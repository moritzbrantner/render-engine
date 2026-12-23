//! The GPU half of the particle simulation (`shaders/particle_sim.wgsl`): one pool of particle
//! slots shared by every emitter of a [`World`](crate::world::World), and the compute passes of a
//! step.
//!
//! Each emitter owns a range of `capacity` slots in the pool, allocated on its first step. The
//! per-emitter counters (alive count, draw arguments) are indexed by its id. A step uploads spawn
//! counts, seeds and modifiers for emitters that can have particles, using staging copies
//! recorded into the encoder so several steps can share one encoder.

use crate::{
    free_ranges::FreeRanges,
    particles::{
        ColorBlend, EmitterState, InitModifier, MAX_GRADIENT_KEYS, MAX_INIT_MODIFIERS,
        ParticleState, ShapeDimension, Value, render_attributes,
    },
    renderer::FrameTimestamps,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuModifier {
    kind: u32,
    mode: u32,
    _pad: [u32; 2],
    a: Vec4,
    b: Vec4,
}

/// `EmitterStep` in `particle_sim.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuEmitterStep {
    world_from_emitter: Mat4,
    accel: Vec4,
    color_t: [f32; MAX_GRADIENT_KEYS],
    color_v: [Vec4; MAX_GRADIENT_KEYS],
    size_t: [f32; MAX_GRADIENT_KEYS],
    size_v: [Vec2; MAX_GRADIENT_KEYS],
    id: u32,
    base: u32,
    capacity: u32,
    seed: u32,
    spawn: u32,
    spawn_first: u32,
    n_mods: u32,
    color_blend: u32,
    n_color: u32,
    n_size: u32,
    /// Flipbook frames over life (0: no flipbook, the sprite index stays 0).
    sprite_frames: u32,
    /// Spawns of earlier entries of the same emitter in this step (its triggered bursts, each an
    /// entry right before its spawner's): this entry's spawns take the dead-stack rows after
    /// theirs. Only an emitter's last entry ages and moves its particles.
    row_offset: u32,
    mods: [GpuModifier; MAX_INIT_MODIFIERS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StepHeader {
    count: u32,
    total_spawn: u32,
    dt: f32,
    _pad: u32,
}

/// `Particle` in `particle_sim.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParticle {
    position: Vec3,
    age: f32,
    velocity: Vec3,
    lifetime: f32,
    color: Vec4,
    size: f32,
    _pad: [f32; 3],
}

/// `Quad` in `particle_sim.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuQuad {
    position: Vec3,
    sprite: u32,
    velocity: Vec3,
    _pad0: u32,
    size: Vec2,
    _pad1: Vec2,
    color: Vec4,
}

const PARTICLE_BYTES: u64 = std::mem::size_of::<GpuParticle>() as u64;
/// `Quad`: what the render pass reads per instance (`particle_pass`).
pub(crate) const QUAD_BYTES: u64 = std::mem::size_of::<GpuQuad>() as u64;
/// `Counters`: draw arguments (`wgpu::util::DrawIndirectArgs`), alive count, padding.
pub(crate) const COUNTER_BYTES: u64 = 32;

mod kind {
    pub const POSITION_SPHERE: u32 = 0;
    pub const POSITION: u32 = 1;
    pub const VELOCITY_SPHERE: u32 = 2;
    pub const VELOCITY: u32 = 3;
    pub const LIFETIME: u32 = 4;
    pub const AGE: u32 = 5;
    pub const SIZE: u32 = 6;
    pub const COLOR: u32 = 7;
    pub const VELOCITY_CONE: u32 = 8;
}

/// `(mode, a, b)` of a vector: constant in `a`, or uniform between `a` and `b`.
fn value<T: Copy>(v: Value<T>, f: impl Fn(T) -> Vec4) -> (u32, Vec4, Vec4) {
    match v {
        Value::Const(c) => (0, f(c), Vec4::ZERO),
        Value::Uniform { min, max } => (1, f(min), f(max)),
    }
}

/// `(mode, a, b)` of a scalar: constant in `a.x`, or uniform between `a.x` and `a.y` (`scalar`
/// in the shader).
fn scalar(v: Value<f32>) -> (u32, Vec4, Vec4) {
    match v {
        Value::Const(c) => (0, Vec4::new(c, 0.0, 0.0, 0.0), Vec4::ZERO),
        Value::Uniform { min, max } => (1, Vec4::new(min, max, 0.0, 0.0), Vec4::ZERO),
    }
}

fn modifier(m: &InitModifier) -> GpuModifier {
    let (kind, (mode, a, b)) = match *m {
        InitModifier::PositionSphere {
            center,
            radius,
            dimension,
        } => (
            kind::POSITION_SPHERE,
            (
                match dimension {
                    ShapeDimension::Volume => 0,
                    ShapeDimension::Surface => 1,
                },
                center.extend(radius),
                Vec4::ZERO,
            ),
        ),
        InitModifier::Position(v) => (kind::POSITION, value(v, |v: Vec3| v.extend(0.0))),
        InitModifier::VelocitySphere { center, speed } => {
            // The speed goes in `b` (`b.x`, or `b.x..b.y`).
            let (mode, speed, _) = scalar(speed);
            (kind::VELOCITY_SPHERE, (mode, center.extend(0.0), speed))
        }
        InitModifier::Velocity(v) => (kind::VELOCITY, value(v, |v: Vec3| v.extend(0.0))),
        InitModifier::VelocityCone {
            direction,
            spread,
            speed,
        } => {
            // The unit axis and the cosine of the half-angle in `a`, the speed in `b`.
            let (mode, speed, _) = scalar(speed);
            let axis = direction.normalize().extend(spread.cos());
            (kind::VELOCITY_CONE, (mode, axis, speed))
        }
        InitModifier::Lifetime(v) => (kind::LIFETIME, scalar(v)),
        InitModifier::Age(v) => (kind::AGE, scalar(v)),
        InitModifier::Size(v) => (kind::SIZE, scalar(v)),
        InitModifier::Color(v) => (kind::COLOR, value(v, |v| v)),
    };
    GpuModifier {
        kind,
        mode,
        _pad: [0; 2],
        a,
        b,
    }
}

fn emitter_step(
    id: u32,
    e: &EmitterState,
    spawn: u32,
    spawn_first: u32,
    seed: u32,
) -> GpuEmitterStep {
    let d = &e.desc;
    assert!(
        d.init.len() <= MAX_INIT_MODIFIERS,
        "an emitter takes at most {MAX_INIT_MODIFIERS} init modifiers"
    );
    let mut s = GpuEmitterStep::zeroed();
    s.world_from_emitter = e.transform;
    s.accel = d.accel.extend(0.0);
    s.id = id;
    s.base = e.base.expect("allocated before the step");
    s.capacity = d.capacity;
    s.seed = seed;
    s.spawn = spawn;
    s.spawn_first = spawn_first;
    s.n_mods = d.init.len() as u32;
    for (g, m) in s.mods.iter_mut().zip(&d.init) {
        *g = modifier(m);
    }
    if let Some(g) = &d.size_over_life {
        assert!(
            g.keys.len() <= MAX_GRADIENT_KEYS,
            "at most {MAX_GRADIENT_KEYS} size keys"
        );
        s.n_size = g.keys.len() as u32;
        for (i, &(t, v)) in g.keys.iter().enumerate() {
            s.size_t[i] = t;
            s.size_v[i] = v;
        }
    }
    s.sprite_frames = d.texture.and_then(|t| t.flipbook).map_or(0, |f| f.frames);
    s.color_blend = 3;
    if let Some(c) = &d.color_over_life
        && !c.gradient.keys.is_empty()
    {
        assert!(
            c.gradient.keys.len() <= MAX_GRADIENT_KEYS,
            "at most {MAX_GRADIENT_KEYS} colour keys"
        );
        s.n_color = c.gradient.keys.len() as u32;
        for (i, &(t, v)) in c.gradient.keys.iter().enumerate() {
            s.color_t[i] = t;
            s.color_v[i] = v;
        }
        s.color_blend = match c.blend {
            ColorBlend::Overwrite => 0,
            ColorBlend::Multiply => 1,
            ColorBlend::Add => 2,
        };
    }
    s
}

/// The simulation's compute pipelines, shared by every world on the renderer's device.
#[derive(Clone)]
pub(crate) struct SimPipelines {
    layout: wgpu::BindGroupLayout,
    /// `update_args` (prepare writes it) and `update_read` (update reads it and dispatches on
    /// it, which a read-write binding would conflict with).
    update_write_layout: wgpu::BindGroupLayout,
    update_read_layout: wgpu::BindGroupLayout,
    device: wgpu::Device,
    /// The renderer's pipeline cache (#391).
    cache: Option<wgpu::PipelineCache>,
    /// Compiled for the first emitter, or by a warm-up that names particles: a game without
    /// particles compiles none.
    passes: std::sync::Arc<std::sync::OnceLock<SimPasses>>,
}

/// The simulation's three passes.
struct SimPasses {
    init: wgpu::ComputePipeline,
    prepare: wgpu::ComputePipeline,
    update: wgpu::ComputePipeline,
}

impl SimPipelines {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle sim"),
            entries: &[
                storage(0, true),
                storage(1, false),
                storage(2, false),
                storage(3, false),
                storage(4, false),
                storage(5, false),
                storage(6, false),
            ],
        });
        let update_layout = |read_only| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle update"),
                entries: &[storage(0, read_only)],
            })
        };
        let (update_write_layout, update_read_layout) = (update_layout(false), update_layout(true));
        Self {
            layout,
            update_write_layout,
            update_read_layout,
            device: device.clone(),
            cache: cache.cloned(),
            passes: Default::default(),
        }
    }

    /// Compiles the passes unless they are.
    pub(crate) fn warm_up(&self) {
        self.passes();
    }

    fn passes(&self) -> &SimPasses {
        self.passes.get_or_init(|| self.compile())
    }

    fn compile(&self) -> SimPasses {
        let device = &self.device;
        let cache = self.cache.as_ref();
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/particle_sim.wgsl"));
        let pipeline = |entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: groups,
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache,
            })
        };
        let layout = Some(&self.layout);
        SimPasses {
            init: pipeline("init", &[layout]),
            prepare: pipeline("prepare", &[layout, Some(&self.update_write_layout)]),
            update: pipeline("update", &[layout, None, Some(&self.update_read_layout)]),
        }
    }
}

/// Buffers sized for `slots` particle slots, `ids` emitter ids and `per_step` emitters a step.
struct Buffers {
    slots: u32,
    ids: u32,
    per_step: u32,
    particles: wgpu::Buffer,
    dead: wgpu::Buffer,
    quads: wgpu::Buffer,
    lists: [wgpu::Buffer; 2],
    counters: wgpu::Buffer,
    update: wgpu::Buffer,
    step: wgpu::Buffer,
    /// `groups[i]` reads alive list `i` and writes list `1 - i`.
    groups: [wgpu::BindGroup; 2],
    /// `update` for prepare (read-write, group 1) and for update (read-only, group 2).
    update_groups: [wgpu::BindGroup; 2],
}

impl Buffers {
    fn new(
        device: &wgpu::Device,
        pipelines: &SimPipelines,
        slots: u32,
        ids: u32,
        per_step: u32,
    ) -> Self {
        use wgpu::BufferUsages as U;
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: usage | U::STORAGE | U::COPY_SRC | U::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let n = u64::from(slots);
        let particles = buffer("particles", n * PARTICLE_BYTES, U::empty());
        let dead = buffer("particle dead slots", n * 4, U::empty());
        let quads = buffer("particle quads", n * QUAD_BYTES, U::VERTEX);
        let lists = [
            buffer("particle alive list", n * 4, U::empty()),
            buffer("particle alive list", n * 4, U::empty()),
        ];
        let counters = buffer(
            "particle counters",
            u64::from(ids) * COUNTER_BYTES,
            U::INDIRECT,
        );
        let update = buffer("particle update", 16 + u64::from(per_step) * 4, U::INDIRECT);
        let step = buffer(
            "particle step",
            (std::mem::size_of::<StepHeader>()
                + per_step as usize * std::mem::size_of::<GpuEmitterStep>()) as u64,
            U::empty(),
        );
        let group = |current: &wgpu::Buffer, next: &wgpu::Buffer| {
            let all = [&step, &particles, &dead, &quads, &counters, current, next];
            let entries: Vec<_> = all
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle sim"),
                layout: &pipelines.layout,
                entries: &entries,
            })
        };
        let groups = [group(&lists[0], &lists[1]), group(&lists[1], &lists[0])];
        let update_group = |layout| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particle update"),
                layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: update.as_entire_binding(),
                }],
            })
        };
        let update_groups = [
            update_group(&pipelines.update_write_layout),
            update_group(&pipelines.update_read_layout),
        ];
        Self {
            update_groups,
            slots,
            ids,
            per_step,
            particles,
            dead,
            quads,
            lists,
            counters,
            update,
            step,
            groups,
        }
    }
}

/// Uploads into the pool's buffers, recorded into the encoder: [`Uploads::write`] queues bytes for
/// a target range, and [`Uploads::flush`] puts them in a staging buffer with
/// `Queue::write_buffer` and records copies into the targets, so they land in order with the
/// encoder's other commands. Flushes share a staging buffer, each taking the next bytes of it
/// (an emitter fed each frame, `set_particles`, flushes on its own, as every step does); its
/// bytes are taken again once the work of every encoder that copied from it is done. Unlike
/// `wgpu::util::StagingBelt` nothing is mapped: on the WebGPU backend the belt creates its
/// chunks `mappedAtCreation` and old ones are only freed by the JS garbage collector, which ran
/// SwiftShader out of mappable memory after about 200 frames (#108).
struct Uploads {
    device: wgpu::Device,
    queue: wgpu::Queue,
    staging: Vec<Staging>,
    bytes: Vec<u8>,
    uploaded_bytes: u64,
    /// `(target, target offset, staging offset, size)`.
    copies: Vec<(wgpu::Buffer, u64, u64, u64)>,
}

/// A staging buffer: the bytes of it flushes have taken, and the encoders that copy from it and
/// whose work is not done yet.
struct Staging {
    buffer: wgpu::Buffer,
    used: u64,
    pending: Arc<AtomicUsize>,
}

/// A staging buffer's least size.
const STAGING_BYTES: u64 = 1 << 16;

impl Uploads {
    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self {
            device: device.clone(),
            queue: queue.clone(),
            staging: Vec::new(),
            bytes: Vec::new(),
            uploaded_bytes: 0,
            copies: Vec::new(),
        }
    }

    /// Queues writing `bytes` (a multiple of 4 long) at `offset` of `target`.
    fn write(&mut self, target: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let at = self.bytes.len() as u64;
        self.bytes.extend_from_slice(bytes);
        self.copies
            .push((target.clone(), offset, at, bytes.len() as u64));
    }

    /// Records the queued writes into `encoder`.
    fn flush(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if self.copies.is_empty() {
            return;
        }
        let size = self.bytes.len() as u64;
        // A buffer no encoder still copies from starts over.
        for s in &mut self.staging {
            if s.pending.load(Ordering::Acquire) == 0 {
                s.used = 0;
            }
        }
        let fits = self
            .staging
            .iter()
            .position(|s| s.buffer.size() - s.used >= size);
        let i = fits.unwrap_or_else(|| {
            let entry = Staging {
                buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("particle uploads"),
                    size: size.next_power_of_two().max(STAGING_BYTES),
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                used: 0,
                pending: Arc::new(AtomicUsize::new(0)),
            };
            // An idle buffer too small for this upload is replaced, not kept beside it.
            match self.staging.iter().position(|s| s.used == 0) {
                Some(i) => {
                    self.staging[i] = entry;
                    i
                }
                None => {
                    self.staging.push(entry);
                    self.staging.len() - 1
                }
            }
        });
        let s = &mut self.staging[i];
        let base = s.used;
        s.used += size;
        s.pending.fetch_add(1, Ordering::AcqRel);
        self.queue.write_buffer(&s.buffer, base, &self.bytes);
        self.uploaded_bytes += size;
        for (target, offset, at, len) in self.copies.drain(..) {
            encoder.copy_buffer_to_buffer(&s.buffer, base + at, &target, offset, len);
        }
        self.bytes.clear();
        let pending = s.pending.clone();
        encoder.on_submitted_work_done(move || {
            pending.fetch_sub(1, Ordering::AcqRel);
        });
    }
}

/// A world's particle slots and per-emitter counters on the GPU.
pub(crate) struct ParticlePool {
    device: wgpu::Device,
    pipelines: SimPipelines,
    buffers: Buffers,
    /// Which alive list the next step reads.
    current: usize,
    uploads: Uploads,
    free_slots: FreeRanges,
    /// Greatest slot end ever requested. GPU buffers retain their capacity after a removal.
    slot_end: u32,
    pub(crate) allocation_probes: u64,
}

impl ParticlePool {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, pipelines: &SimPipelines) -> Self {
        Self {
            buffers: Buffers::new(device, pipelines, 0, 0, 0),
            device: device.clone(),
            pipelines: pipelines.clone(),
            current: 0,
            uploads: Uploads::new(device, queue),
            free_slots: FreeRanges::new(u32::MAX),
            slot_end: 0,
            allocation_probes: 0,
        }
    }

    /// The quads the last step wrote (`QUAD_BYTES` each, an emitter's at its base slot) and the
    /// draw arguments by emitter id (`COUNTER_BYTES` each).
    pub fn draw_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.buffers.quads, &self.buffers.counters)
    }

    /// Returns an emitter's slot range to the pool.
    pub fn free(&mut self, base: u32, len: u32) {
        self.free_slots.give(base..base + len);
    }

    /// Takes the lowest available contiguous range, including the space after live emitters.
    fn allocate(&mut self, len: u32) -> u32 {
        // For the emitter's first step, not its first burst mid-play.
        self.pipelines.warm_up();
        let start = self
            .free_slots
            .take_counted(len, &mut self.allocation_probes)
            .expect("particle slots exceed the u32 address space");
        self.slot_end = self.slot_end.max(start + len);
        start
    }

    /// Grows the buffers to at least the given sizes, copying what the old ones hold.
    fn reserve(&mut self, encoder: &mut wgpu::CommandEncoder, slots: u32, ids: u32, per_step: u32) {
        let old = &self.buffers;
        if slots <= old.slots && ids <= old.ids && per_step <= old.per_step {
            return;
        }
        let grow = |need: u32, have: u32| {
            if need <= have {
                have
            } else {
                need.max(have * 2)
            }
        };
        let new = Buffers::new(
            &self.device,
            &self.pipelines,
            grow(slots, old.slots),
            grow(ids, old.ids),
            grow(per_step, old.per_step),
        );
        let n = u64::from(old.slots);
        let copy = |encoder: &mut wgpu::CommandEncoder,
                    from: &wgpu::Buffer,
                    to: &wgpu::Buffer,
                    size: u64| {
            if size > 0 {
                encoder.copy_buffer_to_buffer(from, 0, to, 0, size);
            }
        };
        copy(encoder, &old.particles, &new.particles, n * PARTICLE_BYTES);
        copy(encoder, &old.dead, &new.dead, n * 4);
        copy(encoder, &old.quads, &new.quads, n * QUAD_BYTES);
        copy(encoder, &old.lists[0], &new.lists[0], n * 4);
        copy(encoder, &old.lists[1], &new.lists[1], n * 4);
        copy(
            encoder,
            &old.counters,
            &new.counters,
            u64::from(old.ids) * COUNTER_BYTES,
        );
        self.buffers = new;
    }

    /// Grows the buffers for every allocated range, `ids` emitter ids and `per_step` step
    /// entries.
    fn reserve_for(&mut self, encoder: &mut wgpu::CommandEncoder, ids: u32, per_step: u32) {
        self.reserve(encoder, self.slot_end, ids, per_step);
    }

    /// Records replacing emitter `id`'s particles with `states` (those still alive, at most its
    /// capacity), in slots `0..n` of its range: their attributes for later steps, the alive list
    /// the next step reads, the counters and the quads the render pass draws.
    pub fn set_particles(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        id: u32,
        e: &mut EmitterState,
        states: &[ParticleState],
    ) {
        let capacity = e.desc.capacity;
        let base = match e.base {
            Some(base) => base,
            None => *e.base.insert(self.allocate(capacity)),
        };
        self.reserve_for(encoder, id + 1, 0);
        let states: Vec<&ParticleState> = states
            .iter()
            .filter(|p| p.age < p.lifetime)
            .take(capacity as usize)
            .collect();
        let n = states.len() as u32;
        e.may_have_particles = n > 0;
        let particles: Vec<GpuParticle> = states
            .iter()
            .map(|p| GpuParticle {
                position: p.position,
                age: p.age,
                velocity: p.velocity,
                lifetime: p.lifetime,
                color: p.color,
                size: p.size,
                _pad: [0.0; 3],
            })
            .collect();
        let quads: Vec<GpuQuad> = states
            .iter()
            .map(|p| {
                let (size, color, sprite) = render_attributes(&e.desc, p);
                GpuQuad {
                    position: p.position,
                    sprite,
                    velocity: p.velocity,
                    _pad0: 0,
                    size,
                    _pad1: Vec2::ZERO,
                    color,
                }
            })
            .collect();
        let slots: Vec<u32> = (0..n).collect();
        // Rows below n hold the snapshot. Every free row still names its own slot.
        let counters: [u32; 8] = [6, n, 0, 0, n, n, 0, 0];
        let b = &self.buffers;
        let base = u64::from(base);
        let mut write = |buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]| {
            self.uploads.write(buffer, offset, bytes);
        };
        write(
            &b.particles,
            base * PARTICLE_BYTES,
            bytemuck::cast_slice(&particles),
        );
        write(&b.quads, base * QUAD_BYTES, bytemuck::cast_slice(&quads));
        write(
            &b.lists[self.current],
            base * 4,
            bytemuck::cast_slice(&slots),
        );
        write(
            &b.counters,
            u64::from(id) * COUNTER_BYTES,
            bytemuck::cast_slice(&counters),
        );
        self.uploads.flush(encoder);
    }

    /// Records one step of `dt` seconds for `emitters` (`(id, state)`): allocates and resets the
    /// ranges of new emitters, ticks the spawners and the seed chains, uploads the step and
    /// runs init, prepare and update in one compute pass (timed by two queries at
    /// `timestamps.first`).
    pub fn step<'a>(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        emitters: impl Iterator<Item = (u32, &'a mut EmitterState)>,
        dt: f32,
        cosmetic_scale: f32,
        timestamps: Option<FrameTimestamps<'_>>,
    ) -> u32 {
        let mut emitters: Vec<(u32, &mut EmitterState)> = emitters.collect();
        let mut fresh = Vec::new();
        for (id, e) in &mut emitters {
            if e.base.is_none() {
                e.base = Some(self.allocate(e.desc.capacity));
                fresh.push(*id);
            }
        }
        let ids = emitters.iter().map(|(id, _)| id + 1).max().unwrap_or(0);
        // Per emitter, an entry per triggered burst (spawning at its transform), then the
        // spawner's entry, which also ages and moves every particle of the emitter.
        let mut steps = Vec::with_capacity(emitters.len());
        let mut total_spawn = 0;
        for (id, e) in &mut emitters {
            let (spawn, seed) = e.tick(dt, cosmetic_scale);
            // The init pass drops the rows at and past the capacity: they are not dispatched
            // either, so a huge burst or a long step's spawns stay within a dispatch's reach.
            let capacity = e.desc.capacity;
            let mut row_offset = 0;
            for (count, transform) in std::mem::take(&mut e.bursts) {
                if row_offset == capacity {
                    break;
                }
                if count == 0 {
                    continue; // Thinned away by the cosmetic budget.
                }
                let count = count.min(capacity - row_offset);
                let mut s = emitter_step(*id, e, count, total_spawn, seed);
                s.world_from_emitter = transform;
                s.row_offset = row_offset;
                steps.push(s);
                total_spawn += count;
                row_offset += count;
            }
            // Only skip after ticking the spawner, seed and cosmetic carry. Even
            // an inactive emitter can have a triggered burst or surviving particles.
            e.may_have_particles |= row_offset > 0 || spawn > 0;
            if !e.may_have_particles {
                continue;
            }
            let spawn = spawn.min(capacity - row_offset);
            let mut s = emitter_step(*id, e, spawn, total_spawn, seed);
            s.row_offset = row_offset;
            steps.push(s);
            total_spawn += spawn;
        }
        // Keep room for each emitter to wake without reallocating the pool.
        self.reserve_for(encoder, ids, steps.len().max(emitters.len()) as u32);
        for id in fresh {
            encoder.clear_buffer(
                &self.buffers.counters,
                u64::from(id) * COUNTER_BYTES,
                Some(COUNTER_BYTES),
            );
        }
        let b = &self.buffers;
        let header = StepHeader {
            count: steps.len() as u32,
            total_spawn,
            dt,
            _pad: 0,
        };
        if steps.is_empty() {
            // Honour requested timestamps even when the pass has no dispatches.
            if timestamps.is_none() {
                return 0;
            }
        } else {
            let mut bytes = bytemuck::bytes_of(&header).to_vec();
            bytes.extend_from_slice(bytemuck::cast_slice(&steps));
            self.uploads.write(&b.step, 0, &bytes);
            self.uploads.flush(encoder);
        }

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("particle simulation"),
            timestamp_writes: timestamps
                .as_ref()
                .map(|t| wgpu::ComputePassTimestampWrites {
                    query_set: t.query_set,
                    beginning_of_pass_write_index: Some(t.first),
                    end_of_pass_write_index: Some(t.first + 1),
                }),
        });
        if !steps.is_empty() {
            let passes = self.pipelines.passes();
            pass.set_bind_group(0, &b.groups[self.current], &[]);
            if total_spawn > 0 {
                pass.set_pipeline(&passes.init);
                pass.dispatch_workgroups(total_spawn.div_ceil(64), 1, 1);
            }
            pass.set_pipeline(&passes.prepare);
            pass.set_bind_group(1, &b.update_groups[0], &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_bind_group(1, None, &[]);
            pass.set_bind_group(2, &b.update_groups[1], &[]);
            pass.set_pipeline(&passes.update);
            pass.dispatch_workgroups_indirect(&b.update, 0);
            self.current = 1 - self.current;
        }
        header.count
    }

    pub fn uploaded_bytes(&self) -> u64 {
        self.uploads.uploaded_bytes
    }

    /// Every emitter id's alive count after the last submitted step (a readback); empty if the
    /// device is lost.
    pub async fn read_alive(&self, queue: &wgpu::Queue) -> Vec<u32> {
        let size = u64::from(self.buffers.ids) * COUNTER_BYTES;
        if size == 0 {
            return Vec::new();
        }
        let Some(bytes) = crate::readback::read_buffer(
            &self.device,
            queue,
            &self.buffers.counters,
            size,
            "particle alive readback",
        )
        .await
        else {
            return Vec::new();
        };
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&bytes);
        // `Counters::alive` is the fifth word of each.
        words.as_chunks::<8>().0.iter().map(|c| c[4]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flushes of a frame share a staging buffer, each with its own bytes of it, and the
    /// frames after take those bytes again: feeding many emitters holds one buffer, not one
    /// each.
    #[test]
    fn flushes_share_a_staging_buffer_and_take_its_bytes_again() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let (device, queue) = (gpu.renderer().device(), gpu.renderer().queue());
        let target = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut uploads = Uploads::new(device, queue);
        for frame in 0..4u32 {
            let mut encoder = device.create_command_encoder(&Default::default());
            for k in 0..16u32 {
                let word = frame * 100 + k;
                uploads.write(&target, u64::from(k) * 4, &word.to_le_bytes());
                uploads.flush(&mut encoder);
            }
            queue.submit([encoder.finish()]);
            let bytes = pollster::block_on(crate::readback::read_buffer(
                device, queue, &target, 64, "test",
            ))
            .expect("read back");
            let words: &[u32] = bytemuck::cast_slice(&bytes);
            let written: Vec<u32> = (0..16).map(|k| frame * 100 + k).collect();
            assert_eq!(words, written, "frame {frame}");
            assert_eq!(uploads.staging.len(), 1, "frame {frame}");
            assert_eq!(uploads.staging[0].used, 64, "frame {frame}");
        }
        // An upload larger than the buffer takes a larger one in its place once it is idle.
        let large = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 2 * STAGING_BYTES,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        uploads.write(&large, 0, &vec![7u8; 2 * STAGING_BYTES as usize]);
        uploads.flush(&mut encoder);
        queue.submit([encoder.finish()]);
        assert_eq!(uploads.staging.len(), 1);
        assert_eq!(uploads.staging[0].buffer.size(), 2 * STAGING_BYTES);
    }
}
