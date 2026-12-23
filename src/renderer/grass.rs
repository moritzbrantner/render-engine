//! The grass field's GPU side (#298, `grass.rs`): each frame `prepare` culls the world's grass
//! tiles against the frustum and the view's distance and lists one job per visible tile, species
//! and lattice level; a compute pass (`grass_place.wgsl`) places, culls and shapes every
//! candidate blade of those jobs into a near and a far list; the main pass draws both lists with
//! two indirect draws (15 and 7 vertices a blade, `grass.wgsl`) in a part of its own after the
//! opaque draws. A list over its capacity thins evenly (#365): the placement counts its blades by
//! how much thinning would still keep them, a one-workgroup `resolve` picks the share that fits,
//! and the next frame places at it; a list that ran out of room is placed again at once, through
//! an indirect dispatch that is empty otherwise.

use super::{
    DEPTH_FORMAT, Growable, HDR_FORMAT, MainTargets, Renderer, Stamps, TrackedPass, Viewport,
    msaa::PerTargets,
    pipelines::main_source,
    trample::{TrampleFrame, TramplePipelines, trample_source},
    warm_up::{Family, LazyPipelines},
};
use crate::{
    grass::{
        GrassView, MAX_GRASS_SPECIES, SCATTER_CHANNELS, distance_density, f16_to_f32,
        nearest_distance, scatter_levels, tile_levels,
    },
    world::World,
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::sync::OnceLock;

/// Bytes of a placed blade (`GrassBlade` in `grass_place.wgsl`).
const BLADE_BYTES: u64 = 32;
/// Threads per placement workgroup.
const GROUP: u32 = 64;
/// Vertices of a near and a far blade (7 and 3 segments).
const NEAR_VERTICES: u32 = 15;
const FAR_VERTICES: u32 = 7;
/// Blades per instance of the near and far draws: one instance draws a batch of blades through
/// a static 16-bit index buffer (`index_buffer`), so vertex warps are full and shared vertices
/// reused, instead of one tiny strip per instance.
const NEAR_BATCH: u32 = 4096;
const FAR_BATCH: u32 = 8192;
/// Words of the draws buffer: two `DrawIndexedIndirectArgs` (near at 0, far at 5), then the near
/// and far blade counts (10, 11).
const DRAW_WORDS: usize = 12;
/// Bins per list of the thinning over the capacity (#365, `THIN_BINS` in `grass_place.wgsl`), and
/// per halving of the share.
const THIN_BINS: u32 = 768;
const THIN_PER_OCTAVE: f32 = 64.0;
/// Bytes of the thinning's state before its bins (`GrassThin`: the lists placed again and run
/// out of room, the cut each keeps, the cut this frame's blades were kept from).
const THIN_HEADER: u64 = 32;

/// The share of its blades a list thinned from bin `cut` keeps (1 for none).
fn thin_share(cut: u32) -> f32 {
    if cut == 0 {
        1.0
    } else {
        (-(cut as f32) / THIN_PER_OCTAVE).exp2()
    }
}

/// The draws buffer at the start of a frame: each draw's full batch of indices, no instance yet;
/// no blades.
const DRAW_RESET: [u32; DRAW_WORDS] = [
    NEAR_BATCH * (NEAR_VERTICES - 2) * 3,
    0,
    0,
    0,
    0,
    FAR_BATCH * (FAR_VERTICES - 2) * 3,
    0,
    0,
    0,
    0,
    0,
    0,
];

/// The triangle list of `batch` blades of `vertices` each (a strip per blade).
fn index_buffer(device: &wgpu::Device, vertices: u32, batch: u32) -> wgpu::Buffer {
    let mut indices: Vec<u16> = Vec::with_capacity((batch * (vertices - 2) * 3) as usize);
    for blade in 0..batch {
        let base = blade * vertices;
        for k in 0..vertices - 2 {
            indices.extend([base + k, base + k + 1, base + k + 2].map(|i| i as u16));
        }
    }
    wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some("grass indices"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        },
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    planes: [Vec4; 5],
    eye: Vec4,
    view: Vec4,
    wind: Vec4,
    wind_gust: Vec4,
    counts: [u32; 4],
    /// The placement's workgroups along x and y (#365: the re-place's).
    groups: [u32; 4],
    /// The scatter (#368): its first job, the end of its jobs, its capacity and lists.
    scatter: [u32; 4],
    /// Its workgroups along x and y, and 1 when it writes previous transforms (#356).
    scatter_groups: [u32; 4],
    /// `GrassView::scatter_density`.
    scatter_view: Vec4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Job {
    tile: u32,
    species: u32,
    level: u32,
    first_group: u32,
    start: [i32; 2],
    count: [u32; 2],
    /// The square of its tile, `[min, max)` on x and z.
    rect: [f32; 4],
}

/// What the last frame's grass placement kept (#298), read back
/// ([`Renderer::read_grass_counts`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrassCounts {
    /// Blades in the near and far lists.
    pub near: u32,
    pub far: u32,
    /// The share of its blades each list kept (#365): 1 when they fit
    /// [`GrassView::max_blades`], else the share that fits, kept evenly as that much lower a
    /// [`GrassView::density`] would keep them, the blades widened by its inverse square root.
    pub near_share: f32,
    pub far_share: f32,
}

/// What a frame's grass placement did on the CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrassWork {
    /// Tile slots visited while culling the world for this view.
    pub tile_slots_examined: u32,
    /// Tiles in the frustum and within the view's distance.
    pub tiles: u32,
    /// Jobs (tile, species, level) dispatched.
    pub jobs: u32,
    /// Candidate blades the placement tests.
    pub candidates: u64,
    /// Candidate plants the scatter tests (#368).
    pub scatter_candidates: u64,
    /// Scatter draw descriptions checked against the world's meshes and materials.
    pub scatter_lists_examined: u32,
    /// Bytes uploaded to reset the scatter's indexed indirect draws.
    pub scatter_reset_bytes: u64,
}

/// The grass's layouts and pipelines, created by the first frame with grass or a warm-up; each
/// pipeline compiles on its first use.
pub(super) struct GrassPipelines {
    place_layout: wgpu::BindGroupLayout,
    /// The thinning's share per list and the re-place's arguments (#365), after the placement:
    /// its group 0 (the frame, the draws and the thinning) and 1.
    resolve_frame_layout: wgpu::BindGroupLayout,
    resolve_layout: wgpu::BindGroupLayout,
    /// The blades' order (#413, `grass_order.wgsl`): the lists as placed, their runs, and the
    /// lists drawn.
    order_layout: wgpu::BindGroupLayout,
    /// The placement, its resolve and the blades' order.
    compute: OnceLock<GrassCompute>,
    draw_layout: wgpu::BindGroupLayout,
    /// The draws' groups: the frame, the lighting and `draw_layout`.
    draw_pipeline_layout: wgpu::PipelineLayout,
    /// The near and far draws' batches of blades as triangle lists.
    near_indices: wgpu::Buffer,
    far_indices: wgpu::Buffer,
    /// Near ([`NEAR`]) and far ([`FAR`]) per main-pass targets, compiled on first use or in a
    /// warm-up, in the background like the main pass's variants (#371). Blades are lit per
    /// vertex, through the reference light loop (a vertex has no pixel to look its light cluster
    /// up by).
    draws: PerTargets<LazyPipelines>,
    /// Their trample variants (#590, `trample_source`), drawn while the viewport has a trample
    /// map; without one the blades draw through `draws`, whose module is `grass.wgsl` as it is.
    trample_draws: PerTargets<LazyPipelines>,
    /// The trample map's layouts (#590): the blades' group 3.
    trample: TramplePipelines,
}

/// The placement's compute pipelines, and the trample map's stamp (#590).
struct GrassCompute {
    place: wgpu::ComputePipeline,
    resolve: wgpu::ComputePipeline,
    /// The blades' order (#413): the runs' offsets per block of workgroups, the blocks', and the
    /// runs copied into the drawn lists.
    order_blocks: wgpu::ComputePipeline,
    order_top: wgpu::ComputePipeline,
    order: wgpu::ComputePipeline,
    stamp: wgpu::ComputePipeline,
}

/// The near blades' draw in a [`Family::Grass`].
const NEAR: usize = 0;
/// The far blades'.
const FAR: usize = 1;

/// `lit.wgsl`'s block between `// <name>-begin` and `// <name>-end`.
pub(super) fn lit_block(name: &str) -> &'static str {
    let lit = include_str!("../shaders/lit.wgsl");
    let begin = lit
        .find(&format!("// {name}-begin"))
        .expect("lit.wgsl has the block's begin marker");
    let end = lit
        .find(&format!("// {name}-end"))
        .expect("lit.wgsl has the block's end marker");
    &lit[begin..end]
}

/// The placement's module: `lit.wgsl`'s hash and gust blocks, then `grass_place.wgsl`.
fn place_source() -> String {
    [
        lit_block("sampling-hash"),
        lit_block("wind-gust"),
        include_str!("../shaders/grass_common.wgsl"),
        include_str!("../shaders/grass_place.wgsl"),
    ]
    .join("\n")
}

/// The blades' order's module (#413): `place_source`'s prefix, then `grass_order.wgsl`.
fn order_source() -> String {
    [
        lit_block("sampling-hash"),
        lit_block("wind-gust"),
        include_str!("../shaders/grass_common.wgsl"),
        include_str!("../shaders/grass_order.wgsl"),
    ]
    .join("\n")
}

/// Placement workgroups per block of the blades' order (`ORDER_BLOCK` in `grass_order.wgsl`).
const ORDER_BLOCK: u32 = 256;

/// Bytes of the runs buffer for `groups` placement workgroups (`runs` in `grass_order.wgsl`).
fn runs_bytes(groups: u32) -> u64 {
    u64::from(6 * groups + 2 * groups.div_ceil(ORDER_BLOCK)) * 4
}

impl GrassPipelines {
    fn new(renderer: &Renderer) -> Self {
        let device = &renderer.device;
        let entry = |binding, ty, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let buffer = |ty| wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let uniform = buffer(wgpu::BufferBindingType::Uniform);
        let read = buffer(wgpu::BufferBindingType::Storage { read_only: true });
        let write = buffer(wgpu::BufferBindingType::Storage { read_only: false });
        let compute = wgpu::ShaderStages::COMPUTE;
        let place_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass place"),
            entries: &[
                entry(0, uniform, compute),
                entry(1, uniform, compute),
                entry(2, read, compute),
                entry(3, read, compute),
                entry(4, read, compute),
                entry(5, write, compute),
                entry(6, write, compute),
                // The blades' previous tilts under temporal anti-aliasing (#356).
                entry(7, write, compute),
                // The thinning over the capacity (#365).
                entry(8, write, compute),
                // The workgroups' runs of blades (#413).
                entry(9, write, compute),
            ],
        });
        // `resolve`'s group 0: what it reads of the placement's (all of it would be one storage
        // buffer more than a stage may have, with group 1).
        let resolve_frame_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("grass resolve frame"),
                entries: &[
                    entry(0, uniform, compute),
                    entry(6, write, compute),
                    entry(8, write, compute),
                ],
            });
        // The re-place's indirect arguments, bound for `resolve` alone: the re-place reads them
        // as arguments, so its own groups must not hold them writable.
        let resolve_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass resolve"),
            entries: &[entry(0, write, compute)],
        });
        // The blades' order (#413): the frame, the lists as placed, their counts and previous
        // tilts, each slot's run, the runs, and the lists drawn and their previous tilts (the two
        // tilts' bindings writable: without temporal anti-aliasing both are the same empty
        // buffer).
        let order_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass order"),
            entries: &[
                entry(0, uniform, compute),
                entry(5, read, compute),
                entry(6, read, compute),
                entry(7, write, compute),
                entry(8, write, compute),
                entry(9, write, compute),
                entry(10, write, compute),
                entry(11, write, compute),
            ],
        });
        let draw = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass draw"),
            entries: &[
                entry(0, read, wgpu::ShaderStages::VERTEX),
                entry(1, uniform, draw),
                entry(2, uniform, draw),
                // The blade counts, read past the last batch's end.
                entry(3, read, wgpu::ShaderStages::VERTEX),
                // The blades' previous tilts under temporal anti-aliasing (#356).
                entry(4, read, wgpu::ShaderStages::VERTEX),
            ],
        });
        let trample = TramplePipelines::new(device);
        let draw_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("grass"),
            bind_group_layouts: &[
                Some(&renderer.frame_layout),
                Some(&renderer.lighting_layout),
                Some(&draw_layout),
                Some(&trample.draw_layout),
            ],
            immediate_size: 0,
        });
        Self {
            place_layout,
            resolve_frame_layout,
            resolve_layout,
            order_layout,
            compute: OnceLock::new(),
            draw_layout,
            draw_pipeline_layout,
            near_indices: index_buffer(device, NEAR_VERTICES, NEAR_BATCH),
            far_indices: index_buffer(device, FAR_VERTICES, FAR_BATCH),
            draws: Default::default(),
            trample_draws: Default::default(),
            trample,
        }
    }

    /// The placement, its resolve and the blades' order, compiled now if this is their first use.
    fn compute(&self, renderer: &Renderer) -> &GrassCompute {
        self.compute.get_or_init(|| {
            let (device, cache) = (&renderer.device, renderer.pipeline_cache());
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grass place"),
                source: wgpu::ShaderSource::Wgsl(place_source().into()),
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grass place"),
                bind_group_layouts: &[Some(&self.place_layout)],
                immediate_size: 0,
            });
            let place = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grass place"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("place"),
                compilation_options: Default::default(),
                cache,
            });
            let resolve = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("grass resolve"),
                layout: Some(
                    &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("grass resolve"),
                        bind_group_layouts: &[
                            Some(&self.resolve_frame_layout),
                            Some(&self.resolve_layout),
                        ],
                        immediate_size: 0,
                    }),
                ),
                module: &module,
                entry_point: Some("resolve"),
                compilation_options: Default::default(),
                cache,
            });
            let order_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("grass order"),
                source: wgpu::ShaderSource::Wgsl(order_source().into()),
            });
            let order_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("grass order"),
                bind_group_layouts: &[Some(&self.order_layout)],
                immediate_size: 0,
            });
            let order = |entry_point| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry_point),
                    layout: Some(&order_layout),
                    module: &order_module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache,
                })
            };
            let stamp = self.trample.stamp(device, cache);
            GrassCompute {
                place,
                resolve,
                order_blocks: order("order_blocks"),
                order_top: order("order_top"),
                order: order("order"),
                stamp,
            }
        })
    }

    /// The near and far draws into the main pass's `targets` (#356), `trampled` their trample
    /// variant (#590): their module is created now if this is the first use of `targets`, and
    /// each pipeline compiles on its own first use (#371).
    fn draws(&self, renderer: &Renderer, targets: MainTargets, trampled: bool) -> &LazyPipelines {
        let set = if trampled {
            &self.trample_draws
        } else {
            &self.draws
        };
        set.get(targets, || {
            let device = &renderer.device;
            let mut source = main_source(include_str!("../shaders/lit.wgsl"), targets);
            if trampled {
                source = trample_source(&source);
            }
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(if trampled { "grass trample" } else { "grass" }),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            LazyPipelines::new(
                device,
                renderer.pipeline_cache(),
                &module,
                Family::Grass {
                    layout: self.draw_pipeline_layout.clone(),
                    targets,
                },
            )
        })
    }
}

/// The near ([`NEAR`]) or far ([`FAR`]) blades' draw over `module` (the main pass's for
/// `targets`), for [`Family::Grass`]: its colour and, under temporal anti-aliasing, its motion
/// (#356).
pub(super) fn draw_pipeline(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    targets: MainTargets,
    index: usize,
) -> wgpu::RenderPipeline {
    let mut color_targets = vec![Some(wgpu::ColorTargetState {
        format: HDR_FORMAT,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    if targets.motion {
        color_targets.push(Some(wgpu::ColorTargetState {
            format: super::taa::MOTION_FORMAT,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }));
    }
    let entry = if index == NEAR {
        "grass_near_vs"
    } else {
        "grass_far_vs"
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: targets.samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("grass_fs"),
            compilation_options: Default::default(),
            targets: &color_targets,
        }),
        multiview_mask: None,
        cache,
    })
}

impl Renderer {
    fn grass_pipelines(&self) -> &GrassPipelines {
        self.grass_pipelines
            .get_or_init(|| GrassPipelines::new(self))
    }

    /// The trample map's layouts (#590).
    pub(super) fn grass_trample(&self) -> &TramplePipelines {
        &self.grass_pipelines().trample
    }

    /// The grass's near and far draws into `targets`, `trampled` their trample variant (#590),
    /// for `Renderer::warm_up` (#371).
    pub(super) fn grass_draws(&self, targets: MainTargets, trampled: bool) -> &LazyPipelines {
        self.grass_pipelines().draws(self, targets, trampled)
    }

    /// The grass draws' families created so far.
    pub(super) fn grass_draw_sets(&self) -> Vec<&LazyPipelines> {
        self.grass_pipelines.get().map_or_else(Vec::new, |p| {
            p.draws.built().chain(p.trample_draws.built()).collect()
        })
    }
}

/// One viewport's grass: its per-frame jobs and the blades the placement writes.
pub(super) struct GrassFrame {
    pub(super) frame_buffer: wgpu::Buffer,
    view_buffer: wgpu::Buffer,
    pub(super) jobs: Growable,
    jobs_cpu: Vec<Job>,
    /// The near and far lists drawn: `placed` in the order of the placement's workgroups (#413).
    blades: wgpu::Buffer,
    /// The lists as placed, each workgroup's run where it was appended.
    placed: wgpu::Buffer,
    /// Per slot of `placed`, the placement workgroup whose run holds it.
    slot_runs: wgpu::Buffer,
    /// Each placement workgroup's runs and their places in the drawn lists (`runs` in
    /// `grass_order.wgsl`).
    runs: Growable,
    near_capacity: u32,
    far_capacity: u32,
    /// The two indirect draws, whose instance counts the placement appends to.
    draws: wgpu::Buffer,
    /// The draws' starting values (index counts, no instances, no blades), copied over them at
    /// the start of every encoded frame: a prepared frame may be encoded more than once.
    draws_reset: wgpu::Buffer,
    /// The thinning over the capacity (#365, `GrassThin`): which lists the re-place places and
    /// ran out of room (cleared every encoded frame), the cut each list keeps (from frame to
    /// frame), the cut this frame's were kept from, and the blades per bin (cleared).
    thin: wgpu::Buffer,
    /// The re-place's indirect dispatch, which `resolve` writes.
    replace_groups: wgpu::Buffer,
    resolve_group: Option<wgpu::BindGroup>,
    /// Under temporal anti-aliasing (#356): each kept blade's tilt at the frame before's time,
    /// the near ones from 0, the far ones from `far_tilts`, a 256-byte boundary.
    /// And as placed (`placed_tilts`, #413), the same size.
    previous_tilts: Option<[wgpu::Buffer; 2]>,
    far_tilts: u32,
    place_group: Option<wgpu::BindGroup>,
    resolve_frame_group: Option<wgpu::BindGroup>,
    order_group: Option<wgpu::BindGroup>,
    draw_groups: Option<[wgpu::BindGroup; 2]>,
    /// The world and its grass buffers' serial the groups were built for.
    bound: (u64, u64),
    /// Workgroups to dispatch along x and y; none when no tile is in view.
    groups: (u32, u32),
    /// And in all.
    group_count: u32,
    pub(super) work: GrassWork,
    /// The scatter (#368) while the world has any.
    pub(super) scatter: Option<super::scatter::ScatterFrame>,
    /// The trample map (#590) while anything tramples or a trail is fresh.
    pub(super) trample: Option<TrampleFrame>,
}

impl GrassFrame {
    fn new(device: &wgpu::Device, view: &GrassView) -> Self {
        // The far list's binding starts after the near list's, at a 256-byte boundary.
        let near_capacity = view.max_blades.max(8).next_multiple_of(8);
        let far_capacity = view.max_blades.max(8);
        Self {
            frame_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass frame"),
                size: std::mem::size_of::<FrameUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            view_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass view"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            jobs: Growable::new(device, "grass jobs", wgpu::BufferUsages::STORAGE),
            jobs_cpu: Vec::new(),
            blades: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass blades"),
                size: u64::from(near_capacity + far_capacity) * BLADE_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            placed: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass blades placed"),
                size: u64::from(near_capacity + far_capacity) * BLADE_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            slot_runs: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass slot runs"),
                size: u64::from(near_capacity + far_capacity) * 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            runs: Growable::new(device, "grass runs", wgpu::BufferUsages::STORAGE),
            previous_tilts: None,
            far_tilts: near_capacity.next_multiple_of(64),
            near_capacity,
            far_capacity,
            draws_reset: wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("grass draws reset"),
                    contents: bytemuck::cast_slice(&DRAW_RESET),
                    usage: wgpu::BufferUsages::COPY_SRC,
                },
            ),
            thin: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass thinning"),
                size: THIN_HEADER + u64::from(2 * THIN_BINS) * 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            replace_groups: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass re-place"),
                size: 12,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
            resolve_group: None,
            draws: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("grass draws"),
                size: (DRAW_WORDS * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            place_group: None,
            resolve_frame_group: None,
            order_group: None,
            draw_groups: None,
            bound: (0, 0),
            groups: (0, 0),
            group_count: 0,
            work: GrassWork::default(),
            scatter: None,
            trample: None,
        }
    }

    /// Whether the compute pass and the grass part run this frame.
    pub(super) fn active(&self) -> bool {
        self.groups.0 > 0
    }

    pub(super) fn memory(&self) -> u64 {
        self.frame_buffer.size()
            + self.view_buffer.size()
            + self.jobs.buffer.size()
            + self.blades.size()
            + self.placed.size()
            + self.slot_runs.size()
            + self.runs.buffer.size()
            + self.draws.size()
            + self.draws_reset.size()
            + self.thin.size()
            + self.replace_groups.size()
            + self
                .previous_tilts
                .as_ref()
                .map_or(0, |t| t[0].size() + t[1].size())
            + self.trample.as_ref().map_or(0, TrampleFrame::memory)
            + self
                .scatter
                .as_ref()
                .map_or(0, super::scatter::ScatterFrame::memory)
    }

    pub(super) fn encode_place(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &Renderer,
        stamps: &Stamps,
    ) {
        let scatter = self.scatter.as_ref().filter(|s| s.active());
        if self.active() {
            // Reset here, not in `prepare`: a prepared frame may be encoded more than once.
            encoder.copy_buffer_to_buffer(
                &self.draws_reset,
                0,
                &self.draws,
                0,
                (DRAW_WORDS * 4) as u64,
            );
            // The thinning's lists placed again and run out of room, and its bins; the cuts stay.
            encoder.clear_buffer(&self.thin, 0, Some(8));
            encoder.clear_buffer(&self.thin, THIN_HEADER, None);
        }
        if let Some(s) = scatter {
            s.encode_reset(encoder);
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("grass"),
            timestamp_writes: stamps.compute(),
        });
        if self.active() {
            let p = renderer.grass_pipelines().compute(renderer);
            // The trample map (#590), before the blades that read it are drawn.
            if let Some(t) = &self.trample {
                t.encode(&mut pass, &p.stamp);
            }
            pass.set_pipeline(&p.place);
            pass.set_bind_group(0, self.place_group.as_ref(), &[]);
            pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
            // Over the capacity (#365): the cut that fits, and the lists that ran out of room
            // placed again at it (no workgroups otherwise).
            pass.set_pipeline(&p.resolve);
            pass.set_bind_group(0, self.resolve_frame_group.as_ref(), &[]);
            pass.set_bind_group(1, self.resolve_group.as_ref(), &[]);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&p.place);
            pass.set_bind_group(0, self.place_group.as_ref(), &[]);
            pass.dispatch_workgroups_indirect(&self.replace_groups, 0);
            // The blades' order (#413): the workgroups' runs laid out in their order.
            pass.set_pipeline(&p.order_blocks);
            pass.set_bind_group(0, self.order_group.as_ref(), &[]);
            pass.dispatch_workgroups(self.group_count.div_ceil(ORDER_BLOCK), 1, 1);
            pass.set_pipeline(&p.order_top);
            pass.dispatch_workgroups(1, 1, 1);
            pass.set_pipeline(&p.order);
            let slots = (self.near_capacity + self.far_capacity).div_ceil(ORDER_BLOCK);
            pass.dispatch_workgroups(slots.min(65_535), slots.div_ceil(65_535), 1);
        }
        // The scatter (#368): its plants into their lists, thinned over its capacity.
        if let Some(s) = scatter {
            s.encode_place(&mut pass, renderer);
        }
    }

    /// Whether the grass's compute pass runs: blades or scattered plants to place.
    pub(super) fn places(&self) -> bool {
        self.active() || self.scatter.as_ref().is_some_and(|s| s.active())
    }

    /// The near and far blades, in the main pass's opaque part (groups 0 and 1 bound), drawn
    /// into its `targets`.
    pub(super) fn draw<'r>(
        &'r self,
        pass: &mut TrackedPass<'_, 'r, '_>,
        renderer: &'r Renderer,
        targets: MainTargets,
    ) {
        let p = renderer.grass_pipelines();
        let pipelines = p.draws(renderer, targets, self.trample.is_some());
        let groups = self.draw_groups.as_ref().expect("prepared");
        let trample = self
            .trample
            .as_ref()
            .map_or(&p.trample.off, TrampleFrame::draw_group);
        for (k, indices) in [NEAR, FAR]
            .into_iter()
            .zip([&p.near_indices, &p.far_indices])
        {
            // Left out while it compiles in the background (#322, #371).
            let Some(pipeline) = pipelines.ready(k, renderer.async_pipelines()) else {
                pass.left_out();
                continue;
            };
            pass.pipeline(pipeline);
            pass.bind_group(2, Some(&groups[k]), &[]);
            pass.bind_group(3, Some(trample), &[]);
            pass.index_buffer(indices.slice(..), wgpu::IndexFormat::Uint16);
            pass.draw_indexed_indirect(&self.draws, 20 * k as u64);
        }
    }
}

/// The frustum's planes from a reverse-Z infinite projection: left, right, bottom, top, near,
/// inside where `dot(xyz, p) + w >= 0`.
fn frustum_planes(clip_from_world: Mat4) -> [Vec4; 5] {
    let m = clip_from_world.transpose();
    let (r0, r1, r2, r3) = (m.x_axis, m.y_axis, m.z_axis, m.w_axis);
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2].map(|p| p / p.truncate().length().max(1e-12))
}

/// Whether a box is at least partly inside every plane.
fn box_in(planes: &[Vec4; 5], min: Vec3, max: Vec3) -> bool {
    planes.iter().all(|p| {
        let n = p.truncate();
        let far = Vec3::select(n.cmpge(Vec3::ZERO), max, min);
        n.dot(far) + p.w >= 0.0
    })
}

impl Renderer {
    /// The frame's grass (#298): culls the world's tiles, lists the jobs of the visible ones and
    /// writes the placement's uniforms; drops the viewport's grass state when there is none.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_grass(
        &self,
        viewport: &mut Viewport,
        world: &World,
        clip_from_world: Mat4,
        eye: Vec3,
        time: f32,
        fov_y: f32,
        previous_time: Option<f32>,
    ) {
        let store = world.grass();
        let Some(view) = viewport.grass_view.filter(|_| !store.is_empty()) else {
            viewport.grass = None;
            return;
        };
        let device = &self.device;
        if viewport
            .grass
            .as_ref()
            .is_none_or(|g| g.far_capacity != view.max_blades.max(8))
        {
            viewport.grass = Some(GrassFrame::new(device, &view));
            viewport.work.allocations += 1;
        }
        let frame = viewport.grass.as_mut().expect("just made");
        // Grass that reacts to objects (#590): the trample map around the eye.
        self.prepare_trample(&mut frame.trample, world, &view, eye, time);
        // Temporal anti-aliasing (#356): the blades' tilts the frame before, while it is on.
        if previous_time.is_some() != frame.previous_tilts.is_some() {
            frame.previous_tilts = previous_time.map(|_| {
                ["grass previous tilts", "grass previous tilts placed"].map(|label| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(label),
                        size: u64::from(frame.far_tilts + frame.far_capacity) * 4,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })
                })
            });
            frame.place_group = None;
        }
        let planes = frustum_planes(clip_from_world);
        let tallest = store.tallest().max(store.scatter.tallest);
        frame.jobs_cpu.clear();
        let mut work = GrassWork::default();
        let mut groups = 0u32;
        // Every visible square of every tile in view, nearest first: the blades then append
        // roughly front to back (workgroups run about in dispatch order), so the near ones
        // hide the farther ones from early depth testing.
        let mut squares: Vec<(f32, u32, crate::grass::TilePart)> = Vec::new();
        for tile in store.tiles() {
            work.tile_slots_examined += 1;
            let (lo, hi) = (tile.heights.0 - 0.05, tile.heights.1 + tallest + 0.05);
            let min = Vec3::new(tile.origin.x, lo, tile.origin.y);
            let max = Vec3::new(tile.origin.x + tile.size, hi, tile.origin.y + tile.size);
            let nearest = nearest_distance(tile.origin, tile.size, (lo, hi), eye);
            if nearest >= view.distance || !box_in(&planes, min, max) {
                continue;
            }
            work.tiles += 1;
            for part in &tile.parts {
                let (lo, hi) = (part.heights.0 - 0.05, part.heights.1 + tallest + 0.05);
                let min = Vec3::new(part.min.x, lo, part.min.y);
                let max = Vec3::new(part.max.x, hi, part.max.y);
                let nearest = (eye.clamp(min, max) - eye).length();
                if nearest < view.distance && box_in(&planes, min, max) {
                    squares.push((nearest, tile.slot, *part));
                }
            }
        }
        // Preserve GPU slot order for equal distances when a removal moved a CPU row.
        squares.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(nearest, slot, part) in &squares {
            if distance_density(&view, nearest) <= 0.0 {
                continue;
            }
            for (k, species) in store.species.iter().enumerate().take(MAX_GRASS_SPECIES) {
                if part.max_coverage[k] == 0 {
                    continue;
                }
                for blocks in tile_levels(part.min, part.max, species, &view, nearest) {
                    let candidates = blocks.candidates();
                    frame.jobs_cpu.push(Job {
                        tile: slot,
                        species: k as u32,
                        level: blocks.level,
                        first_group: groups,
                        start: blocks.start.to_array(),
                        count: blocks.count,
                        rect: [part.min.x, part.min.y, part.max.x, part.max.y],
                    });
                    groups += candidates.div_ceil(GROUP);
                    work.candidates += u64::from(candidates);
                }
            }
        }
        // The scatter's jobs (#368), after the blades', their workgroups counted from 0.
        let grass_jobs = frame.jobs_cpu.len() as u32;
        let mut scatter_groups = 0u32;
        for &(nearest, slot, part) in &squares {
            for (k, s) in store.scatter.species.iter().enumerate() {
                if part.max_scatter[s.channel as usize % SCATTER_CHANNELS] == 0 {
                    continue;
                }
                for blocks in scatter_levels(part.min, part.max, s, &view, nearest) {
                    let candidates = blocks.candidates();
                    frame.jobs_cpu.push(Job {
                        tile: slot,
                        species: k as u32,
                        level: blocks.level,
                        first_group: scatter_groups,
                        start: blocks.start.to_array(),
                        count: blocks.count,
                        rect: [part.min.x, part.min.y, part.max.x, part.max.y],
                    });
                    scatter_groups += candidates.div_ceil(GROUP);
                    work.scatter_candidates += u64::from(candidates);
                }
            }
        }
        work.jobs = frame.jobs_cpu.len() as u32;
        frame.work = work;
        frame.groups = if groups == 0 {
            (0, 0)
        } else {
            (groups.min(65_535), groups.div_ceil(65_535))
        };
        frame.group_count = groups;
        if frame.jobs_cpu.is_empty() {
            if let Some(s) = &mut frame.scatter {
                s.groups = (0, 0);
            }
            return;
        }
        let scatter_capacity = view.max_scatter.max(64).next_multiple_of(64);
        let scatter_split = |g: u32| [g.min(65_535), g.div_ceil(65_535)];
        let queue = &self.queue;
        let jobs_bytes = (frame.jobs_cpu.len() * std::mem::size_of::<Job>()) as u64;
        let jobs_grown = frame.jobs.reserve(device, jobs_bytes);
        let runs_grown = frame.runs.reserve(device, runs_bytes(groups));
        queue.write_buffer(&frame.jobs.buffer, 0, bytemuck::cast_slice(&frame.jobs_cpu));
        let (wind, mut wind_gust) = crate::wind::frame_fields(viewport.wind);
        wind_gust.z = 2.0 * (0.5 * fov_y).tan() / viewport.render_height.max(1) as f32;
        wind_gust.w = previous_time.unwrap_or(0.0);
        queue.write_buffer(
            &frame.frame_buffer,
            0,
            bytemuck::bytes_of(&FrameUniform {
                planes,
                eye: eye.extend(time),
                view: Vec4::new(view.near, view.distance, view.density, view.lod_distance),
                wind,
                wind_gust,
                counts: [
                    grass_jobs,
                    frame.near_capacity,
                    frame.far_capacity,
                    if frame.previous_tilts.is_some() {
                        frame.far_tilts
                    } else {
                        0
                    },
                ],
                groups: [frame.groups.0, frame.groups.1, groups, 0],
                scatter: [
                    grass_jobs,
                    frame.jobs_cpu.len() as u32,
                    scatter_capacity,
                    store.scatter.lists.len() as u32,
                ],
                scatter_groups: {
                    let [x, y] = scatter_split(scatter_groups);
                    [x, y, u32::from(previous_time.is_some()), 0]
                },
                scatter_view: Vec4::new(view.scatter_density, 0.0, 0.0, 0.0),
            }),
        );
        queue.write_buffer(
            &frame.view_buffer,
            0,
            bytemuck::bytes_of(&Vec4::new(
                view.near,
                view.distance,
                view.density,
                view.lod_distance,
            )),
        );
        let bound = (world.id(), store.serial);
        if jobs_grown || runs_grown || frame.bound != bound || frame.place_group.is_none() {
            let p = self.grass_pipelines();
            let species = store.species_buffer.as_ref().expect("species set");
            fn whole(b: &wgpu::Buffer) -> wgpu::BindingResource<'_> {
                b.as_entire_binding()
            }
            let (drawn_tilts, placed_tilts) = match &frame.previous_tilts {
                Some([drawn, placed]) => (drawn, placed),
                None => (&self.no_previous, &self.no_previous),
            };
            frame.place_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grass place"),
                layout: &p.place_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: whole(&frame.frame_buffer),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: whole(species),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: whole(store.header_buffer.as_ref().expect("tiles added")),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: whole(store.data_buffer.as_ref().expect("tiles added")),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: whole(&frame.jobs.buffer),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: whole(&frame.placed),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: whole(&frame.draws),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: whole(placed_tilts),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: whole(&frame.thin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: whole(&frame.runs.buffer),
                    },
                ],
            }));
            frame.resolve_frame_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("grass resolve frame"),
                    layout: &p.resolve_frame_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: whole(&frame.frame_buffer),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: whole(&frame.draws),
                        },
                        wgpu::BindGroupEntry {
                            binding: 8,
                            resource: whole(&frame.thin),
                        },
                    ],
                }));
            frame.order_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grass order"),
                layout: &p.order_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: whole(&frame.frame_buffer),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: whole(&frame.placed),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: whole(&frame.draws),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: whole(placed_tilts),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: whole(&frame.slot_runs),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: whole(&frame.runs.buffer),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: whole(&frame.blades),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: whole(drawn_tilts),
                    },
                ],
            }));
            frame.resolve_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grass resolve"),
                layout: &p.resolve_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: whole(&frame.replace_groups),
                }],
            }));
            let tilts = |offset: u32, blades: u32| match &frame.previous_tilts {
                Some([buffer, _]) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer,
                    offset: u64::from(offset) * 4,
                    size: wgpu::BufferSize::new(u64::from(blades) * 4),
                }),
                None => whole(&self.no_previous),
            };
            let list = |offset: u64, blades: u32, tilts: wgpu::BindingResource<'_>| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("grass draw"),
                    layout: &p.draw_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &frame.blades,
                                offset,
                                size: wgpu::BufferSize::new(u64::from(blades) * BLADE_BYTES),
                            }),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: whole(species),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: whole(&frame.view_buffer),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: whole(&frame.draws),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: tilts,
                        },
                    ],
                })
            };
            frame.draw_groups = Some([
                list(0, frame.near_capacity, tilts(0, frame.near_capacity)),
                list(
                    u64::from(frame.near_capacity) * BLADE_BYTES,
                    frame.far_capacity,
                    tilts(frame.far_tilts, frame.far_capacity),
                ),
            ]);
            frame.bound = bound;
        }
        // The scatter (#368): its buffers, draws and groups.
        let inputs = super::scatter::ScatterInputs {
            frame_serial: viewport.frame_serial,
            frame: &viewport.frame_buffer,
            joints: &viewport.joint_buffer.buffer,
            mist: viewport
                .mist_grid
                .as_ref()
                .map_or(&self.no_mist_grid, |g| &g.view),
        };
        if self.prepare_scatter(
            frame,
            world,
            &view,
            scatter_groups,
            previous_time.is_some(),
            jobs_grown,
            inputs,
        ) {
            viewport.work.allocations += 1;
        }
    }

    /// The blades the last frame's grass placement kept, near and far, and the share of its
    /// blades each list kept (#365; reads back: for tools and tests). Natively the future
    /// completes on its first poll (`pollster::block_on`).
    pub async fn read_grass_counts(&self, viewport: &Viewport) -> Option<GrassCounts> {
        let frame = viewport.grass.as_ref().filter(|g| g.active())?;
        let bytes = crate::readback::read_buffer(
            &self.device,
            &self.queue,
            &frame.draws,
            (DRAW_WORDS * 4) as u64,
            "grass draws readback",
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let (near, far) = (words[10], words[11]);
        let bytes = crate::readback::read_buffer(
            &self.device,
            &self.queue,
            &frame.thin,
            THIN_HEADER,
            "grass thinning readback",
        )
        .await?;
        // `GrassThin::applied`.
        let thin: &[u32] = bytemuck::cast_slice(&bytes);
        Some(GrassCounts {
            near,
            far,
            near_share: thin_share(thin[4]),
            far_share: thin_share(thin[5]),
        })
    }

    /// The blades the last frame's placement kept: root (m) and height (m) of each, near ones
    /// first (reads back: for tests).
    #[doc(hidden)]
    pub async fn read_grass_blades(&self, viewport: &Viewport) -> Option<Vec<Vec4>> {
        let GrassCounts { near, far, .. } = self.read_grass_counts(viewport).await?;
        let frame = viewport.grass.as_ref()?;
        let bytes = crate::readback::read_buffer(
            &self.device,
            &self.queue,
            &frame.blades,
            frame.blades.size(),
            "grass blades readback",
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let blade = |i: usize| {
            let w = &words[i * 8..i * 8 + 8];
            let height = f16_to_f32((w[3] & 0xffff) as u16);
            Vec4::new(
                f32::from_bits(w[0]),
                f32::from_bits(w[1]),
                f32::from_bits(w[2]),
                height,
            )
        };
        let mut out: Vec<Vec4> = (0..near as usize).map(blade).collect();
        let base = frame.near_capacity as usize;
        out.extend((0..far as usize).map(|i| blade(base + i)));
        Some(out)
    }
}

impl Renderer {
    /// Compiles the grass's placement if it is not yet (`Warmup::grass`; its blade draws compile
    /// with the main pass's variants, `Renderer::grass_draws`, #371), and the scatter's
    /// placement (#368; its draws are its materials' lit pipelines); how many it compiled.
    pub(super) fn warm_up_grass(&self, scatter: bool) -> usize {
        let p = self.grass_pipelines();
        let fresh = p.compute.get().is_none();
        p.compute(self);
        let scattered = scatter && self.warm_up_scatter();
        3 * usize::from(fresh) + 2 * usize::from(scattered)
    }

    /// How many grass compute pipelines are compiled: the placement and its resolve (#365), the
    /// trample map's stamp (#590), and the scatter's (#368). The draws count with the lazily
    /// compiled families.
    pub(super) fn grass_compiled(&self) -> usize {
        3 * usize::from(
            self.grass_pipelines
                .get()
                .is_some_and(|p| p.compute.get().is_some()),
        ) + self.scatter_compiled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_removal_and_reuse_preserve_the_job_order_at_equal_distance() {
        use crate::grass::{GrassSpecies, GrassTile};
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let renderer = gpu.renderer();
        let mut world = World::new(renderer);
        world.set_grass_species(&[GrassSpecies::MEADOW]);
        let tile = GrassTile {
            origin: glam::Vec2::new(-1.0, -4.0),
            size: 2.0,
            samples: 2,
            heights: vec![0.0; 4],
            coverage: vec![[255, 0, 0, 0]; 4],
            coverage_1: Vec::new(),
            scatter: Vec::new(),
            split: Default::default(),
        };
        let first = world.add_grass_tile(&tile);
        world.add_grass_tile(&tile);
        world.add_grass_tile(&tile);
        world.remove_grass_tile(first);
        let mut v = Viewport::new(renderer, 64, 64);
        v.set_grass(Some(GrassView {
            max_blades: 512,
            ..GrassView::HIGH
        }));
        let projection = crate::renderer::perspective_infinite_reverse(1.0, 1.0, 0.1);
        let mut job_slots = |world: &World| {
            renderer.prepare_grass(&mut v, world, projection, Vec3::ZERO, 0.0, 1.0, None);
            let mut slots: Vec<_> = v
                .grass
                .as_ref()
                .unwrap()
                .jobs_cpu
                .iter()
                .map(|j| j.tile)
                .collect();
            slots.dedup();
            slots
        };
        assert_eq!(job_slots(&world), [1, 2]);
        world.add_grass_tile(&tile);
        world.remove_grass_tile(first);
        assert_eq!(job_slots(&world), [0, 1, 2]);
    }

    #[test]
    fn idle_grass_memory_includes_both_indirect_argument_buffers() {
        let gpu = crate::headless::Headless::new().expect("a wgpu adapter");
        let view = GrassView {
            max_blades: 9,
            ..GrassView::HIGH
        };
        let frame = GrassFrame::new(gpu.renderer().device(), &view);
        // Nine far blades and a near list aligned to eight blades. The live draw arguments
        // and the template copied over them each occupy twelve words.
        // Drawn and as placed, and each placed slot's run (#413).
        let blades = 2 * (9 + 16) * BLADE_BYTES + (9 + 16) * 4;
        let arguments = 2 * size_of_val(&DRAW_RESET) as u64;
        let thinning = THIN_HEADER + u64::from(2 * THIN_BINS) * 4 + 12;
        assert_eq!(
            frame.memory(),
            blades
                + arguments
                + thinning
                + frame.frame_buffer.size()
                + frame.view_buffer.size()
                + frame.jobs.buffer.size()
                + frame.runs.buffer.size()
        );
    }
}
