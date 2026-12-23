//! The trample map's GPU side (#590, `grass/trample.rs`): per viewport, two `Rgba16Float` maps
//! of the toroidal window around its eye, one written each frame from the other by the stamp
//! (`grass_trample.wgsl`, in the grass's compute pass before the placement), the one written read
//! by the blades (`grass.wgsl`'s group 3). The map is made with the first interactor over the
//! viewport's grass and dropped once every trail has recovered; without it the blades bind
//! [`TramplePipelines::off`], whose view tells them not to read any map, and draw as they did
//! before interactors existed.
//!
//! Which map a frame writes is picked when it is prepared, so a prepared frame encoded again
//! stamps the same map from the same one (as `Headless::gpu_frame_times` encodes it); a frame
//! prepared but never encoded leaves the maps as they were and carries its advance to the next.

use super::{
    Renderer,
    compute_passes::{ComputePass, LazyCompute},
};
use crate::grass::{
    GrassSpecies, MAX_GRASS_SPECIES, MAX_TRAMPLE_RECOVERY, TRAMPLE_AGE_STEP, TrampleClock,
    TrampleContact, TrampleWindow, f16_to_f32, trample_contacts,
};
use crate::world::World;
use bytemuck::{Pod, Zeroable};
use glam::{IVec4, UVec4, Vec3, Vec4};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) const TRAMPLE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Interactors a frame stamps at most (`TRAMPLE_INTERACTORS` in `grass_trample.wgsl`).
const INTERACTORS: usize = crate::grass::MAX_GRASS_INTERACTORS;

/// `TrampleStamp` in `grass_trample.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StampUniform {
    window: IVec4,
    counts: UVec4,
    step: Vec4,
    interactors: [Vec4; 3 * INTERACTORS],
}

/// `GrassTrampleView` in `grass.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewUniform {
    window: Vec4,
    species: [Vec4; MAX_GRASS_SPECIES],
}

/// The trample's layouts, its stamp and the group blades bind while no map is.
pub(super) struct TramplePipelines {
    stamp_layout: wgpu::BindGroupLayout,
    /// The stamp's pass, compiled in the background too.
    stamp: LazyCompute,
    /// The blades' group 3: the view, the map and its sampler.
    pub(super) draw_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The blades' group without a map: a view that reads none.
    pub(super) off: wgpu::BindGroup,
}

impl TramplePipelines {
    pub(super) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding, visibility, filterable| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let stamp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass trample stamp"),
            entries: &[
                uniform(0, compute),
                texture(1, compute, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: compute,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: TRAMPLE_FORMAT,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        // Group 3 from binding 3: the clustered light assignment's module holds its clusters in
        // bindings 0 to 2 of the same group, and the blades are in that module too.
        let draw = wgpu::ShaderStages::VERTEX;
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass trample"),
            entries: &[
                uniform(3, draw),
                texture(4, draw, true),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: draw,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        // World texels wrap onto the map: it repeats.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("grass trample"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let none = map(device, 1, "grass trample none");
        let off_view = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("grass trample off"),
                contents: bytemuck::bytes_of(&ViewUniform::zeroed()),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let off = draw_group(device, &draw_layout, &off_view, &none, &sampler);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grass trample"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/grass_trample.wgsl").into()),
        });
        let stamp = LazyCompute::new(
            device,
            cache,
            vec![ComputePass::new(
                device,
                "grass trample",
                &module,
                "stamp",
                &[Some(&stamp_layout)],
            )],
        );
        Self {
            stamp_layout,
            stamp,
            draw_layout,
            sampler,
            off,
        }
    }

    /// The stamp's pass, for a warm-up.
    pub(super) fn stamp(&self) -> &LazyCompute {
        &self.stamp
    }
}

fn map(device: &wgpu::Device, texels: u32, label: &'static str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: texels,
            height: texels,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TRAMPLE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn draw_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::Buffer,
    map: &wgpu::Texture,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("grass trample"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 3,
                resource: view.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&map.create_view(&Default::default())),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

/// One viewport's trample map while anything tramples or a trail is fresh.
pub(super) struct TrampleFrame {
    texels: u32,
    extent: f32,
    maps: [wgpu::Texture; 2],
    stamp_buffer: wgpu::Buffer,
    view_buffer: wgpu::Buffer,
    /// Per map written: the stamp's group (reading the other map).
    stamp_groups: [wgpu::BindGroup; 2],
    /// Per map: the blades' group reading it.
    draw_groups: [wgpu::BindGroup; 2],
    /// The map this frame writes and its blades read.
    current: usize,
    /// Whether the frame prepared last was encoded (its map written).
    encoded: AtomicBool,
    /// The window the map written last frame holds, and the one this frame's will.
    before: Option<TrampleWindow>,
    prepared: Option<TrampleWindow>,
    clock: TrampleClock,
    /// The advance not yet stamped (frames prepared but not encoded carry theirs).
    pending: f32,
    /// Seconds since anything touched the grass: once past every species' recovery, the map is
    /// dropped.
    since_contact: f32,
    /// This frame's contacts.
    pub(super) contacts: usize,
}

impl TrampleFrame {
    fn new(device: &wgpu::Device, pipelines: &TramplePipelines, texels: u32, extent: f32) -> Self {
        let maps = [
            map(device, texels, "grass trample a"),
            map(device, texels, "grass trample b"),
        ];
        let stamp_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass trample stamp"),
            size: size_of::<StampUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass trample view"),
            size: size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stamp_group = |write: usize| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("grass trample stamp"),
                layout: &pipelines.stamp_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: stamp_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            &maps[1 - write].create_view(&Default::default()),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            &maps[write].create_view(&Default::default()),
                        ),
                    },
                ],
            })
        };
        let stamp_groups = [stamp_group(0), stamp_group(1)];
        let draw_groups = [0, 1].map(|k| {
            draw_group(
                device,
                &pipelines.draw_layout,
                &view_buffer,
                &maps[k],
                &pipelines.sampler,
            )
        });
        Self {
            texels,
            extent,
            maps,
            stamp_buffer,
            view_buffer,
            stamp_groups,
            draw_groups,
            current: 0,
            encoded: AtomicBool::new(false),
            before: None,
            prepared: None,
            clock: TrampleClock::default(),
            pending: 0.0,
            since_contact: 0.0,
            contacts: 0,
        }
    }

    pub(super) fn memory(&self) -> u64 {
        2 * u64::from(self.texels * self.texels) * 8
            + self.stamp_buffer.size()
            + self.view_buffer.size()
    }

    /// The blades' group 3 this frame.
    pub(super) fn draw_group(&self) -> &wgpu::BindGroup {
        &self.draw_groups[self.current]
    }

    /// The stamp, in the grass's compute pass; whether it was ready. Left out while it compiles in
    /// the background: the next frame stamps what this one would have, as after a frame that was
    /// prepared and not encoded.
    pub(super) fn encode(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        pipelines: &TramplePipelines,
        asynchronous: bool,
    ) -> bool {
        let Some(stamp) = pipelines.stamp.ready(0, asynchronous) else {
            return false;
        };
        pass.set_pipeline(stamp);
        pass.set_bind_group(0, &self.stamp_groups[self.current], &[]);
        let groups = self.texels.div_ceil(8);
        pass.dispatch_workgroups(groups, groups, 1);
        self.encoded.store(true, Ordering::Relaxed);
        true
    }
}

/// The trample variant of the blades' module (#590): `source` (the main pass's module for the
/// blades, `pipelines::main_source`) with the bend inserted into `grass.wgsl`'s `grass_vertex`
/// (the blade's tilt bent before it is shaped, under temporal anti-aliasing the frame before's
/// too; the canopy's darkening lifted and the trail's tint by how flat it lies) and
/// `grass_trample_draw.wgsl` appended. The blades draw through it only while their viewport has a
/// trample map, so without one they draw through `grass.wgsl` as it is: the same frames, the same
/// cost.
pub(super) fn trample_source(source: &str) -> String {
    use super::taa::replace_once;
    let mut s = replace_once(
        source,
        "    let tilt = unpack2x16float(b.tilt);",
        "    var tilt = unpack2x16float(b.tilt);",
    );
    s = replace_once(
        &s,
        "    let to_eye = frame.eye.xyz - root;\n    let distance = length(to_eye);\n    let shape = grass_shape(",
        "    // Pushed and flattened by what moves through the grass (#590).
    var trample: GrassTrample;
    trample.weight = 0.0;
    trample.flat = 0.0;
    if (grass_trample_view.window.w > 0.5) {
        trample = grass_trample_at(root, h, facing, species);
        tilt = grass_trample_tilt(tilt, trample);
    }
    let to_eye = frame.eye.xyz - root;\n    let distance = length(to_eye);\n    let shape = grass_shape(",
    );
    s = replace_once(
        &s,
        "    let depth = mix(saturate(1.0 - (spine.y - root.y) / top), mix(tip_depth, 1.0, 0.35), far_blade);",
        "    var depth = mix(saturate(1.0 - (spine.y - root.y) / top), mix(tip_depth, 1.0, 0.35), far_blade);
    if (trample.flat > 0.0) {
        // Laid grass has no canopy over it: its neighbours lie flat too.
        depth *= 1.0 - trample.flat;
    }",
    );
    s = replace_once(
        &s,
        "    color *= 1.0 + 0.35 * gusting;\n",
        "    color *= 1.0 + 0.35 * gusting;
    if (trample.flat > 0.0) {
        // The trail's tint, by how flat the blade lies.
        color *= mix(vec3(1.0), grass_trample_view.species[species].rgb, trample.flat);
    }\n",
    );
    // Temporal anti-aliasing (#356): the frame before's blade bent alike.
    let previous = "unpack2x16float(grass_previous_tilts[blade_index])";
    if s.contains(previous) {
        s = replace_once(
            &s,
            previous,
            "grass_trample_tilt(unpack2x16float(grass_previous_tilts[blade_index]), trample)",
        );
    }
    s.push('\n');
    s.push_str(include_str!("../shaders/grass_trample_draw.wgsl"));
    s
}

/// The species' trail tints and recoveries as the blades read them.
fn species_rows(species: &[GrassSpecies]) -> [Vec4; MAX_GRASS_SPECIES] {
    let mut rows = [Vec4::ZERO; MAX_GRASS_SPECIES];
    for (row, s) in rows.iter_mut().zip(species) {
        *row = s
            .trail_tint
            .extend(s.recovery.clamp(TRAMPLE_AGE_STEP, MAX_TRAMPLE_RECOVERY));
    }
    rows
}

impl Renderer {
    /// The frame's trample map (#590): made with the first interactor over the grass, stepped
    /// (its window moved to `eye`, its clock to `time`, this frame's contacts written) while any
    /// trail is fresh, dropped once every one has recovered.
    pub(super) fn prepare_trample(
        &self,
        trample: &mut Option<TrampleFrame>,
        world: &World,
        view: &crate::grass::GrassView,
        eye: Vec3,
        time: f32,
    ) {
        let store = world.grass();
        let (extent, texels) = (view.trample_extent, view.trample_texels);
        if extent <= 0.0 || texels == 0 {
            *trample = None;
            return;
        }
        let window = TrampleWindow::around(eye, extent, texels);
        let contacts: Vec<TrampleContact> = if store.interactors.is_empty() {
            Vec::new()
        } else {
            trample_contacts(
                &store.interactors,
                |p| store.ground_at(p),
                eye,
                &window,
                store.tallest(),
            )
        };
        if trample
            .as_ref()
            .is_some_and(|t| t.texels != texels || t.extent != extent)
        {
            *trample = None;
        }
        if trample.is_none() && contacts.is_empty() {
            return;
        }
        let pipelines = self.grass_trample();
        let t = trample
            .get_or_insert_with(|| TrampleFrame::new(&self.device, pipelines, texels, extent));
        let advance = t.clock.advance(time);
        if t.encoded.swap(false, Ordering::Relaxed) {
            t.current = 1 - t.current;
            t.before = t.prepared;
            t.pending = 0.0;
        }
        t.pending += advance;
        t.prepared = Some(window);
        t.contacts = contacts.len();
        if contacts.is_empty() {
            t.since_contact += advance;
            let recovery = store
                .species
                .iter()
                .map(|s| s.recovery.clamp(TRAMPLE_AGE_STEP, MAX_TRAMPLE_RECOVERY))
                .fold(TRAMPLE_AGE_STEP, f32::max);
            if t.since_contact >= recovery {
                *trample = None;
                return;
            }
        } else {
            t.since_contact = 0.0;
        }
        let mut interactors = [Vec4::ZERO; 3 * INTERACTORS];
        for (rows, c) in interactors.as_chunks_mut::<3>().0.iter_mut().zip(&contacts) {
            rows.copy_from_slice(&c.rows());
        }
        let before = t.before.filter(|b| b.texels == texels);
        let stamp = StampUniform {
            window: IVec4::new(
                window.origin.x,
                window.origin.y,
                before.map_or(0, |b| b.origin.x),
                before.map_or(0, |b| b.origin.y),
            ),
            counts: UVec4::new(
                texels,
                contacts.len() as u32,
                u32::from(before.is_none()),
                0,
            ),
            step: Vec4::new(window.texel(), t.pending, 0.0, 0.0),
            interactors,
        };
        let corner = window.corner();
        let view = ViewUniform {
            window: Vec4::new(corner.x, corner.y, window.extent(), 1.0),
            species: species_rows(&store.species),
        };
        self.queue
            .write_buffer(&t.stamp_buffer, 0, bytemuck::bytes_of(&stamp));
        self.queue
            .write_buffer(&t.view_buffer, 0, bytemuck::bytes_of(&view));
    }

    /// The trample map the last encoded frame wrote: its window and its texels by slot (push x,
    /// z, crush, age), rows along x; `None` without one (reads back: for tests and tools).
    #[doc(hidden)]
    pub async fn read_grass_trample(
        &self,
        viewport: &super::Viewport,
    ) -> Option<(TrampleWindow, Vec<Vec4>)> {
        let t = viewport.grass.as_ref()?.trample.as_ref()?;
        let window = t.prepared?;
        let n = t.texels;
        let row = (n * 8).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grass trample readback"),
            size: u64::from(row * n),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            t.maps[t.current].as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        let bytes = crate::readback::read_buffer(
            &self.device,
            &self.queue,
            &buffer,
            buffer.size(),
            "grass trample readback",
        )
        .await?;
        let mut texels = Vec::with_capacity((n * n) as usize);
        for y in 0..n {
            let line: &[u16] =
                bytemuck::cast_slice(&bytes[(y * row) as usize..][..(n * 8) as usize]);
            texels.extend(line.as_chunks::<4>().0.iter().map(|c| {
                Vec4::new(
                    f16_to_f32(c[0]),
                    f16_to_f32(c[1]),
                    f16_to_f32(c[2]),
                    f16_to_f32(c[3]),
                )
            }));
        }
        Some((window, texels))
    }
}
