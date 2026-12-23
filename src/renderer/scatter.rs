//! The grass scatter's GPU side (#368, `grass/scatter.rs`): `prepare_grass` lists a job per
//! visible square, scatter species and lattice level beside the blades' jobs; in the grass's
//! compute pass `grass_scatter.wgsl` places every candidate plant of those jobs and writes an
//! instance row (the lit pass's layout: model and normal matrices, tint, dither fade) for each
//! part of the level it draws, gathering each part's rows into its list and counting them into
//! the list's indexed indirect draw. The main pass draws each list through the lit pipelines of
//! its kit material, with a frame group of its own whose instances are the scatter's rows and
//! whose visible indices are the list's: no `INDIRECT_FIRST_INSTANCE` needed. Over the capacity
//! the plants thin evenly as the blades do (#365).

use super::{
    Renderer, Viewport,
    compute_passes::{ComputePass, LazyCompute},
    pipelines::face_variant,
    viewport::{Draw, Phase},
};
use crate::{grass::GrassView, world::World};
use glam::Mat4;

/// Bytes of an instance row (`Instance` in `lit.wgsl`) and of a previous model matrix.
const ROW_BYTES: u64 = 128;
const PREVIOUS_BYTES: u64 = 64;
/// Bytes of the state before the draws' arguments: the header (8 words) and the bins (768).
const ARGS_OFFSET: u64 = 32 + 768 * 4;
const ARGS_BYTES: u64 = 20;
const SCATTER_PER_OCTAVE: f32 = 64.0;

/// What the last frame's scatter kept (#368), read back
/// ([`Renderer::read_grass_scatter`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterCounts {
    /// Instance rows written (a plant's parts, twice while it cross-fades).
    pub rows: u32,
    /// The share of its plants the scatter kept (#365's thinning): 1 within
    /// [`GrassView::max_scatter`], else the share that fits.
    pub share: f32,
    /// Instances per draw list (species by species, level by level, part by part).
    pub lists: Vec<u32>,
    /// Whether the frame placed its plants twice: it ran out of room and thinned (or thinned
    /// otherwise than the frame before). A view that holds still does so once, then keeps its
    /// share.
    pub placed_again: bool,
}

/// One instance row read back (for tests): its list, model matrix, tint and fade.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScatterRow {
    pub list: u32,
    pub world_from_local: Mat4,
    pub tint: glam::Vec3,
    /// `Appearance::fade_bits`.
    pub fade_bits: u16,
}

/// The scatter's layouts and compute passes, created by the first frame that scatters or a
/// warm-up.
pub(super) struct ScatterPipelines {
    /// The grass's frame, species, tiles and jobs.
    frame_layout: wgpu::BindGroupLayout,
    /// The scatter species, rows, previous transforms, lists and state.
    layout: wgpu::BindGroupLayout,
    /// The re-place's indirect dispatch, written by `scatter_resolve` alone.
    replace_layout: wgpu::BindGroupLayout,
    /// The placement ([`PLACE`]) and its resolve ([`RESOLVE`]): compiled in the background too,
    /// the plants left out until both are ready.
    passes: LazyCompute,
}

const PLACE: usize = 0;
const RESOLVE: usize = 1;

fn scatter_source() -> String {
    [
        super::grass::lit_block("sampling-hash"),
        super::grass::lit_block("wind-gust"),
        include_str!("../shaders/grass_common.wgsl"),
        include_str!("../shaders/grass_scatter.wgsl"),
    ]
    .join("\n")
}

impl ScatterPipelines {
    fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let compute = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = wgpu::BufferBindingType::Uniform;
        let read = wgpu::BufferBindingType::Storage { read_only: true };
        let write = wgpu::BufferBindingType::Storage { read_only: false };
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass scatter frame"),
            entries: &[
                entry(0, uniform),
                entry(1, uniform),
                entry(2, read),
                entry(3, read),
                entry(4, read),
            ],
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass scatter"),
            entries: &[
                entry(0, uniform),
                entry(1, write),
                entry(2, write),
                entry(3, write),
                entry(4, write),
            ],
        });
        let replace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("grass scatter re-place"),
            entries: &[entry(0, write)],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("grass scatter"),
            source: wgpu::ShaderSource::Wgsl(scatter_source().into()),
        });
        let (frame, lists, replace) = (Some(&frame_layout), Some(&layout), Some(&replace_layout));
        let passes = LazyCompute::new(
            device,
            cache,
            vec![
                ComputePass::new(device, "scatter", &module, "scatter", &[frame, lists]),
                ComputePass::new(
                    device,
                    "scatter_resolve",
                    &module,
                    "scatter_resolve",
                    &[frame, lists, replace],
                ),
            ],
        );
        Self {
            frame_layout,
            layout,
            replace_layout,
            passes,
        }
    }
}

impl Renderer {
    fn scatter_pipelines(&self) -> &ScatterPipelines {
        self.scatter_pipelines
            .get_or_init(|| ScatterPipelines::new(&self.device, self.pipeline_cache()))
    }

    /// The scatter's placement and resolve, for a warm-up.
    pub(super) fn scatter_passes(&self) -> &LazyCompute {
        &self.scatter_pipelines().passes
    }

    /// Them, if they were created.
    pub(super) fn scatter_passes_built(&self) -> Option<&LazyCompute> {
        self.scatter_pipelines.get().map(|p| &p.passes)
    }
}

/// One viewport's scatter: the rows and lists the placement writes and the draws that read them.
pub(super) struct ScatterFrame {
    /// Instance rows in all, and per list's visible indices (a multiple of 64, so each list's
    /// run starts at a 256-byte boundary).
    capacity: u32,
    rows: wgpu::Buffer,
    /// Under temporal anti-aliasing (#356): each row's model matrix the frame before.
    previous: Option<wgpu::Buffer>,
    visible: wgpu::Buffer,
    /// `ScatterState`: the thinning's header and bins, then the lists' indirect draws.
    state: wgpu::Buffer,
    /// The draws' starting values (each list's mesh, no instances), copied over them at the
    /// start of every encoded frame; written by `prepare`.
    args_reset: wgpu::Buffer,
    /// Arguments last uploaded, in list order.
    reset_args: Vec<[u32; 5]>,
    /// Draw revision at the last update, for the world in `bound`.
    draw_revision: u64,
    replace: wgpu::Buffer,
    /// The world's scatter lists it was made for (`ScatterStore::serial`).
    serial: u64,
    /// One per list, in the store's order.
    pub(super) draws: Vec<Draw>,
    place_groups: Option<[wgpu::BindGroup; 3]>,
    /// Per list, the frame group its draws bind.
    pub(super) draw_groups: Vec<wgpu::BindGroup>,
    /// The world, store and viewport frame serials the groups were built for.
    bound: (u64, u64, u64, bool),
    /// Workgroups along x and y; none when no job is listed.
    pub(super) groups: (u32, u32),
}

impl ScatterFrame {
    fn new(device: &wgpu::Device, view: &GrassView, lists: u32, serial: u64) -> Self {
        let capacity = view.max_scatter.max(64).next_multiple_of(64);
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(4),
                usage,
                mapped_at_creation: false,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            capacity,
            rows: buffer(
                "grass scatter rows",
                u64::from(capacity) * ROW_BYTES,
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            previous: None,
            visible: buffer(
                "grass scatter lists",
                u64::from(capacity) * 4 * u64::from(lists.max(1)),
                storage | wgpu::BufferUsages::COPY_SRC,
            ),
            state: buffer(
                "grass scatter state",
                ARGS_OFFSET + ARGS_BYTES * u64::from(lists.max(1)),
                storage
                    | wgpu::BufferUsages::INDIRECT
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            ),
            reset_args: Vec::new(),
            draw_revision: 0,
            args_reset: buffer(
                "grass scatter draws reset",
                ARGS_BYTES * u64::from(lists.max(1)),
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            ),
            replace: buffer(
                "grass scatter re-place",
                12,
                storage | wgpu::BufferUsages::INDIRECT,
            ),
            serial,
            draws: Vec::new(),
            place_groups: None,
            draw_groups: Vec::new(),
            bound: (0, 0, 0, false),
            groups: (0, 0),
        }
    }

    pub(super) fn active(&self) -> bool {
        self.groups.0 > 0
    }

    pub(super) fn memory(&self) -> u64 {
        self.rows.size()
            + self.previous.as_ref().map_or(0, wgpu::Buffer::size)
            + self.visible.size()
            + self.state.size()
            + self.args_reset.size()
            + self.replace.size()
    }

    fn update_draws(
        &mut self,
        world: &World,
        queue: &wgpu::Queue,
        lists: &[crate::grass::ScatterList],
        work: &mut super::GrassWork,
    ) {
        // Each list's draw: its mesh's indices, through the masked pipelines (any plant may be
        // dithering, #277), the instances counted on the GPU.
        self.draws.clear();
        // The buffer starts zeroed. Upload only the span of lists whose arguments changed.
        let mut first = lists.len();
        let mut end = 0;
        self.reset_args.resize(lists.len(), [0; 5]);
        for (k, list) in lists.iter().enumerate() {
            work.scatter_lists_examined += 1;
            let mesh = world.mesh(list.mesh);
            let material = &world.material(list.material).material;
            self.draws.push(Draw {
                face: face_variant(false, material.double_sided),
                phase: Phase::Mask,
                vertex: mesh.vertex_kind(),
                mesh: list.mesh,
                material: list.material,
                instances: 0..0,
                gpu: Some(k as u32),
                indices: None,
                cut: None,
            });
            let args = [
                mesh.index_count,
                0,
                mesh.at.first_index,
                mesh.at.base_vertex,
                0,
            ];
            if self.reset_args[k] != args {
                self.reset_args[k] = args;
                first = first.min(k);
                end = k + 1;
            }
        }
        if first < end {
            let bytes = bytemuck::cast_slice(&self.reset_args[first..end]);
            queue.write_buffer(&self.args_reset, first as u64 * ARGS_BYTES, bytes);
            work.scatter_reset_bytes = bytes.len() as u64;
        }
        self.draw_revision = world.grass().scatter.draw_revision;
    }

    /// The indirect draw of list `list` in [`Self::state`].
    pub(super) fn args(&self, list: u32) -> (&wgpu::Buffer, u64) {
        (&self.state, ARGS_OFFSET + ARGS_BYTES * u64::from(list))
    }

    /// Resets the lists and the thinning's counts (not in `prepare`: a prepared frame may be
    /// encoded more than once).
    pub(super) fn encode_reset(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(
            &self.args_reset,
            0,
            &self.state,
            ARGS_OFFSET,
            ARGS_BYTES * self.draws.len() as u64,
        );
        // `redo`, `overflow` and `rows`, and the bins; the cuts stay.
        encoder.clear_buffer(&self.state, 0, Some(8));
        encoder.clear_buffer(&self.state, 16, Some(4));
        encoder.clear_buffer(&self.state, 32, Some(768 * 4));
    }

    /// The placement, its resolve and the re-place, in the grass's compute pass; whether they
    /// were ready. Left out while they compile in the background: the lists were reset to no
    /// plants.
    pub(super) fn encode_place(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        renderer: &Renderer,
    ) -> bool {
        let p = renderer.scatter_passes();
        if !p.all_ready(renderer.async_pipelines()) {
            return false;
        }
        let groups = self.place_groups.as_ref().expect("prepared");
        pass.set_pipeline(p.get(PLACE));
        pass.set_bind_group(0, &groups[0], &[]);
        pass.set_bind_group(1, &groups[1], &[]);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
        pass.set_pipeline(p.get(RESOLVE));
        pass.set_bind_group(2, &groups[2], &[]);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(p.get(PLACE));
        pass.dispatch_workgroups_indirect(&self.replace, 0);
        true
    }
}

/// The share kept from bin `cut` (1 for none).
fn cut_share(cut: u32) -> f32 {
    if cut == 0 {
        1.0
    } else {
        (-(cut as f32) / SCATTER_PER_OCTAVE).exp2()
    }
}

/// What a scatter's draw groups take from their viewport.
pub(super) struct ScatterInputs<'a> {
    /// `Viewport::frame_serial`: the frame group's build its groups copy.
    pub frame_serial: u64,
    pub frame: &'a wgpu::Buffer,
    pub joints: &'a wgpu::Buffer,
    pub mist: &'a wgpu::TextureView,
}

impl Renderer {
    /// The frame's scatter state for `view` (#368): its buffers, draws, reset arguments and
    /// groups, in `grass` (dropped without scatter); `groups` its workgroups, `previous` whether
    /// it writes previous transforms. Whether it allocated.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_scatter(
        &self,
        grass: &mut super::grass::GrassFrame,
        world: &World,
        view: &GrassView,
        groups: u32,
        previous: bool,
        jobs_grown: bool,
        inputs: ScatterInputs<'_>,
    ) -> bool {
        let store = &world.grass().scatter;
        if store.is_empty() {
            grass.scatter = None;
            return false;
        }
        let device = &self.device;
        let lists = store.lists.len() as u32;
        let capacity = view.max_scatter.max(64).next_multiple_of(64);
        let mut allocated = false;
        if grass.scatter.as_ref().is_none_or(|s| {
            s.capacity != capacity || s.draws.len() as u32 != lists || s.serial != store.serial
        }) {
            grass.scatter = Some(ScatterFrame::new(device, view, lists, store.serial));
            allocated = true;
        }
        let (frame_buffer, jobs) = (&grass.frame_buffer, &grass.jobs.buffer);
        let frame_serial = inputs.frame_serial;
        let s = grass.scatter.as_mut().expect("just made");
        s.groups = if groups == 0 {
            (0, 0)
        } else {
            (groups.min(65_535), groups.div_ceil(65_535))
        };
        if previous != s.previous.is_some() {
            s.previous = previous.then(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("grass scatter previous"),
                    size: u64::from(s.capacity) * PREVIOUS_BYTES,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                })
            });
            s.place_groups = None;
            s.draw_groups.clear();
        }
        if s.draws.is_empty() || s.bound.0 != world.id() || s.draw_revision != store.draw_revision {
            s.update_draws(world, &self.queue, &store.lists, &mut grass.work);
        }
        let grass_store = world.grass();
        let bound = (world.id(), grass_store.serial, frame_serial, previous);
        let whole = wgpu::Buffer::as_entire_binding;
        let previous_buffer = s.previous.as_ref().unwrap_or(&self.no_previous);
        if s.place_groups.is_none() || jobs_grown || s.bound.0 != bound.0 || s.bound.1 != bound.1 {
            let p = self.scatter_pipelines();
            let group = |layout, entries: &[wgpu::BindGroupEntry<'_>]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("grass scatter"),
                    layout,
                    entries,
                })
            };
            let at = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            s.place_groups = Some([
                group(
                    &p.frame_layout,
                    &[
                        at(0, whole(frame_buffer)),
                        at(1, whole(grass_store.species_buffer.as_ref().expect("set"))),
                        at(2, whole(grass_store.header_buffer.as_ref().expect("tiles"))),
                        at(3, whole(grass_store.data_buffer.as_ref().expect("tiles"))),
                        at(4, whole(jobs)),
                    ],
                ),
                group(
                    &p.layout,
                    &[
                        at(0, whole(store.buffer.as_ref().expect("set"))),
                        at(1, whole(&s.rows)),
                        at(2, whole(previous_buffer)),
                        at(3, whole(&s.visible)),
                        at(4, whole(&s.state)),
                    ],
                ),
                group(&p.replace_layout, &[at(0, whole(&s.replace))]),
            ]);
        }
        if s.draw_groups.len() != lists as usize || s.bound != bound {
            // Each list's frame group: the viewport's, with the scatter's rows for instances and
            // the list's run of indices for visible ones.
            s.draw_groups = (0..lists)
                .map(|k| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("grass scatter draw"),
                        layout: &self.frame_layout,
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: whole(inputs.frame),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: whole(&s.rows),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                    buffer: &s.visible,
                                    offset: u64::from(k) * u64::from(s.capacity) * 4,
                                    size: wgpu::BufferSize::new(u64::from(s.capacity) * 4),
                                }),
                            },
                            wgpu::BindGroupEntry {
                                binding: 3,
                                resource: whole(inputs.joints),
                            },
                            wgpu::BindGroupEntry {
                                binding: 4,
                                resource: wgpu::BindingResource::TextureView(inputs.mist),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: wgpu::BindingResource::Sampler(&self.mist_grid_sampler),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: whole(previous_buffer),
                            },
                        ],
                    })
                })
                .collect();
        }
        s.bound = bound;
        allocated
    }

    /// What the last frame's scatter kept: its rows, the share of its plants it kept (#365's
    /// thinning) and each list's instances (reads back: for tools and tests). Natively the future
    /// completes on its first poll (`pollster::block_on`).
    pub async fn read_grass_scatter(&self, viewport: &Viewport) -> Option<ScatterCounts> {
        let s = viewport.grass.as_ref()?.scatter.as_ref()?;
        let bytes = crate::readback::read_buffer(
            &self.device,
            &self.queue,
            &s.state,
            s.state.size(),
            "grass scatter readback",
        )
        .await?;
        let words: &[u32] = bytemuck::cast_slice(&bytes);
        let base = (ARGS_OFFSET / 4) as usize;
        Some(ScatterCounts {
            rows: words[4],
            share: cut_share(words[3]),
            lists: (0..s.draws.len())
                .map(|k| words[base + 5 * k + 1])
                .collect(),
            placed_again: words[0] != 0,
        })
    }

    /// The rows the last frame's scatter wrote, list by list (reads back: for tests).
    #[doc(hidden)]
    pub async fn read_grass_scatter_rows(&self, viewport: &Viewport) -> Option<Vec<ScatterRow>> {
        let counts = self.read_grass_scatter(viewport).await?;
        let s = viewport.grass.as_ref()?.scatter.as_ref()?;
        let (device, queue) = (&self.device, &self.queue);
        let rows = crate::readback::read_buffer(
            device,
            queue,
            &s.rows,
            s.rows.size(),
            "grass scatter rows readback",
        )
        .await?;
        let visible = crate::readback::read_buffer(
            device,
            queue,
            &s.visible,
            s.visible.size(),
            "grass scatter lists readback",
        )
        .await?;
        let rows: &[f32] = bytemuck::cast_slice(&rows);
        let visible: &[u32] = bytemuck::cast_slice(&visible);
        let mut out = Vec::new();
        for (k, &n) in counts.lists.iter().enumerate() {
            for i in 0..n as usize {
                let r = visible[k * s.capacity as usize + i] as usize;
                let w = &rows[r * 32..r * 32 + 32];
                out.push(ScatterRow {
                    list: k as u32,
                    world_from_local: Mat4::from_cols_slice(&w[..16]),
                    tint: glam::Vec3::new(w[19], w[23], w[27]),
                    fade_bits: (w[29].to_bits() >> 16) as u16,
                });
            }
        }
        Some(out)
    }
}
