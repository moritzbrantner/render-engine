//! The opt-in GPU selection and culling of a virtual geometry cut ([`CutSelection::Gpu`], issue
//! #195; see `docs/virtual-geometry-mode.md`). Off by default; [`CutSelection::Cpu`] stays the
//! reference.
//!
//! The world keeps every cluster mesh's groups and clusters in two storage buffers
//! (`cut_tables.rs`). Each frame `prepare` writes one row per cluster mesh instance and the
//! view table, and nothing per group or cluster. One compute pass then runs twice over them
//! (`shaders/gpu_cut.wgsl`): per instance and group, whether the camera's cut draws the group;
//! per instance, cluster and view, whether the view sees the cluster, the first of a run of
//! neighbours in the indices appending the run's indirect draw. The render passes issue one
//! `multi_draw_indexed_indirect_count` per view and batch (the instances of one mesh, material
//! and face), over the draws the compute pass counted.
//!
//! [`CutSelection::Gpu`]: crate::virtual_geometry::CutSelection::Gpu
//! [`CutSelection::Cpu`]: crate::virtual_geometry::CutSelection::Cpu

use super::{
    Growable, Renderer,
    encode::Stamps,
    gpu_culling::{INDIRECT_STRIDE, view_rows},
    viewport::Viewport,
};
use crate::{
    mesh_pool::Placement,
    virtual_geometry::{ClusterTable, CutView},
    world::World,
};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use std::sync::Arc;

/// Invocations per workgroup (the shader's `@workgroup_size(64)`).
const WORKGROUP: u32 = 64;
/// Views a frame's cut is culled for on the GPU: the bits of [`InstanceGpu::views`]. A frame
/// with more selects its cut on the CPU.
pub(super) const MAX_VIEWS: u32 = 128;
/// Groups, or clusters, of all cluster mesh instances one dispatch covers; the instances
/// beyond select their cut on the CPU.
pub(super) const MAX_ITEMS: u32 = 65_535 * WORKGROUP;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsGpu {
    eye: [f32; 3],
    pixels_per_unit: f32,
    near: f32,
    budget: f32,
    instance_count: u32,
    batch_count: u32,
    args_per_view: u32,
    visible_base: u32,
    group_items: u32,
    cluster_items: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceGpu {
    world_from_local: Mat4,
    views: [u32; 4],
    groups: u32,
    clusters: u32,
    cluster_count: u32,
    depth: u32,
    first_group_item: u32,
    first_cluster_item: u32,
    batch: u32,
    args_first: u32,
    first_index: u32,
    base_vertex: i32,
    scale: f32,
    _pad: u32,
}

/// A cluster mesh instance whose cut the compute pass selects.
pub(super) struct CutInstance {
    pub(super) table: Arc<ClusterTable>,
    /// Where its mesh lies in the shared vertex and index buffers.
    pub(super) at: Placement,
    /// Its row in the instance buffer.
    pub(super) row: u32,
    pub(super) world_from_local: Mat4,
    pub(super) batch: u32,
}

/// The instances of one mesh, material and face: one multi-draw per view.
#[derive(Clone, Copy)]
pub(super) struct CutBatch {
    /// Its first indirect draw among a view's.
    pub(super) first: u32,
    /// The most draws it can have: the largest cuts of its instances.
    pub(super) max: u32,
}

/// One frame's cuts for the compute pass, grouped by `write_instances`.
#[derive(Default)]
pub(super) struct CutFrame {
    pub(super) view: Option<CutView>,
    /// Whether the compute pass selects this frame's cuts (else the walks in `prepare`).
    pub(super) on_gpu: bool,
    pub(super) instances: Vec<CutInstance>,
    pub(super) batches: Vec<CutBatch>,
    pub(super) group_items: u32,
    pub(super) cluster_items: u32,
}

impl CutFrame {
    /// Indirect draws reserved per view.
    pub(super) fn args_per_view(&self) -> u32 {
        self.batches.last().map_or(0, |b| b.first + b.max)
    }

    /// Adds an instance to the last batch, or to a new one, unless its groups or clusters no
    /// longer fit one dispatch.
    pub(super) fn push(
        &mut self,
        table: &Arc<ClusterTable>,
        at: Placement,
        row: u32,
        m: Mat4,
        new_batch: bool,
    ) -> bool {
        let groups = table.rows.groups.len() as u32;
        let clusters = table.rows.clusters.len() as u32;
        if self.group_items.saturating_add(groups) > MAX_ITEMS
            || self.cluster_items.saturating_add(clusters) > MAX_ITEMS
        {
            return false;
        }
        self.group_items += groups;
        self.cluster_items += clusters;
        if new_batch {
            self.batches.push(CutBatch {
                first: self.args_per_view(),
                max: 0,
            });
        }
        let batch = self.batches.len() as u32 - 1;
        self.batches[batch as usize].max += table.max_cut;
        self.instances.push(CutInstance {
            table: table.clone(),
            at,
            row,
            world_from_local: m,
            batch,
        });
        true
    }
}

/// What culling the views leaves for the compute pass.
pub(super) struct CutCulled<'a> {
    /// Per instance, a bit per view it draws into.
    pub(super) views: &'a [[u32; 4]],
    /// Where the instances' rows start in the visible-index buffer.
    pub(super) visible_base: u32,
}

/// What one view drew of the cuts in a frame ([`Renderer::read_gpu_cut`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuCutView {
    /// Indirect draws the compute pass wrote: runs of clusters whose indices follow on.
    pub draws: u32,
    /// The triangles of those draws.
    pub triangles: u64,
}

/// [`Viewport::set_cut_selection`]: the device lacks what [`CutSelection::Gpu`] needs, and the
/// viewport stays on [`CutSelection::Cpu`].
///
/// [`CutSelection::Gpu`]: crate::virtual_geometry::CutSelection::Gpu
/// [`CutSelection::Cpu`]: crate::virtual_geometry::CutSelection::Cpu
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCutUnsupported;

impl std::fmt::Display for GpuCutUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a GPU-selected cut needs MULTI_DRAW_INDIRECT_COUNT, INDIRECT_FIRST_INSTANCE and 7 storage buffers per shader stage"
        )
    }
}

impl std::error::Error for GpuCutUnsupported {}

/// The compute pass's pipelines and per-frame buffers on one viewport.
pub(super) struct GpuCut {
    select: wgpu::ComputePipeline,
    emit: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    instances: Growable,
    views: Growable,
    /// Per instance and group: whether the cut draws it.
    selected: Growable,
    args: Growable,
    counts: Growable,
    bind_group: Option<wgpu::BindGroup>,
    /// The world and the generation of its tables the bind group holds.
    tables: (u64, u64),
    /// Workgroups of `select`, and of `emit` per view.
    dispatch: (u32, u32),
    /// The last prepare's views and batches, for [`Renderer::read_gpu_cut`].
    views_written: u32,
    batches: Vec<CutBatch>,
}

impl Renderer {
    /// Whether [`CutSelection::Gpu`] is available on this device: `MULTI_DRAW_INDIRECT_COUNT`
    /// (a view's draws are counted on the GPU), `INDIRECT_FIRST_INSTANCE` (each draw names its
    /// instance) and seven storage buffers in one compute stage. Browsers' WebGPU has no
    /// counted multi-draw, so there a cut is selected on the CPU.
    ///
    /// [`CutSelection::Gpu`]: crate::virtual_geometry::CutSelection::Gpu
    pub fn supports_gpu_cut(&self) -> bool {
        self.device.features().contains(
            wgpu::Features::MULTI_DRAW_INDIRECT_COUNT | wgpu::Features::INDIRECT_FIRST_INSTANCE,
        ) && self.device.limits().max_storage_buffers_per_shader_stage >= 7
    }

    /// Per view (the camera first), what the GPU-selected cuts drew in the frame last submitted
    /// for `viewport`; `None` with [`CutSelection::Cpu`]. Reads back: for tests and tools, not
    /// the frame loop.
    ///
    /// [`CutSelection::Cpu`]: crate::virtual_geometry::CutSelection::Cpu
    pub async fn read_gpu_cut(&self, viewport: &Viewport) -> Option<Vec<GpuCutView>> {
        let gpu = viewport.gpu_cut.as_ref()?;
        let views = gpu.views_written as usize;
        let batches = gpu.batches.len();
        let per_view = gpu.batches.last().map_or(0, |b| b.first + b.max) as usize;
        if views * batches == 0 {
            return Some(vec![GpuCutView::default(); views]);
        }
        let (device, queue) = (&self.device, &self.queue);
        let counts = crate::readback::read_buffer(
            device,
            queue,
            &gpu.counts.buffer,
            (views * batches * 4) as u64,
            "gpu cut counts",
        )
        .await?;
        let args = crate::readback::read_buffer(
            device,
            queue,
            &gpu.args.buffer,
            (views * per_view) as u64 * INDIRECT_STRIDE,
            "gpu cut draws",
        )
        .await?;
        let counts: &[u32] = bytemuck::cast_slice(&counts);
        let args: &[[u32; 5]] = bytemuck::cast_slice(&args);
        Some(
            (0..views)
                .map(|view| {
                    let mut seen = GpuCutView::default();
                    for (b, batch) in gpu.batches.iter().enumerate() {
                        let count = counts[view * batches + b];
                        let first = view * per_view + batch.first as usize;
                        seen.draws += count;
                        seen.triangles += args[first..first + count as usize]
                            .iter()
                            .map(|a| u64::from(a[0] / 3))
                            .sum::<u64>();
                    }
                    seen
                })
                .collect(),
        )
    }
}

impl GpuCut {
    pub(super) fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/gpu_cut.wgsl"));
        let buffer = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage =
            |binding, read_only| buffer(binding, wgpu::BufferBindingType::Storage { read_only });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu cut"),
            entries: &[
                buffer(0, wgpu::BufferBindingType::Uniform),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu cut"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry_point| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let drawn = storage | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_SRC;
        Self {
            select: pipeline("select"),
            emit: pipeline("emit"),
            layout,
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gpu cut params"),
                size: size_of::<ParamsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            instances: Growable::new(device, "gpu cut instances", storage),
            views: Growable::new(device, "gpu cut views", storage),
            selected: Growable::new(device, "gpu cut selected groups", storage),
            args: Growable::new(device, "gpu cut indirect args", drawn),
            counts: Growable::new(device, "gpu cut draw counts", drawn),
            bind_group: None,
            tables: (0, 0),
            dispatch: (0, 0),
            views_written: 0,
            batches: Vec::new(),
        }
    }

    pub(super) fn args_buffer(&self) -> &wgpu::Buffer {
        &self.args.buffer
    }

    pub(super) fn counts_buffer(&self) -> &wgpu::Buffer {
        &self.counts.buffer
    }

    pub(super) fn buffer_bytes(&self) -> u64 {
        self.params.size()
            + [
                &self.instances,
                &self.views,
                &self.selected,
                &self.args,
                &self.counts,
            ]
            .map(Growable::size)
            .iter()
            .sum::<u64>()
    }

    /// Writes this frame's rows: an instance each and the views.
    pub(super) fn write(
        viewport: &mut Viewport,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        world: &World,
        frame: &CutFrame,
        CutCulled {
            views,
            visible_base,
        }: CutCulled<'_>,
        clip_from_world: Mat4,
    ) {
        let view_rows = view_rows(viewport, clip_from_world);
        let view_count = view_rows.len() as u32;
        let (mut group_items, mut cluster_items) = (0, 0);
        let mut rows: Vec<InstanceGpu> = Vec::with_capacity(frame.instances.len().max(1));
        for (instance, views) in frame.instances.iter().zip(views) {
            let table = &instance.table;
            let m = instance.world_from_local;
            rows.push(InstanceGpu {
                world_from_local: m,
                views: *views,
                groups: table.rows.groups.start,
                clusters: table.rows.clusters.start,
                cluster_count: table.rows.clusters.len() as u32,
                depth: table.depth,
                first_group_item: group_items,
                first_cluster_item: cluster_items,
                batch: instance.batch,
                args_first: frame.batches[instance.batch as usize].first,
                first_index: instance.at.first_index,
                base_vertex: instance.at.base_vertex as i32,
                scale: crate::virtual_geometry::largest_scale(&m),
                _pad: 0,
            });
            group_items += table.rows.groups.len() as u32;
            cluster_items += table.rows.clusters.len() as u32;
        }
        if rows.is_empty() {
            rows.push(InstanceGpu::zeroed());
        }
        let batch_count = frame.batches.len() as u32;
        let args_per_view = frame.args_per_view();
        let cut = frame.view;
        let params = ParamsGpu {
            eye: cut.map_or([0.0; 3], |c| c.eye.to_array()),
            pixels_per_unit: cut.map_or(0.0, |c| c.pixels_per_unit),
            near: cut.map_or(1.0, |c| c.near),
            budget: cut.map_or(0.0, |c| c.budget),
            instance_count: frame.instances.len() as u32,
            batch_count,
            args_per_view,
            visible_base,
            group_items,
            cluster_items,
        };
        let gpu = viewport
            .gpu_cut
            .as_mut()
            .expect("write only with the GPU cut on");
        let work = &mut viewport.work;
        let mut upload = |buffer: &mut Growable, bytes: &[u8]| {
            work.upload_bytes += bytes.len() as u64;
            let grown = buffer.write(device, queue, bytes);
            work.allocations += u32::from(grown);
            grown
        };
        let mut grown = upload(&mut gpu.instances, bytemuck::cast_slice(&rows))
            | upload(&mut gpu.views, bytemuck::cast_slice(&view_rows));
        // Written by the compute pass alone (the counts, once `encode` has zeroed them).
        for (buffer, size) in [
            (&mut gpu.counts, u64::from(view_count * batch_count) * 4),
            (&mut gpu.selected, u64::from(group_items) * 4),
            (
                &mut gpu.args,
                u64::from(view_count) * u64::from(args_per_view) * INDIRECT_STRIDE,
            ),
        ] {
            let replaced = buffer.reserve(device, size);
            work.allocations += u32::from(replaced);
            grown |= replaced;
        }
        queue.write_buffer(&gpu.params, 0, bytemuck::bytes_of(&params));
        work.upload_bytes += size_of::<ParamsGpu>() as u64;
        work.virtual_gpu_tests =
            u64::from(group_items) + u64::from(cluster_items) * u64::from(view_count);
        let tables = world.cut_tables();
        let held = (world.id(), tables.generation());
        if grown || gpu.tables != held || gpu.bind_group.is_none() {
            fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
                wgpu::BindGroupEntry {
                    binding,
                    resource: buffer.as_entire_binding(),
                }
            }
            gpu.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpu cut"),
                layout: &gpu.layout,
                entries: &[
                    entry(0, &gpu.params),
                    entry(1, &gpu.instances.buffer),
                    entry(2, tables.groups()),
                    entry(3, tables.clusters()),
                    entry(4, &gpu.views.buffer),
                    entry(5, &gpu.selected.buffer),
                    entry(6, &gpu.args.buffer),
                    entry(7, &gpu.counts.buffer),
                ],
            }));
            gpu.tables = held;
        }
        gpu.dispatch = (
            group_items.div_ceil(WORKGROUP),
            cluster_items.div_ceil(WORKGROUP),
        );
        gpu.views_written = view_count;
        gpu.batches.clear();
        gpu.batches.extend_from_slice(&frame.batches);
    }

    /// Records the pass: the cut, then each view's draws of it. The draw counts are zeroed
    /// here, not in `prepare`, so a prepared frame can be encoded more than once.
    pub(super) fn encode(&self, encoder: &mut wgpu::CommandEncoder, stamps: &Stamps<'_>) {
        let counts = u64::from(self.views_written) * self.batches.len() as u64 * 4;
        if counts > 0 {
            encoder.clear_buffer(&self.counts.buffer, 0, Some(counts));
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("gpu cut"),
            timestamp_writes: stamps.compute(),
        });
        let (groups, clusters) = self.dispatch;
        if groups > 0 && clusters > 0 && self.views_written > 0 {
            pass.set_bind_group(0, self.bind_group.as_ref(), &[]);
            pass.set_pipeline(&self.select);
            pass.dispatch_workgroups(groups, 1, 1);
            pass.set_pipeline(&self.emit);
            pass.dispatch_workgroups(clusters, self.views_written, 1);
        }
    }
}
