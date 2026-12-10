//! The draw state a render pass has bound, so that `encode` records a state call only when it
//! changes what the pass has bound (#221).
//!
//! A [`TrackedPass`] wraps one render pass and starts with nothing bound, so every pass binds
//! its own state. Within a pass a call is skipped only when the state it would set is the
//! state already bound:
//!
//! - a pipeline: the same pipeline object;
//! - a bind group at an index: the same group object (or none) with the same dynamic offsets;
//! - a vertex buffer at a slot: the same buffer object, offset and size;
//! - the index buffer: the same buffer object, offset, size and format.
//!
//! Setting a pipeline keeps the bind groups and buffers bound, as WebGPU's `setPipeline` does
//! (wgpu keeps them across a pipeline layout change too, and binds them again where its backend
//! needs that), so a pipeline change forgets nothing here: the next draw's groups and buffers
//! are compared like any other draw's. The same calls are skipped natively and in the browser.

use std::ops::Range;

/// Bind group indices and vertex buffer slots the engine's pipelines use.
const GROUPS: usize = 4;
const SLOTS: usize = 5;
/// Dynamic offsets a bound group is compared with; a group set with more is never skipped.
const OFFSETS: usize = 2;

/// GPU state calls of a frame's render passes, by kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateCalls {
    pub pipelines: u32,
    pub bind_groups: u32,
    pub vertex_buffers: u32,
    pub index_buffers: u32,
}

impl StateCalls {
    /// All four kinds together.
    pub fn total(&self) -> u32 {
        self.pipelines + self.bind_groups + self.vertex_buffers + self.index_buffers
    }
}

/// What [`Renderer::encode`](super::Renderer::encode) recorded into the frame's render passes
/// (the compute passes before them are not counted): its passes, its draw calls, the state
/// calls it made, and those it left out because the pass had that state bound already (#221).
/// Exact for a prepared frame, so it is the count to compare where timing the calls is not; it
/// is the same natively and in the browser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeWork {
    /// Render passes begun.
    pub passes: u32,
    /// Draw calls, direct and indirect.
    pub draws: u32,
    /// State calls made.
    pub set: StateCalls,
    /// State calls left out: the pass had that state bound already.
    pub skipped: StateCalls,
    /// Draws left out because their pipeline variant was still compiling in the background
    /// (`Renderer::set_async_pipelines`, #322, #335).
    pub compiling: u32,
}

impl EncodeWork {
    /// The calls into the render passes that set state or draw.
    pub fn calls(&self) -> u32 {
        self.set.total() + self.draws
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Group<'r> {
    group: Option<&'r wgpu::BindGroup>,
    offsets: [u32; OFFSETS],
    len: usize,
}

#[derive(Clone, Copy, PartialEq)]
struct Slice<'r> {
    buffer: &'r wgpu::Buffer,
    offset: u64,
    size: u64,
}

impl<'r> Slice<'r> {
    fn of(s: &wgpu::BufferSlice<'r>) -> Self {
        Self {
            buffer: s.buffer(),
            offset: s.offset(),
            size: s.size(),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Whether equivalent state calls are left out: always, but in the tests that compare a
    /// frame encoded with and without.
    pub(crate) static SKIP: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn skip() -> bool {
    #[cfg(test)]
    return SKIP.with(std::cell::Cell::get);
    #[cfg(not(test))]
    true
}

/// A render pass, the state it has bound (borrowed for `'r`), and the frame's count of calls.
/// Record every state call and draw of the pass through it.
pub(crate) struct TrackedPass<'e, 'r, 'w> {
    pass: wgpu::RenderPass<'e>,
    pipeline: Option<&'r wgpu::RenderPipeline>,
    groups: [Option<Group<'r>>; GROUPS],
    vertex: [Option<Slice<'r>>; SLOTS],
    index: Option<(Slice<'r>, wgpu::IndexFormat)>,
    work: &'w mut EncodeWork,
}

impl<'e, 'r, 'w> TrackedPass<'e, 'r, 'w> {
    pub(crate) fn new(pass: wgpu::RenderPass<'e>, work: &'w mut EncodeWork) -> Self {
        work.passes += 1;
        Self {
            pass,
            pipeline: None,
            groups: [None; GROUPS],
            vertex: [None; SLOTS],
            index: None,
            work,
        }
    }

    /// The pass itself, for calls that bind no draw state (queries).
    pub(crate) fn raw(&mut self) -> &mut wgpu::RenderPass<'e> {
        &mut self.pass
    }

    pub(crate) fn pipeline(&mut self, p: &'r wgpu::RenderPipeline) {
        if skip() && self.pipeline == Some(p) {
            self.work.skipped.pipelines += 1;
            return;
        }
        self.pass.set_pipeline(p);
        self.pipeline = Some(p);
        self.work.set.pipelines += 1;
    }

    pub(crate) fn bind_group(
        &mut self,
        index: u32,
        group: Option<&'r wgpu::BindGroup>,
        offsets: &[u32],
    ) {
        let i = index as usize;
        let state = (offsets.len() <= OFFSETS).then(|| {
            let mut g = Group {
                group,
                offsets: [0; OFFSETS],
                len: offsets.len(),
            };
            g.offsets[..offsets.len()].copy_from_slice(offsets);
            g
        });
        if skip() && state.is_some() && self.groups.get(i) == Some(&state) {
            self.work.skipped.bind_groups += 1;
            return;
        }
        self.pass.set_bind_group(index, group, offsets);
        if let Some(g) = self.groups.get_mut(i) {
            *g = state;
        }
        self.work.set.bind_groups += 1;
    }

    pub(crate) fn vertex_buffer(&mut self, slot: u32, slice: wgpu::BufferSlice<'r>) {
        let (i, state) = (slot as usize, Slice::of(&slice));
        if skip() && self.vertex.get(i) == Some(&Some(state)) {
            self.work.skipped.vertex_buffers += 1;
            return;
        }
        self.pass.set_vertex_buffer(slot, slice);
        if let Some(v) = self.vertex.get_mut(i) {
            *v = Some(state);
        }
        self.work.set.vertex_buffers += 1;
    }

    pub(crate) fn index_buffer(&mut self, slice: wgpu::BufferSlice<'r>, format: wgpu::IndexFormat) {
        let state = (Slice::of(&slice), format);
        if skip() && self.index == Some(state) {
            self.work.skipped.index_buffers += 1;
            return;
        }
        self.pass.set_index_buffer(slice, format);
        self.index = Some(state);
        self.work.set.index_buffers += 1;
    }

    /// A draw left out: its pipeline is still compiling in the background (#322).
    pub(crate) fn left_out(&mut self) {
        self.work.compiling += 1;
    }

    pub(crate) fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.pass.draw(vertices, instances);
        self.work.draws += 1;
    }

    pub(crate) fn draw_indexed(
        &mut self,
        indices: Range<u32>,
        base_vertex: i32,
        instances: Range<u32>,
    ) {
        self.pass.draw_indexed(indices, base_vertex, instances);
        self.work.draws += 1;
    }

    pub(crate) fn draw_indirect(&mut self, buffer: &wgpu::Buffer, offset: u64) {
        self.pass.draw_indirect(buffer, offset);
        self.work.draws += 1;
    }

    pub(crate) fn draw_indexed_indirect(&mut self, buffer: &wgpu::Buffer, offset: u64) {
        self.pass.draw_indexed_indirect(buffer, offset);
        self.work.draws += 1;
    }

    pub(crate) fn multi_draw_indexed_indirect_count(
        &mut self,
        buffer: &wgpu::Buffer,
        offset: u64,
        count_buffer: &wgpu::Buffer,
        count_offset: u64,
        max_count: u32,
    ) {
        self.pass.multi_draw_indexed_indirect_count(
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_count,
        );
        self.work.draws += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::Headless;

    const SHADER: &str = "
        @group(0) @binding(0) var<uniform> u: vec4<f32>;
        @vertex fn with_group(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
            return vec4(p, 1.0) + u * 0.0;
        }
        @vertex fn without_group(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> {
            return vec4(p, 1.0);
        }
        @fragment fn colour() -> @location(0) vec4<f32> { return vec4(1.0); }
    ";
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// Records one pass.
    type Record = for<'a, 'e, 'w, 'p> fn(&'p mut TrackedPass<'e, 'a, 'w>, &'a Fixture);

    /// Two pipelines over a layout with one dynamic uniform group, one over an empty layout,
    /// buffers to bind and a target to draw into.
    struct Fixture {
        gpu: Headless,
        pipelines: [wgpu::RenderPipeline; 3],
        groups: [wgpu::BindGroup; 2],
        vertices: [wgpu::Buffer; 2],
        indices: wgpu::Buffer,
        target: wgpu::TextureView,
    }

    impl Fixture {
        fn new() -> Self {
            let gpu = Headless::new().expect("a wgpu adapter");
            let device = gpu.renderer().device();
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                }],
            });
            let layout = |groups: &[Option<&wgpu::BindGroupLayout>]| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: None,
                    bind_group_layouts: groups,
                    immediate_size: 0,
                })
            };
            let (with, without) = (layout(&[Some(&group_layout)]), layout(&[]));
            let pipeline = |layout, entry, blend| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: None,
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        buffers: &[Some(wgpu::VertexBufferLayout {
                            array_stride: 12,
                            step_mode: wgpu::VertexStepMode::Vertex,
                            attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                        })],
                    },
                    primitive: Default::default(),
                    depth_stencil: None,
                    multisample: Default::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("colour"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: FORMAT,
                            blend,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: gpu.renderer().pipeline_cache(),
                })
            };
            let pipelines = [
                pipeline(&with, "with_group", None),
                pipeline(&with, "with_group", Some(wgpu::BlendState::ALPHA_BLENDING)),
                pipeline(&without, "without_group", None),
            ];
            let buffer = |usage| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: 512,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let groups = [0, 1].map(|_| {
                let uniforms = buffer(wgpu::BufferUsages::UNIFORM);
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &group_layout,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &uniforms,
                            offset: 0,
                            size: wgpu::BufferSize::new(16),
                        }),
                    }],
                })
            });
            let target = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: 4,
                        height: 4,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            Self {
                pipelines,
                groups,
                vertices: [0, 1].map(|_| buffer(wgpu::BufferUsages::VERTEX)),
                indices: buffer(wgpu::BufferUsages::INDEX),
                target,
                gpu,
            }
        }

        /// Records `passes` render passes into one encoder and submits it, failing on any
        /// validation error: a skipped call must leave the pass able to draw.
        fn record(&self, passes: &[Record]) -> EncodeWork {
            let device = self.gpu.renderer().device();
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut encoder = device.create_command_encoder(&Default::default());
            let mut work = EncodeWork::default();
            for record in passes {
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.target,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                record(&mut TrackedPass::new(pass, &mut work), self);
            }
            self.gpu.renderer().queue().submit([encoder.finish()]);
            let error = pollster::block_on(scope.pop());
            assert!(error.is_none(), "{error:?}");
            work
        }
    }

    fn calls(
        pipelines: u32,
        bind_groups: u32,
        vertex_buffers: u32,
        index_buffers: u32,
    ) -> StateCalls {
        StateCalls {
            pipelines,
            bind_groups,
            vertex_buffers,
            index_buffers,
        }
    }

    #[test]
    fn equivalent_state_is_skipped_and_changed_state_bound() {
        let f = Fixture::new();
        let work = f.record(&[|p, f| {
            p.pipeline(&f.pipelines[0]);
            p.pipeline(&f.pipelines[0]); // skipped
            p.bind_group(0, Some(&f.groups[0]), &[0]);
            p.bind_group(0, Some(&f.groups[0]), &[0]); // skipped
            p.vertex_buffer(0, f.vertices[0].slice(..));
            p.vertex_buffer(0, f.vertices[0].slice(..)); // skipped
            p.index_buffer(f.indices.slice(..), wgpu::IndexFormat::Uint32);
            p.index_buffer(f.indices.slice(..), wgpu::IndexFormat::Uint32); // skipped
            p.draw_indexed(0..0, 0, 0..1);
            p.draw(0..3, 0..1);
        }]);
        assert_eq!(work.set, calls(1, 1, 1, 1));
        assert_eq!(work.skipped, calls(1, 1, 1, 1));
        assert_eq!((work.passes, work.draws, work.calls()), (1, 2, 6));
    }

    #[test]
    fn a_changed_object_offset_range_or_format_is_bound_again() {
        let f = Fixture::new();
        let work = f.record(&[|p, f| {
            p.pipeline(&f.pipelines[0]);
            p.pipeline(&f.pipelines[1]); // another pipeline
            p.bind_group(0, Some(&f.groups[0]), &[0]);
            p.bind_group(0, Some(&f.groups[0]), &[256]); // another dynamic offset
            p.bind_group(0, Some(&f.groups[1]), &[256]); // another group
            p.vertex_buffer(0, f.vertices[0].slice(..));
            p.vertex_buffer(0, f.vertices[0].slice(12..)); // another offset
            p.vertex_buffer(0, f.vertices[0].slice(12..48)); // another size
            p.vertex_buffer(0, f.vertices[1].slice(12..48)); // another buffer
            p.vertex_buffer(1, f.vertices[1].slice(12..48)); // another slot
            p.index_buffer(f.indices.slice(..), wgpu::IndexFormat::Uint32);
            p.index_buffer(f.indices.slice(..), wgpu::IndexFormat::Uint16); // another format
            p.index_buffer(f.indices.slice(4..), wgpu::IndexFormat::Uint16); // another range
            p.draw(0..3, 0..1);
        }]);
        assert_eq!(work.set, calls(2, 3, 5, 3));
        assert_eq!(work.skipped, StateCalls::default());
    }

    #[test]
    fn a_pass_starts_with_nothing_bound() {
        let f = Fixture::new();
        let bind: Record = |p, f| {
            p.pipeline(&f.pipelines[0]);
            p.bind_group(0, Some(&f.groups[0]), &[0]);
            p.vertex_buffer(0, f.vertices[0].slice(..));
            p.index_buffer(f.indices.slice(..), wgpu::IndexFormat::Uint32);
            p.draw(0..3, 0..1);
        };
        let work = f.record(&[bind, bind, bind]);
        assert_eq!(work.set, calls(3, 3, 3, 3));
        assert_eq!(work.skipped, StateCalls::default());
        assert_eq!((work.passes, work.draws), (3, 3));
    }

    /// A pipeline over another layout, here one without the group, keeps the group and buffers
    /// bound, as WebGPU does: drawing with the first pipeline again needs neither rebound.
    #[test]
    fn a_pipeline_change_keeps_groups_and_buffers_bound() {
        let f = Fixture::new();
        let work = f.record(&[|p, f| {
            p.pipeline(&f.pipelines[0]);
            p.bind_group(0, Some(&f.groups[0]), &[256]);
            p.vertex_buffer(0, f.vertices[0].slice(..));
            p.draw(0..3, 0..1);
            p.pipeline(&f.pipelines[2]);
            p.vertex_buffer(0, f.vertices[0].slice(..)); // skipped
            p.draw(0..3, 0..1);
            p.pipeline(&f.pipelines[0]);
            p.bind_group(0, Some(&f.groups[0]), &[256]); // skipped
            p.vertex_buffer(0, f.vertices[0].slice(..)); // skipped
            p.draw(0..3, 0..1);
        }]);
        assert_eq!(work.set, calls(3, 1, 1, 0));
        assert_eq!(work.skipped, calls(0, 1, 2, 0));
    }
}
