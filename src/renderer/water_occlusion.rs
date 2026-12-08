//! Water reflections of hidden water (#301, `WaterReflections::skip_hidden`): the main pass
//! counts, per candidate plane, the samples of a box round its water that pass the opaque scene's
//! depth test (an occlusion query per plane over proxy boxes, colour writes off), read back a few
//! frames later without waiting; a plane whose newest count is zero draws no reflection pass.
//!
//! The counts are mapped two `prepare`s after the frame that wrote them, by which time the
//! consumer has submitted it, and carry that frame's number, so a frame encoded but never
//! submitted reads as no count rather than as hidden water. A plane with no count yet (new, or
//! older than [`MAX_AGE`] frames) draws.
//!
//! Not on a browser's WebGPU (#317, [`Occlusion::supported`]): wgpu drops the pass's query
//! set there, so every plane draws.

use super::{DEPTH_FORMAT, HDR_FORMAT, MainTargets, Renderer};
use glam::Vec3;
use std::{
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
};

/// Planes counted per frame; the rest draw.
pub(super) const QUERIES: u32 = 16;
/// Frames whose counts are in flight at once.
const SLOTS: usize = 4;
/// How far (m) above and below its water's bounds the counted box reaches: a flat surface's box
/// is the surface itself, so the box shows exactly where the water would (it runs under the
/// banks with it), with a few centimetres for the waves' lift. A larger box shows over a bank or
/// wall that hides the water and keeps the plane drawn.
const MARGIN: Vec3 = Vec3::new(0.0, 0.05, 0.0);
/// How old (frames) the newest counts may be and still skip a plane.
pub(super) const MAX_AGE: u64 = 8;
/// Prepares between a frame's encoding and mapping its counts.
const MAP_DELAY: u64 = 2;
/// Boxes counted per frame at most; a plane with more of its water counts its first ones.
const MAX_BOXES: usize = 64;
/// A box's 12 triangles.
const BOX_VERTICES: u32 = 36;

const FREE: u8 = 0;
const RESERVED: u8 = 1;
const ENCODED: u8 = 2;
const MAPPING: u8 = 3;
const READY: u8 = 4;
const FAILED: u8 = 5;

/// One frame's counts: the queries, where they resolve and are read back (the frame's number
/// after the counts), and which plane each counts.
struct Slot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    heights: Vec<f32>,
}

/// A viewport's occlusion counts of its reflection planes' water.
pub(super) struct Occlusion {
    slots: Vec<Slot>,
    /// Prepares so far.
    frame: u64,
    /// The slot this frame's queries write, and each query's vertices in `vertices`.
    current: Option<usize>,
    ranges: Vec<Range<u32>>,
    vertices: Option<wgpu::Buffer>,
    /// The newest counts read back: their frame, and per plane height whether any sample passed.
    latest: Option<(u64, Vec<(f32, bool)>)>,
}

/// The bytes of a slot's results: a count per query, then the frame's number.
const RESULT_BYTES: u64 = (QUERIES as u64 + 1) * 8;

impl Occlusion {
    /// Whether `device` can count: not on a browser's WebGPU (#317), where wgpu (30, and its
    /// trunk in December 2026) never passes a render pass's `occlusion_query_set` on to the
    /// browser, so every occlusion query would fail validation and void the frame's commands.
    /// There every plane draws, as with `skip_hidden` off.
    pub(super) fn supported(device: &wgpu::Device) -> bool {
        device.adapter_info().backend != wgpu::Backend::BrowserWebGpu
    }

    pub(super) fn new(device: &wgpu::Device) -> Self {
        let slots = (0..SLOTS)
            .map(|_| Slot {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("water occlusion"),
                    ty: wgpu::QueryType::Occlusion,
                    count: QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water occlusion"),
                    size: RESULT_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water occlusion readback"),
                    size: RESULT_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
                frame: 0,
                heights: Vec::new(),
            })
            .collect();
        Self {
            slots,
            frame: 0,
            current: None,
            ranges: Vec::new(),
            vertices: None,
            latest: None,
        }
    }

    /// At the start of a frame's `prepare`: takes in the counts read back, maps those encoded
    /// [`MAP_DELAY`] prepares ago and frees a slot the last frame reserved but did not encode.
    /// Polls `device` without waiting (natively the read-back callbacks run then).
    pub(super) fn read(&mut self, device: &wgpu::Device) {
        self.frame += 1;
        self.current = None;
        self.ranges.clear();
        let _ = device.poll(wgpu::PollType::Poll);
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let counts =
                        slot.readback
                            .slice(..)
                            .get_mapped_range()
                            .ok()
                            .and_then(|bytes| {
                                let words: &[u64] = bytemuck::cast_slice(&bytes);
                                // Only what the frame's submitted commands copied.
                                (words[QUERIES as usize] == slot.frame).then(|| {
                                    slot.heights
                                        .iter()
                                        .zip(words)
                                        .map(|(&h, &samples)| (h, samples > 0))
                                        .collect::<Vec<_>>()
                                })
                            });
                    slot.readback.unmap();
                    slot.state.store(FREE, Ordering::Release);
                    if let Some(counts) = counts
                        && self.latest.as_ref().is_none_or(|(f, _)| slot.frame > *f)
                    {
                        self.latest = Some((slot.frame, counts));
                    }
                }
                FAILED | RESERVED => slot.state.store(FREE, Ordering::Release),
                ENCODED if slot.frame + MAP_DELAY <= self.frame => {
                    slot.state.store(MAPPING, Ordering::Release);
                    let state = slot.state.clone();
                    slot.readback
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |r| {
                            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
                        });
                }
                _ => {}
            }
        }
    }

    /// Whether the newest counts saw none of the water of the plane at `height` (within
    /// `tolerance`): counted within [`MAX_AGE`] frames, with no sample passing.
    pub(super) fn hidden(&self, height: f32, tolerance: f32) -> bool {
        let Some((frame, counts)) = &self.latest else {
            return false;
        };
        if self.frame > frame + MAX_AGE {
            return false;
        }
        let mut counted = false;
        for &(h, visible) in counts {
            if (h - height).abs() <= tolerance {
                if visible {
                    return false;
                }
                counted = true;
            }
        }
        counted
    }

    /// This frame's boxes: per plane (at most [`QUERIES`]) its height and the bounds of its
    /// water, each with [`MARGIN`] above and below. Reserves a free slot (none: nothing is counted this
    /// frame) and writes the boxes and the frame's number.
    pub(super) fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &[(f32, Vec<(Vec3, Vec3)>)],
    ) {
        if planes.is_empty() {
            return;
        }
        let Some(i) = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == FREE)
        else {
            return;
        };
        let mut vertices: Vec<[f32; 3]> = Vec::new();
        let mut heights = Vec::new();
        for (height, bounds) in planes.iter().take(QUERIES as usize) {
            let start = vertices.len() as u32;
            for &(lo, hi) in bounds {
                if vertices.len() >= MAX_BOXES * BOX_VERTICES as usize {
                    break;
                }
                push_box(&mut vertices, lo - MARGIN, hi + MARGIN);
            }
            heights.push(*height);
            self.ranges.push(start..vertices.len() as u32);
        }
        let bytes: &[u8] = bytemuck::cast_slice(&vertices);
        if self
            .vertices
            .as_ref()
            .is_none_or(|b| b.size() < bytes.len() as u64)
        {
            self.vertices = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("water occlusion boxes"),
                size: (bytes.len() as u64).next_power_of_two().max(1024),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        queue.write_buffer(self.vertices.as_ref().expect("made above"), 0, bytes);
        let slot = &mut self.slots[i];
        slot.frame = self.frame;
        slot.heights = heights;
        queue.write_buffer(
            &slot.resolve,
            u64::from(QUERIES) * 8,
            &self.frame.to_le_bytes(),
        );
        slot.state.store(RESERVED, Ordering::Release);
        self.current = Some(i);
    }

    /// The query set the main pass's opaque part counts into this frame, if any.
    pub(super) fn query_set(&self) -> Option<&wgpu::QuerySet> {
        self.current.map(|i| &self.slots[i].query_set)
    }

    /// Draws this frame's boxes into the main pass's opaque part, of `targets`, a query per
    /// plane.
    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        renderer: &Renderer,
        frame: &wgpu::BindGroup,
        targets: MainTargets,
    ) {
        let (Some(_), Some(vertices)) = (self.current, &self.vertices) else {
            return;
        };
        pass.set_pipeline(
            renderer
                .reflection_pipelines()
                .occlusion
                .get(targets, || occlusion_pipeline(renderer, targets)),
        );
        pass.set_bind_group(0, frame, &[]);
        pass.set_vertex_buffer(0, vertices.slice(..));
        for (k, range) in self.ranges.iter().enumerate() {
            pass.begin_occlusion_query(k as u32);
            pass.draw(range.clone(), 0..1);
            pass.end_occlusion_query();
        }
    }

    /// After the main pass's opaque part: resolves this frame's counts and copies them, with
    /// the frame's number, for reading back.
    pub(super) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(i) = self.current else { return };
        let slot = &self.slots[i];
        let state = slot.state.load(Ordering::Acquire);
        if state != RESERVED && state != ENCODED {
            return;
        }
        encoder.resolve_query_set(
            &slot.query_set,
            0..self.ranges.len() as u32,
            &slot.resolve,
            0,
        );
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, RESULT_BYTES);
        slot.state.store(ENCODED, Ordering::Release);
    }
}

/// The 12 triangles of the box `lo..hi`, appended to `out`.
fn push_box(out: &mut Vec<[f32; 3]>, lo: Vec3, hi: Vec3) {
    let corner = |i: usize| {
        [
            if i & 1 == 0 { lo.x } else { hi.x },
            if i & 2 == 0 { lo.y } else { hi.y },
            if i & 4 == 0 { lo.z } else { hi.z },
        ]
    };
    // Each face as two triangles (no culling: the winding does not matter).
    const FACES: [[usize; 4]; 6] = [
        [0, 1, 3, 2],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 3, 7, 6],
        [0, 2, 6, 4],
        [1, 3, 7, 5],
    ];
    for [a, b, c, d] in FACES {
        out.extend([a, b, c, a, c, d].map(corner));
    }
}

/// The boxes' pipeline: positions through the camera's `clip_from_world` (the frame uniform's
/// first field), depth-tested against the opaque scene without writing it, no colour, no
/// culling; in the main pass's opaque part, of `targets`.
pub(super) fn occlusion_pipeline(
    renderer: &Renderer,
    targets: MainTargets,
) -> wgpu::RenderPipeline {
    let device = &renderer.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("water occlusion"),
        source: wgpu::ShaderSource::Wgsl(
            "struct Camera { clip_from_world: mat4x4<f32> }
@group(0) @binding(0) var<uniform> camera: Camera;
@vertex
fn occlusion_vs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {
    return camera.clip_from_world * vec4(position, 1.0);
}
@fragment
fn occlusion_fs() -> @location(0) vec4<f32> {
    return vec4(0.0);
}"
            .into(),
        ),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("water occlusion"),
        bind_group_layouts: &[Some(&renderer.frame_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("water occlusion"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("occlusion_vs"),
            compilation_options: Default::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 12,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            })],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: targets.samples,
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("occlusion_fs"),
            compilation_options: Default::default(),
            // Under temporal anti-aliasing the opaque part also has the motion vectors (#356).
            targets: &[HDR_FORMAT, super::taa::MOTION_FORMAT][..1 + usize::from(targets.motion)]
                .iter()
                .map(|&format| {
                    Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::empty(),
                    })
                })
                .collect::<Vec<_>>(),
        }),
        multiview_mask: None,
        cache: None,
    })
}
