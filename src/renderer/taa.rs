//! Temporal anti-aliasing (#356), following Bevy 0.20's `TemporalAntiAliasing`
//! (`bevy_anti_alias::taa`): each frame the camera's projection moves by a sub-pixel Halton
//! offset, the main pass's opaque part writes every draw's motion vector beside its colour
//! (`motion.wgsl`), and a fullscreen pass (`taa.wgsl`) blends the frame into a history
//! reprojected along them, clipped to the frame's 3×3 colour variance in YCoCg. The HDR frame it
//! writes is what bloom and tone mapping read; the overlay is drawn after it, unjittered.

use super::{
    Growable, HDR_FORMAT, LazyModule, Renderer, Stamps, TrackedPass,
    warm_up::{Family, LazyPipelines},
};
use crate::world::SkinId;
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// The motion vectors' format (Bevy's `MOTION_VECTOR_PREPASS_FORMAT`).
pub(crate) const MOTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
/// The history's depth, for the disocclusion test.
const DEPTH_HISTORY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// Temporal anti-aliasing (#356, Bevy's `TemporalAntiAliasing` with its required `MipBias`),
/// per viewport ([`Viewport::set_temporal_anti_aliasing`](super::Viewport::set_temporal_anti_aliasing)).
/// It replaces nothing on its own: Bevy runs it without MSAA
/// ([`Viewport::set_msaa`](super::Viewport::set_msaa)), which is what it is measured best with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalAntiAliasing {
    /// Robust contrast-adaptive sharpening of the resolved frame (Bevy's
    /// `ContrastAdaptiveSharpening` strength, AMD's RCAS), 0 for none; at most 1.
    pub sharpening: f32,
    /// Added to the level of detail material textures are sampled at (Bevy's `MipBias`, −1 under
    /// TAA): the jitter's average sharpens what a lower level would blur.
    pub mip_bias: f32,
    /// Reject the history where the reprojected surface was hidden the frame before (no Bevy
    /// counterpart): stops ghosts in what moving foliage and objects uncover.
    pub disocclusion: bool,
    /// Lean on the current frame where blended draws, water and particles changed the opaque
    /// scene (AMD FSR 2's reactive mask; no Bevy counterpart): they write no motion vectors.
    pub reactive: bool,
    /// Upscale: at a [render scale](super::Viewport::set_render_scale) below 1, resolve into a
    /// history of the output's size, so that the jittered frames add up to its detail (temporal
    /// upsampling, as Unreal's and AMD FSR 2's; no Bevy counterpart), rather than resolve at the
    /// render size and stretch the result. Bloom and tone mapping then run at the output's size.
    /// The jitter takes more phases and the mip bias follows the scale. At scale 1 nothing
    /// changes.
    pub upscale: bool,
}

impl TemporalAntiAliasing {
    /// Bevy's: its resolve and mip bias alone (the oracle's parity configuration).
    pub const BEVY: Self = Self {
        sharpening: 0.0,
        mip_bias: -1.0,
        disocclusion: false,
        reactive: false,
        upscale: false,
    };

    /// Bevy's plus the disocclusion test and the reactive mask.
    pub const DEFAULT: Self = Self {
        disocclusion: true,
        reactive: true,
        ..Self::BEVY
    };

    /// [`Self::DEFAULT`] upscaling, a little sharpened: for a render scale of about 0.5 to 0.8.
    pub const UPSCALE: Self = Self {
        upscale: true,
        sharpening: 0.3,
        ..Self::DEFAULT
    };
}

impl Default for TemporalAntiAliasing {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Bevy's jitter: the Halton (2, 3) sequence minus a half, in pixels, by frame.
const HALTON: [Vec2; 8] = [
    Vec2::new(0.0, 0.0),
    Vec2::new(0.0, -0.16666666),
    Vec2::new(-0.25, 0.16666669),
    Vec2::new(0.25, -0.3888889),
    Vec2::new(-0.375, -0.055555552),
    Vec2::new(0.125, 0.2777778),
    Vec2::new(-0.125, -0.2777778),
    Vec2::new(0.375, 0.055555582),
];

/// The sub-pixel offset of frame `frame` (pixels; Bevy's `TemporalJitter::offset`).
pub fn jitter(frame: u32) -> Vec2 {
    HALTON[frame as usize % HALTON.len()]
}

/// The jitter's phases when each axis upscales by `ratio` (output over render size): Bevy's 8 for
/// each output pixel a render pixel covers, so each gets as many samples as without upscaling
/// (AMD FSR 2's count).
fn upscale_phases(ratio: f32) -> u32 {
    (8.0 * ratio * ratio).ceil() as u32
}

/// The sub-pixel offset (render pixels) of frame `frame` over `phases` of the Halton (2, 3)
/// sequence.
fn upscale_jitter(frame: u32, phases: u32) -> Vec2 {
    let halton = |mut i: u32, base: u32| {
        let (mut f, mut r) = (1.0, 0.0);
        while i > 0 {
            f /= base as f32;
            r += f * (i % base) as f32;
            i /= base;
        }
        r
    };
    let i = frame % phases + 1;
    Vec2::new(halton(i, 2), halton(i, 3)) - 0.5
}

/// `clip_from_view` moved by `offset` pixels of a `size` view (Bevy's
/// `TemporalJitter::jitter_projection`).
pub fn jitter_projection(mut clip_from_view: Mat4, offset: Vec2, size: (u32, u32)) -> Mat4 {
    let mut jitter = offset * Vec2::new(2.0, -2.0) / Vec2::new(size.0 as f32, size.1 as f32);
    // Orthographic.
    if clip_from_view.w_axis.w == 1.0 {
        jitter *= Vec2::new(clip_from_view.x_axis.x, clip_from_view.y_axis.y) * 0.5;
    }
    clip_from_view.z_axis.x += jitter.x;
    clip_from_view.z_axis.y += jitter.y;
    clip_from_view
}

/// The dither patterns' offset on frame `frame` (pixels): fades and stochastic cut-outs move by
/// the plastic sequence's steps over a 64-pixel tile, so the history averages them.
fn dither_offset(frame: u32) -> f32 {
    (frame % 64) as f32 * 5.588238
}

/// The targets temporal anti-aliasing adds to a viewport's (`Targets::taa`), of the render size;
/// upscaling, what the resolve writes is of the output's.
pub(super) struct TemporalTargets {
    /// Whether the resolve upscales.
    pub(super) upscales: bool,
    /// What the main pass resolves into (or draws into, single-sampled): the frame the resolve
    /// reads. Its output is the viewport's HDR frame.
    pub(super) scene_texture: wgpu::Texture,
    pub(super) scene_view: wgpu::TextureView,
    /// The opaque part's motion vectors, multisampled like the main pass.
    pub(super) motion_view: wgpu::TextureView,
    /// The colour history (alpha its confidence) and its depth, read and written by turns.
    history: [wgpu::TextureView; 2],
    depth: [wgpu::TextureView; 2],
    /// The opaque scene before blended draws, water and particles (the reactive mask's, and the
    /// water's scene colour under TAA).
    pub(super) opaque_texture: wgpu::Texture,
    pub(super) opaque_view: wgpu::TextureView,
    /// The resolve's output, sharpened into the HDR frame (with `sharpening`).
    sharpen_input: Option<wgpu::TextureView>,
    bytes: u64,
}

impl TemporalTargets {
    pub(super) fn new(
        device: &wgpu::Device,
        render: (u32, u32),
        resolved: (u32, u32),
        samples: u32,
        sharpen: bool,
    ) -> Self {
        let mut bytes = 0;
        let mut texture_of = |label,
                              (width, height): (u32, u32),
                              format: wgpu::TextureFormat,
                              samples: u32,
                              usage| {
            bytes += u64::from(width)
                * u64::from(height)
                * u64::from(samples)
                * u64::from(format.block_copy_size(None).unwrap_or(4));
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let target = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let mut texture =
            |label, format, samples, usage| texture_of(label, render, format, samples, usage);
        let copied = target | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let scene_texture = texture("taa scene", HDR_FORMAT, 1, copied);
        // The crate's tests read the motion vectors back.
        let motion_usage = if cfg!(test) {
            target | wgpu::TextureUsages::COPY_SRC
        } else {
            target
        };
        let motion = texture("taa motion vectors", MOTION_FORMAT, samples, motion_usage);
        let opaque_texture = texture("taa opaque scene", HDR_FORMAT, 1, copied);
        let mut output = |label, format| view(&texture_of(label, resolved, format, 1, target));
        let history = [0, 1].map(|_| output("taa history", HDR_FORMAT));
        let depth = [0, 1].map(|_| output("taa depth history", DEPTH_HISTORY_FORMAT));
        let sharpen_input = sharpen.then(|| output("taa sharpen input", HDR_FORMAT));
        Self {
            upscales: render != resolved,
            scene_view: view(&scene_texture),
            scene_texture,
            motion_view: view(&motion),
            history,
            depth,
            opaque_view: view(&opaque_texture),
            opaque_texture,
            sharpen_input,
            bytes,
        }
    }

    pub(super) fn memory(&self) -> u64 {
        self.bytes
    }
}

/// The resolve's uniform (`Taa` in `taa.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TaaUniform {
    world_from_clip: Mat4,
    previous_clip_from_world: Mat4,
    flags: Vec4,
    upscale: Vec4,
}

/// A viewport's temporal anti-aliasing between frames.
pub(super) struct TemporalState {
    pub(super) settings: TemporalAntiAliasing,
    /// Frames prepared since it was turned on, from 1 (Bevy's `FrameCount` at its first
    /// rendered frame): the jitter's phase and the history's parity.
    frame: u32,
    /// This frame's: which history it reads (the other it writes) and whether it starts it over.
    parity: usize,
    reset: bool,
    /// A reset asked for (`Viewport::reset_temporal_history`) or due (new targets).
    reset_next: bool,
    /// The frame before's unjittered `clip_from_world`, eye and time.
    previous: Option<(Mat4, Vec3, f32)>,
    /// This frame's unjittered `clip_from_world` and the frame before's.
    clips: (Mat4, Mat4),
    /// The frame before's time (s).
    previous_time: f32,
    /// Per instance row, its model matrix the frame before where it moved (zero elsewhere;
    /// `motion.wgsl`).
    pub(super) previous_rows: Growable,
    /// Retained rows written with a matrix last frame (zeroed again unless they move on).
    moved: Vec<u32>,
    /// Each skin's palette as the frame before drew it.
    palettes: HashMap<SkinId, Vec<Mat4>>,
    /// The rows the list wrote last frame (first and end; empty when none of it moved).
    listed_rows: (u32, u32),
    /// Scratch of `write_previous`, kept between frames: the retained rows it edits, the run
    /// it uploads and the map the palettes move through.
    edits: Vec<(u32, Mat4)>,
    run: Vec<Mat4>,
    spare_palettes: HashMap<SkinId, Vec<Mat4>>,
    /// The world (its id) the frame before drew (#398).
    world: Option<u64>,
    /// Whether the frame last prepared was encoded (#398; set by `encode`, which reads the
    /// viewport shared).
    encoded: AtomicBool,
    uniform: wgpu::Buffer,
    sharpen_uniform: wgpu::Buffer,
    /// The resolve's groups by parity and the sharpening's, built with the targets.
    groups: Option<([wgpu::BindGroup; 2], Option<wgpu::BindGroup>)>,
    /// Whether this frame's main pass snapshots its opaque scene for the reactive mask.
    pub(super) snapshot: bool,
    /// Whether this frame resolves: its resolve's (and sharpening's) pipelines are compiled.
    /// With `Renderer::set_async_pipelines` they compile in the background (#371), and until
    /// they are ready the frame is the main pass's, unresolved.
    resolving: bool,
}

impl TemporalState {
    pub(super) fn new(device: &wgpu::Device, settings: TemporalAntiAliasing) -> Self {
        let uniform = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            settings,
            // Bevy's `FrameCount` is 1 by the first frame it renders: the sequence starts there.
            frame: 1,
            parity: 0,
            reset: true,
            reset_next: true,
            previous: None,
            clips: (Mat4::IDENTITY, Mat4::IDENTITY),
            previous_time: 0.0,
            previous_rows: Growable::new(device, "previous instances", wgpu::BufferUsages::STORAGE),
            moved: Vec::new(),
            palettes: HashMap::new(),
            listed_rows: (0, 0),
            edits: Vec::new(),
            run: Vec::new(),
            spare_palettes: HashMap::new(),
            world: None,
            encoded: AtomicBool::new(false),
            uniform: uniform("taa", std::mem::size_of::<TaaUniform>() as u64),
            sharpen_uniform: uniform("taa sharpening", 16),
            groups: None,
            snapshot: false,
            resolving: false,
        }
    }

    /// Starts the history over at the next frame (a camera cut), or after new targets.
    pub(super) fn reset(&mut self) {
        self.reset_next = true;
        self.groups = None;
    }

    /// The frame before's time (s; this frame's on the first).
    pub(super) fn previous_time(&self) -> f32 {
        self.previous_time
    }

    /// How much larger the output is than a frame rendered at `scale` per axis, where this
    /// upscales.
    fn upscales(&self, scale: f32) -> Option<f32> {
        (self.settings.upscale && scale < 1.0).then(|| 1.0 / scale)
    }

    /// This frame's sub-pixel jitter (render pixels), at render `scale`.
    pub(super) fn jitter(&self, scale: f32) -> Vec2 {
        self.upscales(scale).map_or_else(
            || jitter(self.frame),
            |ratio| upscale_jitter(self.frame, upscale_phases(ratio)),
        )
    }

    /// The mip bias at render `scale`: upscaling, textures are read at the output's level.
    fn mip_bias(&self, scale: f32) -> f32 {
        self.settings.mip_bias - self.upscales(scale).map_or(0.0, f32::log2)
    }

    /// Fills the frame uniform's temporal fields for this frame of `world` (its id), seen
    /// through `unjittered_clip_from_world` from `eye` at `time`.
    ///
    /// The frame before is the one last prepared and encoded (#398): the history starts over,
    /// as at a camera cut, on the first frame, after a reset, on another world (whose
    /// instances and skins have nothing to do with this one's), and after a frame prepared but
    /// never encoded (the history holds an older frame than the one the motion would be
    /// measured from). A frame that starts over has no motion of its own: the camera, the
    /// instances, the skins and the wind stand still in it.
    pub(super) fn begin_frame(
        &mut self,
        frame: &mut super::gpu::FrameUniform,
        world: u64,
        unjittered_clip_from_world: Mat4,
        eye: Vec3,
        time: f32,
        scale: f32,
    ) {
        let skipped = !self.encoded.swap(false, Ordering::Relaxed);
        self.reset =
            self.reset_next || self.previous.is_none() || self.world != Some(world) || skipped;
        self.reset_next = false;
        self.world = Some(world);
        self.parity = (self.frame % 2) as usize;
        if self.reset {
            self.previous = None;
            self.palettes.clear();
        }
        let (previous_clip, previous_eye, previous_time) =
            self.previous
                .unwrap_or((unjittered_clip_from_world, eye, time));
        frame.unjittered_clip_from_world = unjittered_clip_from_world;
        frame.previous_clip_from_world = previous_clip;
        frame.temporal = Vec4::new(
            previous_time,
            dither_offset(self.frame),
            self.mip_bias(scale),
            1.0,
        );
        frame.previous_eye = previous_eye.extend(1.0);
        self.clips = (unjittered_clip_from_world, previous_clip);
        self.previous_time = previous_time;
        self.previous = Some((unjittered_clip_from_world, eye, time));
    }

    /// Writes the frame before's model matrices of this frame's instance rows: the retained
    /// rows that `moved` (slot, its matrix the frame before) and the listed ones from
    /// `first_listed` on (`listed`, each its matrix the frame before or `None` where it stood
    /// still); and appends to `joints`, this frame's joint buffer, the frame before's palettes
    /// of its skins at their `offsets` from its end (`motion.wgsl` reads them from the frame
    /// uniform's `previous_eye.w` on), `palette` giving a skin's matrices now. A skin is known
    /// by its generational handle, so a new skin in a removed one's slot starts still (#398).
    ///
    /// A row holds a matrix only for the frame it moved in: the retained rows that moved last
    /// frame and the rows the list wrote then are zeroed unless this frame writes them again,
    /// wherever this frame's rows lie (a shorter list's last rows too, which retained rows may
    /// take later). The rows upload in runs, as the instances' own do. On a frame that starts
    /// over nothing moves. Returns whether the rows' buffer was replaced (the frame group binds
    /// it).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_previous<'a>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rows: u32,
        moved: &[(u32, Mat4)],
        first_listed: u32,
        listed: impl ExactSizeIterator<Item = Option<Mat4>> + Clone,
        offsets: &HashMap<SkinId, u32>,
        joints: &mut Vec<Mat4>,
        palette: impl Fn(SkinId) -> &'a [Mat4],
    ) -> bool {
        const ROW: u64 = 64;
        /// Rows between two written ones that one write bridges (zeros, as they hold).
        const MERGE_GAP: u32 = 16;
        let replaced = self
            .previous_rows
            .reserve(device, u64::from(rows.max(1)) * ROW);
        let buffer = &self.previous_rows.buffer;
        let write = |first: u32, rows: &[Mat4]| {
            queue.write_buffer(buffer, u64::from(first) * ROW, bytemuck::cast_slice(rows));
        };
        let still = self.reset;
        let run = &mut self.run;

        // The list's rows: written whole where an instance of it moved, else left empty.
        let now = if !still && listed.clone().any(|m| m.is_some()) {
            (first_listed, first_listed + listed.len() as u32)
        } else {
            (first_listed, first_listed)
        };
        if !replaced {
            // What the list wrote last frame and does not write over now.
            let (start, end) = self.listed_rows;
            for (from, to) in [(start, end.min(now.0)), (start.max(now.1), end)] {
                if from < to {
                    run.clear();
                    run.resize((to - from) as usize, Mat4::ZERO);
                    write(from, run);
                }
            }
        }
        self.listed_rows = now;

        // The retained rows: those that moved last frame stand still now unless they move on.
        // No other retained row holds a matrix, so a run's gaps are zeros.
        let edits = &mut self.edits;
        edits.clear();
        if !replaced {
            edits.extend(self.moved.iter().map(|&slot| (slot, Mat4::ZERO)));
        }
        self.moved.clear();
        if !still {
            edits.extend_from_slice(moved);
            self.moved.extend(moved.iter().map(|&(slot, _)| slot));
        }
        // Stable: a slot's matrix after its zero.
        edits.sort_by_key(|&(slot, _)| slot);
        let mut next = 0;
        while next < edits.len() {
            let first = edits[next].0;
            let mut last = first;
            run.clear();
            while let Some(&(slot, matrix)) = edits.get(next).filter(|e| e.0 <= last + MERGE_GAP) {
                run.resize((slot - first) as usize + 1, Mat4::ZERO);
                run[(slot - first) as usize] = matrix;
                last = slot;
                next += 1;
            }
            write(first, run);
        }

        if now.0 < now.1 {
            run.clear();
            run.extend(listed.map(|m| m.unwrap_or(Mat4::ZERO)));
            write(first_listed, run);
        }

        let base = joints.len();
        joints.extend_from_within(..);
        // Each skin's palette now, kept for the next frame in the vector that held the frame
        // before's; the skins not drawn this frame are forgotten.
        let mut kept = std::mem::take(&mut self.spare_palettes);
        for (&skin, &offset) in offsets {
            let now = palette(skin);
            let at = base + offset as usize;
            // Cleared when the frame starts over (`begin_frame`).
            let mut before = self.palettes.remove(&skin).unwrap_or_default();
            if before.len() == now.len() {
                joints[at..at + now.len()].copy_from_slice(&before);
            }
            before.clear();
            before.extend_from_slice(now);
            kept.insert(skin, before);
        }
        self.palettes.clear();
        self.spare_palettes = std::mem::replace(&mut self.palettes, kept);
        replaced
    }

    /// Writes the resolve's uniform and (re)builds its groups over `targets`, `depth_view` being
    /// the main pass's depth. With `snapshot` the main pass snapshots its opaque scene for the
    /// reactive mask. Without the resolve's pipelines compiled, in the background with
    /// `Renderer::set_async_pipelines` (#371), the frame is left unresolved and the history starts
    /// over at the first frame that resolves.
    pub(super) fn prepare_resolve(
        &mut self,
        renderer: &Renderer,
        targets: &super::viewport::Targets,
        snapshot: bool,
        scale: f32,
    ) {
        let t = targets.taa.as_ref().expect("temporal targets with TAA");
        self.snapshot = snapshot;
        let p = renderer.taa_pipelines(targets.samples);
        let asynchronous = renderer.async_pipelines();
        // Both asked for in the same frame, so both start compiling.
        let resolve = p
            .pipelines
            .ready(resolve_index(t.upscales), asynchronous)
            .is_some();
        let sharpen =
            t.sharpen_input.is_none() || p.pipelines.ready(SHARPEN, asynchronous).is_some();
        self.resolving = resolve && sharpen;
        if !self.resolving {
            self.reset_next = true;
        }
        let (unjittered, previous_clip) = self.clips;
        let flags = Vec4::new(
            f32::from(u8::from(self.reset)),
            f32::from(u8::from(self.settings.disocclusion)),
            f32::from(u8::from(self.settings.reactive && snapshot)),
            1.0,
        );
        renderer.queue.write_buffer(
            &self.uniform,
            0,
            bytemuck::bytes_of(&TaaUniform {
                world_from_clip: unjittered.inverse(),
                previous_clip_from_world: previous_clip,
                flags,
                // The sample of a pixel whose projection moved by an offset shows what lies that
                // offset from its centre.
                upscale: self.jitter(scale).extend(0.0).extend(0.0),
            }),
        );
        renderer.queue.write_buffer(
            &self.sharpen_uniform,
            0,
            bytemuck::bytes_of(&Vec4::new(
                self.settings.sharpening.clamp(0.0, 1.0),
                0.0,
                0.0,
                0.0,
            )),
        );
        if self.groups.is_some() {
            return;
        }
        let device = &renderer.device;
        let groups = [0, 1].map(|parity| {
            let read = 1 - parity;
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa"),
                layout: &p.layout,
                entries: &[
                    texture_entry(0, &t.scene_view),
                    texture_entry(1, &t.history[read]),
                    texture_entry(2, &t.motion_view),
                    texture_entry(3, &targets.depth_view),
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Sampler(&p.nearest),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&p.linear),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.uniform.as_entire_binding(),
                    },
                    texture_entry(7, &t.depth[read]),
                    texture_entry(8, &t.opaque_view),
                ],
            })
        });
        let sharpen = t.sharpen_input.as_ref().map(|input| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("taa sharpening"),
                layout: &p.sharpen_layout,
                entries: &[
                    texture_entry(0, input),
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.sharpen_uniform.as_entire_binding(),
                    },
                ],
            })
        });
        self.groups = Some((groups, sharpen));
    }

    /// After `prepare`: the next frame's jitter and history.
    pub(super) fn end_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    /// Records the resolve: the main pass's frame blended into the history into `hdr_view`
    /// (through the sharpening with it on).
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &Renderer,
        targets: &super::viewport::Targets,
        stamps: &Stamps<'_>,
        work: &mut super::EncodeWork,
    ) {
        let t = targets.taa.as_ref().expect("temporal targets with TAA");
        self.encoded.store(true, Ordering::Relaxed);
        let attachment = |view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        };
        if !self.resolving {
            // Its pipelines still compiling in the background (#371): the main pass's frame as
            // it is, and empty passes for the timestamps a timer expects of the resolve's.
            if t.upscales {
                // Of another size: stretched, by a draw that compiles in no time.
                let p = renderer.taa_pipelines(targets.samples);
                let (groups, _) = self.groups.as_ref().expect("prepared");
                let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("taa stretch"),
                    color_attachments: &[attachment(&targets.hdr_view)],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let mut pass = TrackedPass::new(pass, work);
                pass.pipeline(p.pipelines.get(STRETCH));
                pass.bind_group(0, Some(&groups[self.parity]), &[]);
                pass.draw(0..3, 0..1);
            } else {
                encoder.copy_texture_to_texture(
                    t.scene_texture.as_image_copy(),
                    targets.hdr_texture.as_image_copy(),
                    t.scene_texture.size(),
                );
            }
            for _ in 0..self.passes() {
                if let Some(timestamp_writes) = stamps.render() {
                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("taa compiling"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &targets.hdr_view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: Some(timestamp_writes),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                }
            }
            work.compiling += 1;
            return;
        }
        let (groups, sharpen) = self.groups.as_ref().expect("prepared");
        let pipelines = &renderer.taa_pipelines(targets.samples).pipelines;
        let write = self.parity;
        let output = t.sharpen_input.as_ref().unwrap_or(&targets.hdr_view);
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("taa"),
            color_attachments: &[
                attachment(output),
                attachment(&t.history[write]),
                attachment(&t.depth[write]),
            ],
            depth_stencil_attachment: None,
            timestamp_writes: stamps.render(),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let mut pass = TrackedPass::new(pass, work);
        pass.pipeline(pipelines.get(resolve_index(t.upscales)));
        pass.bind_group(0, Some(&groups[write]), &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        if let Some(group) = sharpen {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("taa sharpening"),
                color_attachments: &[attachment(&targets.hdr_view)],
                depth_stencil_attachment: None,
                timestamp_writes: stamps.render(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = TrackedPass::new(pass, work);
            pass.pipeline(pipelines.get(SHARPEN));
            pass.bind_group(0, Some(group), &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Passes it records each frame (for timestamp queries).
    pub(super) fn passes(&self) -> u32 {
        1 + u32::from(self.settings.sharpening > 0.0)
    }
}

fn texture_entry(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

/// The resolve's index in [`TaaPipelines::pipelines`].
pub(super) const RESOLVE: usize = 0;
/// The sharpening's, compiled only for a viewport that sharpens.
pub(super) const SHARPEN: usize = 1;
/// The resolve that upscales (`TemporalAntiAliasing::upscale`), and the stretch in its place while
/// it compiles in the background.
const UPSCALE: usize = 2;
const STRETCH: usize = 3;
/// How many there are.
pub(super) const PIPELINES: usize = 4;

/// The resolve's, where it upscales or not.
pub(super) fn resolve_index(upscales: bool) -> usize {
    if upscales { UPSCALE } else { RESOLVE }
}

/// The resolve's and the sharpening's layouts and pipelines over a main pass of some samples per
/// pixel.
pub(super) struct TaaPipelines {
    layout: wgpu::BindGroupLayout,
    sharpen_layout: wgpu::BindGroupLayout,
    nearest: wgpu::Sampler,
    linear: wgpu::Sampler,
    /// The resolve and the sharpening, each compiled on its first use or in a warm-up, in the
    /// background like the main pass's variants (#371): creating the family compiles nothing.
    pub(super) pipelines: LazyPipelines,
}

impl TaaPipelines {
    fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>, samples: u32) -> Self {
        let module = LazyModule::new("taa", move || {
            super::msaa::source_for(include_str!("../shaders/taa.wgsl"), samples)
        });
        let fragment = wgpu::ShaderStages::FRAGMENT;
        let texture = |binding, sample_type, multisampled| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled,
            },
            count: None,
        };
        let filterable = wgpu::TextureSampleType::Float { filterable: true };
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        let multisampled = samples > 1;
        let uniform = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let sampler = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: fragment,
            ty: wgpu::BindingType::Sampler(ty),
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa"),
            entries: &[
                texture(0, filterable, false),
                texture(1, filterable, false),
                texture(2, unfilterable, multisampled),
                texture(3, wgpu::TextureSampleType::Depth, multisampled),
                sampler(4, wgpu::SamplerBindingType::NonFiltering),
                sampler(5, wgpu::SamplerBindingType::Filtering),
                uniform(6),
                texture(7, unfilterable, false),
                texture(8, unfilterable, false),
            ],
        });
        let sharpen_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa sharpening"),
            entries: &[texture(0, unfilterable, false), uniform(1)],
        });
        let pipeline_layout = |label, group: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(group)],
                immediate_size: 0,
            })
        };
        let pipelines = LazyPipelines::new(
            device,
            cache,
            &module,
            Family::Taa {
                resolve: pipeline_layout("taa", &layout),
                sharpen: pipeline_layout("taa sharpening", &sharpen_layout),
            },
        );
        let sampler = |label, filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                mag_filter: filter,
                min_filter: filter,
                ..Default::default()
            })
        };
        Self {
            layout,
            sharpen_layout,
            nearest: sampler("taa nearest", wgpu::FilterMode::Nearest),
            linear: sampler("taa linear", wgpu::FilterMode::Linear),
            pipelines,
        }
    }
}

/// The pipeline `index` ([`RESOLVE`] to [`STRETCH`]) over `module` (`taa.wgsl`), for
/// [`Family::Taa`].
pub(super) fn pipeline(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    module: &wgpu::ShaderModule,
    resolve_layout: &wgpu::PipelineLayout,
    sharpen_layout: &wgpu::PipelineLayout,
    index: usize,
) -> wgpu::RenderPipeline {
    let target = |format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    };
    let resolved = || {
        vec![
            target(HDR_FORMAT),
            target(HDR_FORMAT),
            target(DEPTH_HISTORY_FORMAT),
        ]
    };
    let color = || vec![target(HDR_FORMAT)];
    let (label, layout, entry_point, targets) = match index {
        RESOLVE => ("taa", resolve_layout, "taa_fs", resolved()),
        UPSCALE => ("taa upscale", resolve_layout, "taa_upscale_fs", resolved()),
        STRETCH => ("taa stretch", resolve_layout, "stretch_fs", color()),
        _ => ("taa sharpening", sharpen_layout, "sharpen_fs", color()),
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("fullscreen_vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache,
    })
}

impl Renderer {
    /// The resolve's layouts and pipeline family over a main pass of `samples` per pixel,
    /// created by the first viewport that turns temporal anti-aliasing on or warms up for it;
    /// its pipelines compile on first use (#371).
    pub(super) fn taa_pipelines(&self, samples: u32) -> &TaaPipelines {
        self.taa_pipelines[usize::from(samples == 1)]
            .get_or_init(|| TaaPipelines::new(&self.device, self.pipeline_cache(), samples))
    }
}

/// `source` with `from` replaced by `to`, which must occur exactly once.
pub(super) fn replace_once(source: &str, from: &str, to: &str) -> String {
    assert_eq!(
        source.matches(from).count(),
        1,
        "the main pass's module has `{from}` once"
    );
    source.replacen(from, to, 1)
}

/// The main pass's module with motion vectors (#356): `source` (`pipelines::lit_source`) with the
/// entry points `motion.wgsl` wraps turned into functions, `VertexOut` and `GrassOut` given the
/// frame before's world position, and `motion.wgsl` appended.
pub(crate) fn motion_source(source: &str) -> String {
    let mut s = source.to_owned();
    for (from, to) in [
        (
            "    @location(7) surface_mask: vec4<f32>,\n}",
            "    @location(7) surface_mask: vec4<f32>,\n    // The frame before's (#356).\n    @location(8) previous_world: vec3<f32>,\n}",
        ),
        (
            "@vertex\nfn lit_vs(in: VertexIn) -> VertexOut {",
            "fn lit_vs_current(in: VertexIn) -> VertexOut {",
        ),
        (
            "@vertex\nfn lit_skinned_vs(in: SkinnedVertexIn) -> VertexOut {",
            "fn lit_skinned_vs_current(in: SkinnedVertexIn) -> VertexOut {",
        ),
        (
            "@fragment\nfn lit_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {",
            "fn lit_fragment(vertex: VertexOut, is_front: bool) -> vec4<f32> {",
        ),
        (
            "@fragment\nfn lit_masked_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {",
            "fn lit_masked_fragment(vertex: VertexOut, is_front: bool) -> vec4<f32> {",
        ),
        (
            "@fragment\nfn lit_coverage_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {",
            "fn lit_coverage_fragment(vertex: VertexOut, is_front: bool) -> vec4<f32> {",
        ),
        // A pixel depth offset's masked draws (#382): `motion.wgsl` writes their motion too.
        (
            "@fragment\nfn lit_masked_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {",
            "fn lit_masked_depth_offset_fragment(vertex: VertexOut, is_front: bool) -> DepthOffsetOut {",
        ),
        (
            "@fragment\nfn lit_coverage_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {",
            "fn lit_coverage_depth_offset_fragment(vertex: VertexOut, is_front: bool) -> DepthOffsetOut {",
        ),
        (
            "    @location(0) radiance: vec3<f32>,\n}",
            "    @location(0) radiance: vec3<f32>,\n    // This frame's and the frame before's world position (#356).\n    @location(1) world: vec3<f32>,\n    @location(2) previous_world: vec3<f32>,\n}",
        ),
        (
            "    var out: GrassOut;\n    out.clip = frame.clip_from_world * vec4(world, 1.0);",
            "    var out: GrassOut;\n    out.clip = frame.clip_from_world * vec4(world, 1.0);\n    out.world = world;\n    out.previous_world = grass_shape(root, h, w, facing, unpack2x16float(grass_previous_tilts[blade_index]), sp.shape.z, morph, frame.previous_eye.xyz, vertex, segments).world;",
        ),
        (
            "@fragment\nfn grass_fs(in: GrassOut) -> @location(0) vec4<f32> {",
            "fn grass_color(in: GrassOut) -> vec4<f32> {",
        ),
        // The dither patterns move every frame, so the history averages them (fades, #277).
        (
            "let noise = fract(52.9829189 * fract(dot(floor(position), vec2(0.06711056, 0.00583715))));",
            "let noise = taa_noise(position);",
        ),
        // Without multisampling, alpha-to-coverage cards cut out stochastically (#276).
        (
            "if (m.base_color.a * fade < material.alpha_cutoff || faded_out(in.instance, in.clip.xy)) {",
            "if (!taa_keeps(m.base_color.a, fade, in.clip.xy) || faded_out(in.instance, in.clip.xy)) {",
        ),
        (
            "if (cutout_alpha(in) * fade < material.alpha_cutoff || faded_out(in.instance, in.clip.xy)) {",
            "if (!taa_keeps(cutout_alpha(in), fade, in.clip.xy) || faded_out(in.instance, in.clip.xy)) {",
        ),
        // So do impostors' (#388).
        (
            "return alpha >= material.alpha_cutoff; // impostor-keeps",
            "return taa_keeps(alpha, 1.0, position);",
        ),
    ] {
        s = replace_once(&s, from, to);
    }
    // Material textures sample with Bevy's mip bias; the emissive's slot is a 2D array (#549).
    let mut s = s
        .replace(
            "textureSample(emissive_texture,",
            "taa_sample_layer(emissive_texture,",
        )
        .replace("textureSample(", "taa_sample(");
    s.push('\n');
    s.push_str(include_str!("../shaders/motion.wgsl"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The motion module parses and validates, single-sampled and not, with either light loop.
    #[test]
    fn motion_source_validates() {
        let lit = super::super::pipelines::lit_source(include_str!("../shaders/lit.wgsl"));
        for source in [
            motion_source(&lit),
            super::super::msaa::single_sample_source(&motion_source(&lit)),
        ] {
            let module = naga::front::wgsl::parse_str(&source).expect("parses");
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .expect("validates");
        }
    }
}

#[cfg(test)]
mod gpu_tests {
    use super::super::{Msaa, TemporalAntiAliasing, Viewport};
    use crate::{
        headless::Headless,
        material::StandardMaterial,
        mesh::{MeshData, Shape},
        scene::*,
        wind::{FoliageWind, Wind, WindAttributes, WindWeights},
        world::{Appearance, Instance, MaterialId, MeshId, ShadowCasting, World},
    };
    use glam::{Mat4, Quat, Vec2, Vec3, Vec4};

    pub(super) const SIZE: (u32, u32) = (64, 48);

    pub(super) fn scene(eye: Vec3, time: f32) -> Scene {
        Scene {
            camera: Camera {
                eye,
                target: eye - Vec3::Z * 5.0,
                fov_y: 50f32.to_radians(),
                near: 0.1,
                ev100: 0.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::default(),
            },
            clear_color: Vec3::ZERO,
            sun: None,
            moon: None,
            sky: None,
            ambient: Ambient {
                color: Vec3::ONE,
                brightness: 1.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time,
        }
    }

    pub(in crate::renderer) fn instance(
        mesh: MeshId,
        material: MaterialId,
        world_from_local: Mat4,
    ) -> Instance {
        Instance {
            mesh,
            material,
            world_from_local,
            skin: None,
            shadow: ShadowCasting::ALL,
            appearance: Appearance::default(),
            previous_world_from_local: None,
        }
    }

    /// A quad facing the camera (+z), `size` metres square, its bottom edge at `y`.
    pub(super) fn facing(at: Vec3) -> Mat4 {
        Mat4::from_rotation_translation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2), at)
    }

    /// The motion vector at the centre pixel of the last frame `viewport` drew.
    pub(super) fn centre_motion(gpu: &Headless, viewport: &Viewport) -> Vec2 {
        let t = viewport.targets.taa.as_ref().expect("TAA on");
        let texture = t.motion_view.texture();
        let (width, height) = (texture.width(), texture.height());
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        gpu.queue.submit([encoder.finish()]);
        let bytes = gpu.read(buffer.slice(..)).unwrap();
        let at = ((height / 2) * row + (width / 2) * 4) as usize;
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([bytes[at + i], bytes[at + i + 1]]));
        Vec2::new(half(0), half(2))
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = i32::from((h >> 10) & 0x1f);
        let mantissa = f32::from(h & 0x3ff);
        sign * match exp {
            0 => mantissa * 2f32.powi(-24),
            31 => f32::INFINITY,
            _ => (1.0 + mantissa / 1024.0) * 2f32.powi(exp - 15),
        }
    }

    /// Bevy's motion vector of a point moving from `before` to `now` (world) seen from `eye`
    /// then and `eye_now` now (looking down −z), in UV units.
    pub(super) fn expected(before: Vec3, now: Vec3, eye_before: Vec3, eye_now: Vec3) -> Vec2 {
        let ndc = |p: Vec3, eye: Vec3| {
            let clip = super::super::projection::perspective_infinite_reverse(
                50f32.to_radians(),
                SIZE.0 as f32 / SIZE.1 as f32,
                0.1,
            ) * super::super::look_at(eye, eye - Vec3::Z * 5.0)
                * p.extend(1.0);
            Vec2::new(clip.x, clip.y) / clip.w
        };
        (ndc(now, eye_now) - ndc(before, eye_before)) * Vec2::new(0.5, -0.5)
    }

    fn close(got: Vec2, want: Vec2, tolerance: f32) -> bool {
        (got - want).length() <= tolerance * want.length().max(1e-3)
    }

    /// Every kind of motion writes Bevy's motion vector: a listed instance from its
    /// `previous_world_from_local`, a retained one from where the viewport last drew it, a
    /// skinned one from its skin's previous palette, the camera's own motion, and the wind from
    /// the frame before's time.
    #[test]
    fn motion_vectors_follow_every_kind_of_motion() {
        let Ok(gpu) = Headless::new() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let renderer = gpu.renderer();
        let mut world = World::new(renderer);
        let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(2.0))));
        let mut skinned = MeshData::shape(Shape::Plane(Vec2::splat(2.0)));
        skinned.joints = vec![[1, 0, 0, 0]; skinned.positions.len()];
        skinned.weights = vec![Vec4::X; skinned.positions.len()];
        let skinned = world.add_mesh(&skinned);
        let material = world.add_material(&StandardMaterial::default());
        let viewport = || {
            let mut v = Viewport::new(renderer, SIZE.0, SIZE.1);
            v.set_msaa(renderer, Msaa::Off);
            v.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
            v
        };
        let eye = Vec3::new(0.0, 0.0, 5.0);
        let (a, b) = (Vec3::new(-0.05, 0.0, 0.0), Vec3::new(0.1, 0.03, 0.0));
        let want = expected(a, b, eye, eye);

        // Listed.
        let mut v = viewport();
        gpu.render(
            &mut v,
            &world,
            &scene(eye, 0.0),
            &[instance(quad, material, facing(a))],
        )
        .unwrap();
        let moving = Instance {
            previous_world_from_local: Some(facing(a)),
            ..instance(quad, material, facing(b))
        };
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[moving])
            .unwrap();
        let got = centre_motion(&gpu, &v);
        assert!(close(got, want, 0.05), "listed: {got} against {want}");
        // Listed without a previous matrix: only the camera moves it.
        gpu.render(
            &mut v,
            &world,
            &scene(eye, 0.0),
            &[instance(quad, material, facing(b))],
        )
        .unwrap();
        assert!(
            centre_motion(&gpu, &v).length() < 1e-4,
            "a still listed instance"
        );

        // Retained.
        let mut v = viewport();
        let id = world.add_instance(instance(quad, material, facing(a)));
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[]).unwrap();
        world.set_instance(id, instance(quad, material, facing(b)));
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[]).unwrap();
        let got = centre_motion(&gpu, &v);
        assert!(close(got, want, 0.05), "retained: {got} against {want}");
        // It stands still the frame after.
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[]).unwrap();
        assert!(
            centre_motion(&gpu, &v).length() < 1e-4,
            "a retained instance at rest"
        );
        world.remove_instance(id);

        // Skinned: the skin moves the quad from `a` to `b`.
        let mut v = viewport();
        let skin = world.add_skin(&[Mat4::IDENTITY, Mat4::from_translation(a)]);
        let posed = Instance {
            skin: Some(skin),
            ..instance(skinned, material, facing(Vec3::ZERO))
        };
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[posed])
            .unwrap();
        world.set_skin(
            skin,
            &[
                Mat4::IDENTITY,
                Mat4::from_translation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2) * b),
            ],
        );
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[posed])
            .unwrap();
        let got = centre_motion(&gpu, &v);
        let skinned_want = expected(
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * a,
            b,
            eye,
            eye,
        );
        assert!(
            close(got, skinned_want, 0.05),
            "skinned: {got} against {skinned_want}"
        );

        // The camera: a still quad seen from an eye that moved.
        let mut v = viewport();
        let eye_now = eye + Vec3::new(0.08, -0.04, 0.0);
        gpu.render(
            &mut v,
            &world,
            &scene(eye, 0.0),
            &[instance(quad, material, facing(Vec3::ZERO))],
        )
        .unwrap();
        gpu.render(
            &mut v,
            &world,
            &scene(eye_now, 0.0),
            &[instance(quad, material, facing(Vec3::ZERO))],
        )
        .unwrap();
        let got = centre_motion(&gpu, &v);
        let camera_want = expected(eye_now.with_z(0.0), eye_now.with_z(0.0), eye, eye_now);
        assert!(
            close(got, camera_want, 0.05),
            "camera: {got} against {camera_want}"
        );

        // The wind: a small card three metres up its plant (above the bend's height, where the
        // bend swings it nearly whole), between two times.
        let plant = FoliageWind {
            sway: 0.6,
            height: 1.0,
            branch: 0.0,
            flutter: 0.0,
            weights: WindWeights::Height,
        };
        let windy = world.add_material(&StandardMaterial {
            wind: Some(plant),
            ..StandardMaterial::default()
        });
        let mut card = MeshData::shape(Shape::Plane(Vec2::splat(1.0)));
        // Turned to face +z by `facing`, local −z is up.
        card.positions.iter_mut().for_each(|p| p.z -= 3.0);
        let card = world.add_mesh(&card);
        let wind = Wind::default();
        let mut v = viewport();
        v.set_wind(Some(wind));
        let (t0, t1) = (0.0, 0.4);
        let centre = |time: f32| {
            crate::wind::displace(
                &wind,
                &plant,
                time,
                Vec3::new(0.0, 3.0, 0.0),
                Vec3::ZERO,
                Vec3::Z,
                WindAttributes::default(),
            )
        };
        // Looking at where the wind bent it to.
        let up = Vec3::new(centre(t1).x, 3.0, 5.0);
        let stand = facing(Vec3::ZERO);
        gpu.render(
            &mut v,
            &world,
            &scene(up, t0),
            &[instance(card, windy, stand)],
        )
        .unwrap();
        gpu.render(
            &mut v,
            &world,
            &scene(up, t1),
            &[instance(card, windy, stand)],
        )
        .unwrap();
        let got = centre_motion(&gpu, &v);
        let wind_want = expected(centre(t0), centre(t1), up, up);
        assert!(wind_want.length() > 1e-3, "the wind moves the card");
        assert!(
            close(got, wind_want, 0.15),
            "wind: {got} against {wind_want}"
        );
        // At the same time again, it stands still.
        gpu.render(
            &mut v,
            &world,
            &scene(up, t1),
            &[instance(card, windy, stand)],
        )
        .unwrap();
        assert!(centre_motion(&gpu, &v).length() < 1e-4, "the wind at rest");
    }

    /// A pixel depth offset (#382) moves as the relief it writes: a resting quad with a constant
    /// depth a metre deep, seen as the camera moves sideways, writes the motion of the point a
    /// metre behind it, not of the quad's surface.
    #[test]
    fn depth_offset_moves_with_the_relief() {
        let Ok(gpu) = Headless::new() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let renderer = gpu.renderer();
        let mut world = World::new(renderer);
        // Two metres a UV repeat: a depth scale of 0.5 at depth 1 lies a metre deep.
        let mut plane = MeshData::shape(Shape::Plane(Vec2::splat(2.0)));
        plane.uvs = plane
            .positions
            .iter()
            .map(|p| Vec2::new(p.x, p.z) / 2.0)
            .collect();
        plane.generate_tangents().expect("tangents");
        let quad = world.add_mesh(&plane);
        let depth = world.add_texture(&crate::material::TextureData {
            width: 1,
            height: 1,
            format: wgpu::TextureFormat::Rgba8Unorm,
            levels: vec![vec![255; 4]],
            sampler: Default::default(),
        });
        let material = world.add_material(&StandardMaterial {
            depth_map: Some(depth),
            parallax_depth_scale: 0.5,
            parallax_depth_offset: true,
            ..StandardMaterial::default()
        });
        let mut v = Viewport::new(renderer, SIZE.0, SIZE.1);
        v.set_msaa(renderer, Msaa::Off);
        v.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
        let (before, now) = (Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.25, 0.1, 5.0));
        let at = [instance(quad, material, facing(Vec3::ZERO))];
        gpu.render(&mut v, &world, &scene(before, 0.0), &at)
            .unwrap();
        gpu.render(&mut v, &world, &scene(now, 0.0), &at).unwrap();
        let got = centre_motion(&gpu, &v);
        let relief = Vec3::new(now.x, now.y, -1.0);
        let surface = Vec3::new(now.x, now.y, 0.0);
        let want = expected(relief, relief, before, now);
        let flat = expected(surface, surface, before, now);
        assert!(
            close(got, want, 0.03) && !close(got, flat, 0.1),
            "{got} against the relief's {want}, the surface's {flat}"
        );
    }
}

/// Temporal identity (#398): motion only where the same instance or skin moved within one
/// world between two frames prepared and encoded in turn; read from the motion vectors.
#[cfg(test)]
mod identity_tests {
    use super::super::{Msaa, TemporalAntiAliasing, Viewport};
    use crate::{
        headless::Headless,
        material::StandardMaterial,
        mesh::{MeshData, Shape},
        world::{Instance, MaterialId, MeshId, World},
    };
    use glam::{Mat4, Vec2, Vec3, Vec4};

    use super::gpu_tests::{SIZE, centre_motion, expected, facing, instance, scene};

    struct Content {
        quad: MeshId,
        skinned: MeshId,
        material: MaterialId,
    }

    fn content(world: &mut World) -> Content {
        let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(2.0))));
        let mut skinned = MeshData::shape(Shape::Plane(Vec2::splat(2.0)));
        skinned.joints = vec![[1, 0, 0, 0]; skinned.positions.len()];
        skinned.weights = vec![Vec4::X; skinned.positions.len()];
        let skinned = world.add_mesh(&skinned);
        let material = world.add_material(&StandardMaterial::default());
        Content {
            quad,
            skinned,
            material,
        }
    }

    /// A skin moving its quad `x` metres sideways.
    fn pose(x: f32) -> [Mat4; 2] {
        [Mat4::IDENTITY, Mat4::from_translation(Vec3::X * x)]
    }

    const EYE: Vec3 = Vec3::new(0.0, 0.0, 5.0);
    const A: Vec3 = Vec3::new(-0.05, 0.0, 0.0);
    const B: Vec3 = Vec3::new(0.1, 0.03, 0.0);

    fn still(gpu: &Headless, v: &Viewport, what: &str) {
        let got = centre_motion(gpu, v);
        assert!(got.length() < 1e-4, "{what}: {got}, not still");
    }

    fn moved(gpu: &Headless, v: &Viewport, want: Vec2, what: &str) {
        let got = centre_motion(gpu, v);
        assert!(
            (got - want).length() <= 0.05 * want.length(),
            "{what}: {got} against {want}"
        );
    }

    fn setup() -> Option<(Headless, World, Content)> {
        let Ok(gpu) = Headless::new() else {
            eprintln!("skipped: no wgpu adapter");
            return None;
        };
        let mut world = World::new(gpu.renderer());
        let c = content(&mut world);
        Some((gpu, world, c))
    }

    fn viewport(gpu: &Headless) -> Viewport {
        let renderer = gpu.renderer();
        let mut v = Viewport::new(renderer, SIZE.0, SIZE.1);
        v.set_msaa(renderer, Msaa::Off);
        v.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::DEFAULT));
        v
    }

    /// A retained instance removed and another added in its slot before the next frame is born
    /// still; ordinary moves after it follow the instance, frame after frame.
    #[test]
    fn a_reused_instance_slot_is_born_still() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        let s = scene(EYE, 0.0);
        let mut v = viewport(&gpu);
        let old = world.add_instance(instance(c.quad, c.material, facing(A)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        world.remove_instance(old);
        let new = world.add_instance(instance(c.quad, c.material, facing(B)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "a new instance in a reused slot");
        world.set_instance(new, instance(c.quad, c.material, facing(A)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        moved(&gpu, &v, expected(B, A, EYE, EYE), "its first move");
        world.set_instance(new, instance(c.quad, c.material, facing(B)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        moved(&gpu, &v, expected(A, B, EYE, EYE), "its next move");
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "at rest");
    }

    /// A skin added in a removed skin's slot with as many joints does not take its pose.
    #[test]
    fn a_reused_skin_slot_is_born_still() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        let s = scene(EYE, 0.0);
        let mut v = viewport(&gpu);
        let old = world.add_skin(&pose(-0.1));
        let posed = |skin| Instance {
            skin: Some(skin),
            ..instance(c.skinned, c.material, facing(Vec3::ZERO))
        };
        gpu.render(&mut v, &world, &s, &[posed(old)]).unwrap();
        world.remove_skin(old);
        let new = world.add_skin(&pose(0.1));
        gpu.render(&mut v, &world, &s, &[posed(new)]).unwrap();
        still(&gpu, &v, "a new skin in a reused slot");
        world.set_skin(new, &pose(-0.1));
        gpu.render(&mut v, &world, &s, &[posed(new)]).unwrap();
        let want = expected(Vec3::X * 0.1, Vec3::X * -0.1, EYE, EYE);
        moved(&gpu, &v, want, "the same skin posed again");
    }

    /// Another world's instances and skins, in the same slots, share nothing with the first's,
    /// and the camera's move between them is a cut.
    #[test]
    fn another_world_starts_over() {
        let Some((gpu, mut first, c)) = setup() else {
            return;
        };
        let mut second = World::new(gpu.renderer());
        let d = content(&mut second);
        let mut v = viewport(&gpu);
        first.add_instance(instance(c.quad, c.material, facing(A)));
        let skin = first.add_skin(&pose(-0.1));
        let skinned = Instance {
            skin: Some(skin),
            ..instance(c.skinned, c.material, facing(Vec3::ZERO))
        };
        gpu.render(&mut v, &first, &scene(EYE, 0.0), &[skinned])
            .unwrap();
        // Colliding handles: slot 0 of each.
        second.add_instance(instance(d.quad, d.material, facing(B)));
        let skin = second.add_skin(&pose(0.1));
        let eye = EYE + Vec3::new(0.08, -0.04, 0.0);
        gpu.render(&mut v, &second, &scene(eye, 0.0), &[]).unwrap();
        still(&gpu, &v, "a retained instance of another world");
        let skinned = Instance {
            skin: Some(skin),
            ..instance(d.skinned, d.material, facing(Vec3::ZERO))
        };
        gpu.render(&mut v, &first, &scene(EYE, 0.0), &[]).unwrap();
        gpu.render(&mut v, &second, &scene(EYE, 0.0), &[skinned])
            .unwrap();
        still(&gpu, &v, "a skin of another world");
    }

    /// A camera cut draws no motion, and the history then follows the camera again.
    #[test]
    fn a_cut_draws_no_motion() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        world.add_instance(instance(c.quad, c.material, facing(Vec3::ZERO)));
        let mut v = viewport(&gpu);
        let eye = EYE + Vec3::new(0.08, -0.04, 0.0);
        gpu.render(&mut v, &world, &scene(EYE, 0.0), &[]).unwrap();
        v.reset_temporal_history();
        gpu.render(&mut v, &world, &scene(eye, 0.0), &[]).unwrap();
        still(&gpu, &v, "the frame after a cut");
        gpu.render(&mut v, &world, &scene(EYE, 0.0), &[]).unwrap();
        moved(
            &gpu,
            &v,
            expected(Vec3::ZERO, Vec3::ZERO, eye, EYE),
            "the frame after that",
        );
    }

    /// A frame prepared but not encoded is not the frame before the next one: the history
    /// starts over.
    #[test]
    fn a_frame_not_encoded_starts_over() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        world.add_instance(instance(c.quad, c.material, facing(Vec3::ZERO)));
        let mut v = viewport(&gpu);
        let eye = EYE + Vec3::new(0.08, -0.04, 0.0);
        gpu.render(&mut v, &world, &scene(EYE, 0.0), &[]).unwrap();
        gpu.renderer()
            .prepare(&mut v, &world, &scene(eye, 0.0), &[]);
        gpu.render(&mut v, &world, &scene(EYE, 0.0), &[]).unwrap();
        still(&gpu, &v, "after a frame not encoded");
    }

    /// The listed rows of the frame before that retained rows now take hold no history for
    /// the retained instances.
    #[test]
    fn retained_rows_over_listed_ones_start_still() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        let s = scene(EYE, 0.0);
        let mut v = viewport(&gpu);
        let listed = Instance {
            previous_world_from_local: Some(facing(A)),
            ..instance(c.quad, c.material, facing(B))
        };
        // The first frame starts the history: nothing moves in it.
        gpu.render(
            &mut v,
            &world,
            &s,
            &[instance(c.quad, c.material, facing(A))],
        )
        .unwrap();
        gpu.render(&mut v, &world, &s, &[listed]).unwrap();
        moved(&gpu, &v, expected(A, B, EYE, EYE), "the listed instance");
        world.add_instance(instance(c.quad, c.material, facing(B)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "a retained instance in a listed row");
    }

    /// Nor do rows the list left a frame earlier: a shorter list forgets its last rows, which
    /// retained instances added later must find empty.
    #[test]
    fn rows_a_shorter_list_left_start_still() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        let s = scene(EYE, 0.0);
        let mut v = viewport(&gpu);
        let listed = Instance {
            previous_world_from_local: Some(facing(A)),
            ..instance(c.quad, c.material, facing(B))
        };
        gpu.render(
            &mut v,
            &world,
            &s,
            &[instance(c.quad, c.material, facing(A))],
        )
        .unwrap();
        gpu.render(&mut v, &world, &s, &[listed]).unwrap();
        moved(&gpu, &v, expected(A, B, EYE, EYE), "the listed instance");
        // A frame without it, then a retained instance in the row it had.
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        world.add_instance(instance(c.quad, c.material, facing(B)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(
            &gpu,
            &v,
            "a retained instance in a row listed two frames ago",
        );
    }

    /// Moved rows upload in runs that bridge the rows between them: each row still gets its own
    /// matrix, the bridged ones none, and all are empty again the frame after.
    #[test]
    fn rows_moved_together_keep_their_own_motion() {
        let Some((gpu, mut world, c)) = setup() else {
            return;
        };
        let s = scene(EYE, 0.0);
        let mut v = viewport(&gpu);
        // Quads out of view in the slots around the one at the centre (slot 20).
        let aside = |k: u32| facing(Vec3::new(40.0 + k as f32, 0.0, 0.0));
        let mut add = |k: u32| world.add_instance(instance(c.quad, c.material, aside(k)));
        let mut others: Vec<_> = (0..20).map(&mut add).collect();
        let centre = world.add_instance(instance(c.quad, c.material, facing(A)));
        let mut add = |k: u32| world.add_instance(instance(c.quad, c.material, aside(k)));
        others.extend((20..40).map(&mut add));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "before any move");

        // The centre quad and two others move: one run over the rows between them.
        let shift = Mat4::from_translation(Vec3::Y * 3.0);
        for k in [12, 27] {
            let moved = instance(c.quad, c.material, shift * aside(k));
            world.set_instance(others[k as usize], moved);
        }
        world.set_instance(centre, instance(c.quad, c.material, facing(B)));
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        moved(&gpu, &v, expected(A, B, EYE, EYE), "the centre quad");
        // Others move on, the centre quad rests in the row their run bridges.
        for k in [12, 27] {
            world.set_instance(others[k as usize], instance(c.quad, c.material, aside(k)));
        }
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "at rest between rows that move");
        gpu.render(&mut v, &world, &s, &[]).unwrap();
        still(&gpu, &v, "at rest");
    }
}

#[cfg(test)]
mod upscale_tests {
    use super::super::{Msaa, TemporalAntiAliasing, Viewport};
    use super::gpu_tests::{instance, scene};
    use crate::{
        headless::Headless,
        material::{Sampler, StandardMaterial, TextureData},
        mesh::{MeshData, Shape},
        world::{Instance, World},
    };
    use glam::{Mat4, Quat, Vec3, Vec4};

    const SIZE: (u32, u32) = (128, 96);

    /// A fence of thin leaning bars before a ground of small checks: edges and texture finer than
    /// a render pixel at half scale.
    fn world(gpu: &Headless) -> (World, Vec<Instance>) {
        let mut world = World::new(gpu.renderer());
        let checks = TextureData {
            width: 2,
            height: 2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            levels: vec![
                [
                    [230, 220, 200, 255],
                    [30, 50, 80, 255],
                    [30, 50, 80, 255],
                    [230, 220, 200, 255],
                ]
                .concat(),
            ],
            sampler: Sampler {
                mag_filter: wgpu::FilterMode::Nearest,
                ..Sampler::default()
            },
        };
        let checks = world.add_texture(&checks);
        let wall = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(8.0, 8.0, 0.1))));
        let bar = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.05, 6.0, 0.05))));
        let checked = world.add_material(&StandardMaterial {
            base_color_texture: Some(checks),
            ..StandardMaterial::default()
        });
        let light = world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.9, 0.5, 0.1, 1.0),
            ..StandardMaterial::default()
        });
        let mut instances = vec![instance(
            wall,
            checked,
            Mat4::from_translation(Vec3::new(0.0, 0.0, -7.0)),
        )];
        instances.extend((-6..=6).map(|i| {
            let at = Vec3::new(i as f32 * 0.4, 0.0, -5.0);
            instance(
                bar,
                light,
                Mat4::from_rotation_translation(Quat::from_rotation_z(0.2), at),
            )
        }));
        (world, instances)
    }

    /// The frame after `eyes`, one a frame, at render `scale`.
    fn frame(
        gpu: &Headless,
        scale: f32,
        taa: Option<TemporalAntiAliasing>,
        eyes: impl Iterator<Item = Vec3>,
    ) -> Vec<u8> {
        let (world, instances) = world(gpu);
        let renderer = gpu.renderer();
        let mut view = Viewport::new(renderer, SIZE.0, SIZE.1);
        view.set_msaa(renderer, Msaa::Off);
        view.set_temporal_anti_aliasing(renderer, taa);
        view.set_render_scale(renderer, scale);
        let mut rgba = Vec::new();
        for eye in eyes {
            rgba = gpu
                .render(&mut view, &world, &scene(eye, 0.0), &instances)
                .expect("frame")
                .rgba;
        }
        rgba
    }

    /// The scene from `eye` with 8 × 8 samples a pixel.
    fn reference(gpu: &Headless, eye: Vec3) -> Vec<f32> {
        const N: u32 = 8;
        let (world, instances) = world(gpu);
        let renderer = gpu.renderer();
        let mut view = Viewport::new(renderer, SIZE.0 * N, SIZE.1 * N);
        view.set_msaa(renderer, Msaa::Off);
        let rgba = gpu
            .render(&mut view, &world, &scene(eye, 0.0), &instances)
            .expect("frame")
            .rgba;
        let mut out = vec![0.0; (SIZE.0 * SIZE.1 * 4) as usize];
        for (i, &v) in rgba.iter().enumerate() {
            let (p, c) = (i as u32 / 4, i % 4);
            let (x, y) = (p % (SIZE.0 * N) / N, p / (SIZE.0 * N) / N);
            out[((y * SIZE.0 + x) * 4) as usize + c] += f32::from(v) / (N * N) as f32;
        }
        out
    }

    /// Mean difference in 8-bit levels, off the border.
    fn error(frame: &[u8], reference: &[f32]) -> f32 {
        let mut sum = 0.0;
        let mut n = 0.0;
        for y in 4..SIZE.1 - 4 {
            for x in 4..SIZE.0 - 4 {
                for c in 0..3 {
                    let i = ((y * SIZE.0 + x) * 4 + c) as usize;
                    sum += (f32::from(frame[i]) - reference[i]).abs();
                    n += 1.0;
                }
            }
        }
        sum / n
    }

    /// Upscaling puts back the detail that stretching a half-size frame loses, standing still and
    /// while the camera moves, close to temporal anti-aliasing at full size.
    #[test]
    fn upscaling_restores_the_outputs_detail() {
        let gpu = Headless::new().expect("a wgpu adapter");
        let still = |_: u32| Vec3::ZERO;
        let pan = |i: u32| Vec3::X * (0.013 * i as f32);
        for (name, eye) in [("still", &still as &dyn Fn(u32) -> Vec3), ("pan", &pan)] {
            const FRAMES: u32 = 96;
            let truth = reference(&gpu, eye(FRAMES - 1));
            let run =
                |scale, taa| error(&frame(&gpu, scale, Some(taa), (0..FRAMES).map(eye)), &truth);
            let upscaling = TemporalAntiAliasing {
                upscale: true,
                ..TemporalAntiAliasing::DEFAULT
            };
            let full = run(1.0, TemporalAntiAliasing::DEFAULT);
            for (scale, share) in [(0.5, 0.92), (0.67, 0.85), (0.75, 0.85)] {
                let stretched = run(scale, TemporalAntiAliasing::DEFAULT);
                let upscaled = run(scale, upscaling);
                let errors = format!(
                    "{name} {scale}: stretched {stretched:.2}, upscaled {upscaled:.2}, full size {full:.2}"
                );
                println!("{errors}");
                assert!(upscaled < share * stretched, "{errors}");
                // At three quarters it is as good as the full-size frame.
                assert!(scale < 0.75 || upscaled < 1.05 * full, "{errors}");
            }
        }
    }

    /// The disocclusion test keeps the history of thin bars the jitter moves in and out of a pixel
    /// (#676), and still rejects what a moving block uncovers.
    #[test]
    fn disocclusion_rejects_what_was_hidden_not_thin_edges() {
        let gpu = Headless::new().expect("a wgpu adapter");
        let without = TemporalAntiAliasing {
            disocclusion: false,
            ..TemporalAntiAliasing::DEFAULT
        };
        let run = |eye: &dyn Fn(u32) -> Vec3, taa| {
            let truth = reference(&gpu, eye(95));
            error(&frame(&gpu, 1.0, Some(taa), (0..96).map(eye)), &truth)
        };
        for (name, eye) in [
            ("still", &(|_| Vec3::ZERO) as &dyn Fn(u32) -> Vec3),
            ("pan", &|i| Vec3::X * (0.013 * i as f32)),
        ] {
            let (with, without) = (run(eye, TemporalAntiAliasing::DEFAULT), run(eye, without));
            println!("{name}: with the test {with:.2}, without {without:.2}");
            assert!(
                with < 1.1 * without,
                "{name}: {with:.2} against {without:.2}"
            );
        }

        // A block passes before the bars and the wall at 6 pixels a frame.
        let (mut world, bars) = world(&gpu);
        let block = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(1.0, 1.0, 0.1))));
        let red = world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.9, 0.02, 0.02, 1.0),
            ..StandardMaterial::default()
        });
        let at = |i: i32| Mat4::from_translation(Vec3::new(0.15 * i as f32 - 1.0, 0.0, -3.0));
        let with_block = |i: i32| {
            let mut instances = bars.clone();
            instances.push(Instance {
                previous_world_from_local: Some(at(i - 1)),
                ..instance(block, red, at(i))
            });
            instances
        };
        let renderer = gpu.renderer();
        let draw = |taa, size: u32, frames: std::ops::Range<i32>| {
            let mut view = Viewport::new(renderer, SIZE.0 * size, SIZE.1 * size);
            view.set_msaa(renderer, Msaa::Off);
            view.set_temporal_anti_aliasing(renderer, taa);
            let mut rgba = Vec::new();
            for i in frames {
                rgba = gpu
                    .render(&mut view, &world, &scene(Vec3::ZERO, 0.0), &with_block(i))
                    .expect("frame")
                    .rgba;
            }
            rgba
        };
        // Red left where the block was the frame before and is no more, off its new edge.
        let [before, now, clear] = [10, 11, 1000].map(|i| draw(None, 1, i..i + 1));
        let covers = |frame: &[u8], p: usize| frame[p * 4..][..3] != clear[p * 4..][..3];
        let width = SIZE.0 as usize;
        let uncovered: Vec<usize> = (0..clear.len() / 4)
            .filter(|&p| {
                let near = (p..=p + 2).any(|q| q / width == p / width && covers(&now, q));
                covers(&before, p) && !near
            })
            .collect();
        assert!(uncovered.len() > 50, "{} pixels", uncovered.len());
        let ghost = |taa| {
            let shown = draw(Some(taa), 1, 0..12);
            let red = |rgba: &[u8], p: usize| f32::from(rgba[p * 4]) - f32::from(rgba[p * 4 + 1]);
            let left: f32 = uncovered
                .iter()
                .map(|&p| red(&shown, p) - red(&clear, p))
                .sum();
            left / uncovered.len() as f32
        };
        let (with, without) = (ghost(TemporalAntiAliasing::DEFAULT), ghost(without));
        println!("red left behind: with the test {with:.2}, without {without:.2}");
        assert!(with < 0.5 * without, "{with:.2} against {without:.2}");
    }

    /// At full size upscaling is temporal anti-aliasing as it is; with multisampling it resolves too.
    #[test]
    fn upscaling_changes_nothing_at_full_size() {
        let gpu = Headless::new().expect("a wgpu adapter");
        let upscaling = TemporalAntiAliasing {
            upscale: true,
            ..TemporalAntiAliasing::DEFAULT
        };
        let run = |taa| frame(&gpu, 1.0, Some(taa), (0..5).map(|_| Vec3::ZERO));
        assert!(run(upscaling) == run(TemporalAntiAliasing::DEFAULT));

        let (world, instances) = world(&gpu);
        let renderer = gpu.renderer();
        let mut view = Viewport::new(renderer, SIZE.0, SIZE.1);
        view.set_temporal_anti_aliasing(renderer, Some(TemporalAntiAliasing::UPSCALE));
        view.set_render_scale(renderer, 0.5);
        for _ in 0..16 {
            let scene = scene(Vec3::ZERO, 0.0);
            let rgba = gpu
                .render(&mut view, &world, &scene, &instances)
                .expect("frame")
                .rgba;
            assert!(error(&rgba, &reference(&gpu, Vec3::ZERO)) < 8.0);
        }
    }
}
