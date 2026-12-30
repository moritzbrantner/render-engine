//! Local reflections on water (#228, `Viewport::set_water_reflections`): clipped planar
//! reflections. Each frame (or every `update_interval` frames) the opaque and alpha-masked scene
//! is drawn mirrored in the plane of each of the nearest visible water surfaces (shared by
//! surfaces at the same height, at most `max_planes`), from the camera's own view through the
//! mirror, at `scale` of the render size, single-sampled, into one layer of an Rgba16Float array:
//! what is under the plane is culled and discarded, there is no sky (alpha 0, where the water
//! keeps its environment reflection), and no water, blended draws or particles (no recursion).
//! Because the camera's projection is kept, a water fragment finds its reflection at its own
//! screen position (bent by its ripples); `water.wgsl` swaps the environment's specular
//! reflection for it there.
//!
//! The mirrored view shades with the lit pass's own shader and lighting (shadow maps, the
//! environment, every light through the per-fragment loop, fog over the mirrored path, and with
//! a sky its aerial perspective in a pass of its own, #272), the sun's cascades chosen by the
//! real camera's view depth; it keeps no ambient occlusion and no water volume.

use super::{
    DEPTH_FORMAT, HDR_FORMAT, LazyModule, Renderer,
    gpu::FrameUniform,
    pipelines::{LitPipelines, lit_pipelines, lit_source},
    retained::RetainedInstances,
    viewport::Draw,
    water_occlusion::Occlusion,
};
use crate::{
    cull::{Frustum, Obb},
    material::{WaterReflections, WaterVolume},
    world::{Instance, World},
};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::ops::Range;

/// The most planes a viewport draws.
pub const MAX_PLANES: u32 = 4;

/// The lit pipelines of the mirrored views: `lit.wgsl` with its clip hook, single-sampled, the
/// reference light loop (their views have no clusters of their own).
pub(super) struct ReflectionPipelines {
    pub(super) lit: LitPipelines,
}

impl ReflectionPipelines {
    fn new(renderer: &Renderer) -> Self {
        let device = &renderer.device;
        let shader = LazyModule::new("water reflection", || {
            lit_source(include_str!("../shaders/lit.wgsl")).replace(
                "// water-reflection-clip",
                "if (in.world.y < frame.water_reflection.y) { discard; } //",
            )
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water reflection"),
            bind_group_layouts: &[
                Some(&renderer.frame_layout),
                Some(&renderer.lighting_layout),
                Some(&renderer.material_layout),
            ],
            immediate_size: 0,
        });
        Self {
            lit: lit_pipelines(
                device,
                renderer.pipeline_cache(),
                &layout,
                &shader,
                1,
                false,
            ),
        }
    }
}

impl Renderer {
    /// The water reflections' layout, created by the first viewport that turns them on; each
    /// pipeline compiles on first use (#245), their module with the first.
    pub(super) fn reflection_pipelines(&self) -> &ReflectionPipelines {
        self.reflection_pipelines
            .get_or_init(|| ReflectionPipelines::new(self))
    }
}

/// One plane the frame draws: its height, the mirrored view's frustum and its draws.
pub(super) struct ReflectionPlane {
    pub(super) height: f32,
    /// The mirrored view, cut to the part of the frame its water covers.
    pub(super) frustum: Frustum,
    /// That part in the layer's pixels: x, y, width, height.
    pub(super) scissor: [u32; 4],
    pub(super) draws: Range<usize>,
}

/// Water's reflectance at normal incidence (`water.wgsl`'s `WATER_F0`).
const WATER_F0: f32 = 0.02;

/// How far a water fragment's lookup into its layer may move from its own position, as a share
/// of the frame: its ripples' bend (`water.wgsl`'s `WATER_REFLECTION_BEND` for a full unit of
/// tilt) plus its blur taps (`CROP_TEXELS`), so cutting a pass never cuts what the water reads.
const CROP_MARGIN: f32 = 0.06;
const CROP_TEXELS: f32 = 48.0;

/// What a water surface covers of the camera's frame (#271): the bounds of its rectangle on its
/// plane clipped to the frustum, in normalised device coordinates, the share of the frame it
/// takes and water's largest Fresnel reflectance over it (where it is seen nearest grazing).
#[derive(Clone, Copy, Debug)]
struct Coverage {
    min: Vec2,
    max: Vec2,
    area: f32,
    fresnel: f32,
}

impl Coverage {
    /// The rectangle `lo..hi` (x and z) at `height`, seen from `eye` through `clip_from_world`;
    /// `None` when none of it is in the frame.
    fn of(lo: Vec3, hi: Vec3, height: f32, eye: Vec3, clip_from_world: Mat4) -> Option<Self> {
        // Sutherland–Hodgman in clip space, carrying the world points along: in front of the
        // eye, then the four sides. A quad clipped by five planes keeps at most nine corners.
        let mut points = [(Vec4::ZERO, Vec3::ZERO); 12];
        let mut count = 0;
        for (x, z) in [(lo.x, lo.z), (hi.x, lo.z), (hi.x, hi.z), (lo.x, hi.z)] {
            let p = Vec3::new(x, height, z);
            points[count] = (clip_from_world * p.extend(1.0), p);
            count += 1;
        }
        let planes = [
            (Vec4::W, 1e-4),
            (Vec4::new(1.0, 0.0, 0.0, 1.0), 0.0),
            (Vec4::new(-1.0, 0.0, 0.0, 1.0), 0.0),
            (Vec4::new(0.0, 1.0, 0.0, 1.0), 0.0),
            (Vec4::new(0.0, -1.0, 0.0, 1.0), 0.0),
        ];
        for (plane, offset) in planes {
            let mut out = [(Vec4::ZERO, Vec3::ZERO); 12];
            let mut kept = 0;
            for k in 0..count {
                let (a, b) = (points[k], points[(k + 1) % count]);
                let (da, db) = (plane.dot(a.0) - offset, plane.dot(b.0) - offset);
                if da >= 0.0 {
                    out[kept] = a;
                    kept += 1;
                }
                if (da >= 0.0) != (db >= 0.0) {
                    let t = da / (da - db);
                    out[kept] = (a.0.lerp(b.0, t), a.1.lerp(b.1, t));
                    kept += 1;
                }
            }
            (points, count) = (out, kept);
        }
        if count < 3 {
            return None;
        }
        let ndc = |k: usize| points[k].0.truncate().truncate() / points[k].0.w;
        let (mut min, mut max) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
        let mut twice_area = 0.0;
        let mut fresnel: f32 = 0.0;
        for (k, (_, world)) in points[..count].iter().enumerate() {
            let (a, b) = (ndc(k), ndc((k + 1) % count));
            min = min.min(a);
            max = max.max(a);
            twice_area += a.perp_dot(b);
            let cos = (eye.y - height) / world.distance(eye).max(1e-6);
            fresnel = fresnel.max(WATER_F0 + (1.0 - WATER_F0) * (1.0 - cos).powi(5));
        }
        Some(Self {
            min,
            max,
            // The frame is 2 × 2 in device coordinates.
            area: (0.5 * twice_area).abs() / 4.0,
            fresnel,
        })
    }

    /// Two surfaces on one plane.
    fn union(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
            area: (self.area + other.area).min(1.0),
            fresnel: self.fresnel.max(other.fresnel),
        }
    }

    /// The covered part with the water's reach around it, on a `width` × `height` layer: the
    /// clip-space transform that makes it the whole frustum, and its scissor rectangle; `None`
    /// when it has no pixel.
    fn crop(&self, width: u32, height: u32) -> Option<(Mat4, [u32; 4])> {
        let size = Vec2::new(width as f32, height as f32);
        let margin = Vec2::splat(2.0 * CROP_MARGIN) + 2.0 * CROP_TEXELS / size;
        let min = (self.min - margin).max(Vec2::NEG_ONE);
        let max = (self.max + margin).min(Vec2::ONE);
        // Device y points up, pixel rows down.
        let x0 = ((min.x * 0.5 + 0.5) * size.x).floor() as u32;
        let x1 = ((max.x * 0.5 + 0.5) * size.x).ceil() as u32;
        let y0 = ((0.5 - max.y * 0.5) * size.y).floor() as u32;
        let y1 = ((0.5 - min.y * 0.5) * size.y).ceil() as u32;
        let (x1, y1) = (x1.min(width), y1.min(height));
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let half = 0.5 * (max - min);
        let centre = 0.5 * (max + min);
        let crop = Mat4::from_cols(
            Vec4::new(1.0 / half.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / half.y, 0.0, 0.0),
            Vec4::Z,
            Vec4::new(-centre.x / half.x, -centre.y / half.y, 0.0, 1.0),
        );
        Some((crop, [x0, y0, x1 - x0, y1 - y0]))
    }
}

/// A viewport's water reflections: their settings, targets, per-plane frame uniforms and the
/// planes the frame draws and the water reads.
pub(super) struct Reflections {
    pub(super) settings: WaterReflections,
    pub(super) size: (u32, u32),
    /// Every layer, as the water samples them.
    pub(super) array_view: wgpu::TextureView,
    layer_views: Vec<wgpu::TextureView>,
    pub(super) depth_view: wgpu::TextureView,
    frame_buffers: Vec<wgpu::Buffer>,
    /// Group 0 of each plane's pass (its frame uniform and the frame's instances); `None` after
    /// the frame group was rebuilt.
    pub(super) frame_groups: Vec<Option<wgpu::BindGroup>>,
    /// The planes drawn this frame (none between updates).
    pub(super) planes: Vec<ReflectionPlane>,
    /// The heights of the planes in the layers, which the water reads.
    pub(super) read: Vec<f32>,
    frames: u64,
    /// The sky's aerial perspective over the layers, reading `depth_view` (#272); `None`
    /// until the first frame with a sky, and after the sky's targets were replaced.
    pub(super) haze_group: Option<wgpu::BindGroup>,
    /// The counts of each plane's water the camera sees, with `skip_hidden` (#301, #357).
    pub(super) occlusion: Option<Occlusion>,
    /// This frame's planes to count: their heights and their surfaces' bounds' share of the
    /// frame.
    counted: Vec<(f32, f32)>,
}

impl Reflections {
    /// Targets for `settings` (clamped) at `render` size.
    /// `settings` within what the reflections take: what [`Self::settings`] then reports.
    pub(super) fn clamped(settings: WaterReflections) -> WaterReflections {
        WaterReflections {
            scale: settings.scale.clamp(0.25, 1.0),
            max_planes: settings.max_planes.clamp(1, MAX_PLANES),
            update_interval: settings.update_interval.max(1),
            plane_tolerance: settings.plane_tolerance.max(0.0),
            min_reflectance: settings.min_reflectance.max(0.0),
            min_coverage: settings.min_coverage.max(0.0),
            lod_bias: settings.lod_bias,
            skip_hidden: settings.skip_hidden,
        }
    }

    pub(super) fn new(renderer: &Renderer, settings: WaterReflections, render: (u32, u32)) -> Self {
        let settings = Self::clamped(settings);
        let size = (
            ((render.0 as f32 * settings.scale).round() as u32).max(1),
            ((render.1 as f32 * settings.scale).round() as u32).max(1),
        );
        let device = &renderer.device;
        let extent = |layers| wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: layers,
        };
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water reflections"),
            size: extent(settings.max_planes),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water reflection depth"),
            size: extent(1),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let layer_views = (0..settings.max_planes)
            .map(|layer| {
                color.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let frame_buffers = (0..settings.max_planes)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water reflection frame"),
                    size: std::mem::size_of::<FrameUniform>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            settings,
            size,
            array_view: color.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            }),
            layer_views,
            depth_view: depth.create_view(&Default::default()),
            frame_buffers,
            frame_groups: vec![None; settings.max_planes as usize],
            planes: Vec::new(),
            read: Vec::new(),
            frames: 0,
            haze_group: None,
            occlusion: (settings.skip_hidden && Occlusion::supported(device))
                .then(|| Occlusion::new(device)),
            counted: Vec::new(),
        }
    }

    pub(super) fn settings(&self) -> WaterReflections {
        self.settings
    }

    /// Bytes held: every layer (8 per pixel) and the depth target (4).
    pub(super) fn memory(&self) -> u64 {
        let pixels = u64::from(self.size.0) * u64::from(self.size.1);
        pixels * (8 * u64::from(self.settings.max_planes) + 4)
    }

    /// Chooses this frame's planes from the water instances the camera (`clip_from_world`) sees
    /// from `eye`, listed this frame or retained in the world (none between updates, when the
    /// water reads the last ones): the plane through the middle of each one's bounds, nearest
    /// first, one per `plane_tolerance`, none the camera is under (or inside `volume` below),
    /// reflecting less than `min_reflectance` or covering less than `min_coverage`, none whose
    /// water the camera did not see in a recent frame (with `skip_hidden`, #301), at most
    /// `max_planes`. Each pass is cut to the part of the frame its water covers (#271).
    pub(super) fn choose_planes(
        &mut self,
        world: &World,
        retained: &RetainedInstances,
        instances: &[Instance],
        eye: Vec3,
        volume: Option<&WaterVolume>,
        clip_from_world: Mat4,
    ) {
        self.planes.clear();
        self.counted.clear();
        // Under the surface of the viewport's water volume, its surfaces show from below.
        let inside = volume.filter(|v| eye.cmpge(v.min).all() && eye.cmple(v.max).all());
        let over_volume = |lo: Vec3, hi: Vec3| {
            inside.is_some_and(|v| {
                hi.y >= v.min.y
                    && lo.x <= v.max.x
                    && hi.x >= v.min.x
                    && lo.z <= v.max.z
                    && hi.z >= v.min.z
            })
        };
        let update = self
            .frames
            .is_multiple_of(u64::from(self.settings.update_interval));
        self.frames += 1;
        if !update {
            return;
        }
        let listed = instances
            .iter()
            .filter(|i| world.material(i.material).mirrors)
            .map(|i| Obb::new(world.mesh(i.mesh).aabb, i.world_from_local));
        let kept = retained
            .water
            .iter()
            .filter(|&&s| world.material(retained.key(s).material).mirrors)
            .map(|&s| retained.obbs[s as usize]);
        let camera = Frustum::camera(clip_from_world);
        let mut candidates: Vec<(f32, f32, Coverage)> = listed
            .chain(kept)
            .filter_map(|obb| {
                if !camera.intersects(&obb) {
                    return None;
                }
                let (lo, hi) = obb.bounds();
                let height = 0.5 * (lo.y + hi.y);
                if eye.y <= height || over_volume(lo, hi) {
                    return None;
                }
                let coverage = Coverage::of(lo, hi, height, eye, clip_from_world)?;
                Some((eye.clamp(lo, hi).distance(eye), height, coverage))
            })
            .collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Planes nearest first, each with what its surfaces cover together.
        let tolerance = self.settings.plane_tolerance;
        let mut groups: Vec<(f32, Coverage)> = Vec::new();
        for (_, height, coverage) in candidates {
            match groups
                .iter_mut()
                .find(|(h, _)| (h - height).abs() <= tolerance)
            {
                Some((_, c)) => *c = c.union(&coverage),
                None => groups.push((height, coverage)),
            }
        }
        // With `update_interval` > 1 the water reads a layer drawn for an earlier camera, so it
        // keeps the whole frame.
        let crop = self.settings.update_interval == 1;
        let (width, height) = self.size;
        let worth: Vec<_> = groups
            .into_iter()
            .filter(|(_, c)| {
                c.fresnel >= self.settings.min_reflectance && c.area >= self.settings.min_coverage
            })
            .collect();
        // Planes whose water the camera did not see in a recent frame, or saw cover less than
        // `min_coverage` of it, draw no pass (#301, #357); every plane worth drawing is counted
        // again this frame.
        let min_coverage = self.settings.min_coverage;
        let drawn: Vec<(f32, Coverage)> = worth
            .iter()
            .filter(|(h, c)| {
                self.occlusion
                    .as_mut()
                    .is_none_or(|o| o.draws(*h, tolerance, c.area, min_coverage))
            })
            .take(self.settings.max_planes as usize)
            .copied()
            .collect();
        if self.occlusion.is_some() {
            self.counted = worth.iter().map(|(h, c)| (*h, c.area)).collect();
        }
        self.planes = drawn
            .into_iter()
            .filter_map(|(h, c)| {
                let (crop_from_clip, scissor) = if crop {
                    c.crop(width, height)?
                } else {
                    (Mat4::IDENTITY, [0, 0, width, height])
                };
                Some(ReflectionPlane {
                    height: h,
                    frustum: Frustum::reflection(crop_from_clip * clip_from_world * mirror(h), h),
                    scissor,
                    draws: 0..0,
                })
            })
            .collect();
        self.read = self.planes.iter().map(|p| p.height).collect();
    }

    /// Before choosing this frame's planes: takes in the water counts read back since (#301).
    pub(super) fn read_counts(&mut self, device: &wgpu::Device) {
        if let Some(o) = &mut self.occlusion {
            o.read(device);
        }
    }

    /// After choosing them: the planes the main pass counts the water of this frame, over a
    /// frame of `samples` samples.
    pub(super) fn write_counts(&mut self, queue: &wgpu::Queue, samples: u64) {
        let tolerance = self.settings.plane_tolerance;
        if let Some(o) = &mut self.occlusion {
            o.write(queue, &self.counted, tolerance, samples);
        }
    }

    /// The mirrored views' frame uniforms, from the camera's `frame`: the projection through the
    /// mirror, the mirrored eye, the clip height; no ambient occlusion, water volume or
    /// reflections of their own. The real camera's view stays for the sun's cascades.
    pub(super) fn write_frames(&self, queue: &wgpu::Queue, frame: &FrameUniform) -> u64 {
        for (plane, buffer) in self.planes.iter().zip(&self.frame_buffers) {
            let m = mirror(plane.height);
            let mut f = *frame;
            f.clip_from_world = frame.clip_from_world * m;
            f.eye = m.transform_point3(frame.eye.truncate()).extend(1.0);
            f.camera_forward = m
                .transform_vector3(frame.camera_forward.truncate())
                .extend(0.0);
            f.light_counts.z = 0;
            f.water_min = Vec4::ZERO;
            f.water_absorption = Vec4::ZERO;
            f.water_reflection = Vec4::new(1.0, plane.height, 0.0, 0.0);
            f.water_reflection_heights = Vec4::ZERO;
            queue.write_buffer(buffer, 0, bytemuck::bytes_of(&f));
        }
        self.planes.len() as u64 * std::mem::size_of::<FrameUniform>() as u64
    }

    /// The camera frame's fields for the water: how many planes it reads, their tolerance and
    /// their heights.
    pub(super) fn water_fields(&self) -> (Vec4, Vec4) {
        let mut heights = [0.0; 4];
        for (h, read) in heights.iter_mut().zip(&self.read) {
            *h = *read;
        }
        (
            Vec4::new(
                0.0,
                0.0,
                self.read.len() as f32,
                self.settings.plane_tolerance,
            ),
            Vec4::from_array(heights),
        )
    }

    /// Plane `k`'s frame group, built on `layout` from its uniform and the frame's other
    /// entries (`rest`: the instances, visible indices and joints).
    pub(super) fn ensure_frame_group(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        k: usize,
        rest: &[wgpu::BindGroupEntry<'_>],
    ) {
        if self.frame_groups[k].is_some() {
            return;
        }
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: self.frame_buffers[k].as_entire_binding(),
        }];
        entries.extend_from_slice(rest);
        self.frame_groups[k] = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water reflection frame"),
            layout,
            entries: &entries,
        }));
    }

    /// Plane `k`'s pass: its layer cleared to transparent black (no reflection) and the depth,
    /// drawing only within the part of the frame its water covers.
    pub(super) fn begin_pass<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        k: usize,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'e>>,
    ) -> wgpu::RenderPass<'e> {
        let [x, y, width, height] = self.planes[k].scissor;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water reflection"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.layer_views[k],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_scissor_rect(x, y, width, height);
        pass
    }

    /// Plane `k`'s haze pass (#272): its layer kept, the sky's aerial perspective blended over
    /// what the reflection pass drew (its depth read as a texture).
    pub(super) fn begin_haze_pass<'e>(
        &'e self,
        encoder: &'e mut wgpu::CommandEncoder,
        k: usize,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'e>>,
    ) -> wgpu::RenderPass<'e> {
        let [x, y, width, height] = self.planes[k].scissor;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("water reflection haze"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.layer_views[k],
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        // Only where the reflection pass drew (#271).
        pass.set_scissor_rect(x, y, width, height);
        pass
    }
}

/// A mirrored view's draws, `draws[start..]`, `levels` coarser than the camera's (#294,
/// `WaterReflections::lod_bias`): each draw's mesh follows the links
/// `World::set_coarser_level` declares, and the draws of a level that drops the part go.
/// Draws of a selected cut or culled on the GPU keep their mesh. Returns the views' new end.
pub(super) fn coarser_draws(
    draws: &mut Vec<Draw>,
    start: usize,
    levels: u32,
    world: &World,
) -> usize {
    if levels == 0 {
        return draws.len();
    }
    let mut kept = start;
    for i in start..draws.len() {
        let d = &mut draws[i];
        if d.gpu.is_none() && d.indices.is_none() && d.cut.is_none() {
            match world.coarser_level(d.mesh, levels) {
                Some(mesh) => {
                    d.mesh = mesh;
                    // Its own streams: a coarser level may have no second UV set (#337).
                    d.vertex = world.mesh(mesh).vertex_kind();
                }
                None => continue,
            }
        }
        // Kept draws stay in their order; dropped ones end up past `kept`.
        draws.swap(kept, i);
        kept += 1;
    }
    draws.truncate(kept);
    kept
}

/// The mirror in the horizontal plane at `height`: y → 2·height − y.
pub(super) fn mirror(height: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(0.0, 2.0 * height, 0.0))
        * Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0))
}
