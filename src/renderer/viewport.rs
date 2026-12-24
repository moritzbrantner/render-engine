//! Per-size targets and per-frame GPU state, reused and grown from frame to frame.

use super::{
    DEPTH_FORMAT, HDR_FORMAT, MainTargets, Msaa, Renderer,
    bloom::BloomChain,
    clustered::{ClusterConfig, ClusteredLightingUnsupported, ClusteredLights, LightAssignment},
    gpu::{FrameUniform, InstanceData},
    gpu_culling::GpuCulling,
    gpu_cut::{GpuCut, GpuCutUnsupported},
    retained::RetainedInstances,
    textures::UploadedEnvironment,
};
use crate::{
    cull::Frustum,
    mesh_pool::VertexKind,
    particle_pass::ParticleFrame,
    scene::Tonemapping,
    sky::SkyTargets,
    virtual_geometry::CutSelection,
    world::{MaterialId, MeshId, TextureId, World},
};
use glam::Vec3;
use std::ops::Range;

/// One instanced HUD rectangle. The vertex shader selects a corner of the clip and UV bounds.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub(super) struct OverlayInstance {
    pub(super) clip: [f32; 4],
    pub(super) color: [f32; 4],
    /// Half width, half height and clamped corner radius, in pixels.
    pub(super) shape: [f32; 3],
    pub(super) uv: [f32; 4],
}

/// A run of overlay rectangles drawn with one image (white for none), in list order.
#[derive(Clone, Debug)]
pub(super) struct OverlayBatch {
    pub(super) texture: Option<TextureId>,
    pub(super) instances: Range<u32>,
}

/// Stride of the per-view shadow uniforms (dynamic-offset alignment).
pub(super) const SHADOW_VIEW_STRIDE: u64 = 256;

/// The main-pass phase of a draw, in drawing order (Bevy's `Opaque3d`, `AlphaMask3d`,
/// `Transparent3d`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Phase {
    Opaque = 0,
    Mask = 1,
    /// Water surfaces (`World::add_water_material`, #200): after the opaque scene and the sky,
    /// which they read, before the blended draws.
    Water = 2,
    Blend = 3,
    /// Past the last phase (an exclusive range bound).
    End = 4,
}

impl Phase {
    /// Whether its draws are sorted back to front each frame (blended and water draws) rather
    /// than grouped by pipeline, material and mesh.
    pub(super) fn sorted(self) -> bool {
        matches!(self, Phase::Water | Phase::Blend)
    }
}

/// What a frame with visible water keeps: the resolved opaque scene and sky (the colour behind
/// the surface) and the lighting group that also binds it and the scene depth.
pub(super) struct WaterTargets {
    pub(super) scene_color: wgpu::TextureView,
    /// Its texture, which a single-sampled main pass copies the frame into (#356).
    pub(super) scene_color_texture: wgpu::Texture,
    /// `None` after the lighting or the targets changed.
    pub(super) lighting_group: Option<wgpu::BindGroup>,
}

/// What a frame whose camera looks from inside the water volume keeps (#230): the lighting
/// group of its `underwater` part (the water part's layout, with a placeholder colour).
pub(super) struct UnderwaterPart {
    /// `None` after the lighting or the targets changed.
    pub(super) lighting_group: Option<wgpu::BindGroup>,
}

/// The engine's own render targets for one output size plus the per-frame GPU state (frame
/// uniforms, instances, lights, shadow maps), reused and grown as needed from frame to frame.
pub struct Viewport {
    pub(super) width: u32,
    pub(super) height: u32,
    /// The scene's share of the output size per axis (`set_render_scale`, #203), and the size the
    /// scene's targets have: `width` × `height` at 1.
    pub(super) render_scale: f32,
    pub(super) render_width: u32,
    pub(super) render_height: u32,
    /// Which water effects (#229) the frame draws (`set_water_effects`).
    pub(super) water_effects: crate::material::WaterEffects,
    /// The colour grading and deband dither (#275, `set_color_grading`, `set_deband_dither`),
    /// their uniform, and whether it needs writing at the next `prepare`.
    pub(super) color_grading: crate::grading::ColorGrading,
    pub(super) deband_dither: bool,
    pub(super) grading_buffer: wgpu::Buffer,
    pub(super) grading_stale: bool,
    /// The wind (#273, `set_wind`).
    pub(super) wind: Option<crate::wind::Wind>,
    /// How the world's grass is drawn (#298, `set_grass`), and its per-frame state while it is.
    pub(super) grass_view: Option<crate::grass::GrassView>,
    pub(super) grass: Option<super::grass::GrassFrame>,
    /// The height fog and mist volumes (#279, `set_height_fog`).
    pub(super) height_fog: Option<crate::height_fog::HeightFog>,
    /// The cloud shadows (#374, `set_cloud_shadows`).
    pub(super) cloud_shadows: Option<crate::cloud_shadows::CloudShadows>,
    /// The light shafts (#279, `set_light_shafts`), and their target while they draw.
    pub(super) light_shafts: crate::height_fog::LightShafts,
    pub(super) shafts: Option<super::shafts::ShaftsPart>,
    /// How fogged surfaces integrate the mist volumes (#301, `set_mist_evaluation`), and the
    /// grid while the frame fills one.
    pub(super) mist_evaluation: crate::height_fog::MistEvaluation,
    pub(super) mist_grid: Option<super::mist_grid::MistGrid>,
    /// The main pass's multisampling (`set_msaa`, #356).
    pub(super) msaa: Msaa,
    /// Temporal anti-aliasing while it is on (`set_temporal_anti_aliasing`, #356).
    pub(super) taa: Option<super::taa::TemporalState>,
    pub(super) targets: Targets,
    /// The tone-mapping bind group for the operator it was built for.
    pub(super) tonemap: Option<(Tonemapping, wgpu::BindGroup)>,
    pub(super) frame_buffer: wgpu::Buffer,
    pub(super) instance_buffer: Growable,
    /// The joint palettes of this frame's skins, one run per skin.
    pub(super) joint_buffer: Growable,
    /// Every view's culled instance indices, one run per draw.
    pub(super) visible_buffer: Growable,
    pub(super) light_buffer: Growable,
    /// The world's irradiance volume texels in `lighting_group` (#669).
    pub(super) irradiance_buffer: wgpu::Buffer,
    pub(super) shadow_view_buffer: Growable,
    pub(super) frame_group: Option<wgpu::BindGroup>,
    /// Bumped whenever `frame_group` is built again, so groups made like it (the grass scatter's
    /// draws, #368) follow.
    pub(super) frame_serial: u64,
    pub(super) shadow_view_group: Option<wgpu::BindGroup>,
    pub(super) lighting_group: Option<wgpu::BindGroup>,
    /// Sun cascades, then spot maps (Bevy keeps both in one array).
    pub(super) directional_shadows: ShadowArray,
    pub(super) point_shadows: ShadowArray,
    pub(super) environment: Option<UploadedEnvironment>,
    /// The sky's LUTs and environment cubes while the scene has a sky.
    pub(super) sky: Option<SkyTargets>,
    /// Every shadow pass in order: sun cascades, spot maps, point-light cube faces.
    pub(super) shadow_passes: Vec<ShadowPass>,
    /// Every view's draws: the main pass's (`main_draws`), then each shadow pass's.
    pub(super) draws: Vec<Draw>,
    pub(super) main_draws: Range<usize>,
    /// Scratch for the frame's instances in draw order, kept between frames with its allocation.
    pub(super) draw_keys: Vec<DrawKey>,
    /// Scratch for the keys sorted each frame (listed and retained blended instances), likewise.
    pub(super) frame_keys: Vec<DrawKey>,
    pub(super) grouped: super::prepare::Grouped,
    pub(super) cull_scratch: super::prepare::CullScratch,
    /// Scratch for the listed instances' rows of the instance buffer, likewise.
    pub(super) instance_data: Vec<InstanceData>,
    /// The world's retained instances as this viewport last derived and uploaded them.
    pub(super) retained: RetainedInstances,
    /// Which sun cascades keep their maps between frames.
    pub(super) staggered: super::stagger::StaggeredCascades,
    /// Whether the last prepared frame was encoded, writing its shadow maps and main-pass depth.
    pub(super) frame_encoded: std::sync::atomic::AtomicBool,
    /// Whether cluster meshes draw at a cut (#165).
    pub(super) virtual_geometry: crate::virtual_geometry::VirtualGeometry,
    /// Rows in the instance buffer this frame: the retained slots, then the listed instances.
    pub(super) instance_rows: u32,
    pub(super) clear_color: wgpu::Color,
    pub(super) tonemapping: Tonemapping,
    pub(super) particles: ParticleFrame,
    /// The scene's overlay rectangles, one instance per quad.
    pub(super) overlay_buffer: Growable,
    /// The overlay's draws, one per run of quads with the same image.
    pub(super) overlay_batches: Vec<OverlayBatch>,
    /// Instances resident in the overlay buffer. Shorter lists leave the unused
    /// suffix intact on both sides. Only the current batches select what is drawn.
    pub(super) overlay_data: Vec<OverlayInstance>,
    /// What the last `prepare` did (see [`PrepareWork`]).
    pub(super) work: PrepareWork,
    /// The opt-in GPU compaction path's state; `None` is the reference CPU path.
    pub(super) gpu_culling: Option<GpuCulling>,
    /// The opt-in GPU selection of the cut (`CutSelection::Gpu`); `None` selects it on the CPU.
    pub(super) gpu_cut: Option<GpuCut>,
    /// The clustered light assignment's state (the default); `None` is the per-fragment loop.
    pub(super) clustered: Option<ClusteredLights>,
    /// A pipeline-statistics query set the main pass writes (`FRAGMENT_SHADER_INVOCATIONS`,
    /// one query per lit pass part: the opaque part, then the transparent one with a sky; and
    /// the masked depth prepass that starts the opaque part, #327). For profiling only.
    pub(super) fragment_statistics: Option<wgpu::QuerySet>,
    /// While the frame draws water: the scene colour behind it and its lighting group.
    pub(super) water: Option<WaterTargets>,
    /// The HDR bloom's settings and mip chain while it is on (`set_bloom`, #233).
    pub(super) bloom: Option<BloomChain>,
    /// The screen-space ambient occlusion's settings and targets while it is on
    /// (`set_ambient_occlusion`, #232).
    pub(super) ssao: Option<super::ssao::SsaoTargets>,
    /// The body of water the consumer says the camera is in or next to (`set_water_volume`,
    /// #230).
    pub(super) water_volume: Option<crate::material::WaterVolume>,
    /// While the camera's near plane reaches into the water volume: the underwater part's
    /// lighting group (`None` after the lighting or the targets changed).
    pub(super) underwater: Option<UnderwaterPart>,
    /// The water reflections' settings, targets and planes while they are on
    /// (`set_water_reflections`, #228).
    pub(super) reflections: Option<super::reflection::Reflections>,
}

/// Where a viewport's frustum culling runs. The reference path is [`Culling::Cpu`]; see
/// `docs/gpu-driven-experiment.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Culling {
    /// Per view on the CPU, in `prepare`: the reference path and the fallback.
    #[default]
    Cpu,
    /// Opaque and alpha-masked unskinned instances are tested and compacted per view by a
    /// compute pass and drawn with one indexed indirect draw per run. Blended and skinned
    /// instances stay on the CPU path in the same frame. Experimental.
    GpuIndirect,
}

/// [`Viewport::set_culling`]: the device lacks what [`Culling::GpuIndirect`] needs, and the
/// viewport stays on [`Culling::Cpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuCullingUnsupported;

impl std::fmt::Display for GpuCullingUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GPU culling needs INDIRECT_FIRST_INSTANCE and 5 storage buffers per shader stage"
        )
    }
}

impl std::error::Error for GpuCullingUnsupported {}

/// What a viewport's per-frame state retains, from [`Viewport::memory`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewportMemory {
    /// Per-frame GPU buffers both paths have: frame, instances, joints, visible indices, lights,
    /// shadow views and overlay quads (at their high-water size).
    pub gpu_buffer_bytes: u64,
    /// GPU buffers only [`Culling::GpuIndirect`] adds: group and view tables, indirect arguments.
    pub gpu_culling_bytes: u64,
    /// GPU buffers only [`CutSelection::Gpu`](crate::virtual_geometry::CutSelection::Gpu) adds:
    /// instance and view rows, the selected groups, indirect arguments and their counts. The
    /// indirect arguments reserve a draw per cluster of each instance's largest cut and view.
    pub gpu_cut_bytes: u64,
    /// GPU buffers only [`LightAssignment::Clustered`] adds: its uniform, cluster table and
    /// index list.
    pub clustered_lighting_bytes: u64,
    /// CPU scratch vectors kept between frames (draw keys, instance data, culling, draws, shadow passes,
    /// overlay vertices, the retained instances' copy and the cluster assignment's).
    pub cpu_scratch_bytes: u64,
    /// The resolved scene colour the water part reads (Rgba16Float, the viewport's size),
    /// held while water is drawn ([`WaterMaterial`](crate::material::WaterMaterial)).
    pub water_texture_bytes: u64,
    /// The HDR bloom's mip chain (Rgba16Float, every level), held while bloom is on
    /// ([`Viewport::set_bloom`]).
    pub bloom_texture_bytes: u64,
    /// The screen-space ambient occlusion's textures at the render size, held while it is on
    /// ([`Viewport::set_ambient_occlusion`]): the prepass's depth and normals, the five-level
    /// depth chain, the noisy and denoised occlusion and the depth differences.
    pub ambient_occlusion_texture_bytes: u64,
    /// The water reflections' layers (Rgba16Float, one per plane) and depth at their size, held
    /// while they are on ([`Viewport::set_water_reflections`]).
    pub water_reflection_texture_bytes: u64,
    /// The grass's per-frame buffers (#298), held while the world has grass: the placed blades
    /// (32 bytes each, [`GrassView::max_blades`](crate::grass::GrassView::max_blades) near and
    /// far), the jobs, the indirect draws and the uniforms.
    pub grass_bytes: u64,
    /// The mist grid (#301): 2 bytes per slice, 64 slices per tile, 72 tiles down and as many
    /// across as keeps them square (1.1 MiB at 16:9), held while the height fog has mist
    /// volumes ([`Viewport::set_mist_evaluation`]).
    pub mist_grid_bytes: u64,
    /// Temporal anti-aliasing's (#356), held while it is on
    /// ([`Viewport::set_temporal_anti_aliasing`]): at the render size the frame it resolves
    /// (Rgba16Float), the motion vectors (Rg16Float per sample), two colour histories
    /// (Rgba16Float), two depth histories (R32Float), the opaque scene the reactive mask and the
    /// water read (Rgba16Float) and with sharpening its input (Rgba16Float); and the frame
    /// before's instance rows (64 bytes each).
    pub temporal_anti_aliasing_bytes: u64,
}

/// The CPU-side work the last [`Renderer::prepare`] did for a viewport, counted where it is
/// done. Deterministic for the same inputs, so tests hold `prepare` to the work contracts in
/// `docs/consumer-integration.md` ("Work contracts").
///
/// With `N` instances (retained plus listed), `V` views (the camera plus every shadow view)
/// and `L` shadowed point or spot lights, `prepare` tests `N · V` boxes plus `N · L` light
/// spheres every frame. Changed retained rows and every listed instance (`instance_writes`)
/// upload in runs (`instance_uploads`), which can span small gaps between edits. What the
/// views keep only drives the visible-index upload and the draws.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrepareWork {
    /// Instances drawn: the world's retained instances plus the listed ones (`N`).
    pub instances: u32,
    /// Retained slots checked for edits or content invalidation during synchronization.
    pub retained_slots_examined: u32,
    /// Changed instance rows included in the upload: every listed one, plus the retained ones
    /// added, changed or removed since this viewport's last `prepare` (all of them after the
    /// buffer grows or the viewport is given another world) and skinned ones, posed each frame.
    pub instance_writes: u32,
    /// Destination runs written to the instance buffer (direct or staged). Nearby retained and listed rows share a write.
    pub instance_uploads: u32,
    /// Views culled: the camera plus every sun cascade, spot map and point-light cube face.
    pub views: u32,
    /// Instance bounds tested on the CPU, one by one: per view, the listed, skinned, blended
    /// and large instances and the retained ones in grid cells the view straddles, plus one
    /// sphere test per such instance and shadowed point or spot light. A cell a view takes or
    /// drops whole costs [`Self::cell_tests`] instead. With [`Culling::GpuIndirect`], only the
    /// blended and skinned instances that stay on the CPU.
    pub bounds_tests: u64,
    /// Grid cells over the static retained instances tested against a view or a light's range:
    /// the cells times the views, plus the cells once per shadowed point or spot light.
    pub cell_tests: u64,
    /// Retained instances placed in a grid cell, a draw or a list (#183): those added or moved
    /// to another cell or draw since the last `prepare`, plus memberships rebuilt to tighten
    /// the grid after removals and moves. Loose draw keys keep their order during a rebuild.
    pub regrouped: u32,
    /// With [`VirtualGeometry::Cut`](crate::virtual_geometry::VirtualGeometry::Cut) (#165): the
    /// clusters the cut selected, summed over the cluster mesh instances, their triangles, and
    /// those instances' source triangles. Each view then culls those instances with their boxes
    /// and draws the selected clusters; zero without virtual geometry.
    pub virtual_clusters: u32,
    pub virtual_triangles: u64,
    pub virtual_source_triangles: u64,
    /// Groups of clusters the cut tested: those above it and on it, walking from the roots.
    pub virtual_groups_tested: u32,
    /// Cluster draws merged into the one before them over the views: a cut's clusters of one
    /// instance whose indices follow on, drawn as one range.
    pub virtual_draws_merged: u32,
    /// With [`CutSelection::Gpu`](crate::virtual_geometry::CutSelection::Gpu): the tests the
    /// compute pass runs in place of the walks, a group per instance plus a cluster per
    /// instance and view. The cut it selects is then known only after the GPU ran
    /// ([`Renderer::read_gpu_cut`]): [`Self::virtual_clusters`], [`Self::virtual_triangles`]
    /// and [`Self::virtual_groups_tested`] count the instances selected on the CPU alone.
    pub virtual_gpu_tests: u64,
    /// Instance and view pairs the [`Culling::GpuIndirect`] compute pass tests (the GPU's
    /// share of the bounds tests); zero on the CPU path.
    pub gpu_bounds_tests: u64,
    /// Instances the camera keeps on the CPU (`k`). With [`Culling::GpuIndirect`] the compacted
    /// runs are only known after the GPU runs ([`Renderer::read_gpu_culled`]), so this counts
    /// only the instances culled on the CPU.
    pub visible: u32,
    /// Instances kept on the CPU, summed over the shadow views.
    pub shadow_visible: u32,
    /// Draw calls the main pass will submit. With [`Culling::GpuIndirect`], one indirect draw
    /// per eligible run, emptied by culling or not.
    pub draws: u32,
    /// Draw calls the shadow passes will submit, summed.
    pub shadow_draws: u32,
    /// Indexed triangles submitted by the main pass's CPU draws, before clipping and
    /// rasterization. Excludes GPU-indirect draws, whose instance counts need readback.
    pub cpu_triangles: u64,
    /// Indexed triangles submitted by CPU shadow draws, summed over shadow views.
    /// Excludes GPU-indirect draws, as [`Self::cpu_triangles`] does.
    pub cpu_shadow_triangles: u64,
    /// Instances inside a sun cascade that cast nothing there for being too small
    /// ([`SunShadows::min_caster_texels`](crate::scene::SunShadows::min_caster_texels)), summed
    /// over the cascades and counted on the CPU.
    pub shadow_size_culled: u32,
    /// Sun cascades that kept an earlier frame's map
    /// ([`SunShadows::cascade_update_intervals`](crate::scene::SunShadows::cascade_update_intervals)):
    /// neither culled for nor drawn this frame.
    pub cascades_kept: u32,
    /// Bytes written to GPU buffers and textures: the frame uniform, instances, joint
    /// palettes, lights, shadow views, visible indices, the [`Culling::GpuIndirect`] tables
    /// and environment cube maps. The sky's and the particles' fixed-size uniforms are not
    /// counted.
    pub upload_bytes: u64,
    /// GPU buffers and textures created: grown per-frame buffers, resized shadow-map arrays,
    /// uploaded environment maps, the sky's targets and temporary browser instance transfers.
    pub allocations: u32,
    /// Light against cluster-box tests of [`LightAssignment::Clustered`]; zero without it.
    pub light_cluster_tests: u64,
    /// Lights placed in clusters, summed over the clusters (the list's length before overflow).
    pub light_cluster_entries: u64,
    /// Clusters whose list exceeded [`ClusterConfig::max_lights_per_cluster`] and fell back to
    /// every light.
    pub cluster_overflows: u32,
}

pub(super) struct Targets {
    /// The main pass's samples per pixel (`Viewport::set_msaa`, #356).
    pub(super) samples: u32,
    /// The multisampled colour the main pass resolves into `hdr_view`; `None` single-sampled,
    /// where the main pass draws into `hdr_view` itself.
    pub(super) msaa_view: Option<wgpu::TextureView>,
    pub(super) depth_view: wgpu::TextureView,
    /// The resolved HDR frame, read by the tone-mapping pass.
    pub(super) hdr_view: wgpu::TextureView,
    /// Its texture: a single-sampled main pass copies it where a multisampled one resolves.
    pub(super) hdr_texture: wgpu::Texture,
    /// The tone-mapped frame (Rgba16Float, like Bevy's main texture), read by the blit pass.
    pub(super) post_view: wgpu::TextureView,
    /// The HDR frame is smaller than the output (`Viewport::set_render_scale`): tone mapping
    /// samples it up.
    pub(super) scaled: bool,
    pub(super) blit_group: wgpu::BindGroup,
    /// Temporal anti-aliasing's (#356): the main pass then resolves into its scene texture,
    /// and its resolve writes `hdr_view`.
    pub(super) taa: Option<super::taa::TemporalTargets>,
}

impl Targets {
    /// The frame the main pass resolves (or draws) into: the HDR frame, or under temporal
    /// anti-aliasing the frame its resolve reads.
    pub(super) fn scene_view(&self) -> &wgpu::TextureView {
        self.taa.as_ref().map_or(&self.hdr_view, |t| &t.scene_view)
    }

    /// Its texture.
    pub(super) fn scene_texture(&self) -> &wgpu::Texture {
        self.taa
            .as_ref()
            .map_or(&self.hdr_texture, |t| &t.scene_texture)
    }
}

/// A buffer that is rewritten every frame and replaced by a larger one when it runs out.
pub(crate) struct Growable {
    pub(crate) buffer: wgpu::Buffer,
    label: &'static str,
    usage: wgpu::BufferUsages,
}

impl Growable {
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &'static str,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        Self {
            buffer: Self::create(device, label, usage, 256),
            label,
            usage,
        }
    }

    fn create(
        device: &wgpu::Device,
        label: &str,
        usage: wgpu::BufferUsages,
        size: u64,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Replaces the buffer with an empty one of at least `size` bytes if it is smaller,
    /// returning whether it did.
    pub(crate) fn reserve(&mut self, device: &wgpu::Device, size: u64) -> bool {
        let grown = size > self.buffer.size();
        if grown {
            self.buffer = Self::create(device, self.label, self.usage, size.next_power_of_two());
        }
        grown
    }

    /// Writes `bytes` (never empty), returning whether the buffer was replaced.
    pub(crate) fn write(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> bool {
        self.write_at(device, queue, 0, bytes, bytes.len() as u64)
    }

    /// Writes `bytes` at `offset`, growing the buffer to hold at least `size` bytes first.
    /// Returns whether the buffer was replaced.
    pub(crate) fn write_at(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        offset: u64,
        bytes: &[u8],
        size: u64,
    ) -> bool {
        let grown = self.reserve(device, size);
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, offset, bytes);
        }
        grown
    }

    pub(crate) fn size(&self) -> u64 {
        self.buffer.size()
    }
}

/// A depth texture array of shadow maps with a view per layer.
pub(super) struct ShadowArray {
    pub(super) size: u32,
    pub(super) layers: u32,
    /// The whole array as the main pass samples it (2D array or cube array).
    pub(super) view: wgpu::TextureView,
    pub(super) layer_views: Vec<wgpu::TextureView>,
}

impl ShadowArray {
    pub(super) fn new(
        device: &wgpu::Device,
        label: &str,
        size: u32,
        layers: u32,
        cube: bool,
    ) -> Self {
        let texture = shadow_maps(device, label, size, layers);
        Self {
            size,
            layers,
            view: texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(if cube {
                    wgpu::TextureViewDimension::CubeArray
                } else {
                    wgpu::TextureViewDimension::D2Array
                }),
                ..Default::default()
            }),
            layer_views: (0..layers)
                .map(|layer| {
                    texture.create_view(&wgpu::TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        base_array_layer: layer,
                        array_layer_count: Some(1),
                        ..Default::default()
                    })
                })
                .collect(),
        }
    }
}

/// One depth-only pass into a shadow-map layer.
pub(super) struct ShadowPass {
    /// A spot or point-light view (perspective, clipped depth) rather than a sun cascade.
    pub(super) local: bool,
    /// Layer in the directional array, or in the point array for point-light faces.
    pub(super) layer: u32,
    pub(super) point: bool,
    /// Index of the view's matrix in the shadow-view buffer.
    pub(super) view: u32,
    /// The instances the pass keeps after culling.
    pub(super) frustum: Frustum,
    /// A local light's position and range: Bevy first drops casters outside this sphere.
    pub(super) sphere: Option<(Vec3, f32)>,
    /// A sun cascade's smallest caster: an instance whose box's half diagonal is below this
    /// many metres casts nothing in it (`SunShadows::min_caster_texels`; 0 keeps all).
    pub(super) min_radius: f32,
    /// This pass's range of `Viewport::draws`.
    pub(super) draws: Range<usize>,
}

/// What places an instance in the frame's draw order, with what its draw needs.
#[derive(Clone, Copy, Debug)]
pub(super) struct DrawKey {
    pub(super) phase: Phase,
    pub(super) face: usize,
    pub(super) material: MaterialId,
    pub(super) mesh: MeshId,
    /// Blended instances: the origin's view-space depth, set each frame.
    pub(super) view_z: f32,
    pub(super) vertex: VertexKind,
    /// Whether its mesh has a cluster hierarchy (`World::add_cluster_mesh`).
    pub(super) virtual_mesh: bool,
    /// The instance's row in the instance buffer: a retained instance's world slot, or the
    /// retained slots' count plus its index in the frame's list. Ties sort by it, so the
    /// consumer's order decides among otherwise equal instances.
    pub(super) index: u32,
}

impl DrawKey {
    /// Bevy's phase order: opaque, then alpha-masked (each by face variant, material and mesh),
    /// then blended from back to front by origin.
    pub(super) fn draw_order(&self, other: &Self) -> std::cmp::Ordering {
        self.phase
            .cmp(&other.phase)
            .then_with(|| {
                if self.phase.sorted() {
                    self.view_z.total_cmp(&other.view_z)
                } else {
                    self.group().cmp(&other.group())
                }
            })
            .then(self.index.cmp(&other.index))
    }

    /// What a draw is grouped by within its phase: face variant, material and mesh.
    pub(super) fn group(&self) -> (usize, MaterialId, MeshId) {
        (self.face, self.material, self.mesh)
    }

    /// Whether both draw with the same pipeline, material and mesh.
    pub(super) fn same_draw(&self, other: &Self) -> bool {
        (self.phase, self.face, self.material, self.mesh, self.vertex)
            == (
                other.phase,
                other.face,
                other.material,
                other.mesh,
                other.vertex,
            )
    }
}

/// Consecutive instances sharing a pipeline, material and mesh: in the sorted instance list
/// while grouping, then in the visible-index buffer once culled for a view.
#[derive(Clone)]
pub(super) struct Draw {
    pub(super) face: usize,
    pub(super) phase: Phase,
    pub(super) vertex: VertexKind,
    pub(super) mesh: MeshId,
    pub(super) material: MaterialId,
    pub(super) instances: Range<u32>,
    /// With [`Culling::GpuIndirect`]: on a group, its row in the GPU tables (`None` when it
    /// stays on the CPU); on a culled draw, its slot in the indirect buffer.
    pub(super) gpu: Option<u32>,
    /// The indices of a cluster mesh's cut it draws (one cluster, or neighbouring ones merged;
    /// [`VirtualGeometry::Cut`]); `None` draws the mesh's `index_count` (a cluster mesh's
    /// source).
    ///
    /// [`VirtualGeometry::Cut`]: crate::virtual_geometry::VirtualGeometry::Cut
    pub(super) indices: Option<Range<u32>>,
    /// A cut the compute pass selects: its indirect draws.
    pub(super) cut: Option<CutDraw>,
}

impl Draw {
    /// Whether it is the group `key` draws in.
    pub(super) fn draws(&self, key: &DrawKey) -> bool {
        self.phase == key.phase && (self.face, self.material, self.mesh) == key.group()
    }
}

/// The draws of a GPU-selected cut ([`CutSelection::Gpu`]): on a group, `args` is its batch;
/// on a culled draw, its first indirect draw, with `count` its count's slot and `max` the most
/// it can have.
///
/// [`CutSelection::Gpu`]: crate::virtual_geometry::CutSelection::Gpu
#[derive(Clone, Copy, Debug)]
pub(super) struct CutDraw {
    pub(super) args: u32,
    pub(super) count: u32,
    pub(super) max: u32,
}

impl Draw {
    /// The indices it draws.
    pub(super) fn indices(&self, world: &World) -> Range<u32> {
        self.indices
            .clone()
            .unwrap_or_else(|| 0..world.mesh(self.mesh).index_count)
    }
}

impl Viewport {
    /// Targets for a `width`×`height` output; call [`Renderer::prepare`] before each frame.
    /// Lights are assigned with [`LightAssignment::default`] (clustered) where the device supports
    /// it, else per fragment ([`Viewport::light_assignment`] says which).
    pub fn new(renderer: &Renderer, width: u32, height: u32) -> Self {
        let device = &renderer.device;
        Self {
            width,
            height,
            render_scale: 1.0,
            render_width: width,
            render_height: height,
            water_effects: crate::material::WaterEffects::ALL,
            color_grading: crate::grading::ColorGrading::default(),
            deband_dither: false,
            grading_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("colour grading"),
                size: std::mem::size_of::<crate::grading::GradingUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            grading_stale: true,
            wind: None,
            grass_view: Some(crate::grass::GrassView::HIGH),
            grass: None,
            height_fog: None,
            cloud_shadows: None,
            light_shafts: crate::height_fog::LightShafts::Off,
            shafts: None,
            mist_evaluation: crate::height_fog::MistEvaluation::Grid,
            mist_grid: None,
            msaa: Msaa::default(),
            taa: None,
            targets: Targets::new(
                renderer,
                (width, height),
                (width, height),
                Msaa::default().samples(),
                None,
            ),
            tonemap: None,
            frame_buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame"),
                size: std::mem::size_of::<FrameUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            instance_buffer: Growable::new(device, "instances", wgpu::BufferUsages::STORAGE),
            joint_buffer: Growable::new(device, "joints", wgpu::BufferUsages::STORAGE),
            visible_buffer: Growable::new(device, "visible instances", wgpu::BufferUsages::STORAGE),
            light_buffer: Growable::new(device, "lights", wgpu::BufferUsages::STORAGE),
            irradiance_buffer: renderer.no_irradiance.clone(),
            shadow_view_buffer: Growable::new(device, "shadow views", wgpu::BufferUsages::UNIFORM),
            frame_group: None,
            frame_serial: 0,
            shadow_view_group: None,
            lighting_group: None,
            directional_shadows: ShadowArray::new(device, "directional shadow maps", 1, 1, false),
            point_shadows: ShadowArray::new(device, "point shadow maps", 1, 6, true),
            environment: None,
            sky: None,
            shadow_passes: Vec::new(),
            draws: Vec::new(),
            main_draws: 0..0,
            draw_keys: Vec::new(),
            frame_keys: Vec::new(),
            grouped: Default::default(),
            cull_scratch: Default::default(),
            instance_data: Vec::new(),
            retained: RetainedInstances::default(),
            staggered: Default::default(),
            frame_encoded: std::sync::atomic::AtomicBool::new(false),
            virtual_geometry: Default::default(),
            instance_rows: 0,
            clear_color: wgpu::Color::BLACK,
            tonemapping: Tonemapping::default(),
            particles: ParticleFrame::new(device),
            overlay_buffer: Growable::new(device, "overlay", wgpu::BufferUsages::VERTEX),
            overlay_batches: Vec::new(),
            overlay_data: Vec::new(),
            work: PrepareWork::default(),
            gpu_culling: None,
            gpu_cut: None,
            // The default: clustered where the device supports it, else the reference loop.
            clustered: ClusteredLights::new(renderer, ClusterConfig::default()).ok(),
            fragment_statistics: None,
            water: None,
            bloom: None,
            ssao: None,
            water_volume: None,
            underwater: None,
            reflections: None,
        }
    }

    /// Selects how fragments find their point and spot lights from the next
    /// [`Renderer::prepare`] on. Fails, and leaves the viewport on
    /// [`LightAssignment::PerFragment`], where the device lacks what the clustered path needs
    /// ([`Renderer::supports_clustered_lighting`]).
    pub fn set_light_assignment(
        &mut self,
        renderer: &Renderer,
        assignment: LightAssignment,
    ) -> Result<(), ClusteredLightingUnsupported> {
        self.clustered = None;
        if let LightAssignment::Clustered(config) = assignment {
            self.clustered = Some(ClusteredLights::new(renderer, config)?);
        }
        Ok(())
    }

    /// How this viewport's fragments find their lights.
    pub fn light_assignment(&self) -> LightAssignment {
        self.clustered
            .as_ref()
            .map_or(LightAssignment::PerFragment, |c| {
                LightAssignment::Clustered(c.config)
            })
    }

    /// Has the main pass count fragment shader invocations into `query_set` (a
    /// [`wgpu::QueryType::PipelineStatistics`] set of three): one count per lit pass part (the grass
    /// blades, #298, count with the opaque one), then the alpha-masked draws' depth prepass that
    /// starts the opaque part (#327; the shading of those draws counts with the opaque part).
    /// Needs `PIPELINE_STATISTICS_QUERY`. `None` stops. For profiling.
    pub fn set_fragment_statistics(&mut self, query_set: Option<wgpu::QuerySet>) {
        self.fragment_statistics = query_set;
    }

    /// Draws cluster meshes ([`World::add_cluster_mesh`]) at a cut chosen per instance and frame
    /// from the camera ([`VirtualGeometry::Cut`]), or as ordinary meshes of their source clusters
    /// ([`VirtualGeometry::Off`], the default). An experiment (#165), not the production path;
    /// see [`crate::virtual_geometry`].
    ///
    /// [`VirtualGeometry::Cut`]: crate::virtual_geometry::VirtualGeometry::Cut
    /// [`VirtualGeometry::Off`]: crate::virtual_geometry::VirtualGeometry::Off
    pub fn set_virtual_geometry(&mut self, mode: crate::virtual_geometry::VirtualGeometry) {
        self.virtual_geometry = mode;
    }

    pub fn virtual_geometry(&self) -> crate::virtual_geometry::VirtualGeometry {
        self.virtual_geometry
    }

    /// Selects where a cut ([`VirtualGeometry::Cut`]) is chosen and culled for each view from
    /// the next [`Renderer::prepare`] on. Fails, and leaves the viewport on
    /// [`CutSelection::Cpu`], where the device lacks what [`CutSelection::Gpu`] needs
    /// ([`Renderer::supports_gpu_cut`]).
    ///
    /// [`VirtualGeometry::Cut`]: crate::virtual_geometry::VirtualGeometry::Cut
    pub fn set_cut_selection(
        &mut self,
        renderer: &Renderer,
        selection: CutSelection,
    ) -> Result<(), GpuCutUnsupported> {
        self.gpu_cut = None;
        if selection == CutSelection::Gpu {
            if !renderer.supports_gpu_cut() {
                return Err(GpuCutUnsupported);
            }
            self.gpu_cut = Some(GpuCut::new(&renderer.device, renderer.pipeline_cache()));
        }
        Ok(())
    }

    /// Where this viewport's cuts are selected.
    pub fn cut_selection(&self) -> CutSelection {
        if self.gpu_cut.is_some() {
            CutSelection::Gpu
        } else {
            CutSelection::Cpu
        }
    }

    /// Selects where frustum culling runs from the next [`Renderer::prepare`] on. Fails, and
    /// leaves the viewport on [`Culling::Cpu`], where the device lacks what
    /// [`Culling::GpuIndirect`] needs ([`Renderer::supports_gpu_culling`]).
    pub fn set_culling(
        &mut self,
        renderer: &Renderer,
        culling: Culling,
    ) -> Result<(), GpuCullingUnsupported> {
        self.gpu_culling = None;
        if culling == Culling::GpuIndirect {
            if !renderer.supports_gpu_culling() {
                return Err(GpuCullingUnsupported);
            }
            self.gpu_culling = Some(GpuCulling::new(&renderer.device, renderer.pipeline_cache()));
        }
        Ok(())
    }

    /// Where this viewport's culling runs.
    pub fn culling(&self) -> Culling {
        if self.gpu_culling.is_some() {
            Culling::GpuIndirect
        } else {
            Culling::Cpu
        }
    }

    /// Recreates the size-dependent targets (after a window resize). The render scale stays.
    pub fn resize(&mut self, renderer: &Renderer, width: u32, height: u32) {
        self.retarget(renderer, (width, height), self.render_scale);
    }

    /// The main pass's multisampling (#356, Bevy's `Msaa`): [`Msaa::Sample4`] by default.
    /// [`Msaa::Off`] draws one sample per pixel: aliased on its own, the configuration temporal
    /// anti-aliasing ([`Viewport::set_temporal_anti_aliasing`]) is meant for, as in Bevy.
    /// Changing it recreates the scene's targets, like a resize; its pipelines compile on first
    /// use.
    pub fn set_msaa(&mut self, renderer: &Renderer, msaa: Msaa) {
        if msaa == self.msaa {
            return;
        }
        self.msaa = msaa;
        self.retarget_with(renderer, (self.width, self.height), self.render_scale, true);
        self.lighting_group = None;
    }

    /// The main pass's multisampling ([`Viewport::set_msaa`]).
    pub fn msaa(&self) -> Msaa {
        self.msaa
    }

    /// What the main pass renders into this frame: its samples, and motion vectors under
    /// temporal anti-aliasing.
    pub(crate) fn main_targets(&self) -> MainTargets {
        MainTargets {
            samples: self.msaa.samples(),
            motion: self.taa.is_some(),
        }
    }

    /// Whether the main pass draws in parts (opaque, then the rest): with a sky, water or an
    /// underwater part, and under temporal anti-aliasing, whose motion vectors only the opaque
    /// part writes.
    pub(super) fn split_main_pass(&self) -> bool {
        self.sky.is_some()
            || self.water.is_some()
            || self.underwater.is_some()
            || self.taa.is_some()
    }

    /// Temporal anti-aliasing (#356, Bevy's `TemporalAntiAliasing`), off by default: the
    /// projection jitters by a sub-pixel Halton offset each frame, the main pass's opaque part
    /// writes motion vectors, and a resolve blends each frame into a history reprojected along
    /// them, clipped to the frame's colour variance, before bloom and tone mapping; the overlay
    /// stays unjittered. Bevy runs it without MSAA ([`Viewport::set_msaa`]). Listed instances
    /// move as [`Instance::previous_world_from_local`](crate::world::Instance) says; retained
    /// ones, skins, the wind and the grass as the viewport saw them the frame before. Turning it
    /// on or off recreates the scene's targets; the history starts over then, after a resize, at
    /// [`Viewport::reset_temporal_history`], when the viewport is given another world, and after
    /// a frame prepared but not encoded (#398: the frame before is the one last prepared and
    /// encoded). A frame that starts over draws no motion. A retained instance moves only when
    /// its own transform is edited: one added in a removed one's slot, or a skin in a removed
    /// skin's, starts still. Off, frames are unchanged.
    pub fn set_temporal_anti_aliasing(
        &mut self,
        renderer: &Renderer,
        taa: Option<super::TemporalAntiAliasing>,
    ) {
        let before = self.taa.as_ref().map(|t| t.settings);
        if before == taa {
            return;
        }
        // What its targets depend on.
        let targets =
            |t: Option<super::TemporalAntiAliasing>| t.map(|t| (t.sharpening > 0.0, t.upscale));
        let retarget = targets(before) != targets(taa);
        match (taa, &mut self.taa) {
            (None, _) => self.taa = None,
            (Some(settings), Some(t)) => t.settings = settings,
            (Some(settings), None) => {
                self.taa = Some(super::taa::TemporalState::new(&renderer.device, settings));
            }
        }
        if retarget {
            self.retarget_with(renderer, (self.width, self.height), self.render_scale, true);
        }
        // The frame group binds the frame before's instances and joints.
        self.frame_group = None;
        // Retained instances report their moves only under temporal anti-aliasing.
        self.retained.track_moves(self.taa.is_some());
    }

    /// The viewport's temporal anti-aliasing ([`Viewport::set_temporal_anti_aliasing`]).
    pub fn temporal_anti_aliasing(&self) -> Option<super::TemporalAntiAliasing> {
        self.taa.as_ref().map(|t| t.settings)
    }

    /// Starts temporal anti-aliasing's history over at the next frame (Bevy's
    /// `TemporalAntiAliasing::reset`): after a camera cut, where the frame before has nothing to
    /// do with the next.
    pub fn reset_temporal_history(&mut self) {
        if let Some(t) = &mut self.taa {
            t.reset();
        }
    }

    /// Renders the scene at `scale` of the output size per axis (#203). Its passes draw into
    /// targets of [`Viewport::render_size`], and tone mapping samples that frame up to the
    /// output size, where the overlay is drawn, so the HUD keeps the output's resolution.
    /// Temporal anti-aliasing can put the output's detail back together instead
    /// ([`TemporalAntiAliasing::upscale`](super::TemporalAntiAliasing::upscale)).
    /// `scale` is clamped to [`MIN_RENDER_SCALE`]..=1; at 1 (the default) every target is the
    /// output's size and the frame is unchanged. Changing the render size reallocates the scene's
    /// targets, like a resize: let a
    /// [`RenderScaleController`](crate::render_scale::RenderScaleController) decide when.
    pub fn set_render_scale(&mut self, renderer: &Renderer, scale: f32) {
        self.retarget(renderer, (self.width, self.height), scale);
    }

    /// Which of the water effects (#229) this viewport draws: all of them by default, none for the
    /// cheapest water (as before them). The quality profiles hold a tier
    /// ([`QualitySettings::water`](crate::quality::QualitySettings::water)); takes effect at the
    /// next [`Renderer::prepare`].
    pub fn set_water_effects(&mut self, effects: crate::material::WaterEffects) {
        self.water_effects = effects;
    }

    /// The water effects [`Viewport::set_water_effects`] set.
    pub fn water_effects(&self) -> crate::material::WaterEffects {
        self.water_effects
    }

    /// How the tone-mapping pass grades the frame (#275; Bevy's `ColorGrading`): white balance,
    /// hue, exposure and per-section saturation, contrast, lift, gamma and gain before tone
    /// mapping, saturation after. The default is the identity. Takes effect at the next
    /// [`Renderer::prepare`]; set it per frame to follow the time of day
    /// ([`ColorGrading::lerp`](crate::grading::ColorGrading::lerp)).
    pub fn set_color_grading(&mut self, grading: crate::grading::ColorGrading) {
        self.grading_stale |= grading != self.color_grading;
        self.color_grading = grading;
    }

    /// The grading [`Viewport::set_color_grading`] set.
    pub fn color_grading(&self) -> crate::grading::ColorGrading {
        self.color_grading
    }

    /// Dithers the tone-mapped frame against banding in skies, fog and dark gradients (#275;
    /// Bevy's `DebandDither::Enabled`): ±½ of an 8-bit step in gamma space. Off by default.
    pub fn set_deband_dither(&mut self, on: bool) {
        self.grading_stale |= on != self.deband_dither;
        self.deband_dither = on;
    }

    /// Whether [`Viewport::set_deband_dither`] is on.
    pub fn deband_dither(&self) -> bool {
        self.deband_dither
    }

    /// The wind materials with a [`FoliageWind`](crate::wind::FoliageWind) move in (#273), on the
    /// clock of `Scene::time`; `None` (the default) draws them still, exactly as without. Takes
    /// effect at the next [`Renderer::prepare`].
    pub fn set_wind(&mut self, wind: Option<crate::wind::Wind>) {
        self.wind = wind;
    }

    /// How this viewport draws the world's grass (#298): [`GrassView::HIGH`] by default; `None`
    /// draws none. A world without grass tiles draws none either way, and its frames are those
    /// of a build without grass.
    ///
    /// [`GrassView::HIGH`]: crate::grass::GrassView::HIGH
    pub fn set_grass(&mut self, view: Option<crate::grass::GrassView>) {
        self.grass_view = view;
    }

    pub fn grass(&self) -> Option<crate::grass::GrassView> {
        self.grass_view
    }

    /// What the last frame's grass placement did on the CPU: tiles in view, jobs and candidate
    /// blades (#298).
    pub fn grass_work(&self) -> super::GrassWork {
        self.grass.as_ref().map(|g| g.work).unwrap_or_default()
    }

    /// Whether the last prepared frame places grass or scattered plants (#368): its compute pass.
    pub(super) fn grass_active(&self) -> bool {
        self.grass
            .as_ref()
            .is_some_and(super::grass::GrassFrame::places)
    }

    /// The wind [`Viewport::set_wind`] set.
    pub fn wind(&self) -> Option<crate::wind::Wind> {
        self.wind
    }

    /// Fog thickening towards the ground and local mist (#279), over every lit fragment, water
    /// surface and fogged particle, before the distance fog and the sky's aerial perspective;
    /// `None` (the default) draws frames exactly as without. The clear colour and the sky are
    /// not fogged, as with the distance fog. Takes effect at the next [`Renderer::prepare`].
    pub fn set_height_fog(&mut self, fog: Option<crate::height_fog::HeightFog>) {
        self.height_fog = fog;
    }

    /// The fog [`Viewport::set_height_fog`] set.
    pub fn height_fog(&self) -> Option<&crate::height_fog::HeightFog> {
        self.height_fog.as_ref()
    }

    /// Moving cloud shadows (#374, [`CloudShadows`](crate::cloud_shadows::CloudShadows)): the
    /// sun's direct light dimmed under a cloud layer the scene does not draw, on every lit
    /// fragment, grass blade, translucent leaf, water surface, caustic and reflection, drifting on
    /// [`Scene::time`](crate::scene::Scene::time). The sky, ambient and environment light, the
    /// moon and local lights keep theirs. `None` (the default) draws frames exactly as without;
    /// [`QualitySettings::cloud_shadows`](crate::quality::QualitySettings::cloud_shadows) turns
    /// them off on the low profile. Takes effect at the next [`Renderer::prepare`].
    pub fn set_cloud_shadows(&mut self, clouds: Option<crate::cloud_shadows::CloudShadows>) {
        self.cloud_shadows = clouds;
    }

    /// The cloud shadows [`Viewport::set_cloud_shadows`] set.
    pub fn cloud_shadows(&self) -> Option<crate::cloud_shadows::CloudShadows> {
        self.cloud_shadows
    }

    /// Sets every [`ViewSettings`](super::ViewSettings) field through its setter (#551): the
    /// value a consumer composes once for both browser lanes, which a mirrored world hands to
    /// three-lighting with its frame ([`World::mirror_frame`](crate::world::World::mirror_frame)).
    pub fn set_view_settings(&mut self, settings: &super::ViewSettings) {
        let s = settings.clone();
        self.set_wind(s.wind);
        self.set_grass(s.grass);
        self.set_water_effects(s.water_effects);
        self.set_height_fog(s.height_fog);
        self.set_cloud_shadows(s.cloud_shadows);
        self.set_light_shafts(s.light_shafts);
        self.set_color_grading(s.color_grading);
        self.set_deband_dither(s.deband_dither);
    }

    /// The settings [`Viewport::set_view_settings`] (or each setter) set.
    pub fn view_settings(&self) -> super::ViewSettings {
        super::ViewSettings {
            wind: self.wind,
            grass: self.grass_view,
            water_effects: self.water_effects,
            height_fog: self.height_fog.clone(),
            cloud_shadows: self.cloud_shadows,
            light_shafts: self.light_shafts,
            color_grading: self.color_grading,
            deband_dither: self.deband_dither,
        }
    }

    /// Volumetric light shafts through the height fog's sun glow (#279,
    /// [`LightShafts`](crate::height_fog::LightShafts)): `Off` (the default) leaves the glow
    /// analytic, `Half` and `Full` march it through the sun's shadow cascades at half or full
    /// render resolution in two passes after the main pass. They draw while the viewport has a
    /// [`HeightFog`](crate::height_fog::HeightFog) with a sun glow and the scene a sun;
    /// [`QualitySettings::light_shafts`](crate::quality::QualitySettings::light_shafts) holds a
    /// profile's. Takes effect at the next [`Renderer::prepare`].
    pub fn set_light_shafts(&mut self, shafts: crate::height_fog::LightShafts) {
        self.light_shafts = shafts;
    }

    /// The light shafts [`Viewport::set_light_shafts`] set.
    pub fn light_shafts(&self) -> crate::height_fog::LightShafts {
        self.light_shafts
    }

    /// The body of water the camera is in or next to (#230), from the consumer's own geography;
    /// `None` (the default) for none, and the frame is drawn exactly as without this. Takes
    /// effect at the next [`Renderer::prepare`]; set it every frame the camera may move between
    /// bodies. While the camera's near plane reaches into the volume, the main pass gains an
    /// `underwater` part after the opaque scene and the sky that attenuates them by the water
    /// along each view ray (per MSAA sample) and adds its in-scattered light; blended instances
    /// and particles in or behind the water are attenuated by it from either side, and the
    /// water surface seen from below shows what is above it through its Fresnel transmission
    /// (total internal reflection beyond the critical angle). See
    /// [`WaterVolume`](crate::material::WaterVolume).
    pub fn set_water_volume(&mut self, volume: Option<crate::material::WaterVolume>) {
        self.water_volume = volume;
    }

    /// Local reflections on water (#228): `None` (the default) keeps the environment-only
    /// reflection and draws the frame exactly as without this. On, each frame draws the opaque
    /// scene mirrored in the planes of the nearest visible water surfaces (a `water reflection`
    /// pass each, before the main pass) into textures the water reads in place of the
    /// environment where they have something; see
    /// [`WaterReflections`](crate::material::WaterReflections). Not with
    /// [`Culling::GpuIndirect`] or a GPU-selected cut (opt-in experiments): the water then keeps
    /// the environment. Takes effect at the next [`Renderer::prepare`].
    pub fn set_water_reflections(
        &mut self,
        renderer: &Renderer,
        reflections: Option<crate::material::WaterReflections>,
    ) {
        // The settings it has: its targets, its planes and what it knows of hidden water stand
        // (a consumer may set its quality every frame).
        let now = self.reflections.as_ref().map(|r| r.settings());
        if now == reflections.map(super::reflection::Reflections::clamped) {
            return;
        }
        self.reflections = reflections.map(|r| {
            super::reflection::Reflections::new(
                renderer,
                r,
                (self.render_width, self.render_height),
            )
        });
        // The water's lighting group binds the reflections.
        self.water = None;
    }

    /// The water reflections [`Viewport::set_water_reflections`] set (clamped).
    pub fn water_reflections(&self) -> Option<crate::material::WaterReflections> {
        self.reflections.as_ref().map(|r| r.settings())
    }

    /// The water volume [`Viewport::set_water_volume`] set.
    pub fn water_volume(&self) -> Option<crate::material::WaterVolume> {
        self.water_volume
    }

    /// The render scale [`Viewport::set_render_scale`] set, after clamping.
    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// The size the scene is rendered at: the output size times the render scale, rounded, at
    /// least 1 × 1.
    pub fn render_size(&self) -> (u32, u32) {
        (self.render_width, self.render_height)
    }

    fn retarget(&mut self, renderer: &Renderer, size: (u32, u32), scale: f32) {
        self.retarget_with(renderer, size, scale, false);
    }

    /// [`Viewport::retarget`], recreating the targets even at the same size with `force` (the
    /// main pass's samples changed).
    fn retarget_with(
        &mut self,
        renderer: &Renderer,
        (width, height): (u32, u32),
        scale: f32,
        force: bool,
    ) {
        let scale = if scale.is_nan() {
            1.0
        } else {
            scale.clamp(MIN_RENDER_SCALE, 1.0)
        };
        let render = render_size((width, height), scale);
        self.render_scale = scale;
        if force
            || (width, height) != (self.width, self.height)
            || render != (self.render_width, self.render_height)
        {
            self.width = width;
            self.height = height;
            (self.render_width, self.render_height) = render;
            self.targets = Targets::new(
                renderer,
                render,
                (width, height),
                self.msaa.samples(),
                self.taa.as_ref().map(|t| t.settings),
            );
            if let Some(t) = &mut self.taa {
                t.reset();
            }
            self.tonemap = None;
            if let Some(sky) = &mut self.sky {
                sky.depth_changed();
            }
            self.particles.depth_changed();
            // The water pass reads the old depth and colour targets.
            self.water = None;
            self.underwater = None;
            // The light shafts read the old depth target.
            self.shafts = None;
            // The reflections follow the render size; the water's lighting group binds them.
            if let Some(r) = self.reflections.take() {
                self.reflections = Some(super::reflection::Reflections::new(
                    renderer,
                    r.settings(),
                    render,
                ));
            }
            // The bloom chain follows the render size and reads the HDR target.
            if let Some(bloom) = self.bloom.take() {
                self.set_bloom(renderer, Some(bloom.settings()));
            }
            // The ambient occlusion's targets follow the render size; the lighting group binds
            // its texture.
            if let Some(ssao) = self.ssao.take() {
                self.ssao = Some(super::ssao::SsaoTargets::new(
                    renderer,
                    ssao.settings(),
                    render,
                    &self.targets.depth_view,
                    self.targets.samples,
                ));
                self.lighting_group = None;
            }
        }
    }

    /// What the last [`Renderer::prepare`] into this viewport did.
    pub fn work(&self) -> PrepareWork {
        self.work
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Timestamp queries [`Renderer::encode`] writes for this viewport's last prepared frame: a
    /// begin and an end per pass.
    pub fn timestamp_queries(&self) -> u32 {
        let mut count = 0;
        self.visit_pass_groups(|labels, repetitions| count += labels.len() * repetitions);
        2 * count as u32
    }

    /// One label per timed pass, in the order [`Renderer::encode`] writes their timestamps: the
    /// sky's compute passes, the GPU culling pass, the GPU cut's pass, the shadow passes, the
    /// ambient occlusion's prepass and three compute passes when it is on, the `mist grid` while
    /// the height fog's mist volumes fill one (#301), a `water reflection`
    /// pass per plane (each followed by its `water reflection haze` with a sky), the main pass (three parts
    /// with a sky, an `underwater` part while the camera looks from inside the water volume, a
    /// `water` part before the transparent one when water is visible, then the
    /// particle pass when a soft emitter draws; split under temporal anti-aliasing too), the
    /// `light shafts` march and composite while they draw (#279), the `taa` resolve and its
    /// `taa sharpening` while temporal anti-aliasing is on (#356), the bloom's downsamples and
    /// upsamples (one span each) when bloom is on, tone mapping and the blit.
    pub fn pass_labels(&self) -> Vec<&'static str> {
        let mut labels = Vec::with_capacity(self.timestamp_queries() as usize / 2);
        self.visit_pass_groups(|group, repetitions| {
            for _ in 0..repetitions {
                labels.extend_from_slice(group);
            }
        });
        labels
    }

    /// The ordered spans of a single frame, before expanding repeated shadow or reflection views.
    fn visit_pass_groups(&self, mut group: impl FnMut(&[&'static str], usize)) {
        let sky_passes = self.sky.as_ref().map_or(0, |s| s.compute_passes()) as usize;
        group(&["sky"], sky_passes);
        if self.gpu_culling.is_some() {
            group(&["gpu culling"], 1);
        }
        if self.gpu_cut.is_some() {
            group(&["gpu cut"], 1);
        }
        if self.grass_active() {
            group(&["grass"], 1);
        }
        group(&["shadow"], self.shadow_passes.len());
        if let Some(ssao) = &self.ssao {
            group(ssao.pass_labels(), 1);
        }
        if self.mist_grid.is_some() {
            group(&["mist grid"], 1);
        }
        if let Some(r) = &self.reflections {
            // With a sky, each plane's haze pass follows it (#272).
            let per_plane: &[&str] = if self.sky.is_some() {
                &["water reflection", "water reflection haze"]
            } else {
                &["water reflection"]
            };
            group(per_plane, r.planes.len());
        }
        if !self.split_main_pass() {
            group(&["lit"], 1);
        } else {
            group(&["lit opaque"], 1);
            if self.sky.is_some() {
                group(&["render sky"], 1);
            }
            if self.underwater.is_some() {
                group(&["underwater"], 1);
            }
            if self.water.is_some() {
                group(&["water"], 1);
            }
            group(&["lit transparent"], 1);
        }
        if self.particles.soft() {
            group(&["particles"], 1);
        }
        if self.shafts.is_some() {
            group(&["light shafts", "light shafts composite"], 1);
        }
        if let Some(t) = &self.taa {
            group(&["taa"], 1);
            if t.passes() > 1 {
                group(&["taa sharpening"], 1);
            }
        }
        if self.bloom.is_some() {
            group(&["bloom downsample", "bloom upsample"], 1);
        }
        group(&["tonemap", "blit"], 1);
    }

    /// What this viewport's per-frame state retains at the moment (high-water buffer sizes
    /// and scratch capacities), for profiling and the D10 memory row.
    pub fn memory(&self) -> ViewportMemory {
        ViewportMemory {
            gpu_buffer_bytes: self.frame_buffer.size()
                + self.instance_buffer.size()
                + self.joint_buffer.size()
                + self.visible_buffer.size()
                + self.light_buffer.size()
                + self.shadow_view_buffer.size()
                + self.overlay_buffer.size(),
            gpu_culling_bytes: self
                .gpu_culling
                .as_ref()
                .map_or(0, GpuCulling::buffer_bytes),
            gpu_cut_bytes: self.gpu_cut.as_ref().map_or(0, GpuCut::buffer_bytes),
            clustered_lighting_bytes: self.clustered.as_ref().map_or(0, ClusteredLights::memory),
            cpu_scratch_bytes: (self.draw_keys.capacity() * std::mem::size_of::<DrawKey>()
                + self.frame_keys.capacity() * std::mem::size_of::<DrawKey>()
                + self.instance_data.capacity() * std::mem::size_of::<InstanceData>()
                + self.draws.capacity() * std::mem::size_of::<Draw>()
                + self.shadow_passes.capacity() * std::mem::size_of::<ShadowPass>()
                + self.overlay_data.capacity() * std::mem::size_of::<OverlayInstance>())
                as u64
                + self.grouped.memory()
                + self.cull_scratch.memory()
                + self.retained.memory()
                + self
                    .clustered
                    .as_ref()
                    .map_or(0, ClusteredLights::cpu_memory),
            // Under temporal anti-aliasing the water reads its opaque scene (counted there).
            water_texture_bytes: self
                .water
                .as_ref()
                .filter(|_| self.targets.taa.is_none())
                .map_or(0, |_| {
                    u64::from(self.render_width) * u64::from(self.render_height) * 8
                }),
            bloom_texture_bytes: self.bloom.as_ref().map_or(0, BloomChain::memory),
            ambient_occlusion_texture_bytes: self
                .ssao
                .as_ref()
                .map_or(0, super::ssao::SsaoTargets::memory),
            water_reflection_texture_bytes: self
                .reflections
                .as_ref()
                .map_or(0, super::reflection::Reflections::memory),
            grass_bytes: self
                .grass
                .as_ref()
                .map_or(0, super::grass::GrassFrame::memory),
            mist_grid_bytes: self
                .mist_grid
                .as_ref()
                .map_or(0, super::mist_grid::MistGrid::memory),
            temporal_anti_aliasing_bytes: self
                .targets
                .taa
                .as_ref()
                .map_or(0, super::taa::TemporalTargets::memory)
                + self.taa.as_ref().map_or(0, |t| t.previous_rows.size()),
        }
    }
}

/// The smallest [`Viewport::set_render_scale`].
pub const MIN_RENDER_SCALE: f32 = 0.25;

/// `output` scaled by `scale` per axis, rounded, at least 1 × 1.
fn render_size((width, height): (u32, u32), scale: f32) -> (u32, u32) {
    let scaled = |n: u32| ((n as f32 * scale).round() as u32).clamp(1, n.max(1));
    (scaled(width), scaled(height))
}

impl Targets {
    /// The scene's targets at `render` size with `samples` per pixel (and with `taa` its
    /// targets), the tone-mapped frame at `output` size.
    pub(super) fn new(
        renderer: &Renderer,
        render: (u32, u32),
        output: (u32, u32),
        samples: u32,
        taa: Option<super::TemporalAntiAliasing>,
    ) -> Self {
        let device = &renderer.device;
        let texture_of = |label, (width, height): (u32, u32), format, sample_count, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let texture = |label, size, format, sample_count, usage| {
            texture_of(label, size, format, sample_count, usage).create_view(&Default::default())
        };
        let attachment = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let sampled = attachment | wgpu::TextureUsages::TEXTURE_BINDING;
        let post_view = texture("tone-mapped colour", output, HDR_FORMAT, 1, sampled);
        let blit_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit"),
            layout: &renderer.blit_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&post_view),
            }],
        });
        // The crate's own tests read the HDR frame back (bloom's energy); a single-sampled main
        // pass copies it where a multisampled one resolves (the scene colour behind water); under
        // temporal anti-aliasing the frame is copied into it while the resolve compiles (#371).
        let mut hdr_usage = sampled;
        if cfg!(test) || samples == 1 {
            hdr_usage |= wgpu::TextureUsages::COPY_SRC;
        }
        if taa.is_some() {
            hdr_usage |= wgpu::TextureUsages::COPY_DST;
        }
        // Temporal anti-aliasing that upscales resolves into the output's size.
        let resolved = if taa.is_some_and(|t| t.upscale) {
            output
        } else {
            render
        };
        let hdr_texture = texture_of("hdr colour", resolved, HDR_FORMAT, 1, hdr_usage);
        Self {
            samples,
            msaa_view: (samples > 1)
                .then(|| texture("msaa hdr colour", render, HDR_FORMAT, samples, attachment)),
            // The sky pass reads the depth of the opaque draws.
            depth_view: texture("depth", render, DEPTH_FORMAT, samples, sampled),
            hdr_view: hdr_texture.create_view(&Default::default()),
            hdr_texture,
            scaled: resolved != output,
            post_view,
            blit_group,
            taa: taa.map(|t| {
                super::taa::TemporalTargets::new(
                    device,
                    render,
                    resolved,
                    samples,
                    t.sharpening > 0.0,
                )
            }),
        }
    }
}

/// A depth texture array for shadow maps.
fn shadow_maps(device: &wgpu::Device, label: &str, size: u32, layers: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}
