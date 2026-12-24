//! The wgpu renderer: one shadow pass per sun cascade, spot light and point-light cube face,
//! optional screen-space ambient occlusion (`Viewport::set_ambient_occlusion`: a single-sampled
//! depth and normal prepass and three compute passes), one forward PBR pass with 4× MSAA (or one
//! sample, `Viewport::set_msaa`) into an HDR target (opaque, then alpha-masked, then blended
//! instances back to front, then particles), optional temporal anti-aliasing
//! (`Viewport::set_temporal_anti_aliasing`: jitter, motion vectors and Bevy's resolve), optional
//! HDR bloom (`Viewport::set_bloom`), a
//! tone-mapping pass into an Rgba16Float target that then draws the scene's screen-space overlay
//! quads (Bevy UI), and a blit into the consumer's colour target (Bevy's bloom, tonemapping, UI
//! and upscaling nodes).
//!
//! [`Renderer`] holds the pipelines, a [`World`] the consumer's meshes, textures and materials,
//! and a [`Viewport`] the per-size targets and per-frame buffers. Each frame:
//! [`Renderer::prepare`] writes the frame's camera, lights and instances into the viewport, then
//! [`Renderer::encode`] records the passes into the consumer's encoder, ending in its target.

#[cfg(target_arch = "wasm32")]
mod async_pipelines;
mod bindings;
mod bloom;
mod clustered;
mod compute_passes;
mod encode;
mod gpu;
mod gpu_culling;
mod gpu_cut;
mod grass;
mod grid;
mod lazy_module;
mod lights;
#[cfg(test)]
mod lit_size;
mod mist_grid;
mod msaa;
mod pipeline_cache;
#[cfg(not(target_arch = "wasm32"))]
mod pipeline_workers;
mod pipelines;
mod prepare;
mod projection;
mod reflection;
mod retained;
mod scatter;
mod shafts;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sky_tests;
mod ssao;
mod stagger;
mod taa;
#[cfg(test)]
mod test_readback;
mod textures;
mod trample;
#[cfg(test)]
mod variant_tests;
mod view_settings;
mod viewport;
mod warm_up;
mod water_occlusion;

pub use crate::particle_pass::ParticleWarmup;
pub(crate) use bindings::TrackedPass;
pub use bindings::{EncodeWork, StateCalls};
pub use bloom::{Bloom, BloomComposite, bloom_format};
pub use clustered::{ClusterConfig, ClusteredLightingUnsupported, LightAssignment};
pub(crate) use compute_passes::{ComputePass, LazyCompute};
pub use encode::FrameTimestamps;
pub(crate) use encode::Stamps;
pub use gpu_cut::{GpuCutUnsupported, GpuCutView};
pub use grass::{GrassCounts, GrassWork};
pub(crate) use lazy_module::LazyModule;
pub use msaa::Msaa;
pub(crate) use msaa::{MainTargets, source_for};
pub use pipeline_cache::create_pipeline_cache;
pub(crate) use pipelines::WATER_VOLUME_SOURCE;
#[cfg(test)]
pub(crate) use projection::perspective_infinite_reverse;
pub use projection::{Cascade, look_at};
pub use scatter::ScatterCounts;
#[doc(hidden)]
pub use scatter::ScatterRow;
pub use ssao::{
    AmbientOcclusion, AmbientOcclusionDepth, AmbientOcclusionQuality, AmbientOcclusionUnsupported,
    MAIN_PASS_DEPTH_TOLERANCE,
};
pub use taa::{TemporalAntiAliasing, jitter, jitter_projection};
pub use view_settings::ViewSettings;
pub(crate) use viewport::Growable;
pub use viewport::{
    Culling, GpuCullingUnsupported, MIN_RENDER_SCALE, PrepareWork, Viewport, ViewportMemory,
};
pub(crate) use warm_up::{Compiles, Lazy, Variants};
pub use warm_up::{NamedMaterials, Warmup};

use crate::{particle_pass::ParticlePipelines, particle_sim::SimPipelines, sky::SkyPipelines};

/// MSAA sample count of the main pass by default (Bevy's default `Msaa::Sample4`;
/// `Viewport::set_msaa`).
pub const SAMPLE_COUNT: u32 = 4;
/// Format of the main pass (Bevy's `ViewTarget::TEXTURE_FORMAT_HDR`).
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The memory hints to ask for a device with: small blocks. wgpu's default reserves upload memory in
/// blocks of 64 MiB, then 128. On a discrete card without resizable BAR they lie in the 256 MiB
/// through which every program and the desktop map its memory, so one program's second block left
/// them a quarter of it; on NVIDIA the desktop and then the driver failed once it was full. Blocks
/// here start at 4 MiB and end at 32.
pub fn memory_hints() -> wgpu::MemoryHints {
    wgpu::MemoryHints::MemoryUsage
}

/// The device limits to ask an adapter with `adapter` limits for: WebGPU's defaults, plus the
/// storage textures per shader stage that screen-space ambient occlusion needs (#232) where the
/// adapter has them (`Limits::default` allows 4, the depth chain writes 5).
pub fn renderer_limits(adapter: &wgpu::Limits) -> wgpu::Limits {
    let mut limits = wgpu::Limits::default();
    limits.max_storage_textures_per_shader_stage =
        adapter.max_storage_textures_per_shader_stage.clamp(
            limits.max_storage_textures_per_shader_stage,
            ssao::STORAGE_TEXTURES,
        );
    limits
}

/// Fixed GPU state on the consumer's device: pipelines, layouts and samplers.
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    frame_layout: wgpu::BindGroupLayout,
    shadow_view_layout: wgpu::BindGroupLayout,
    lighting_layout: wgpu::BindGroupLayout,
    /// The lighting layout plus the scene depth and colour the water part reads, over a
    /// multisampled and a single-sampled main pass (#356; `Renderer::water_lighting_layout`).
    water_lighting_layouts: [wgpu::BindGroupLayout; 2],
    material_layout: wgpu::BindGroupLayout,
    /// Water materials' (#314): the first `world::WATER_MATERIAL_TEXTURES` slots only.
    water_material_layout: wgpu::BindGroupLayout,
    tonemap_layout: wgpu::BindGroupLayout,
    blit_layout: wgpu::BindGroupLayout,
    /// Copies the tone-mapped Rgba16Float frame into the output (Bevy's upscaling blit).
    blit_pipeline: wgpu::RenderPipeline,
    /// Draws the scene's overlay quads over the tone-mapped frame, before the blit.
    overlay_pipeline: wgpu::RenderPipeline,
    /// Indexed by [`pipelines::shadow_pipeline_index`]: sun cascades (orthographic, unclipped depth)
    /// and spot/point views (perspective, clipped depth, as in Bevy), per face variant, opaque
    /// or cut out by alpha. Like every [`warm_up::LazyPipelines`], each compiles on first use
    /// or in [`Renderer::warm_up`] (#245).
    shadow_pipelines: warm_up::LazyPipelines,
    /// The reference path's lit pipelines, indexed by [`pipelines::lit_pipeline_index`], and the
    /// water part's, indexed by face variant, per main-pass targets (#356).
    main: pipelines::MainPipelines,
    /// Indexed by [`pipelines::tonemap_index`]: per operator, then the same scaled (#203).
    tonemap_pipelines: warm_up::LazyPipelines,
    shadow_sampler: wgpu::Sampler,
    /// Bevy's non-comparison shadow sampler for the soft-shadow blocker search.
    shadow_linear_sampler: wgpu::Sampler,
    /// Bevy's default image sampler (trilinear, clamped), which Bevy uses for environment maps.
    environment_sampler: wgpu::Sampler,
    /// A black 1² cube bound when the scene has no environment map.
    no_environment: wgpu::TextureView,
    tony_mc_mapface_lut: wgpu::TextureView,
    agx_lut: wgpu::TextureView,
    lut_sampler: wgpu::Sampler,
    /// The atmosphere's LUT, environment and fullscreen passes, compiled by the first frame
    /// with a sky (#245).
    sky: std::sync::OnceLock<SkyPipelines>,
    /// The atmosphere LUTs' sampler (`SkyPipelines::lut_sampler`'s twin), bound in every
    /// lighting group whether or not the scene has a sky.
    atmosphere_lut_sampler: wgpu::Sampler,
    /// A 1² transmittance LUT bound when the scene has no sky.
    no_transmittance: wgpu::TextureView,
    /// A 1² one-layer array bound for the water reflections while a viewport has none (#228).
    no_reflection: wgpu::TextureView,
    /// The water reflections' pipelines, compiled by the first viewport that turns them on.
    reflection_pipelines: std::sync::OnceLock<reflection::ReflectionPipelines>,
    /// Camera-facing particle quads (`particle_pass`).
    particles: ParticlePipelines,
    /// The particle simulation's compute pipelines, shared by its worlds (`particle_sim`).
    sim: SimPipelines,
    /// The clustered path's lit pipelines, compiled by the first viewport that uses them.
    clustered_pipelines: std::sync::OnceLock<clustered::ClusteredPipelines>,
    /// The bloom pipelines, compiled by the first viewport that turns bloom on (#233).
    bloom_pipelines: std::sync::OnceLock<bloom::BloomPipelines>,
    /// The storage format of the ambient occlusion's textures, probed once (#232).
    ssao_format: std::sync::OnceLock<Option<wgpu::TextureFormat>>,
    /// The ambient occlusion's pipelines, compiled by the first viewport that turns it on.
    ssao_pipelines: std::sync::OnceLock<ssao::SsaoPipelines>,
    /// The underwater part's pipelines over a multisampled and a single-sampled main pass,
    /// compiled by the first frame that needs them (#230).
    underwater_pipelines: [std::sync::OnceLock<pipelines::UnderwaterPipelines>; 2],
    /// The light shafts' pipelines over a multisampled and a single-sampled main pass, compiled
    /// by the first frame that draws them (#279).
    shafts_pipelines: [std::sync::OnceLock<shafts::ShaftsPipelines>; 2],
    /// The grass placement and blade pipelines, compiled by the first frame with grass (#298).
    grass_pipelines: std::sync::OnceLock<grass::GrassPipelines>,
    scatter_pipelines: std::sync::OnceLock<scatter::ScatterPipelines>,
    /// The mist grid's compute pipeline, compiled by the first frame that fills one (#301).
    mist_grid_pipeline: std::sync::OnceLock<mist_grid::MistGridPipeline>,
    /// A 1² texture bound in the frame group while a viewport has no mist grid, and the grid's
    /// sampler.
    no_mist_grid: wgpu::TextureView,
    mist_grid_sampler: wgpu::Sampler,
    /// A 1² texture bound in the lighting group while a viewport has no ambient occlusion.
    no_ambient_occlusion: wgpu::TextureView,
    /// Bound in the lighting group while the world has no irradiance volumes (#669).
    no_irradiance: wgpu::Buffer,
    /// The temporal anti-aliasing resolve over a multisampled and a single-sampled main pass,
    /// compiled by the first viewport that turns it on (#356).
    taa_pipelines: [std::sync::OnceLock<taa::TaaPipelines>; 2],
    /// A matrix of zeros bound as the frame before's instances and joints while a viewport has
    /// no temporal anti-aliasing (#356).
    no_previous: wgpu::Buffer,
    /// Another, for the grass's order: it writes the drawn tilts beside the placed ones, and WebGPU
    /// lets no dispatch bind one buffer writable twice (a browser drops the whole frame; native
    /// drivers are not checked).
    no_drawn_tilts: wgpu::Buffer,
    /// [`Renderer::set_async_pipelines`] (#322).
    async_pipelines: std::sync::atomic::AtomicBool,
    /// The consumer's pipeline cache, passed to every pipeline (#391,
    /// [`Renderer::with_pipeline_cache`]).
    pipeline_cache: Option<wgpu::PipelineCache>,
}

impl Renderer {
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// The pipeline cache every pipeline is created with ([`Renderer::with_pipeline_cache`]):
    /// store its [`get_data`](wgpu::PipelineCache::get_data) after the warm-up and on exit.
    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref()
    }

    pub(crate) fn material_layout(&self) -> &wgpu::BindGroupLayout {
        &self.material_layout
    }

    pub(crate) fn water_material_layout(&self) -> &wgpu::BindGroupLayout {
        &self.water_material_layout
    }

    pub(crate) fn particle_texture_layout(&self) -> &wgpu::BindGroupLayout {
        &self.particles.texture_layout
    }

    pub(crate) fn sim_pipelines(&self) -> &SimPipelines {
        &self.sim
    }

    /// The sky's pipelines, compiled on first use.
    pub(crate) fn sky(&self) -> &SkyPipelines {
        self.sky
            .get_or_init(|| SkyPipelines::new(&self.device, &self.queue, self.pipeline_cache()))
    }
}
