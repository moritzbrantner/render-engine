//! The sky passes: Bevy 0.20's atmosphere (`bevy_pbr::atmosphere`, Hillaire's LUT method) and
//! the runtime environment-map filter its `AtmosphereEnvironmentMapLight` drives
//! (`GeneratedEnvironmentMapLight`).
//!
//! Each frame, before the shadow and main passes: the transmittance, multiscattering, sky-view
//! and aerial-view LUTs (one compute pass), then, with sky ambient light and only when the sky
//! changed ([`EnvironmentInputs`]), the sky rendered into a 128² cube, its mip chain, the
//! GGX-prefiltered specular cube (one dispatch per mip) and the 32² irradiance cube. After the opaque draws a fullscreen pass blends the sky and the aerial
//! perspective into the HDR frame; the main pass reads the transmittance LUT to filter the
//! sun and moon light.

use crate::{
    renderer::{Compiles, ComputePass, Lazy, LazyCompute, Stamps, TrackedPass, Variants},
    scene::{Camera, Scene, Sky},
};
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat4, Quat, UVec2, Vec3, Vec3A, Vec4};

/// Bevy `Atmosphere::earth`.
pub(crate) const INNER_RADIUS: f32 = 6_360_000.0;
pub(crate) const OUTER_RADIUS: f32 = 6_460_000.0;
/// Bevy `AtmosphereSettings::default()`.
const TRANSMITTANCE_SIZE: UVec2 = UVec2::new(256, 128);
const MULTISCATTERING_SIZE: UVec2 = UVec2::new(32, 32);
const SKY_VIEW_SIZE: UVec2 = UVec2::new(400, 200);
const AERIAL_VIEW_SIZE: [u32; 3] = [32, 32, 32];
/// Bevy `AtmosphereEnvironmentMapLight::default().size`, and the diffuse cube of
/// `GeneratedEnvironmentMapLight`.
const ENVIRONMENT_SIZE: u32 = 128;
const ENVIRONMENT_MIPS: u32 = ENVIRONMENT_SIZE.ilog2() + 1;
const IRRADIANCE_SIZE: u32 = 32;
/// The environment cubes are re-filtered when a sky light turns by more than this (radians)
/// or the camera's distance from the planet centre moves by more than
/// [`ENVIRONMENT_ALTITUDE_TOLERANCE`] metres since the last filter, and when the ground albedo or
/// a light's colour or disc changes at all. Bevy re-filters every frame; within these
/// tolerances the cubes barely change.
pub(crate) const ENVIRONMENT_TURN_TOLERANCE: f32 = 0.25 * std::f32::consts::PI / 180.0;
pub(crate) const ENVIRONMENT_ALTITUDE_TOLERANCE: f32 = 100.0;
/// `ScatteringMedium::earth(256, 256)`.
const FALLOFF_RESOLUTION: u32 = 256;
const PHASE_RESOLUTION: u32 = 256;
/// Byte offsets of the uniforms in the sky buffer (the largest allowed uniform offset
/// alignment).
const UNIFORM_STRIDE: u64 = 256;
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuAtmosphere {
    ground_albedo: Vec3,
    inner_radius: f32,
    outer_radius: f32,
    _pad: [f32; 3],
    world_to_atmosphere: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSettings {
    transmittance_lut_size: UVec2,
    multiscattering_lut_size: UVec2,
    sky_view_lut_size: UVec2,
    transmittance_lut_samples: u32,
    multiscattering_lut_dirs: u32,
    aerial_view_lut_size: [u32; 3],
    multiscattering_lut_samples: u32,
    sky_view_lut_samples: u32,
    aerial_view_lut_samples: u32,
    aerial_view_lut_max_distance: f32,
    sky_max_samples: u32,
    rendering_method: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuTransforms {
    world_from_atmosphere: Mat4,
    atmosphere_from_world: Mat4,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuView {
    world_from_view: Mat4,
    view_from_clip: Mat4,
    world_position: Vec3,
    exposure: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDirectionalLight {
    color: Vec4,
    direction_to_light: Vec3,
    sun_disk_angular_size: f32,
    sun_disk_intensity: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLights {
    directional_lights: [GpuDirectionalLight; 2],
    n_directional_lights: u32,
    _pad: [u32; 3],
}

/// Bevy `FilteringConstants`, one per dispatch of the environment filter.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilteringConstants {
    mip_level: f32,
    sample_count: u32,
    roughness: f32,
    _pad: u32,
    noise_size_bits: UVec2,
    _pad2: UVec2,
}

/// A directional light as the sky passes and the main pass see it, in Bevy's light order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SkyLight {
    pub direction_to_light: Vec3,
    /// Colour × illuminance.
    pub color: Vec3,
    pub disk_size: f32,
    pub disk_intensity: f32,
}

/// The scene's directional lights in Bevy's order (`prepare_lights` sorts by
/// `shadow_maps_enabled`, then by entity, and the oracle spawns the sun before the moon):
/// unshadowed lights first. Returns the lights and whether the moon comes first.
pub(crate) fn directional_lights(scene: &Scene) -> (Vec<SkyLight>, bool) {
    let disks = scene.sky.map(|s| (s.sun_disk, s.moon_disk));
    let sun = scene.sun.map(|s| SkyLight {
        direction_to_light: -s.direction.normalize(),
        color: s.color * s.illuminance,
        disk_size: disks.map_or(0.0, |d| d.0.angular_size),
        disk_intensity: disks.map_or(0.0, |d| d.0.intensity),
    });
    let moon = scene.moon.map(|m| SkyLight {
        direction_to_light: -m.direction.normalize(),
        color: m.color * m.illuminance,
        disk_size: disks.map_or(0.0, |d| d.1.angular_size),
        disk_intensity: disks.map_or(0.0, |d| d.1.intensity),
    });
    let moon_first = scene.sun.is_some_and(|s| s.shadows.is_some());
    let ordered = if moon_first { [moon, sun] } else { [sun, moon] };
    (ordered.into_iter().flatten().collect(), moon_first)
}

/// Bevy `extract_atmosphere`: the planet centre `INNER_RADIUS` below the origin, unscaled.
pub(crate) fn world_to_atmosphere() -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::IDENTITY, -Vec3::Y * INNER_RADIUS)
        .inverse()
}

/// Bevy's `ScatteringMedium::earth(256, 256)` LUTs (`GpuScatteringMedium::prepare_asset`):
/// absorption and scattering density per falloff parameter, and scattering × phase per falloff
/// and (non-linearly mapped) `neg_LdotV`.
fn earth_medium() -> (Vec<Vec4>, Vec<Vec4>) {
    enum Falloff {
        Exponential(f32),
        Tent { center: f32, width: f32 },
    }
    enum Phase {
        Rayleigh,
        Mie(f32),
        Isotropic,
    }
    struct Term {
        absorption: Vec3,
        scattering: Vec3,
        falloff: Falloff,
        phase: Phase,
    }
    let terms = [
        Term {
            absorption: Vec3::ZERO,
            scattering: Vec3::new(5.802e-6, 13.558e-6, 33.100e-6),
            falloff: Falloff::Exponential(8.0 / 60.0),
            phase: Phase::Rayleigh,
        },
        Term {
            absorption: Vec3::splat(3.996e-6),
            scattering: Vec3::splat(0.444e-6),
            falloff: Falloff::Exponential(1.2 / 60.0),
            phase: Phase::Mie(0.8),
        },
        Term {
            absorption: Vec3::new(0.650e-6, 1.881e-6, 0.085e-6),
            scattering: Vec3::ZERO,
            falloff: Falloff::Tent {
                center: 0.75,
                width: 0.3,
            },
            phase: Phase::Isotropic,
        },
    ];
    let falloff = |f: &Falloff, p: f32| match *f {
        Falloff::Exponential(scale) => {
            let s = -1.0 / scale;
            let exp_p_s = ((1.0 - p) * s).exp();
            let exp_s = s.exp();
            (exp_p_s - exp_s) / (1.0 - exp_s)
        }
        Falloff::Tent { center, width } => (1.0 - (p - center).abs() / (0.5 * width)).max(0.0),
    };
    let phase = |p: &Phase, neg_l_dot_v: f32| {
        const FRAC_4_PI: f32 = 0.25 / std::f32::consts::PI;
        const FRAC_3_16_PI: f32 = 0.1875 / std::f32::consts::PI;
        match *p {
            Phase::Isotropic => FRAC_4_PI,
            Phase::Rayleigh => FRAC_3_16_PI * (1.0 + neg_l_dot_v * neg_l_dot_v),
            Phase::Mie(g) => {
                let denom = 1.0 + g * g - 2.0 * g * neg_l_dot_v;
                FRAC_4_PI * (1.0 - g * g) / (denom * denom.sqrt())
            }
        }
    };
    let n = FALLOFF_RESOLUTION as usize;
    let mut density = vec![Vec4::ZERO; 2 * n];
    let mut scattering = vec![Vec4::ZERO; n * PHASE_RESOLUTION as usize];
    // Falloff depends only on the column, phase only on the row. Keep the
    // order of the terms and multiply scattering by phase before falloff.
    let mut samples = [0.0; FALLOFF_RESOLUTION as usize];
    for t in terms {
        for (i, sample) in samples.iter_mut().enumerate() {
            *sample = falloff(&t.falloff, (i as f32 + 0.5) / n as f32);
            density[i] += t.absorption.extend(0.0) * *sample;
            density[n + i] += t.scattering.extend(0.0) * *sample;
        }
        if t.scattering == Vec3::ZERO {
            continue;
        }
        for (j, row) in scattering.chunks_exact_mut(n).enumerate() {
            let ph = (j as f32 + 0.5) / PHASE_RESOLUTION as f32;
            let s = 2.0 * ph - 1.0;
            let neg_l_dot_v = s.signum() * (1.0 - (1.0 - s.abs()).powf(2.0));
            let color = (t.scattering * phase(&t.phase, neg_l_dot_v)).extend(0.0);
            for (texel, &sample) in row.iter_mut().zip(&samples) {
                *texel += color * sample;
            }
        }
    }
    (density, scattering)
}

#[derive(Clone, Copy)]
enum Entry {
    Uniform,
    Texture2d,
    Texture3d,
    Texture2dArray,
    Sampler,
    Storage2d,
    Storage3d,
    Storage2dArray,
    DepthMs,
    Depth,
}

fn layout(
    device: &wgpu::Device,
    label: &str,
    visibility: wgpu::ShaderStages,
    entries: &[(u32, Entry)],
) -> wgpu::BindGroupLayout {
    let float = wgpu::TextureSampleType::Float { filterable: true };
    let texture = |view_dimension, sample_type, multisampled| wgpu::BindingType::Texture {
        sample_type,
        view_dimension,
        multisampled,
    };
    let storage = |view_dimension| wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: LUT_FORMAT,
        view_dimension,
    };
    let entries: Vec<_> = entries
        .iter()
        .map(|&(binding, e)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: match e {
                Entry::Uniform => wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                Entry::Texture2d => texture(wgpu::TextureViewDimension::D2, float, false),
                Entry::Texture3d => texture(wgpu::TextureViewDimension::D3, float, false),
                Entry::Texture2dArray => texture(wgpu::TextureViewDimension::D2Array, float, false),
                Entry::Depth => texture(
                    wgpu::TextureViewDimension::D2,
                    wgpu::TextureSampleType::Depth,
                    false,
                ),
                Entry::DepthMs => texture(
                    wgpu::TextureViewDimension::D2,
                    wgpu::TextureSampleType::Depth,
                    true,
                ),
                Entry::Sampler => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                Entry::Storage2d => storage(wgpu::TextureViewDimension::D2),
                Entry::Storage3d => storage(wgpu::TextureViewDimension::D3),
                Entry::Storage2dArray => storage(wgpu::TextureViewDimension::D2Array),
            },
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn tex(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(view),
    }
}

fn sampler(binding: u32, sampler: &wgpu::Sampler) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::Sampler(sampler),
    }
}

const COMMON: &str = include_str!("shaders/sky/common.wgsl");

fn module(device: &wgpu::Device, label: &str, source: String) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// The sky's draws: fullscreen passes that blend the sky and its aerial perspective into a colour
/// target whose depth they read, each compiled on its first draw, in a warm-up or in the
/// background ([`Lazy`]).
struct SkyDraws {
    device: wgpu::Device,
    cache: Option<wgpu::PipelineCache>,
    /// Over a multisampled depth, and over a single-sampled one.
    layouts: [wgpu::PipelineLayout; 2],
    modules: [std::sync::OnceLock<wgpu::ShaderModule>; 3],
}

/// The sky over a multisampled main pass, and over a single-sampled one (#356).
const SKY_MULTISAMPLED: usize = 0;
const SKY_SINGLE: usize = 1;
/// The aerial perspective alone, over a water reflection's layer (single-sampled; #272).
const REFLECTION_HAZE: usize = 2;

impl Variants for SkyDraws {
    type Pipeline = wgpu::RenderPipeline;

    #[cfg(target_arch = "wasm32")]
    fn device(&self) -> &wgpu::Device {
        &self.device
    }

    fn len(&self) -> usize {
        self.modules.len()
    }

    fn create(&self, index: usize) -> wgpu::RenderPipeline {
        let multisampled = index == SKY_MULTISAMPLED;
        let draw_sky = index != REFLECTION_HAZE;
        let label = if draw_sky {
            "render sky"
        } else {
            "water reflection haze"
        };
        let device = &self.device;
        let module =
            self.modules[index].get_or_init(|| draw_module(device, label, multisampled, draw_sky));
        draw_pipeline(
            device,
            self.cache.as_ref(),
            label,
            &self.layouts[usize::from(!multisampled)],
            module,
            multisampled,
        )
    }
}

fn draw_module(
    device: &wgpu::Device,
    label: &str,
    multisampled: bool,
    draw_sky: bool,
) -> wgpu::ShaderModule {
    // Bevy blends with the second source (per-channel transmittance) where the device has
    // dual-source blending, else with the mean transmittance in alpha.
    let dual = device
        .features()
        .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
    let source = format!(
        "{}{COMMON}\n@group(0) @binding(13) var depth_texture: {};\nconst DRAW_SKY: bool = {};\n{}\n{}",
        if dual {
            "enable dual_source_blending;\n"
        } else {
            ""
        },
        if multisampled {
            "texture_depth_multisampled_2d"
        } else {
            "texture_depth_2d"
        },
        draw_sky,
        include_str!("shaders/sky/render_sky.wgsl"),
        if dual {
            include_str!("shaders/sky/render_sky_dual.wgsl")
        } else {
            include_str!("shaders/sky/render_sky_alpha.wgsl")
        },
    );
    module(device, label, source)
}

fn draw_pipeline(
    device: &wgpu::Device,
    cache: Option<&wgpu::PipelineCache>,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    multisampled: bool,
) -> wgpu::RenderPipeline {
    let dual = device
        .features()
        .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("fullscreen_vertex_shader"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState {
            count: if multisampled {
                crate::renderer::SAMPLE_COUNT
            } else {
                1
            },
            ..Default::default()
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: crate::renderer::HDR_FORMAT,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: if dual {
                            wgpu::BlendFactor::Src1
                        } else {
                            wgpu::BlendFactor::SrcAlpha
                        },
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Zero,
                        dst_factor: wgpu::BlendFactor::One,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache,
    })
}

/// The sky's pipelines, layouts, samplers and medium LUTs on the consumer's device.
pub(crate) struct SkyPipelines {
    transmittance_layout: wgpu::BindGroupLayout,
    multiscattering_layout: wgpu::BindGroupLayout,
    sky_view_layout: wgpu::BindGroupLayout,
    aerial_view_layout: wgpu::BindGroupLayout,
    environment_layout: wgpu::BindGroupLayout,
    render_layout: wgpu::BindGroupLayout,
    reflection_layout: wgpu::BindGroupLayout,
    filter_layout: wgpu::BindGroupLayout,
    /// The LUTs' and the environment light's passes, by [`TRANSMITTANCE`] to [`IRRADIANCE`].
    passes: LazyCompute,
    draws: Lazy<SkyDraws>,
    /// Bevy `AtmosphereSampler`: bilinear, nearest mip, clamped. The main pass samples the
    /// transmittance LUT with it too.
    pub lut_sampler: wgpu::Sampler,
    /// Bevy `ScatteringMediumSampler`.
    medium_sampler: wgpu::Sampler,
    /// Bevy's `generator_linear_sampler`: trilinear, clamped.
    filter_sampler: wgpu::Sampler,
    /// `Rgba32Float` density and scattering LUTs; `None` without `FLOAT32_FILTERABLE`.
    medium: Option<(wgpu::TextureView, wgpu::TextureView)>,
}

/// The passes in [`SkyPipelines::passes`].
const TRANSMITTANCE: usize = 0;
const MULTISCATTERING: usize = 1;
const SKY_VIEW: usize = 2;
const AERIAL_VIEW: usize = 3;
const ENVIRONMENT: usize = 4;
const DOWNSAMPLE: usize = 5;
const RADIANCE: usize = 6;
const IRRADIANCE: usize = 7;

impl SkyPipelines {
    /// The atmosphere LUTs' sampler: linear, clamped, nearest between mips.
    pub(crate) fn lut_sampler(device: &wgpu::Device) -> wgpu::Sampler {
        device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atmosphere lut"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        })
    }

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        use Entry::*;
        let compute_stage = wgpu::ShaderStages::COMPUTE;
        let medium_entries = [(5, Texture2d), (6, Texture2d), (7, Sampler)];
        let with = |base: &[(u32, Entry)], extra: &[(u32, Entry)]| -> Vec<(u32, Entry)> {
            base.iter().chain(extra).copied().collect()
        };
        // Bevy's `AtmosphereBindGroupLayouts`, `RenderSkyBindGroupLayouts` and the probe layout.
        let transmittance_layout = layout(
            device,
            "transmittance lut",
            compute_stage,
            &with(
                &[(0, Uniform), (1, Uniform)],
                &with(&medium_entries, &[(13, Storage2d)]),
            ),
        );
        let multiscattering_layout = layout(
            device,
            "multiscattering lut",
            compute_stage,
            &with(
                &[(0, Uniform), (1, Uniform)],
                &with(
                    &medium_entries,
                    &[(8, Texture2d), (12, Sampler), (13, Storage2d)],
                ),
            ),
        );
        let all_uniforms = [
            (0, Uniform),
            (1, Uniform),
            (2, Uniform),
            (3, Uniform),
            (4, Uniform),
        ];
        let sky_view_layout = layout(
            device,
            "sky view lut",
            compute_stage,
            &with(
                &all_uniforms,
                &with(
                    &medium_entries,
                    &[
                        (8, Texture2d),
                        (9, Texture2d),
                        (12, Sampler),
                        (13, Storage2d),
                    ],
                ),
            ),
        );
        let aerial_view_layout = layout(
            device,
            "aerial view lut",
            compute_stage,
            &with(
                &[(0, Uniform), (1, Uniform), (3, Uniform), (4, Uniform)],
                &with(
                    &medium_entries,
                    &[
                        (8, Texture2d),
                        (9, Texture2d),
                        (12, Sampler),
                        (13, Storage3d),
                    ],
                ),
            ),
        );
        let all_luts = [
            (8, Texture2d),
            (9, Texture2d),
            (10, Texture2d),
            (11, Texture3d),
            (12, Sampler),
        ];
        let environment_layout = layout(
            device,
            "sky environment",
            compute_stage,
            &with(&all_uniforms, &with(&all_luts, &[(13, Storage2dArray)])),
        );
        let render_layout = layout(
            device,
            "render sky",
            wgpu::ShaderStages::FRAGMENT,
            &with(
                &all_uniforms,
                &with(&medium_entries, &with(&all_luts, &[(13, DepthMs)])),
            ),
        );
        let reflection_layout = layout(
            device,
            "water reflection haze",
            wgpu::ShaderStages::FRAGMENT,
            &with(
                &all_uniforms,
                &with(&medium_entries, &with(&all_luts, &[(13, Depth)])),
            ),
        );
        let filter_layout = layout(
            device,
            "environment filter",
            compute_stage,
            &[
                (0, Texture2dArray),
                (1, Sampler),
                (2, Storage2dArray),
                (3, Uniform),
            ],
        );

        let pass = |label, layout, source: &str| {
            let module = module(device, label, format!("{COMMON}\n{source}"));
            ComputePass::new(device, label, &module, "main", &[Some(layout)])
        };
        let filter = module(
            device,
            "environment filter",
            include_str!("shaders/sky/environment_filter.wgsl").into(),
        );
        let filter =
            |label, entry| ComputePass::new(device, label, &filter, entry, &[Some(&filter_layout)]);
        // In the order of their indices.
        let passes = LazyCompute::new(
            device,
            cache,
            vec![
                pass(
                    "transmittance lut",
                    &transmittance_layout,
                    include_str!("shaders/sky/transmittance.wgsl"),
                ),
                pass(
                    "multiscattering lut",
                    &multiscattering_layout,
                    include_str!("shaders/sky/multiscattering.wgsl"),
                ),
                pass(
                    "sky view lut",
                    &sky_view_layout,
                    include_str!("shaders/sky/sky_view.wgsl"),
                ),
                pass(
                    "aerial view lut",
                    &aerial_view_layout,
                    include_str!("shaders/sky/aerial_view.wgsl"),
                ),
                pass(
                    "sky environment",
                    &environment_layout,
                    include_str!("shaders/sky/environment.wgsl"),
                ),
                filter("environment downsample", "downsample"),
                filter("environment radiance", "generate_radiance_map"),
                filter("environment irradiance", "generate_irradiance_map"),
            ],
        );
        let draws = Lazy::of(SkyDraws {
            device: device.clone(),
            cache: cache.cloned(),
            layouts: [&render_layout, &reflection_layout].map(|layout| {
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("render sky"),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                })
            }),
            modules: Default::default(),
        });

        let lut_sampler = Self::lut_sampler(device);
        let medium_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scattering medium"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let filter_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment filter"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let medium = device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
            .then(|| {
                let (density, scattering) = earth_medium();
                let upload = |label, height, texels: &[Vec4]| {
                    use wgpu::util::DeviceExt;
                    device
                        .create_texture_with_data(
                            queue,
                            &wgpu::TextureDescriptor {
                                label: Some(label),
                                size: wgpu::Extent3d {
                                    width: FALLOFF_RESOLUTION,
                                    height,
                                    depth_or_array_layers: 1,
                                },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: wgpu::TextureFormat::Rgba32Float,
                                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                                view_formats: &[],
                            },
                            wgpu::util::TextureDataOrder::LayerMajor,
                            bytemuck::cast_slice(texels),
                        )
                        .create_view(&Default::default())
                };
                (
                    upload("medium density lut", 2, &density),
                    upload("medium scattering lut", PHASE_RESOLUTION, &scattering),
                )
            });

        Self {
            transmittance_layout,
            multiscattering_layout,
            sky_view_layout,
            aerial_view_layout,
            environment_layout,
            render_layout,
            reflection_layout,
            filter_layout,
            passes,
            draws,
            lut_sampler,
            medium_sampler,
            filter_sampler,
            medium,
        }
    }

    /// Whether the passes the scene's light comes from are compiled: the LUTs' and the environment
    /// light's. While the ones a warm-up started in the background are not, nothing the sky lights
    /// is drawn, for it would be black; those none started compile now, so a sky turned on in
    /// play never blanks the scene.
    pub(crate) fn lights(&self, asynchronous: bool) -> bool {
        self.passes.all_ready_or_compiled(asynchronous)
    }

    /// Its families of pipelines, for a warm-up and its counters.
    pub(crate) fn families(&self) -> [&dyn Compiles; 2] {
        [&self.passes, &self.draws]
    }

    /// What a warm-up compiles for a main pass of `samples` per pixel, with the `haze` over water
    /// reflections: the light's passes before the draws.
    pub(crate) fn variants(
        &self,
        samples: u32,
        haze: bool,
    ) -> impl Iterator<Item = (&dyn Compiles, usize)> {
        let passes = (0..self.passes.len()).map(|i| (&self.passes as &dyn Compiles, i));
        let draws = [
            Some(Self::draw_index(samples)),
            haze.then_some(REFLECTION_HAZE),
        ];
        passes.chain((draws.into_iter().flatten()).map(|i| (&self.draws as &dyn Compiles, i)))
    }

    fn draw_index(samples: u32) -> usize {
        if samples > 1 {
            SKY_MULTISAMPLED
        } else {
            SKY_SINGLE
        }
    }

    /// The layout the sky's draw reads the main pass's depth with: over a single-sampled one,
    /// the reflections'.
    fn depth_layout(&self, samples: u32) -> &wgpu::BindGroupLayout {
        if samples > 1 {
            &self.render_layout
        } else {
            &self.reflection_layout
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Filter {
    Downsample,
    Radiance,
    Irradiance,
}

/// One filter dispatch: its bind group, pipeline and workgroup count per face side.
struct FilterDispatch {
    group: wgpu::BindGroup,
    kind: Filter,
    workgroups: u32,
}

/// A viewport's sky state: LUTs, uniforms, the environment cubes and their bind groups.
pub(crate) struct SkyTargets {
    uniforms: wgpu::Buffer,
    pub transmittance_view: wgpu::TextureView,
    transmittance_group: wgpu::BindGroup,
    multiscattering_group: wgpu::BindGroup,
    sky_view_group: wgpu::BindGroup,
    aerial_view_group: wgpu::BindGroup,
    environment_group: wgpu::BindGroup,
    /// Downsampling (one per mip from 1), then radiance (one per mip), then irradiance.
    filter: Vec<FilterDispatch>,
    /// Bound to the viewport's depth target; rebuilt when it changes.
    render_group: Option<wgpu::BindGroup>,
    luts: [wgpu::TextureView; 4],
    /// The filtered sky cubes the main pass samples (Rgba16Float, like Bevy's).
    pub diffuse_view: wgpu::TextureView,
    pub specular_view: wgpu::TextureView,
    /// The inputs the environment cubes were last filtered for (`None`: no environment light).
    filtered: Option<EnvironmentInputs>,
    /// Whether encodes after the last prepare re-filter the environment cubes.
    refilter: bool,
    /// Set once an encode has recorded the re-filter, so the next prepare can drop it.
    refiltered: std::cell::Cell<bool>,
    /// The scene's ground albedo at the last prepare, and how many values it has taken: the
    /// transmittance and multiscattering LUTs depend on nothing else (the medium and the
    /// settings are constants; Bevy computes them every frame all the same).
    ground_albedo: Option<Vec3>,
    albedo_serial: u64,
    /// The `albedo_serial` those two LUTs hold on the GPU (0: none yet), set once the work of an
    /// encoder that computed them is done: until then every encode computes them, so an encoder
    /// recorded and never submitted leaves nothing stale.
    static_luts: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

/// What the environment cubes depend on: the sky-view LUT at the camera's distance from the
/// planet centre, which the ground albedo and the sky lights shape.
#[derive(Clone, Copy, Debug)]
struct EnvironmentInputs {
    ground_albedo: Vec3,
    radius: f32,
    lights: [Option<SkyLight>; 2],
}

impl EnvironmentInputs {
    /// Whether cubes filtered for `self` still stand for `now`.
    fn covers(&self, now: &Self) -> bool {
        let cos_turn = ENVIRONMENT_TURN_TOLERANCE.cos();
        self.ground_albedo == now.ground_albedo
            && (self.radius - now.radius).abs() <= ENVIRONMENT_ALTITUDE_TOLERANCE
            && self.lights.iter().zip(&now.lights).all(|pair| match pair {
                (None, None) => true,
                (Some(a), Some(b)) => {
                    a.color == b.color
                        && a.disk_size == b.disk_size
                        && a.disk_intensity == b.disk_intensity
                        && a.direction_to_light
                            .normalize()
                            .dot(b.direction_to_light.normalize())
                            >= cos_turn
                }
                _ => false,
            })
    }
}

/// Mip levels of the specular cube the main pass samples.
pub(crate) const SPECULAR_MIPS: u32 = ENVIRONMENT_MIPS;

impl SkyTargets {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, p: &SkyPipelines) -> Self {
        let (density, scattering) = p.medium.as_ref().expect(
            "Scene::sky needs wgpu::Features::FLOAT32_FILTERABLE on the device (Rgba32Float \
             medium LUTs, as in Bevy)",
        );
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sky uniforms"),
            size: 5 * UNIFORM_STRIDE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let texture = |label, size: wgpu::Extent3d, dimension, mips, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size,
                mip_level_count: mips,
                sample_count: 1,
                dimension,
                format: LUT_FORMAT,
                usage,
                view_formats: &[],
            })
        };
        let lut_usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let extent = |w, h, d| wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: d,
        };
        let d2 = wgpu::TextureDimension::D2;
        let luts = [
            texture(
                "transmittance lut",
                extent(TRANSMITTANCE_SIZE.x, TRANSMITTANCE_SIZE.y, 1),
                d2,
                1,
                lut_usage,
            ),
            texture(
                "multiscattering lut",
                extent(MULTISCATTERING_SIZE.x, MULTISCATTERING_SIZE.y, 1),
                d2,
                1,
                lut_usage,
            ),
            texture(
                "sky view lut",
                extent(SKY_VIEW_SIZE.x, SKY_VIEW_SIZE.y, 1),
                d2,
                1,
                lut_usage,
            ),
            texture(
                "aerial view lut",
                extent(
                    AERIAL_VIEW_SIZE[0],
                    AERIAL_VIEW_SIZE[1],
                    AERIAL_VIEW_SIZE[2],
                ),
                wgpu::TextureDimension::D3,
                1,
                lut_usage,
            ),
        ]
        .map(|t| t.create_view(&Default::default()));

        let uniform = |binding: u32, index: u64, size: usize| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &uniforms,
                offset: index * UNIFORM_STRIDE,
                size: wgpu::BufferSize::new(size as u64),
            }),
        };
        let atmosphere = || uniform(0, 0, size_of::<GpuAtmosphere>());
        let settings = || uniform(1, 1, size_of::<GpuSettings>());
        let transforms = || uniform(2, 2, size_of::<GpuTransforms>());
        let view = || uniform(3, 3, size_of::<GpuView>());
        let lights = || uniform(4, 4, size_of::<GpuLights>());
        let medium = || {
            [
                tex(5, density),
                tex(6, scattering),
                sampler(7, &p.medium_sampler),
            ]
        };
        let group = |label, layout: &wgpu::BindGroupLayout, entries: Vec<wgpu::BindGroupEntry>| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &entries,
            })
        };
        let lut_sampler = || sampler(12, &p.lut_sampler);

        let transmittance_group = group(
            "transmittance lut",
            &p.transmittance_layout,
            [atmosphere(), settings()]
                .into_iter()
                .chain(medium())
                .chain([tex(13, &luts[0])])
                .collect(),
        );
        let multiscattering_group = group(
            "multiscattering lut",
            &p.multiscattering_layout,
            [atmosphere(), settings()]
                .into_iter()
                .chain(medium())
                .chain([tex(8, &luts[0]), lut_sampler(), tex(13, &luts[1])])
                .collect(),
        );
        let sky_view_group = group(
            "sky view lut",
            &p.sky_view_layout,
            [atmosphere(), settings(), transforms(), view(), lights()]
                .into_iter()
                .chain(medium())
                .chain([
                    tex(8, &luts[0]),
                    tex(9, &luts[1]),
                    lut_sampler(),
                    tex(13, &luts[2]),
                ])
                .collect(),
        );
        let aerial_view_group = group(
            "aerial view lut",
            &p.aerial_view_layout,
            [atmosphere(), settings(), view(), lights()]
                .into_iter()
                .chain(medium())
                .chain([
                    tex(8, &luts[0]),
                    tex(9, &luts[1]),
                    lut_sampler(),
                    tex(13, &luts[3]),
                ])
                .collect(),
        );

        // The sky cube with its mip chain (Bevy's intermediate texture; the sky is rendered
        // straight into its first level instead of a separate cube Bevy copies from), the
        // specular cube and the diffuse cube.
        let filter_usage =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let source = texture(
            "sky environment",
            extent(ENVIRONMENT_SIZE, ENVIRONMENT_SIZE, 6),
            d2,
            ENVIRONMENT_MIPS,
            filter_usage,
        );
        let specular = texture(
            "sky specular",
            extent(ENVIRONMENT_SIZE, ENVIRONMENT_SIZE, 6),
            d2,
            ENVIRONMENT_MIPS,
            filter_usage,
        );
        let diffuse = texture(
            "sky diffuse",
            extent(IRRADIANCE_SIZE, IRRADIANCE_SIZE, 6),
            d2,
            1,
            filter_usage,
        );
        let array_view = |t: &wgpu::Texture, mip: Option<u32>| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip.unwrap_or(0),
                mip_level_count: mip.map(|_| 1),
                ..Default::default()
            })
        };
        let cube_view = |t: &wgpu::Texture| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            })
        };
        let environment_group = group(
            "sky environment",
            &p.environment_layout,
            [atmosphere(), settings(), transforms(), view(), lights()]
                .into_iter()
                .chain([
                    tex(8, &luts[0]),
                    tex(9, &luts[1]),
                    tex(10, &luts[2]),
                    tex(11, &luts[3]),
                    lut_sampler(),
                ])
                .chain([wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&array_view(&source, Some(0))),
                }])
                .collect(),
        );

        // Bevy `prepare_generated_environment_map_bind_groups`: radiance roughness `mip / 7`
        // with `32 · 2^⌊4·roughness⌋` samples, irradiance 1024 samples.
        let mut constants = Vec::new();
        let mut dispatch = Vec::new();
        for mip in 1..ENVIRONMENT_MIPS {
            dispatch.push((
                array_view(&source, Some(mip - 1)),
                array_view(&source, Some(mip)),
                Filter::Downsample,
                (ENVIRONMENT_SIZE >> mip).div_ceil(8),
            ));
            // The downsample pass reads only the level it writes.
            constants.push(FilteringConstants {
                mip_level: mip as f32,
                ..FilteringConstants::zeroed()
            });
        }
        let all_mips = array_view(&source, None);
        for mip in 0..ENVIRONMENT_MIPS {
            let roughness = mip as f32 / (ENVIRONMENT_MIPS - 1) as f32;
            constants.push(FilteringConstants {
                mip_level: mip as f32,
                sample_count: 32 * 2u32.pow((roughness * 4.0) as u32),
                roughness,
                ..FilteringConstants::zeroed()
            });
            dispatch.push((
                all_mips.clone(),
                array_view(&specular, Some(mip)),
                Filter::Radiance,
                (ENVIRONMENT_SIZE >> mip).div_ceil(8),
            ));
        }
        constants.push(FilteringConstants {
            sample_count: 1024,
            roughness: 1.0,
            ..FilteringConstants::zeroed()
        });
        dispatch.push((
            all_mips.clone(),
            array_view(&diffuse, None),
            Filter::Irradiance,
            IRRADIANCE_SIZE.div_ceil(8),
        ));
        let mut constant_bytes = vec![0u8; constants.len() * UNIFORM_STRIDE as usize];
        for (i, c) in constants.iter().enumerate() {
            let at = i * UNIFORM_STRIDE as usize;
            constant_bytes[at..at + size_of::<FilteringConstants>()]
                .copy_from_slice(bytemuck::bytes_of(c));
        }
        let constants_buffer = crate::upload::buffer(
            device,
            queue,
            "environment filter constants",
            &constant_bytes,
            wgpu::BufferUsages::UNIFORM,
        );
        let filter = dispatch
            .into_iter()
            .enumerate()
            .map(|(i, (input, output, kind, workgroups))| FilterDispatch {
                group: group(
                    "environment filter",
                    &p.filter_layout,
                    vec![
                        tex(0, &input),
                        sampler(1, &p.filter_sampler),
                        tex(2, &output),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &constants_buffer,
                                offset: i as u64 * UNIFORM_STRIDE,
                                size: wgpu::BufferSize::new(size_of::<FilteringConstants>() as u64),
                            }),
                        },
                    ],
                ),
                kind,
                workgroups,
            })
            .collect();

        Self {
            uniforms,
            transmittance_view: luts[0].clone(),
            transmittance_group,
            multiscattering_group,
            sky_view_group,
            aerial_view_group,
            environment_group,
            filter,
            render_group: None,
            luts,
            diffuse_view: cube_view(&diffuse),
            specular_view: cube_view(&specular),
            filtered: None,
            refilter: false,
            refiltered: std::cell::Cell::new(false),
            ground_albedo: None,
            albedo_serial: 0,
            static_luts: Default::default(),
        }
    }

    /// Drops the bind group that reads the old depth target (after a resize).
    pub fn depth_changed(&mut self) {
        self.render_group = None;
    }

    /// Writes this frame's uniforms and (re)binds the depth target.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        p: &SkyPipelines,
        sky: &Sky,
        lights: &[SkyLight],
        camera: &Camera,
        world_from_view: Mat4,
        clip_from_view: Mat4,
        depth_view: &wgpu::TextureView,
        samples: u32,
    ) {
        if self.ground_albedo != Some(sky.ground_albedo) {
            self.ground_albedo = Some(sky.ground_albedo);
            self.albedo_serial += 1;
        }
        let world_to_atmosphere = world_to_atmosphere();
        let atmosphere = GpuAtmosphere {
            ground_albedo: sky.ground_albedo,
            inner_radius: INNER_RADIUS,
            outer_radius: OUTER_RADIUS,
            _pad: [0.0; 3],
            world_to_atmosphere,
        };
        let settings = GpuSettings {
            transmittance_lut_size: TRANSMITTANCE_SIZE,
            multiscattering_lut_size: MULTISCATTERING_SIZE,
            sky_view_lut_size: SKY_VIEW_SIZE,
            transmittance_lut_samples: 40,
            multiscattering_lut_dirs: 64,
            aerial_view_lut_size: AERIAL_VIEW_SIZE,
            multiscattering_lut_samples: 20,
            sky_view_lut_samples: 16,
            aerial_view_lut_samples: 10,
            aerial_view_lut_max_distance: 3.2e4,
            sky_max_samples: 16,
            rendering_method: 0,
            _pad: [0; 3],
        };
        // Bevy `prepare_atmosphere_transforms`.
        let cam_world = world_from_view.w_axis.truncate();
        let cam_pos = Vec3A::from(world_to_atmosphere.transform_point3(cam_world));
        if sky.environment_intensity.is_some() {
            let mut sky_lights = [None; 2];
            for (slot, l) in sky_lights.iter_mut().zip(lights) {
                *slot = Some(*l);
            }
            let now = EnvironmentInputs {
                ground_albedo: sky.ground_albedo,
                radius: cam_pos.length(),
                lights: sky_lights,
            };
            if self.filtered.is_none_or(|f| !f.covers(&now)) {
                self.filtered = Some(now);
                self.refilter = true;
                self.refiltered.set(false);
            } else if self.refiltered.get() {
                self.refilter = false;
            }
        } else {
            self.filtered = None;
            self.refilter = false;
        }
        let atmo_y = cam_pos.try_normalize().unwrap_or(Vec3A::Y);
        let world_ref = Vec3A::NEG_Z;
        let ref_horizontal = world_ref - atmo_y * atmo_y.dot(world_ref);
        let atmo_z = ref_horizontal.try_normalize().unwrap_or_else(|| {
            let fallback_ref = Vec3A::NEG_Y;
            (fallback_ref - atmo_y * atmo_y.dot(fallback_ref)).normalize()
        });
        let atmo_x = atmo_y.cross(atmo_z).normalize();
        let world_from_atmosphere = Mat4::from(Affine3A::from_cols(
            atmo_x,
            atmo_y,
            atmo_z,
            Vec3A::from(cam_world),
        ));
        let transforms = GpuTransforms {
            world_from_atmosphere,
            atmosphere_from_world: world_from_atmosphere.transpose(),
        };
        let view = GpuView {
            world_from_view,
            view_from_clip: clip_from_view.inverse(),
            world_position: camera.eye,
            exposure: camera.exposure(),
        };
        let mut gpu_lights = GpuLights::zeroed();
        for (slot, l) in gpu_lights.directional_lights.iter_mut().zip(lights) {
            *slot = GpuDirectionalLight {
                color: l.color.extend(1.0),
                direction_to_light: l.direction_to_light,
                sun_disk_angular_size: l.disk_size,
                sun_disk_intensity: l.disk_intensity,
                _pad: [0.0; 3],
            };
        }
        gpu_lights.n_directional_lights = lights.len().min(2) as u32;

        let mut bytes = vec![0u8; 5 * UNIFORM_STRIDE as usize];
        let parts: [&[u8]; 5] = [
            bytemuck::bytes_of(&atmosphere),
            bytemuck::bytes_of(&settings),
            bytemuck::bytes_of(&transforms),
            bytemuck::bytes_of(&view),
            bytemuck::bytes_of(&gpu_lights),
        ];
        for (i, part) in parts.iter().enumerate() {
            let at = i * UNIFORM_STRIDE as usize;
            bytes[at..at + part.len()].copy_from_slice(part);
        }
        queue.write_buffer(&self.uniforms, 0, &bytes);

        if self.render_group.is_none() {
            let layout = p.depth_layout(samples);
            self.render_group = Some(self.sky_group(device, p, "render sky", layout, depth_view));
        }
    }

    /// The bind group of the aerial perspective over a water reflection's layer (#272), drawn
    /// with `depth_view`, the reflections' depth.
    pub(crate) fn reflection_group(
        &self,
        device: &wgpu::Device,
        p: &SkyPipelines,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        self.sky_group(
            device,
            p,
            "water reflection haze",
            &p.reflection_layout,
            depth_view,
        )
    }

    /// The sky pass's uniforms, LUTs and `depth_view` on `layout`.
    fn sky_group(
        &self,
        device: &wgpu::Device,
        p: &SkyPipelines,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        depth_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let (density, scattering) = p.medium.as_ref().expect("checked in SkyTargets::new");
        let uniform = |binding: u32, size: usize| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.uniforms,
                offset: u64::from(binding) * UNIFORM_STRIDE,
                size: wgpu::BufferSize::new(size as u64),
            }),
        };
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[
                uniform(0, size_of::<GpuAtmosphere>()),
                uniform(1, size_of::<GpuSettings>()),
                uniform(2, size_of::<GpuTransforms>()),
                uniform(3, size_of::<GpuView>()),
                uniform(4, size_of::<GpuLights>()),
                tex(5, density),
                tex(6, scattering),
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&p.medium_sampler),
                },
                tex(8, &self.luts[0]),
                tex(9, &self.luts[1]),
                tex(10, &self.luts[2]),
                tex(11, &self.luts[3]),
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::Sampler(&p.lut_sampler),
                },
                tex(13, depth_view),
            ],
        })
    }

    /// The compute passes [`Self::encode_luts`] records.
    pub fn compute_passes(&self) -> u32 {
        1 + u32::from(self.refilter)
    }

    /// Records the LUT passes and, with sky ambient light whose inputs changed at the last
    /// prepare, the environment cubes.
    pub fn encode_luts(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        p: &SkyPipelines,
        stamps: &Stamps<'_>,
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("atmosphere luts"),
            timestamp_writes: stamps.compute(),
        });
        let groups_2d = |size: UVec2| (size.x.div_ceil(16), size.y.div_ceil(16));
        // The two LUTs of the atmosphere itself stand while the ground albedo does.
        let serial = self.albedo_serial;
        let standing = self.static_luts.load(std::sync::atomic::Ordering::Acquire) == serial;
        if !standing {
            pass.set_pipeline(p.passes.get(TRANSMITTANCE));
            pass.set_bind_group(0, &self.transmittance_group, &[]);
            let (x, y) = groups_2d(TRANSMITTANCE_SIZE);
            pass.dispatch_workgroups(x, y, 1);
            pass.set_pipeline(p.passes.get(MULTISCATTERING));
            pass.set_bind_group(0, &self.multiscattering_group, &[]);
            pass.dispatch_workgroups(MULTISCATTERING_SIZE.x, MULTISCATTERING_SIZE.y, 1);
        }
        pass.set_pipeline(p.passes.get(SKY_VIEW));
        pass.set_bind_group(0, &self.sky_view_group, &[]);
        let (x, y) = groups_2d(SKY_VIEW_SIZE);
        pass.dispatch_workgroups(x, y, 1);
        pass.set_pipeline(p.passes.get(AERIAL_VIEW));
        pass.set_bind_group(0, &self.aerial_view_group, &[]);
        let (x, y) = groups_2d(UVec2::new(AERIAL_VIEW_SIZE[0], AERIAL_VIEW_SIZE[1]));
        pass.dispatch_workgroups(x, y, 1);
        drop(pass);
        if !standing {
            let held = self.static_luts.clone();
            encoder.on_submitted_work_done(move || {
                held.store(serial, std::sync::atomic::Ordering::Release);
            });
        }

        if !self.refilter {
            return;
        }
        self.refiltered.set(true);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("sky environment"),
            timestamp_writes: stamps.compute(),
        });
        pass.set_pipeline(p.passes.get(ENVIRONMENT));
        pass.set_bind_group(0, &self.environment_group, &[]);
        pass.dispatch_workgroups(ENVIRONMENT_SIZE / 8, ENVIRONMENT_SIZE / 8, 6);
        for d in &self.filter {
            pass.set_pipeline(p.passes.get(match d.kind {
                Filter::Downsample => DOWNSAMPLE,
                Filter::Radiance => RADIANCE,
                Filter::Irradiance => IRRADIANCE,
            }));
            pass.set_bind_group(0, &d.group, &[]);
            pass.dispatch_workgroups(d.workgroups, d.workgroups, 6);
        }
    }

    /// Blends the aerial perspective into a water reflection's layer (#272) with `group`
    /// ([`Self::reflection_group`]): the camera's own, over the reflected light's whole way.
    pub(crate) fn draw_reflection_haze<'r>(
        pass: &mut TrackedPass<'_, 'r, '_>,
        p: &'r SkyPipelines,
        group: &'r wgpu::BindGroup,
        asynchronous: bool,
    ) {
        let Some(pipeline) = p.draws.ready(REFLECTION_HAZE, asynchronous) else {
            return pass.left_out();
        };
        pass.pipeline(pipeline);
        pass.bind_group(0, Some(group), &[]);
        pass.draw(0..3, 0..1);
    }

    /// Blends the sky and aerial perspective into the HDR frame, left out while its pipeline
    /// compiles in the background; `pass` targets the main pass's
    /// colour, of `samples` per pixel, with the depth written by the opaque draws.
    pub(crate) fn draw<'r>(
        &'r self,
        pass: &mut TrackedPass<'_, 'r, '_>,
        p: &'r SkyPipelines,
        samples: u32,
        asynchronous: bool,
    ) {
        let Some(pipeline) = p
            .draws
            .ready(SkyPipelines::draw_index(samples), asynchronous)
        else {
            return pass.left_out();
        };
        pass.pipeline(pipeline);
        pass.bind_group(0, self.render_group.as_ref(), &[]);
        pass.draw(0..3, 0..1);
    }
}

// The uniform layouts the WGSL structs expect.
const _: () = assert!(size_of::<GpuAtmosphere>() == 96);
const _: () = assert!(size_of::<GpuSettings>() == 80);
const _: () = assert!(size_of::<GpuView>() == 144);
const _: () = assert!(size_of::<GpuDirectionalLight>() == 48);
const _: () = assert!(size_of::<GpuLights>() == 112);
const _: () = assert!(size_of::<FilteringConstants>() == 32);
