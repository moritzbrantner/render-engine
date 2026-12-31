//! Optional screen-space ambient occlusion (#232), after Bevy 0.20's
//! `ScreenSpaceAmbientOcclusion` (`bevy_pbr::ssao`): visibility bitmask ambient occlusion on
//! XeGTAO, darkening only indirect light (environment map and ambient) near creases and contact
//! points, never the sun, moon or local lights.
//!
//! Each frame it adds, before the main pass:
//!
//! 1. **Prepass** (`ssao prepass`): the camera's opaque and alpha-masked draws at one sample per
//!    pixel into their own depth and a world-normal target (Bevy's `DepthPrepass` and
//!    `NormalPrepass`, `Rgb10a2Unorm`). The main pass keeps its 4× MSAA targets.
//! 2. **Depth chain** (`ssao depth`): five levels of the prepass depth.
//! 3. **Occlusion** (`ssao`): the visibility per pixel, noisy, and the depth differences
//!    between neighbours.
//! 4. **Denoise** (`ssao denoise`): a 3×3 edge-preserving filter into the AO texture.
//!
//! The lit pass reads the AO texture at each fragment's pixel for opaque and alpha-masked
//! materials (Bevy's multibounce approximation, the minimum with the material's occlusion
//! texture, and specular occlusion from it); blended materials, water and particles ignore it.
//!
//! Off by default ([`Viewport::set_ambient_occlusion`]): then no pass runs, no target exists
//! beyond a 1×1 texture the lit pass's layout binds, and the frame is unchanged. Bevy runs it
//! only without MSAA; here the prepass and the AO are single-sampled under the MSAA main pass,
//! so at a silhouette pixel the fragment may read the occlusion of the surface in front of it.
//!
//! With [`AmbientOcclusionDepth::MainPass`] (#301) there is no prepass: the depth chain starts
//! from the previous frame's main-pass depth (sample 0 of the stored MSAA depth), the occlusion
//! pass rebuilds the normals from that depth, the AO texture keeps the depth beside the
//! visibility, and the lit pass reprojects each fragment into it, taking the occlusion of the
//! nearest pixel at its depth where the stored depth disagrees (a surface the last frame did not
//! see), and none on the first frame.

use super::{DEPTH_FORMAT, Renderer, Viewport, encode::Stamps, pipelines::FACE_VARIANTS};
use glam::Mat4;

/// The prepass's normal target (Bevy's `NORMAL_PREPASS_FORMAT`).
pub(super) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgb10a2Unorm;
/// Levels of the preprocessed depth (Bevy's).
const DEPTH_MIPS: u32 = 5;
/// Storage textures the depth pass writes at once (Bevy's requirement).
pub const STORAGE_TEXTURES: u32 = 5;
/// Side of the Hilbert-curve noise table.
const HILBERT_WIDTH: u16 = 64;

/// How many directions and samples each pixel takes (Bevy's
/// `ScreenSpaceAmbientOcclusionQualityLevel`): more is smoother and slower.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AmbientOcclusionQuality {
    /// 1 slice, 2 samples a side: 4 samples a pixel.
    Low,
    /// 2 slices × 2: 8 samples.
    Medium,
    /// 3 slices × 3: 18 samples (Bevy's default).
    #[default]
    High,
    /// 9 slices × 3: 54 samples.
    Ultra,
    Custom {
        slice_count: u32,
        samples_per_slice_side: u32,
    },
}

impl AmbientOcclusionQuality {
    /// Slices and samples per slice side.
    pub fn sample_counts(&self) -> (u32, u32) {
        match *self {
            Self::Low => (1, 2),
            Self::Medium => (2, 2),
            Self::High => (3, 3),
            Self::Ultra => (9, 3),
            Self::Custom {
                slice_count,
                samples_per_slice_side,
            } => (slice_count.max(1), samples_per_slice_side.max(1)),
        }
    }
}

/// Screen-space ambient occlusion settings (Bevy's `ScreenSpaceAmbientOcclusion`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmbientOcclusion {
    pub quality: AmbientOcclusionQuality,
    /// How far a pixel looks for occluders, in metres of view space: larger gives broader
    /// occlusion with more haloing and noise.
    pub radius: f32,
    /// How thick geometry is assumed to be, in metres: light passes behind an occluder only
    /// further than this behind it.
    pub thickness: f32,
    /// Where the depth comes from (#301): its own prepass (Bevy's, the default) or the main
    /// pass's depth of the previous frame, which draws no geometry again.
    pub depth: AmbientOcclusionDepth,
}

/// The depth [`AmbientOcclusion`] works from (#301).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AmbientOcclusionDepth {
    /// A single-sampled depth and normal prepass of the camera's opaque and alpha-masked draws
    /// (Bevy's `DepthPrepass` and `NormalPrepass`): the frame's own geometry, its normal maps
    /// included, at the cost of drawing it twice.
    #[default]
    Prepass,
    /// The main pass's depth of the previous frame (sample 0 of its MSAA depth, which the main
    /// pass then stores), with normals rebuilt from it: no second geometry pass. The lit pass
    /// reprojects each fragment into the result; a fragment the previous frame did not see
    /// (its stored depth differs by more than [`MAIN_PASS_DEPTH_TOLERANCE`]) takes that of the
    /// nearest pixel found at its depth, within 128, or none; so does every fragment of the first
    /// frame after turning it on or a resize take none. The geometric normals ignore normal
    /// maps, and everything the main pass writes depth for occludes (water surfaces too).
    MainPass,
}

/// How far, relative to its depth, a reprojected fragment may lie from the previous frame's
/// depth at its pixel and still take that pixel's occlusion ([`AmbientOcclusionDepth::MainPass`]).
pub const MAIN_PASS_DEPTH_TOLERANCE: f32 = 0.1;

impl AmbientOcclusion {
    /// Bevy's default: [`AmbientOcclusionQuality::High`], radius 0.7285 m, thickness 0.25 m,
    /// from its own prepass.
    pub const DEFAULT: Self = Self {
        quality: AmbientOcclusionQuality::High,
        radius: 0.5 * 1.457,
        thickness: 0.25,
        depth: AmbientOcclusionDepth::Prepass,
    };
}

impl Default for AmbientOcclusion {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Why a device cannot run [`AmbientOcclusion`]; the frame then renders without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmbientOcclusionUnsupported {
    /// Fewer than [`STORAGE_TEXTURES`] storage textures per shader stage
    /// (`Limits::max_storage_textures_per_shader_stage`, 4 by default: ask for the adapter's).
    StorageTextures(u32),
    /// No compute shaders (a downlevel device).
    Compute,
    /// Neither `R16Float` storage (`TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` on an adapter
    /// that has it) nor filterable `R32Float` (`FLOAT32_FILTERABLE`) for the depth chain.
    DepthFormat,
}

impl std::fmt::Display for AmbientOcclusionUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StorageTextures(n) => write!(
                f,
                "ambient occlusion needs {STORAGE_TEXTURES} storage textures per shader stage, the device allows {n}"
            ),
            Self::Compute => write!(f, "ambient occlusion needs compute shaders"),
            Self::DepthFormat => write!(
                f,
                "ambient occlusion needs R16Float storage or filterable R32Float textures"
            ),
        }
    }
}

impl std::error::Error for AmbientOcclusionUnsupported {}

/// The storage format of the depth chain and the AO textures on `device`: `R16Float` where it
/// can be a storage texture, as in Bevy, else `R32Float` where that is filterable; `None` when
/// neither works.
fn ao_format(device: &wgpu::Device) -> Option<wgpu::TextureFormat> {
    if r16float_storage(device) {
        Some(wgpu::TextureFormat::R16Float)
    } else if device
        .features()
        .contains(wgpu::Features::FLOAT32_FILTERABLE)
    {
        Some(wgpu::TextureFormat::R32Float)
    } else {
        None
    }
}

/// Whether `R16Float` storage textures work: they need the adapter's own format features
/// (`TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, native only), and the adapter must have them,
/// which only creating one tells the device.
fn r16float_storage(device: &wgpu::Device) -> bool {
    if !device
        .features()
        .contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    {
        return false;
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _probe = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ssao format probe"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        pollster::block_on(scope.pop()).is_none()
    }
}

/// Whether `device` can run [`AmbientOcclusion`].
pub(super) fn support(device: &wgpu::Device) -> Result<(), AmbientOcclusionUnsupported> {
    let limits = device.limits();
    if limits.max_compute_workgroups_per_dimension == 0
        || limits.max_compute_invocations_per_workgroup < 64
    {
        return Err(AmbientOcclusionUnsupported::Compute);
    }
    if limits.max_storage_textures_per_shader_stage < STORAGE_TEXTURES {
        return Err(AmbientOcclusionUnsupported::StorageTextures(
            limits.max_storage_textures_per_shader_stage,
        ));
    }
    Ok(())
}

/// The view and settings the compute passes read (`ssao_common.wgsl`'s `SsaoView`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    view_from_world: Mat4,
    view_from_clip: Mat4,
    clip_from_view: Mat4,
    viewport: [f32; 4],
    settings: [f32; 4],
}

/// Shared state for all viewports with ambient occlusion. Only the depth source
/// a viewport actually uses gets its shaders and pipelines (#616).
pub(super) struct SsaoPipelines {
    format: wgpu::TextureFormat,
    /// The renderer's pipeline cache (#391), for the variants compiled later.
    cache: Option<wgpu::PipelineCache>,
    pub(super) prepass: std::sync::OnceLock<PrepassPipelines>,
    common_layout: wgpu::BindGroupLayout,
    ssao_layout: wgpu::BindGroupLayout,
    ssao_pipeline_layout: wgpu::PipelineLayout,
    ssao_module: wgpu::ShaderModule,
    /// The occlusion pass's pipelines compiled so far, by slice and sample count and whether it
    /// rebuilds the normals (#285, #301): a viewport's targets are rebuilt on every resize and
    /// render-scale change, and compiling the pipeline again each time stalled those frames.
    ssao_compiled: std::sync::Mutex<Vec<(SsaoKey, wgpu::ComputePipeline)>>,
    /// The depth chain and denoise of [`AmbientOcclusionDepth::MainPass`], compiled by the first
    /// viewport that uses it.
    /// Over a multisampled and a single-sampled main pass (#356).
    main_pass: [std::sync::OnceLock<DepthPipelines>; 2],
    point_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    hilbert_lut: wgpu::TextureView,
}

/// An occlusion pipeline's slices, samples per slice side and whether it rebuilds the normals.
type SsaoKey = (u32, u32, bool);

/// The extra geometry pass and the compute passes that read its depth.
pub(super) struct PrepassPipelines {
    /// Indexed by [`prepass_index`].
    pub(super) draws: super::warm_up::LazyPipelines,
    /// Bound as the prepass's group 1, which its shaders do not read.
    pub(super) empty_group: wgpu::BindGroup,
    depth: DepthPipelines,
}

/// Depth chain and denoise for a given input depth and output format.
struct DepthPipelines {
    preprocess_layout: wgpu::BindGroupLayout,
    denoise_layout: wgpu::BindGroupLayout,
    preprocess: wgpu::ComputePipeline,
    denoise: wgpu::ComputePipeline,
}

/// Index into [`SsaoPipelines::prepass`]; `depth_offset` writes the main pass's pixel depth
/// offset (#382).
pub(super) fn prepass_index(
    vertex: crate::mesh_pool::VertexKind,
    face: usize,
    masked: bool,
    depth_offset: bool,
) -> usize {
    ((vertex as usize * FACE_VARIANTS + face) * 2 + usize::from(depth_offset)) * 2
        + usize::from(masked)
}

/// A storage format's WGSL name.
fn wgsl_format(format: wgpu::TextureFormat) -> &'static str {
    match format {
        wgpu::TextureFormat::R16Float => "r16float",
        wgpu::TextureFormat::Rgba16Float => "rgba16float",
        _ => "r32float",
    }
}

/// A pass's module: the common part, `header` and the pass with `AO_FORMAT` replaced.
fn source(header: &str, pass: &str, format: wgpu::TextureFormat) -> String {
    let mut out = String::from(include_str!("../shaders/ssao_common.wgsl"));
    out.push('\n');
    out.push_str(header);
    out.push('\n');
    out.push_str(&pass.replace("AO_FORMAT", wgsl_format(format)));
    out
}

/// The depth chain's input with a prepass: its depth, four texels gathered at once.
const PREPASS_INPUT: &str = "
@group(0) @binding(0) var input_depth: texture_depth_2d;

// Level 0's texels (0, 1), (1, 1), (1, 0) and (0, 0) from `pixel`, in `textureGather`'s order.
fn input_depths(pixel: vec2<i32>) -> vec4<f32> {
    let input_depth_size = vec2<f32>(textureDimensions(input_depth));
    let depths_uv = (vec2<f32>(pixel) + view.viewport.xy) / input_depth_size;
    return textureGather(input_depth, point_clamp_sampler, depths_uv, vec2<i32>(1i, 1i));
}
";

/// The depth chain's input from the main pass (#301): sample 0 of its MSAA depth.
const MAIN_PASS_INPUT: &str = "
@group(0) @binding(0) var input_depth: texture_depth_multisampled_2d;

fn input_depth_at(pixel: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(input_depth)) - 1i;
    return textureLoad(input_depth, clamp(pixel, vec2(0i), last), 0i);
}

// Level 0's texels (0, 1), (1, 1), (1, 0) and (0, 0) from `pixel`, in `textureGather`'s order.
fn input_depths(pixel: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(
        input_depth_at(pixel + vec2<i32>(0i, 1i)),
        input_depth_at(pixel + vec2<i32>(1i, 1i)),
        input_depth_at(pixel + vec2<i32>(1i, 0i)),
        input_depth_at(pixel),
    );
}
";

/// The denoised texel with a prepass: the visibility.
const PREPASS_OUTPUT: &str = "
fn ao_texel(pixel: vec2<i32>, visibility: f32) -> vec4<f32> {
    return vec4<f32>(visibility, 0.0, 0.0, 0.0);
}
";

/// The denoised texel from the main pass (#301): the visibility and the depth it was computed
/// at, which the lit pass checks a reprojected fragment against.
const MAIN_PASS_OUTPUT: &str = "
@group(0) @binding(3) var depth_at_pixel: texture_2d<f32>;

fn ao_texel(pixel: vec2<i32>, visibility: f32) -> vec4<f32> {
    return vec4<f32>(visibility, textureLoad(depth_at_pixel, pixel, 0i).r, 0.0, 0.0);
}
";

/// The AO texture's format with [`AmbientOcclusionDepth::MainPass`]: visibility and depth.
const MAIN_PASS_AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

impl SsaoPipelines {
    fn new(renderer: &Renderer, format: wgpu::TextureFormat) -> Self {
        let device = &renderer.device;
        let cache = renderer.pipeline_cache();
        let compute = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty,
            count: None,
        };
        let texture = |sample_type| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        };
        let storage = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let common_layout = layout(
            "ssao common",
            &[
                entry(
                    0,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                ),
                entry(
                    1,
                    wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                ),
                entry(
                    2,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
            ],
        );
        let ssao_layout = layout(
            "ssao",
            &[
                entry(
                    0,
                    texture(wgpu::TextureSampleType::Float { filterable: true }),
                ),
                entry(
                    1,
                    texture(wgpu::TextureSampleType::Float { filterable: false }),
                ),
                entry(2, texture(wgpu::TextureSampleType::Uint)),
                entry(3, storage(format)),
                entry(4, storage(wgpu::TextureFormat::R32Uint)),
            ],
        );
        let ssao_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ssao"),
            bind_group_layouts: &[Some(&ssao_layout), Some(&common_layout)],
            immediate_size: 0,
        });
        let ssao_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ssao"),
            source: wgpu::ShaderSource::Wgsl(
                source("", include_str!("../shaders/ssao.wgsl"), format).into(),
            ),
        });

        let sampler = |filter| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("ssao"),
                min_filter: filter,
                mag_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            })
        };
        let lut: Vec<u16> = (0..HILBERT_WIDTH)
            .flat_map(|x| (0..HILBERT_WIDTH).map(move |y| hilbert_index(x, y)))
            .collect();
        let hilbert_lut = wgpu::util::DeviceExt::create_texture_with_data(
            device,
            &renderer.queue,
            &wgpu::TextureDescriptor {
                label: Some("ssao hilbert index"),
                size: wgpu::Extent3d {
                    width: u32::from(HILBERT_WIDTH),
                    height: u32::from(HILBERT_WIDTH),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R16Uint,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::default(),
            bytemuck::cast_slice(&lut),
        )
        .create_view(&Default::default());

        Self {
            format,
            prepass: Default::default(),
            common_layout,
            ssao_layout,
            ssao_pipeline_layout,
            ssao_module,
            ssao_compiled: Default::default(),
            main_pass: Default::default(),
            point_sampler: sampler(wgpu::FilterMode::Nearest),
            linear_sampler: sampler(wgpu::FilterMode::Linear),
            hilbert_lut,
            cache: cache.cloned(),
        }
    }

    fn view_binding(&self, device: &wgpu::Device) -> (wgpu::Buffer, wgpu::BindGroup) {
        let view_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ssao view"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let common_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ssao common"),
            layout: &self.common_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Sampler(&self.point_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view_buffer.as_entire_binding(),
                },
            ],
        });
        (view_buffer, common_group)
    }

    /// The occlusion pass's pipeline at `quality`, compiled once per sample counts and normal
    /// source (`reconstruct_normals` with [`AmbientOcclusionDepth::MainPass`], #301).
    fn ssao_pipeline(
        &self,
        device: &wgpu::Device,
        quality: AmbientOcclusionQuality,
        reconstruct_normals: bool,
    ) -> wgpu::ComputePipeline {
        let (slices, samples) = quality.sample_counts();
        let key = (slices, samples, reconstruct_normals);
        let mut compiled = self
            .ssao_compiled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, pipeline)) = compiled.iter().find(|(k, _)| *k == key) {
            return pipeline.clone();
        }
        let counts = [
            ("slice_count", f64::from(slices)),
            ("samples_per_slice_side", f64::from(samples)),
            ("reconstruct_normals", 1.0),
        ];
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("ssao"),
            layout: Some(&self.ssao_pipeline_layout),
            module: &self.ssao_module,
            entry_point: Some("ssao"),
            compilation_options: wgpu::PipelineCompilationOptions {
                // The prepass's pipeline leaves `reconstruct_normals` at its default.
                constants: if reconstruct_normals {
                    &counts
                } else {
                    &counts[..2]
                },
                ..Default::default()
            },
            cache: self.cache.as_ref(),
        });
        compiled.push((key, pipeline.clone()));
        pipeline
    }

    pub(super) fn prepass(&self, renderer: &Renderer) -> &PrepassPipelines {
        self.prepass.get_or_init(|| {
            let device = &renderer.device;
            let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("ssao prepass group 1"),
                entries: &[],
            });
            PrepassPipelines {
                empty_group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("ssao prepass group 1"),
                    layout: &empty_layout,
                    entries: &[],
                }),
                draws: super::pipelines::prepass_pipelines(renderer, &empty_layout),
                depth: self.compile_depth(device, AmbientOcclusionDepth::Prepass, 1),
            }
        })
    }

    fn depth(
        &self,
        renderer: &Renderer,
        depth: AmbientOcclusionDepth,
        samples: u32,
    ) -> &DepthPipelines {
        match depth {
            AmbientOcclusionDepth::Prepass => &self.prepass(renderer).depth,
            AmbientOcclusionDepth::MainPass => self.main_pass[usize::from(samples == 1)]
                .get_or_init(|| self.compile_depth(&renderer.device, depth, samples)),
        }
    }

    fn compile_depth(
        &self,
        device: &wgpu::Device,
        depth: AmbientOcclusionDepth,
        samples: u32,
    ) -> DepthPipelines {
        let main = depth == AmbientOcclusionDepth::MainPass;
        let (depth_label, denoise_label, input, output, ao_format) = match depth {
            AmbientOcclusionDepth::Prepass => (
                "ssao depth",
                "ssao denoise",
                PREPASS_INPUT.into(),
                PREPASS_OUTPUT,
                self.format,
            ),
            AmbientOcclusionDepth::MainPass => (
                "ssao main-pass depth",
                "ssao main-pass denoise",
                super::msaa::source_for(MAIN_PASS_INPUT, samples),
                MAIN_PASS_OUTPUT,
                MAIN_PASS_AO_FORMAT,
            ),
        };
        let compute = wgpu::ShaderStages::COMPUTE;
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: compute,
            ty,
            count: None,
        };
        let texture = |sample_type, multisampled| wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled,
        };
        let storage = |format| wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        };
        let layout = |label, entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
        };
        let unfilterable = wgpu::TextureSampleType::Float { filterable: false };
        // Only a main-pass depth input can be multisampled (#356).
        let mut preprocess_entries = vec![entry(
            0,
            texture(wgpu::TextureSampleType::Depth, samples > 1),
        )];
        preprocess_entries.extend((1..=DEPTH_MIPS).map(|b| entry(b, storage(self.format))));
        let preprocess_layout = layout(depth_label, &preprocess_entries);
        let mut denoise_entries = vec![
            entry(0, texture(unfilterable, false)),
            entry(1, texture(wgpu::TextureSampleType::Uint, false)),
            entry(2, storage(ao_format)),
        ];
        if main {
            // Keep the depth beside the visibility for reprojection.
            denoise_entries.push(entry(3, texture(unfilterable, false)));
        }
        let denoise_layout = layout(denoise_label, &denoise_entries);
        let pipeline = |label, group: &wgpu::BindGroupLayout, source: String, entry_point| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(group), Some(&self.common_layout)],
                immediate_size: 0,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: self.cache.as_ref(),
            })
        };
        let preprocess = pipeline(
            depth_label,
            &preprocess_layout,
            source(
                &input,
                include_str!("../shaders/ssao_preprocess_depth.wgsl"),
                self.format,
            ),
            "preprocess_depth",
        );
        let denoise = pipeline(
            denoise_label,
            &denoise_layout,
            source(
                output,
                include_str!("../shaders/ssao_denoise.wgsl"),
                ao_format,
            ),
            "spatial_denoise",
        );
        DepthPipelines {
            preprocess_layout,
            denoise_layout,
            preprocess,
            denoise,
        }
    }
}

impl Renderer {
    /// Whether this device can run [`AmbientOcclusion`] ([`Viewport::set_ambient_occlusion`]).
    pub fn supports_ambient_occlusion(&self) -> Result<(), AmbientOcclusionUnsupported> {
        support(&self.device)?;
        self.ssao_format()
            .map(|_| ())
            .ok_or(AmbientOcclusionUnsupported::DepthFormat)
    }

    /// The storage format of the AO textures, probed once.
    fn ssao_format(&self) -> Option<wgpu::TextureFormat> {
        *self.ssao_format.get_or_init(|| ao_format(&self.device))
    }

    pub(super) fn ssao_pipelines(&self) -> &SsaoPipelines {
        self.ssao_pipelines.get_or_init(|| {
            SsaoPipelines::new(self, self.ssao_format().expect("checked by the caller"))
        })
    }
}

/// A viewport's ambient occlusion: its settings, targets, bind groups and the occlusion pass's
/// pipeline.
pub(super) struct SsaoTargets {
    settings: AmbientOcclusion,
    /// The selected look and its already compiled pipeline, applied by the next prepare.
    pending: Option<(AmbientOcclusion, wgpu::ComputePipeline)>,
    size: (u32, u32),
    /// The main pass's samples per pixel, whose depth `AmbientOcclusionDepth::MainPass` reads.
    samples: u32,
    /// The prepass's depth and normal targets ([`AmbientOcclusionDepth::Prepass`]).
    prepass: Option<(wgpu::TextureView, wgpu::TextureView)>,
    /// The denoised visibility the lit pass reads (and with
    /// [`AmbientOcclusionDepth::MainPass`] the depth it was computed at).
    pub(super) ao_view: wgpu::TextureView,
    view_buffer: wgpu::Buffer,
    common_group: wgpu::BindGroup,
    preprocess_group: wgpu::BindGroup,
    ssao_group: wgpu::BindGroup,
    denoise_group: wgpu::BindGroup,
    ssao_pipeline: wgpu::ComputePipeline,
    /// [`AmbientOcclusionDepth::MainPass`]: the camera of the frame whose main-pass depth the
    /// next frame's passes read.
    depth_camera: Option<(Mat4, Mat4)>,
    /// Becomes the depth camera only if the consumer encodes this prepared frame.
    prepared_camera: Option<(Mat4, Mat4)>,
    /// The camera the AO texture of the prepared frame is computed for, `None` when the frame
    /// has none (the first frame from the main pass's depth).
    pub(super) ao_clip_from_world: Option<Mat4>,
    /// Bytes of every texture above.
    memory: u64,
}

impl SsaoTargets {
    /// Targets for a scene rendered at `size`, whose main pass draws into `main_depth`.
    pub(super) fn new(
        renderer: &Renderer,
        settings: AmbientOcclusion,
        size: (u32, u32),
        main_depth: &wgpu::TextureView,
        samples: u32,
    ) -> Self {
        let device = &renderer.device;
        let p = renderer.ssao_pipelines();
        let main_pass = settings.depth == AmbientOcclusionDepth::MainPass;
        let depth = p.depth(renderer, settings.depth, samples);
        let mut memory = 0u64;
        // A texture has no more levels than its larger side has halvings: the depth chain of a
        // target under 16 pixels (a window dragged almost shut) is padded to hold its five, at
        // the cost of that target's occlusion rather than a validation error.
        let padded = size.0.max(size.1).max(1 << (DEPTH_MIPS - 1));
        let mut texture = |label, format: wgpu::TextureFormat, mips: u32, usage| {
            let (width, height) = if mips > 1 && size.0.max(size.1) < padded {
                (padded, padded)
            } else {
                size
            };
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            });
            let texel = u64::from(format.block_copy_size(None).unwrap_or(4));
            memory += (0..mips)
                .map(|m| {
                    let s = texture.size().mip_level_size(m, wgpu::TextureDimension::D2);
                    u64::from(s.width) * u64::from(s.height) * texel
                })
                .sum::<u64>();
            texture
        };
        let view = |t: &wgpu::Texture| t.create_view(&Default::default());
        let attachment =
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let compute = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let prepass = (!main_pass).then(|| {
            (
                view(&texture("ssao prepass depth", DEPTH_FORMAT, 1, attachment)),
                view(&texture(
                    "ssao prepass normals",
                    NORMAL_FORMAT,
                    1,
                    attachment,
                )),
            )
        });
        let chain = texture("ssao preprocessed depth", p.format, DEPTH_MIPS, compute);
        let noisy = texture("ssao noisy", p.format, 1, compute);
        let ao = texture(
            "ssao",
            if main_pass {
                MAIN_PASS_AO_FORMAT
            } else {
                p.format
            },
            1,
            if cfg!(test) {
                compute | wgpu::TextureUsages::COPY_SRC
            } else {
                compute
            },
        );
        let differences = texture(
            "ssao depth differences",
            wgpu::TextureFormat::R32Uint,
            1,
            compute,
        );
        let (chain_view, noisy_view, ao_view, differences_view) =
            (view(&chain), view(&noisy), view(&ao), view(&differences));
        let group = |label, layout, entries: &[wgpu::BindGroupEntry<'_>]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries,
            })
        };
        let tv = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let (view_buffer, common_group) = p.view_binding(device);
        let mip_views: Vec<_> = (0..DEPTH_MIPS)
            .map(|mip| {
                chain.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("ssao preprocessed depth level"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let input_depth = prepass.as_ref().map_or(main_depth, |(depth, _)| depth);
        let mut preprocess_entries = vec![tv(0, input_depth)];
        preprocess_entries.extend(
            mip_views
                .iter()
                .enumerate()
                .map(|(i, v)| tv(i as u32 + 1, v)),
        );
        let preprocess_group = group("ssao depth", &depth.preprocess_layout, &preprocess_entries);
        // Without a prepass the occlusion pass rebuilds the normals and binds the depth chain
        // in their place, unread.
        let normals = prepass.as_ref().map_or(&chain_view, |(_, normals)| normals);
        let ssao_group = group(
            "ssao",
            &p.ssao_layout,
            &[
                tv(0, &chain_view),
                tv(1, normals),
                tv(2, &p.hilbert_lut),
                tv(3, &noisy_view),
                tv(4, &differences_view),
            ],
        );
        let denoise_entries = [
            tv(0, &noisy_view),
            tv(1, &differences_view),
            tv(2, &ao_view),
            tv(3, &mip_views[0]),
        ];
        let denoise_group = group(
            "ssao denoise",
            &depth.denoise_layout,
            if main_pass {
                &denoise_entries
            } else {
                &denoise_entries[..3]
            },
        );
        Self {
            settings,
            pending: None,
            size,
            samples,
            prepass,
            ao_view,
            view_buffer,
            common_group,
            preprocess_group,
            ssao_group,
            denoise_group,
            ssao_pipeline: p.ssao_pipeline(device, settings.quality, main_pass),
            depth_camera: None,
            prepared_camera: None,
            ao_clip_from_world: None,
            memory,
        }
    }

    pub(super) fn settings(&self) -> AmbientOcclusion {
        self.pending
            .as_ref()
            .map_or(self.settings, |(settings, _)| *settings)
    }

    fn set_look(&mut self, renderer: &Renderer, settings: AmbientOcclusion) {
        self.pending = (settings != self.settings).then(|| {
            let pipeline =
                if settings.quality.sample_counts() == self.settings.quality.sample_counts() {
                    self.ssao_pipeline.clone()
                } else {
                    renderer.ssao_pipelines().ssao_pipeline(
                        &renderer.device,
                        settings.quality,
                        self.reads_main_depth(),
                    )
                };
            (settings, pipeline)
        });
    }

    /// Whether the main pass must store its depth for the next frame's passes
    /// ([`AmbientOcclusionDepth::MainPass`]).
    pub(super) fn reads_main_depth(&self) -> bool {
        self.prepass.is_none()
    }

    /// Whether the prepared frame computes the AO texture: always with a prepass, from the
    /// second frame on from the main pass's depth.
    pub(super) fn runs(&self) -> bool {
        self.ao_clip_from_world.is_some()
    }

    /// The labels of the passes [`SsaoTargets::encode_compute`] and its prepass time, while it
    /// runs.
    pub(super) fn pass_labels(&self) -> &'static [&'static str] {
        match (self.runs(), self.prepass.is_some()) {
            (false, _) => &[],
            (true, true) => &["ssao prepass", "ssao depth", "ssao", "ssao denoise"],
            (true, false) => &["ssao depth", "ssao", "ssao denoise"],
        }
    }

    /// Bytes of its textures: the prepass's depth and normals (with one), the depth chain, the
    /// noisy and denoised AO and the depth differences.
    pub(super) fn memory(&self) -> u64 {
        self.memory
    }

    /// Bytes [`SsaoTargets::prepare`] uploads a frame.
    pub(super) fn upload_bytes(&self) -> u64 {
        std::mem::size_of::<ViewUniform>() as u64
    }

    /// Writes the camera of the depth the compute passes read: the frame's own with a prepass,
    /// else the previous frame's (#301), whose main-pass depth they read. Afterwards
    /// [`SsaoTargets::ao_clip_from_world`] holds that camera's `clip_from_world`, or `None` on
    /// the first frame from the main pass's depth, which has no AO.
    pub(super) fn prepare(
        &mut self,
        renderer: &Renderer,
        clip_from_view: Mat4,
        view_from_world: Mat4,
        last_frame_encoded: bool,
    ) {
        if let Some((settings, pipeline)) = self.pending.take() {
            self.settings = settings;
            self.ssao_pipeline = pipeline;
            // A previously encoded frame can still refer to the old camera and look.
            (self.view_buffer, self.common_group) =
                renderer.ssao_pipelines().view_binding(&renderer.device);
        }
        let camera = if self.prepass.is_some() {
            Some((clip_from_view, view_from_world))
        } else {
            if last_frame_encoded {
                self.depth_camera = self.prepared_camera;
            }
            self.prepared_camera = Some((clip_from_view, view_from_world));
            self.depth_camera
        };
        self.ao_clip_from_world = camera.map(|(clip_from_view, view_from_world)| {
            let uniform = ViewUniform {
                view_from_world,
                view_from_clip: clip_from_view.inverse(),
                clip_from_view,
                viewport: [0.0, 0.0, self.size.0 as f32, self.size.1 as f32],
                settings: [self.settings.radius, self.settings.thickness, 0.0, 0.0],
            };
            renderer
                .queue
                .write_buffer(&self.view_buffer, 0, bytemuck::bytes_of(&uniform));
            clip_from_view * view_from_world
        });
    }

    /// Begins the prepass into its depth and normal targets, timed as one span; `None` without
    /// one ([`AmbientOcclusionDepth::MainPass`]).
    pub(super) fn begin_prepass<'e>(
        &self,
        encoder: &'e mut wgpu::CommandEncoder,
        stamps: &Stamps<'_>,
    ) -> Option<wgpu::RenderPass<'e>> {
        let (depth_view, normal_view) = self.prepass.as_ref()?;
        Some(encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ssao prepass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: normal_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    // An empty pixel faces the camera: Bevy clears its normal prepass to zero,
                    // which decodes to (−1, −1, −1); the sky's pixels never shade with it.
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: stamps.render(),
            occlusion_query_set: None,
            multiview_mask: None,
        }))
    }

    /// Records the depth chain, the occlusion and the denoise passes, one timed pass each.
    pub(super) fn encode_compute(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &Renderer,
        stamps: &Stamps<'_>,
    ) {
        let p = renderer.ssao_pipelines();
        let depth = p.depth(renderer, self.settings.depth, self.samples);
        let (w, h) = self.size;
        let passes: [(&str, &wgpu::ComputePipeline, &wgpu::BindGroup, (u32, u32)); 3] = [
            (
                "ssao depth",
                &depth.preprocess,
                &self.preprocess_group,
                (w.div_ceil(16), h.div_ceil(16)),
            ),
            (
                "ssao",
                &self.ssao_pipeline,
                &self.ssao_group,
                (w.div_ceil(8), h.div_ceil(8)),
            ),
            (
                "ssao denoise",
                &depth.denoise,
                &self.denoise_group,
                (w.div_ceil(8), h.div_ceil(8)),
            ),
        ];
        for (label, pipeline, group, (x, y)) in passes {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: stamps.compute(),
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_bind_group(1, &self.common_group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
    }
}

impl Viewport {
    /// Turns screen-space ambient occlusion on with `settings`, or off with `None` (the
    /// default), freeing its targets (#232). It darkens the environment and ambient light of
    /// opaque and alpha-masked surfaces where nearby geometry hides the sky from them, at the
    /// render size ([`Viewport::set_render_scale`]); direct light is untouched. Fails, leaving
    /// it off, where the device cannot run it ([`Renderer::supports_ambient_occlusion`]). Takes
    /// effect at the next [`Renderer::prepare`]. Editing radius, thickness or quality keeps
    /// the targets and the camera that produced the previous main-pass depth.
    pub fn set_ambient_occlusion(
        &mut self,
        renderer: &Renderer,
        settings: Option<AmbientOcclusion>,
    ) -> Result<(), AmbientOcclusionUnsupported> {
        if settings == self.ssao.as_ref().map(SsaoTargets::settings) {
            return Ok(());
        }
        let Some(settings) = settings else {
            self.ssao = None;
            self.lighting_group = None;
            return Ok(());
        };
        if let Err(e) = renderer.supports_ambient_occlusion() {
            self.ssao = None;
            self.lighting_group = None;
            return Err(e);
        }
        if let Some(targets) = &mut self.ssao
            && targets.settings.depth == settings.depth
        {
            targets.set_look(renderer, settings);
            return Ok(());
        }
        self.ssao = Some(SsaoTargets::new(
            renderer,
            settings,
            (self.render_width, self.render_height),
            &self.targets.depth_view,
            self.targets.samples,
        ));
        // The lighting group binds the AO texture.
        self.lighting_group = None;
        Ok(())
    }

    /// The ambient occlusion [`Viewport::set_ambient_occlusion`] set.
    pub fn ambient_occlusion(&self) -> Option<AmbientOcclusion> {
        self.ssao.as_ref().map(SsaoTargets::settings)
    }
}

// https://www.shadertoy.com/view/3tB3z3, as Bevy's `hilbert_index`.
fn hilbert_index(mut x: u16, mut y: u16) -> u16 {
    let mut index = 0;
    let mut level: u16 = HILBERT_WIDTH / 2;
    while level > 0 {
        let region_x = u16::from(x & level > 0);
        let region_y = u16::from(y & level > 0);
        index += level * level * ((3 * region_x) ^ region_y);
        if region_y == 0 {
            if region_x == 1 {
                x = HILBERT_WIDTH - 1 - x;
                y = HILBERT_WIDTH - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        level /= 2;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_selected_depth_source_compiles_and_switching_back_reuses_it() {
        use super::super::Msaa;
        let Ok(gpu) = crate::headless::Headless::new() else {
            return;
        };
        let renderer = gpu.renderer();
        if renderer.supports_ambient_occlusion().is_err() {
            return;
        }
        let mut viewport = Viewport::new(renderer, 64, 36);
        let main = AmbientOcclusion {
            depth: AmbientOcclusionDepth::MainPass,
            ..AmbientOcclusion::DEFAULT
        };
        viewport
            .set_ambient_occlusion(renderer, Some(main))
            .unwrap();
        let pipelines = renderer.ssao_pipelines();
        let multi = pipelines.main_pass[0].get().unwrap().preprocess.clone();
        assert!(pipelines.main_pass[1].get().is_none());
        viewport.set_msaa(renderer, Msaa::Off);
        let single = pipelines.main_pass[1].get().unwrap().preprocess.clone();
        assert_ne!(multi, single);
        renderer.warm_up(&viewport, &Default::default());
        assert_eq!(renderer.pipelines_compiling(), 0);
        assert!(pipelines.prepass.get().is_none());
        viewport
            .set_ambient_occlusion(renderer, Some(AmbientOcclusion::DEFAULT))
            .unwrap();
        let prepass = pipelines.prepass.get().unwrap().depth.preprocess.clone();
        assert_ne!(single, prepass);
        renderer.warm_up(&viewport, &Default::default());
        viewport
            .set_ambient_occlusion(renderer, Some(main))
            .unwrap();
        assert_eq!(pipelines.main_pass[1].get().unwrap().preprocess, single);
        viewport.set_msaa(renderer, Msaa::Sample4);
        assert_eq!(pipelines.main_pass[0].get().unwrap().preprocess, multi);
    }

    #[test]
    fn quality_levels_follow_bevy() {
        assert_eq!(AmbientOcclusionQuality::Low.sample_counts(), (1, 2));
        assert_eq!(AmbientOcclusionQuality::Medium.sample_counts(), (2, 2));
        assert_eq!(AmbientOcclusionQuality::High.sample_counts(), (3, 3));
        assert_eq!(AmbientOcclusionQuality::Ultra.sample_counts(), (9, 3));
        assert_eq!(AmbientOcclusion::default().radius, 0.7285);
    }

    #[test]
    fn hilbert_table_is_a_permutation() {
        let mut seen = vec![false; 64 * 64];
        for x in 0..64 {
            for y in 0..64 {
                let i = usize::from(hilbert_index(x, y));
                assert!(!seen[i], "index {i} twice");
                seen[i] = true;
            }
        }
        // Bevy's table: the curve starts at the origin.
        assert_eq!(hilbert_index(0, 0), 0);
    }
}

#[cfg(test)]
mod update_work;
