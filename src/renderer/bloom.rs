//! Optional HDR bloom before tone mapping (#233), after Bevy 0.20's `Bloom` (`bevy_post_process`):
//! the resolved HDR frame is downsampled into a mip chain (13-tap filter, Karis average and an
//! optional soft threshold on the first level), upsampled back level by level with a 3×3 tent,
//! and the last level blended into the HDR frame, so tone mapping sees the glow and the overlay
//! drawn after it does not. Off by default ([`Viewport::set_bloom`]): without it no pass runs and
//! no texture exists, and the frame is unchanged.
//!
//! The chain is sized like Bevy's: its first level is [`Bloom::max_mip_dimension`] high and keeps
//! the scene's aspect, whatever the render size ([`Viewport::set_render_scale`]), and it has
//! `ilog2(max_mip_dimension) − 1` levels. It lives in the viewport and is rebuilt with its targets
//! on a resize or a render-scale change, and dropped by `set_bloom(None)`. Its levels are
//! Rg11b10Ufloat like Bevy's where the device has `RG11B10UFLOAT_RENDERABLE` (4 bytes a pixel),
//! else Rgba16Float (8 bytes): [`bloom_format`].

use super::{
    Compiles, HDR_FORMAT, Lazy, LazyModule, Renderer, Variants, Viewport, bindings::TrackedPass,
    encode::Stamps,
};

/// How the upsampled glow is combined with the level above it and finally with the frame
/// (Bevy's `BloomCompositeMode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BloomComposite {
    /// `glow · c + frame · (1 − c)`: the frame's light is redistributed, not added. Use with no
    /// threshold ([`Bloom::NATURAL`]); with one it darkens what stays below it.
    #[default]
    EnergyConserving,
    /// `glow · c + frame`: light above the threshold is added as glow ([`Bloom::EMISSIVE`]).
    Additive,
}

/// Bloom settings (Bevy's `Bloom`, without the anamorphic `scale`). Values act on the exposed HDR
/// frame, so a threshold of 1 picks what is brighter than a white surface at the frame's
/// exposure: emissive surfaces, flashes and lamps, not daylit ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bloom {
    /// Baseline strength of the glow, 0..=1 (0 changes nothing).
    pub intensity: f32,
    /// Extra strength of the coarse (wide) levels, 0..=1.
    pub low_frequency_boost: f32,
    /// How that boost falls off towards the fine levels, 0..1.
    pub low_frequency_boost_curvature: f32,
    /// Share of the levels that contribute, from the finest, 0..=1 (1: all).
    pub high_pass_frequency: f32,
    /// Exposed brightness (largest channel) below which a pixel adds no glow; 0 for none.
    pub threshold: f32,
    /// Softness of the threshold's knee, 0..=1.
    pub threshold_softness: f32,
    pub composite: BloomComposite,
    /// Height of the chain's first level in pixels, clamped to 4..=2048: the quality control.
    /// Halving it quarters the chain's memory and its passes' pixels and drops one level, at
    /// the cost of a blockier glow.
    pub max_mip_dimension: u32,
}

impl Bloom {
    /// Bevy's `Bloom::NATURAL` (its default): every pixel glows a little, energy conserving.
    pub const NATURAL: Self = Self {
        intensity: 0.15,
        low_frequency_boost: 0.7,
        low_frequency_boost_curvature: 0.95,
        high_pass_frequency: 1.0,
        threshold: 0.0,
        threshold_softness: 0.0,
        composite: BloomComposite::EnergyConserving,
        max_mip_dimension: 512,
    };

    /// A restrained glow for emissive materials and effects (spells, torches, muzzle flashes):
    /// only exposed light above 1 blooms, and it is added, so ordinary lit surfaces neither
    /// glow nor dim, and a frame without such light is unchanged but for the threshold's knee.
    pub const EMISSIVE: Self = Self {
        intensity: 0.15,
        low_frequency_boost: 0.7,
        low_frequency_boost_curvature: 0.95,
        high_pass_frequency: 1.0,
        threshold: 1.0,
        threshold_softness: 0.5,
        composite: BloomComposite::Additive,
        max_mip_dimension: 512,
    };

    /// The chain's first level's height after clamping.
    pub fn mip_dimension(&self) -> u32 {
        self.max_mip_dimension.clamp(4, 2048)
    }

    /// Levels of the chain: `ilog2(mip_dimension) − 1`, as Bevy halves "until it is not worth it".
    pub fn mip_count(&self) -> u32 {
        self.mip_dimension().ilog2().max(2) - 1
    }

    /// The first level's size for a scene rendered at `render`: [`Bloom::mip_dimension`] high,
    /// the scene's aspect wide, at most `max_width` (the device's texture limit).
    pub fn texture_size(&self, (width, height): (u32, u32), max_width: u32) -> (u32, u32) {
        let mip = self.mip_dimension();
        let ratio = mip as f32 / height.max(1) as f32;
        let w = ((width as f32 * ratio).round() as u32).clamp(1, max_width.max(1));
        (w, mip)
    }

    /// The constant a level is blended with (Bevy's `compute_blend_factor`): `mip` is the level
    /// being upsampled into the one above it (0: into the frame), `max_mip` the coarsest.
    pub fn blend_factor(&self, mip: f32, max_mip: f32) -> f32 {
        let t = if max_mip > 0.0 { mip / max_mip } else { 0.0 };
        let mut lf_boost = (1.0 - (1.0 - t).powf(1.0 / (1.0 - self.low_frequency_boost_curvature)))
            * self.low_frequency_boost;
        // A frequency of 0 passes the frame's own level alone (the limit of Bevy's term, which
        // divides zero by zero there and blends the frame with a NaN).
        let high_pass_lq = if self.high_pass_frequency > 0.0 {
            1.0 - ((t - self.high_pass_frequency) / self.high_pass_frequency).clamp(0.0, 1.0)
        } else {
            f32::from(u8::from(t <= 0.0))
        };
        lf_boost *= match self.composite {
            BloomComposite::EnergyConserving => 1.0 - self.intensity,
            BloomComposite::Additive => 1.0,
        };
        (self.intensity + lf_boost) * high_pass_lq
    }

    fn threshold_buffer(&self, renderer: &Renderer) -> wgpu::Buffer {
        crate::upload::buffer(
            &renderer.device,
            &renderer.queue,
            "bloom threshold",
            bytemuck::bytes_of(&self.uniform().map(f32::to_le_bytes)),
            wgpu::BufferUsages::UNIFORM,
        )
    }

    /// Bevy's threshold precomputations: threshold, threshold − knee, 2 · knee, 0.25 / knee.
    fn uniform(&self) -> [f32; 4] {
        let knee = self.threshold * self.threshold_softness.clamp(0.0, 1.0);
        [
            self.threshold,
            self.threshold - knee,
            2.0 * knee,
            0.25 / (knee + 0.00001),
        ]
    }
}

impl Default for Bloom {
    /// [`Bloom::NATURAL`], as Bevy.
    fn default() -> Self {
        Self::NATURAL
    }
}

/// The format of the bloom chain on a device with `features`: Bevy's Rg11b10Ufloat where it is
/// renderable (`RG11B10UFLOAT_RENDERABLE`), else Rgba16Float, with twice the memory and finer
/// steps in a faint glow.
pub fn bloom_format(features: wgpu::Features) -> wgpu::TextureFormat {
    if features.contains(wgpu::Features::RG11B10UFLOAT_RENDERABLE) {
        wgpu::TextureFormat::Rg11b10Ufloat
    } else {
        HDR_FORMAT
    }
}

/// The bloom's layouts, created by the first viewport that turns bloom on, and its pipelines, each
/// compiled on its first draw, in a warm-up or in the background.
pub(super) struct BloomPipelines {
    /// The chain's format on this device ([`bloom_format`]).
    format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    draws: Lazy<BloomDraws>,
}

/// The bloom's draws: the first downsample ([`DOWNSAMPLE_FIRST`], and the next with the
/// threshold), the others ([`DOWNSAMPLE`]), and the upsamples ([`upsample_index`]).
struct BloomDraws {
    device: wgpu::Device,
    cache: Option<wgpu::PipelineCache>,
    shader: LazyModule,
    layout: wgpu::PipelineLayout,
    /// The chain's.
    format: wgpu::TextureFormat,
}

const DOWNSAMPLE_FIRST: usize = 0;
const DOWNSAMPLE: usize = 2;
const UPSAMPLE: usize = 3;

/// The upsample under `composite`, into a level or `into_frame`.
fn upsample_index(composite: BloomComposite, into_frame: bool) -> usize {
    let composite = match composite {
        BloomComposite::EnergyConserving => 0,
        BloomComposite::Additive => 1,
    };
    UPSAMPLE + 2 * usize::from(into_frame) + composite
}

impl Variants for BloomDraws {
    type Pipeline = wgpu::RenderPipeline;

    #[cfg(target_arch = "wasm32")]
    fn device(&self) -> &wgpu::Device {
        &self.device
    }

    fn len(&self) -> usize {
        UPSAMPLE + 4
    }

    fn create(&self, index: usize) -> wgpu::RenderPipeline {
        // Bevy's upsampling blend: the constant weighs the glow; alpha keeps the target's.
        let upsample_blend = |dst_factor| wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Constant,
                dst_factor,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let (label, entry, blend, format) = match index {
            0 | 1 => (
                "bloom downsample first",
                "downsample_first",
                None,
                self.format,
            ),
            DOWNSAMPLE => ("bloom downsample", "downsample", None, self.format),
            _ => {
                let index = index - UPSAMPLE;
                let factors = [wgpu::BlendFactor::OneMinusConstant, wgpu::BlendFactor::One];
                (
                    "bloom upsample",
                    "upsample",
                    Some(upsample_blend(factors[index % 2])),
                    [self.format, HDR_FORMAT][index / 2],
                )
            }
        };
        let threshold = index == DOWNSAMPLE_FIRST + 1;
        let constants = [("USE_THRESHOLD", f64::from(u8::from(threshold)))];
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: self.shader.get(&self.device),
                    entry_point: Some("fullscreen_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: self.shader.get(&self.device),
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: self.cache.as_ref(),
            })
    }
}

impl BloomPipelines {
    fn group(
        &self,
        device: &wgpu::Device,
        view: &wgpu::TextureView,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bloom"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let format = bloom_format(device.features());
        let shader = LazyModule::new("bloom", || include_str!("../shaders/bloom.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        Self {
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("bloom"),
                min_filter: wgpu::FilterMode::Linear,
                mag_filter: wgpu::FilterMode::Linear,
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                ..Default::default()
            }),
            draws: Lazy::of(BloomDraws {
                device: device.clone(),
                cache: cache.cloned(),
                shader,
                layout: pipeline_layout,
                format,
            }),
            format,
            layout,
        }
    }
}

impl Renderer {
    fn bloom_pipelines(&self) -> &BloomPipelines {
        self.bloom_pipelines
            .get_or_init(|| BloomPipelines::new(&self.device, self.pipeline_cache()))
    }

    /// The bloom's family of pipelines, if a viewport has turned bloom on.
    pub(super) fn bloom_draws(&self) -> Option<&dyn Compiles> {
        self.bloom_pipelines.get().map(|p| &p.draws as _)
    }
}

/// A viewport's bloom: its settings, the mip chain and the bind groups that read each level.
pub(super) struct BloomChain {
    settings: Bloom,
    texture: wgpu::Texture,
    /// One view per level, finest first.
    mips: Vec<wgpu::TextureView>,
    /// The first downsample's: the HDR frame.
    first_group: wgpu::BindGroup,
    /// Level `i`'s, read by the downsample into `i + 1` and the upsample into `i − 1` (or the
    /// frame).
    mip_groups: Vec<wgpu::BindGroup>,
    /// The blend constant of the upsample from level `i`.
    blend: Vec<f32>,
}

impl BloomChain {
    /// The chain for a scene rendered at `render` into `hdr_view`.
    pub(super) fn new(
        renderer: &Renderer,
        settings: Bloom,
        hdr_view: &wgpu::TextureView,
        render: (u32, u32),
    ) -> Self {
        let device = &renderer.device;
        let pipelines = renderer.bloom_pipelines();
        let (width, height) =
            settings.texture_size(render, device.limits().max_texture_dimension_2d);
        let mip_count = settings.mip_count();
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bloom"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: pipelines.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mips: Vec<_> = (0..mip_count)
            .map(|mip| {
                texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("bloom level"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let uniform = settings.threshold_buffer(renderer);
        let group = |view| pipelines.group(device, view, &uniform);
        let max_mip = (mip_count - 1) as f32;
        Self {
            first_group: group(hdr_view),
            mip_groups: mips.iter().map(group).collect(),
            blend: (0..mip_count)
                .map(|mip| settings.blend_factor(mip as f32, max_mip))
                .collect(),
            settings,
            texture,
            mips,
        }
    }

    /// Reuse the mip chain while its dimensions and HDR target still match.
    fn update(&mut self, renderer: &Renderer, settings: Bloom, hdr_view: &wgpu::TextureView) {
        if (settings.threshold, settings.threshold_softness)
            != (self.settings.threshold, self.settings.threshold_softness)
        {
            // Only the first downsample reads the threshold. Give it a new binding so an
            // already encoded frame keeps its original values even if submitted later.
            self.first_group = renderer.bloom_pipelines().group(
                &renderer.device,
                hdr_view,
                &settings.threshold_buffer(renderer),
            );
        }
        let max_mip = (self.blend.len() - 1) as f32;
        for (mip, factor) in self.blend.iter_mut().enumerate() {
            *factor = settings.blend_factor(mip as f32, max_mip);
        }
        self.settings = settings;
    }

    pub(super) fn settings(&self) -> Bloom {
        self.settings
    }

    /// The levels' sizes, finest first.
    fn mip_sizes(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let extent = self.texture.size();
        let dimension = self.texture.dimension();
        (0..self.mips.len() as u32).map(move |mip| {
            let size = extent.mip_level_size(mip, dimension);
            (size.width, size.height)
        })
    }

    /// Bytes of the chain's texture, every level.
    pub(super) fn memory(&self) -> u64 {
        let texel = u64::from(self.texture.format().block_copy_size(None).unwrap_or(8));
        self.mip_sizes()
            .map(|(w, h)| u64::from(w) * u64::from(h) * texel)
            .sum()
    }

    /// The pipelines its passes draw with, by their index in [`Renderer::bloom_draws`]: the first
    /// downsample, the others, the upsamples into a level and into the frame.
    pub(super) fn variants(&self) -> [usize; 4] {
        let composite = self.settings.composite;
        [
            DOWNSAMPLE_FIRST + usize::from(self.settings.threshold > 0.0),
            DOWNSAMPLE,
            upsample_index(composite, false),
            upsample_index(composite, true),
        ]
    }

    /// Records the downsamples and upsamples, ending in `hdr_view`: two timed spans,
    /// `bloom downsample` and `bloom upsample`, each over its passes. While a pipeline compiles in
    /// the background the frame goes without its glow.
    pub(super) fn encode<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &'a Renderer,
        hdr_view: &wgpu::TextureView,
        stamps: &Stamps<'a>,
        work: &mut super::EncodeWork,
    ) {
        let draws = &renderer.bloom_pipelines().draws;
        let asynchronous = renderer.async_pipelines();
        // Each one asked for, so that all start.
        let [first, downsample, upsample, composite] =
            self.variants().map(|i| draws.ready(i, asynchronous));
        let (Some(first), Some(downsample), Some(upsample), Some(composite)) =
            (first, downsample, upsample, composite)
        else {
            work.compiling += 1;
            return;
        };
        let n = self.mips.len();

        // Downsamples: the frame into level 0, then level i − 1 into level i.
        let span = stamps.pair();
        for mip in 0..n {
            let pass = begin(
                encoder,
                "bloom downsample",
                &self.mips[mip],
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                span_writes(span, mip == 0, mip + 1 == n),
            );
            let mut pass = TrackedPass::new(pass, work);
            if mip == 0 {
                pass.pipeline(first);
                pass.bind_group(0, Some(&self.first_group), &[]);
            } else {
                pass.pipeline(downsample);
                pass.bind_group(0, Some(&self.mip_groups[mip - 1]), &[]);
            }
            pass.draw(0..3, 0..1);
        }

        // Upsamples: level i into level i − 1, from the coarsest, then level 0 into the frame.
        let span = stamps.pair();
        for mip in (0..n).rev() {
            let target = if mip == 0 {
                hdr_view
            } else {
                &self.mips[mip - 1]
            };
            let pass = begin(
                encoder,
                "bloom upsample",
                target,
                wgpu::LoadOp::Load,
                span_writes(span, mip + 1 == n, mip == 0),
            );
            let mut pass = TrackedPass::new(pass, work);
            pass.pipeline(if mip == 0 { composite } else { upsample });
            pass.bind_group(0, Some(&self.mip_groups[mip]), &[]);
            let c = f64::from(self.blend[mip]);
            pass.raw().set_blend_constant(wgpu::Color {
                r: c,
                g: c,
                b: c,
                a: c,
            });
            pass.draw(0..3, 0..1);
        }
    }
}

/// The timestamp writes of one pass of a span over several: the span's begin on its first pass,
/// its end on its last.
fn span_writes(
    span: Option<(&wgpu::QuerySet, u32)>,
    first: bool,
    last: bool,
) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    let (query_set, i) = span?;
    (first || last).then_some(wgpu::RenderPassTimestampWrites {
        query_set,
        beginning_of_pass_write_index: first.then_some(i),
        end_of_pass_write_index: last.then_some(i + 1),
    })
}

fn begin<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &'static str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

impl Viewport {
    /// Turns HDR bloom on with `bloom`'s settings, or off with `None` (the default), freeing its
    /// mip chain (#233). It runs on the resolved HDR frame before tone mapping, at the render
    /// size ([`Viewport::set_render_scale`]); the overlay is drawn after tone mapping at the
    /// output size and never blooms. Settings take effect at the next [`Renderer::encode`].
    /// Editing the glow keeps the chain when the effective mip dimension is unchanged.
    pub fn set_bloom(&mut self, renderer: &Renderer, bloom: Option<Bloom>) {
        let Some(settings) = bloom else {
            self.bloom = None;
            return;
        };
        if let Some(chain) = &mut self.bloom {
            if chain.settings == settings {
                return;
            }
            if chain.settings.mip_dimension() == settings.mip_dimension() {
                chain.update(renderer, settings, &self.targets.hdr_view);
                return;
            }
        }
        self.bloom = Some(BloomChain::new(
            renderer,
            settings,
            &self.targets.hdr_view,
            (self.render_width, self.render_height),
        ));
    }

    /// The bloom [`Viewport::set_bloom`] set.
    pub fn bloom(&self) -> Option<Bloom> {
        self.bloom.as_ref().map(BloomChain::settings)
    }

    /// The sizes of the bloom chain's levels, finest first; empty without bloom.
    pub fn bloom_mip_sizes(&self) -> Vec<(u32, u32)> {
        self.bloom
            .as_ref()
            .map_or_else(Vec::new, |chain| chain.mip_sizes().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_factors_follow_bevy() {
        // Bevy's NATURAL at its 8 levels: the finest level blends at the intensity, the
        // coarse ones get the low-frequency boost.
        let b = Bloom::NATURAL;
        assert_eq!(b.mip_count(), 8);
        assert!((b.blend_factor(0.0, 7.0) - 0.15).abs() < 1e-6);
        let coarse = b.blend_factor(7.0, 7.0);
        assert!((coarse - (0.15 + 0.7 * 0.85)).abs() < 1e-5, "{coarse}");
        // Intensity 0 leaves the frame alone: the final blend is 0.
        let off = Bloom {
            intensity: 0.0,
            ..b
        };
        assert_eq!(off.blend_factor(0.0, 7.0), 0.0);
        // The high pass drops the coarsest levels.
        let high = Bloom {
            high_pass_frequency: 0.5,
            ..b
        };
        assert_eq!(high.blend_factor(7.0, 7.0), 0.0);
        // At frequency 0 it passes the frame's own level alone, and no NaN.
        let finest = Bloom {
            high_pass_frequency: 0.0,
            ..b
        };
        assert!((finest.blend_factor(0.0, 7.0) - 0.15).abs() < 1e-6);
        assert_eq!(finest.blend_factor(1.0, 7.0), 0.0);
    }

    #[test]
    fn chain_is_bounded() {
        let b = Bloom {
            max_mip_dimension: 100_000,
            ..Bloom::NATURAL
        };
        assert_eq!(b.mip_dimension(), 2048);
        assert_eq!(b.mip_count(), 10);
        assert_eq!(b.texture_size((3840, 2160), 8192), (3641, 2048));
        let small = Bloom {
            max_mip_dimension: 0,
            ..Bloom::NATURAL
        };
        assert_eq!(small.mip_count(), 1);
        assert_eq!(Bloom::NATURAL.texture_size((1920, 1080), 8192), (910, 512));
        // A very wide scene is held to the device's limit.
        assert_eq!(
            Bloom::NATURAL.texture_size((100_000, 10), 8192),
            (8192, 512)
        );
    }

    /// Energy: the energy-conserving composite moves the emissive light into a halo and keeps
    /// its total; the additive one adds the glow on top, in proportion to the intensity.
    #[test]
    fn energy_conserving_bloom_keeps_the_light_and_additive_adds_it() {
        use crate::{
            material::StandardMaterial,
            mesh::{MeshData, Shape},
            scene::*,
            world::{Instance, ShadowCasting, World},
        };
        use glam::{Mat4, Vec2, Vec3};
        let Ok(gpu) = crate::headless::Headless::new() else {
            eprintln!("skipped: no wgpu adapter");
            return;
        };
        let renderer = gpu.renderer();
        let mut world = World::new(renderer);
        let glow = world.add_material(&StandardMaterial {
            base_color: glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
            // About 0.5 exposed: below where tone mapping or the Karis average bend much.
            emissive: Vec3::splat(0.6),
            ..StandardMaterial::default()
        });
        let quad = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(1.0))));
        let instances = [Instance {
            mesh: quad,
            material: glow,
            world_from_local: Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2),
            skin: None,
            shadow: ShadowCasting::NONE,
            appearance: Default::default(),
            previous_world_from_local: None,
        }];
        let scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 0.0, 5.0),
                target: Vec3::ZERO,
                up: Vec3::Y,
                fov_y: 0.8,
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
                brightness: 0.0,
            },
            point_lights: Vec::new(),
            spot_lights: Vec::new(),
            shadow_maps: ShadowMapSizes::default(),
            environment: None,
            fog: None,
            overlay: Vec::new(),
            time: 0.0,
        };
        let frame = |bloom| {
            let mut viewport = Viewport::new(renderer, 192, 192);
            viewport.set_bloom(renderer, bloom);
            gpu.render(&mut viewport, &world, &scene, &instances)
                .unwrap();
            super::super::test_readback::hdr_pixels(&gpu, &viewport)
                .into_iter()
                .map(|c| c.dot(Vec3::new(0.2126, 0.7152, 0.0722)))
                .collect::<Vec<_>>()
        };
        let off = frame(None);
        let total = |l: &[f32]| l.iter().map(|&v| f64::from(v)).sum::<f64>();
        // Light outside the quad: the halo.
        let halo = |l: &[f32]| {
            l.iter()
                .zip(&off)
                .filter(|&(_, &o)| o < 1e-3)
                .map(|(&v, _)| f64::from(v))
                .sum::<f64>()
        };
        let e_off = total(&off);
        assert!(e_off > 100.0, "the quad is on screen: {e_off}");
        assert!(halo(&off) < 1e-3);

        let natural = frame(Some(Bloom::NATURAL));
        let e_natural = total(&natural);
        assert!(
            (e_natural - e_off).abs() < 0.03 * e_off,
            "energy conserving: {e_off} → {e_natural}"
        );
        // About 3 % of the light leaves a 45 px quad at the default 0.15.
        assert!(
            halo(&natural) > 0.02 * e_off,
            "halo {} of {e_off}",
            halo(&natural)
        );

        // A consumer can record a frame and change the look before submitting the encoder.
        // Both thresholds use the same shader, but only the first lets this quad bloom.
        let low_threshold = Bloom {
            threshold: 0.01,
            ..Bloom::EMISSIVE
        };
        let expected = frame(Some(low_threshold));
        assert!(expected != frame(Some(Bloom::EMISSIVE)));
        let mut viewport = Viewport::new(renderer, 192, 192);
        viewport.set_bloom(renderer, Some(low_threshold));
        renderer.prepare(&mut viewport, &world, &scene, &instances);
        let target = gpu.target(192, 192).create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        renderer.encode(&mut encoder, &viewport, &world, &target, None);
        viewport.set_bloom(renderer, Some(Bloom::EMISSIVE));
        gpu.queue.submit([encoder.finish()]);
        let recorded = super::super::test_readback::hdr_pixels(&gpu, &viewport);
        assert!(
            recorded
                .iter()
                .zip(expected)
                .all(|(c, l)| c.dot(Vec3::new(0.2126, 0.7152, 0.0722)) == l)
        );

        let additive = |intensity| {
            frame(Some(Bloom {
                intensity,
                composite: BloomComposite::Additive,
                ..Bloom::NATURAL
            }))
        };
        let (low, high) = (total(&additive(0.1)), total(&additive(0.3)));
        assert!(low > 1.05 * e_off, "additive adds light: {e_off} → {low}");
        assert!(
            high > low + 0.05 * e_off,
            "more with intensity: {low} → {high}"
        );
    }
}

#[cfg(test)]
mod update_work;
