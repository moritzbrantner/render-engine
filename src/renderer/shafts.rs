//! Volumetric light shafts (#279, `light_shafts.wgsl`): the height fog's sun glow ray-marched
//! through the sun's shadow cascades over the first `HeightFog::shaft_distance` metres of each
//! view ray, at full or half the render resolution, then added to the resolved HDR frame with a
//! depth-aware upsample and blur. Two fullscreen passes after the main pass (and the soft
//! particles), before bloom: `light shafts` into the viewport's march target and `light shafts
//! composite` into the frame.

use super::{
    HDR_FORMAT, Renderer, Viewport, bindings::TrackedPass, encode::Stamps, pipelines::lit_source,
};
use crate::height_fog::LightShafts;

/// What the march writes: the in-scattered light (rgb) and the view distance it reached (a).
const MARCH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The march and the composite, over the frame group and the water part's lighting layout (its
/// scene depth, and the march's target where the water reads the scene colour), on the
/// reference path's module.
pub(super) struct ShaftsPipelines {
    march: wgpu::RenderPipeline,
    composite: wgpu::RenderPipeline,
}

impl ShaftsPipelines {
    /// Over a main pass of `samples` per pixel (#356), whose depth they read.
    fn new(renderer: &Renderer, samples: u32) -> Self {
        let device = &renderer.device;
        let cache = renderer.pipeline_cache();
        let source = super::msaa::source_for(
            &format!(
                "{}\n{}",
                lit_source(include_str!("../shaders/lit.wgsl")),
                include_str!("../shaders/light_shafts.wgsl")
            ),
            samples,
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light shafts"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("light shafts"),
            bind_group_layouts: &[
                Some(&renderer.frame_layout),
                Some(renderer.water_lighting_layout(samples)),
            ],
            immediate_size: 0,
        });
        let pipeline = |entry_point: &str, format, blend| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("light shafts"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("shafts_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache,
            })
        };
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            // The frame's alpha stays.
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        Self {
            march: pipeline("shafts_march_fs", MARCH_FORMAT, None),
            composite: pipeline("shafts_composite_fs", HDR_FORMAT, Some(add)),
        }
    }
}

impl Renderer {
    /// The light shafts' pipelines over a main pass of `samples` per pixel, compiled by the
    /// first frame that draws them.
    pub(super) fn shafts_pipelines(&self, samples: u32) -> &ShaftsPipelines {
        self.shafts_pipelines[usize::from(samples == 1)]
            .get_or_init(|| ShaftsPipelines::new(self, samples))
    }

    /// Light shafts (#279): while they draw, the viewport's march target at the mode's size and
    /// the two passes' lighting groups (rebuilt with the lighting group); dropped when they do
    /// not.
    pub(super) fn prepare_shafts(&self, viewport: &mut Viewport, on: bool, lighting_dirty: bool) {
        if !on {
            viewport.shafts = None;
            return;
        }
        let mode = viewport.light_shafts;
        let scale = mode.scale();
        let size = (
            viewport.render_width.div_ceil(scale),
            viewport.render_height.div_ceil(scale),
        );
        if viewport
            .shafts
            .as_ref()
            .is_none_or(|s| s.mode != mode || s.size != size)
        {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("light shafts"),
                size: wgpu::Extent3d {
                    width: size.0,
                    height: size.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: MARCH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            viewport.work.allocations += 1;
            viewport.shafts = Some(ShaftsPart {
                mode,
                size,
                samples: viewport.targets.samples,
                view: texture.create_view(&Default::default()),
                march_group: None,
                composite_group: None,
            });
        }
        let part = viewport.shafts.as_ref().expect("made above");
        if !lighting_dirty && part.march_group.is_some() {
            return;
        }
        let group = |label, scene: &wgpu::TextureView| {
            self.lighting_group_with(
                viewport,
                self.water_lighting_layout(viewport.targets.samples),
                label,
                &[
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: wgpu::BindingResource::TextureView(&viewport.targets.depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: wgpu::BindingResource::TextureView(scene),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: wgpu::BindingResource::TextureView(&self.no_reflection),
                    },
                    wgpu::BindGroupEntry {
                        binding: 15,
                        resource: wgpu::BindingResource::Sampler(&self.lut_sampler),
                    },
                ],
            )
        };
        // The march reads no scene colour: a 1² placeholder takes its binding.
        let march = group("light shafts march", &self.no_transmittance);
        let composite = group("light shafts composite", &part.view);
        let part = viewport.shafts.as_mut().expect("made above");
        part.march_group = Some(march);
        part.composite_group = Some(composite);
    }
}

/// A viewport's light shafts while they draw.
pub(super) struct ShaftsPart {
    mode: LightShafts,
    size: (u32, u32),
    /// The main pass's samples per pixel, whose depth the shafts read (#356).
    samples: u32,
    /// The march's target, `size` texels.
    view: wgpu::TextureView,
    march_group: Option<wgpu::BindGroup>,
    composite_group: Option<wgpu::BindGroup>,
}

impl ShaftsPart {
    /// Records the march into its target, then its composite into `hdr_view`: two timed passes.
    pub(super) fn encode<'a>(
        &'a self,
        encoder: &mut wgpu::CommandEncoder,
        renderer: &'a Renderer,
        frame_group: &'a wgpu::BindGroup,
        hdr_view: &wgpu::TextureView,
        stamps: &Stamps<'a>,
        work: &mut super::EncodeWork,
    ) {
        let pipelines = renderer.shafts_pipelines(self.samples);
        for (label, view, load, pipeline, group) in [
            (
                "light shafts",
                &self.view,
                wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                &pipelines.march,
                &self.march_group,
            ),
            (
                "light shafts composite",
                hdr_view,
                wgpu::LoadOp::Load,
                &pipelines.composite,
                &self.composite_group,
            ),
        ] {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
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
                timestamp_writes: stamps.render(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = TrackedPass::new(pass, work);
            pass.pipeline(pipeline);
            pass.bind_group(0, Some(frame_group), &[]);
            pass.bind_group(1, group.as_ref(), &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
