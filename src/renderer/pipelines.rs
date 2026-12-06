//! Creates the renderer's fixed GPU state: bind group layouts, pipelines and samplers.

use super::{
    DEPTH_FORMAT, HDR_FORMAT, Renderer, SAMPLE_COUNT,
    textures::{load_lut, upload_cube},
    viewport::{OverlayVertex, Phase},
};
use crate::{
    particle_pass::ParticlePipelines,
    particle_sim::SimPipelines,
    scene::{Cubemap, Tonemapping},
    sky::SkyPipelines,
    world::streams,
};
use wgpu::util::DeviceExt;

const TONY_MC_MAPFACE_LUT: &[u8] = include_bytes!("../luts/tony_mc_mapface.ktx2");
const AGX_LUT: &[u8] = include_bytes!("../luts/AgX-default_contrast.ktx2");

/// Which faces a pipeline rasterises: bit 0 winds mirrored instances clockwise, bit 1 draws back
/// faces (double-sided materials).
pub(super) const FACE_VARIANTS: usize = 4;

pub(super) fn face_variant(mirrored: bool, double_sided: bool) -> usize {
    usize::from(mirrored) | usize::from(double_sided) << 1
}

/// Index into `Renderer::shadow_pipelines`, in the order `Renderer::new` creates them.
pub(super) fn shadow_pipeline_index(
    skinned: bool,
    local: bool,
    face: usize,
    masked: bool,
) -> usize {
    ((usize::from(skinned) * 2 + usize::from(local)) * FACE_VARIANTS + face) * 2
        + usize::from(masked)
}

/// Index into `Renderer::lit_pipelines`, in the order `Renderer::new` creates them.
pub(super) fn lit_pipeline_index(skinned: bool, face: usize, phase: Phase) -> usize {
    let phase = match phase {
        Phase::Opaque => 0,
        Phase::Mask => 1,
        _ => 2,
    };
    (usize::from(skinned) * FACE_VARIANTS + face) * 3 + phase
}

fn primitive(face: usize) -> wgpu::PrimitiveState {
    wgpu::PrimitiveState {
        front_face: if face & 1 != 0 {
            wgpu::FrontFace::Cw
        } else {
            wgpu::FrontFace::Ccw
        },
        cull_mode: (face & 2 == 0).then_some(wgpu::Face::Back),
        ..Default::default()
    }
}

fn stream(
    stride: usize,
    attributes: &'static [wgpu::VertexAttribute],
) -> Option<wgpu::VertexBufferLayout<'static>> {
    Some(wgpu::VertexBufferLayout {
        array_stride: stride as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes,
    })
}

/// Positions, normals and the surface attributes (see `world::streams`).
fn unskinned_streams() -> [Option<wgpu::VertexBufferLayout<'static>>; 3] {
    [
        stream(12, &streams::POSITIONS[..]),
        stream(12, &streams::NORMALS[..]),
        stream(
            std::mem::size_of::<crate::world::SurfaceVertex>(),
            &streams::SURFACE[..],
        ),
    ]
}

/// The unskinned streams plus the joints and weights.
fn skinned_streams() -> Vec<Option<wgpu::VertexBufferLayout<'static>>> {
    let mut streams_list = unskinned_streams().to_vec();
    streams_list.push(stream(
        std::mem::size_of::<crate::world::SkinVertex>(),
        &streams::SKIN[..],
    ));
    streams_list
}

/// Reverse Z everywhere: nearer is larger.
fn depth(write: bool) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}
/// The main-pass pipelines over `layout` and `shader`, indexed by [`lit_pipeline_index`]: the
/// reference path's (three bind groups) or `LightAssignment::Clustered`'s (a fourth for its
/// cluster tables), with `samples` per pixel (the main pass's [`SAMPLE_COUNT`]; 1 for the water
/// reflections, #228).
pub(super) fn lit_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    samples: u32,
) -> Vec<wgpu::RenderPipeline> {
    let (unskinned, skinned_buffers) = (unskinned_streams(), skinned_streams());
    let mut pipelines = Vec::new();
    for (skinned, face) in [false, true]
        .into_iter()
        .flat_map(|s| (0..FACE_VARIANTS).map(move |f| (s, f)))
    {
        for phase in [Phase::Opaque, Phase::Mask, Phase::Blend] {
            let blend = phase == Phase::Blend;
            let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if skinned {
                &skinned_buffers
            } else {
                &unskinned
            };
            pipelines.push(
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("lit"),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module: shader,
                        entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                        compilation_options: Default::default(),
                        buffers,
                    },
                    primitive: primitive(face),
                    // Blended fragments test depth but do not write it (Bevy).
                    depth_stencil: Some(depth(!blend)),
                    multisample: wgpu::MultisampleState {
                        count: samples,
                        ..Default::default()
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: shader,
                        entry_point: Some(if phase == Phase::Mask {
                            "lit_masked_fs"
                        } else {
                            "lit_fs"
                        }),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: blend.then_some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                }),
            );
        }
    }
    pipelines
}

/// The ambient occlusion prepass's pipelines (#232), indexed by `ssao::prepass_index`: the lit
/// vertex stages, single-sampled, writing depth and the world normal (Bevy's depth and normal
/// prepass). Group 1 is `empty_layout`: the prepass reads no lighting.
pub(super) fn prepass_pipelines(
    renderer: &Renderer,
    empty_layout: &wgpu::BindGroupLayout,
) -> Vec<wgpu::RenderPipeline> {
    let device = &renderer.device;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ssao prepass"),
        source: wgpu::ShaderSource::Wgsl(lit_source(include_str!("../shaders/lit.wgsl")).into()),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("ssao prepass"),
        bind_group_layouts: &[
            Some(&renderer.frame_layout),
            Some(empty_layout),
            Some(&renderer.material_layout),
        ],
        immediate_size: 0,
    });
    let (unskinned, skinned_buffers) = (unskinned_streams(), skinned_streams());
    let mut pipelines = Vec::new();
    for skinned in [false, true] {
        for face in 0..FACE_VARIANTS {
            for masked in [false, true] {
                let buffers: &[Option<wgpu::VertexBufferLayout<'_>>] = if skinned {
                    &skinned_buffers
                } else {
                    &unskinned
                };
                pipelines.push(
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("ssao prepass"),
                        layout: Some(&layout),
                        vertex: wgpu::VertexState {
                            module: &shader,
                            entry_point: Some(if skinned { "lit_skinned_vs" } else { "lit_vs" }),
                            compilation_options: Default::default(),
                            buffers,
                        },
                        primitive: primitive(face),
                        depth_stencil: Some(depth(true)),
                        multisample: wgpu::MultisampleState::default(),
                        fragment: Some(wgpu::FragmentState {
                            module: &shader,
                            entry_point: Some(if masked {
                                "prepass_masked_fs"
                            } else {
                                "prepass_fs"
                            }),
                            compilation_options: Default::default(),
                            targets: &[Some(wgpu::ColorTargetState {
                                format: super::ssao::NORMAL_FORMAT,
                                blend: None,
                                write_mask: wgpu::ColorWrites::ALL,
                            })],
                        }),
                        multiview_mask: None,
                        cache: None,
                    }),
                );
            }
        }
    }
    pipelines
}

/// The main pass's module: `lit` (`lit.wgsl`, or its clustered variant) followed by the water
/// surface's entry point (`water.wgsl`), which shades with its functions. Lit pipelines never
/// touch the water's bindings, so their layouts need not have them.
pub(super) fn lit_source(lit: &str) -> String {
    let water = include_str!("../shaders/water.wgsl");
    let volume = WATER_VOLUME_SOURCE;
    let mut out = String::with_capacity(lit.len() + water.len() + volume.len() + 2);
    out.push_str(lit);
    out.push('\n');
    out.push_str(water);
    out.push('\n');
    out.push_str(volume);
    out
}

/// The water volume's helpers (#230), which every module with `lit.wgsl` or `particles.wgsl`
/// appends once.
pub(crate) const WATER_VOLUME_SOURCE: &str = include_str!("../shaders/water_volume.wgsl");

/// The water part's pipelines over `layout` (the lit layout with the water lighting group as
/// group 1) and `shader` ([`lit_source`]), indexed by face variant: depth tested but not
/// written, writing the surface's whole colour (it reads what is behind it itself).
pub(super) fn water_pipelines(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> Vec<wgpu::RenderPipeline> {
    let buffers = unskinned_streams();
    (0..FACE_VARIANTS)
        .map(|face| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("water"),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module: shader,
                    entry_point: Some("lit_vs"),
                    compilation_options: Default::default(),
                    buffers: &buffers,
                },
                // Both faces: the underside is the surface seen from inside a water volume
                // (#230); without one `water_fs` discards it unless the material is double-sided.
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..primitive(face)
                },
                depth_stencil: Some(depth(false)),
                multisample: wgpu::MultisampleState {
                    count: SAMPLE_COUNT,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("water_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
        .collect()
}

/// The underwater part's fullscreen draws (#230, `water.wgsl`), in order: with dual-source
/// blending one draw per MSAA sample (the frame times the water's transmittance plus its
/// in-scattered light); without it the transmittance per sample, then the in-scattered light per
/// pixel.
pub(super) struct UnderwaterPipelines {
    pub(super) draws: Vec<wgpu::RenderPipeline>,
}

impl UnderwaterPipelines {
    /// Over the frame and water lighting groups (the water part's layout without a material),
    /// on the reference path's module: the draws loop over no local lights, so clustered
    /// viewports use them too.
    fn new(renderer: &Renderer) -> Self {
        let device = &renderer.device;
        let dual = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        let mut source = lit_source(include_str!("../shaders/lit.wgsl"));
        if dual {
            source = format!(
                "enable dual_source_blending;\n{source}\n{}",
                include_str!("../shaders/underwater_dual.wgsl")
            );
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("underwater"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("underwater"),
            bind_group_layouts: &[
                Some(&renderer.frame_layout),
                Some(&renderer.water_lighting_layout),
            ],
            immediate_size: 0,
        });
        let pipeline = |entry_point: &str, src_factor, dst_factor| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("underwater"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("underwater_vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                // The depth is attached read-only, so the draws read it as a texture.
                depth_stencil: Some(wgpu::DepthStencilState {
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    ..depth(false)
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLE_COUNT,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor,
                                dst_factor,
                                operation: wgpu::BlendOperation::Add,
                            },
                            // The frame's alpha stays.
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
                cache: None,
            })
        };
        use wgpu::BlendFactor::{One, Src, Src1, Zero};
        let draws = if dual {
            vec![pipeline("underwater_dual_fs", One, Src1)]
        } else {
            vec![
                pipeline("underwater_transmit_fs", Zero, Src),
                pipeline("underwater_scatter_fs", One, One),
            ]
        };
        Self { draws }
    }
}

impl Renderer {
    /// The underwater part's pipelines, compiled by the first frame that looks from inside a
    /// water volume.
    pub(super) fn underwater_pipelines(&self) -> &UnderwaterPipelines {
        self.underwater_pipelines
            .get_or_init(|| UnderwaterPipelines::new(self))
    }
}

/// Group 1 of the water part: the lighting group's `entries` plus the scene depth (binding 11,
/// multisampled), the resolved scene colour (12) and the water reflections (14, 15; #228).
pub(super) fn water_lighting_entries(
    entries: &[wgpu::BindGroupLayoutEntry],
) -> Vec<wgpu::BindGroupLayoutEntry> {
    let mut out = entries.to_vec();
    out.extend([
        wgpu::BindGroupLayoutEntry {
            binding: 11,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: true,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 12,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        // The water reflections (#228): one layer per plane, and their linear sampler.
        wgpu::BindGroupLayoutEntry {
            binding: 14,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: 15,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ]);
    out
}

/// The tone-mapping pipeline: the shader's `METHOD` constant, plus 3 for a scene rendered below
/// the output's size (#203).
pub(super) fn tonemap_index(t: Tonemapping, scaled: bool) -> usize {
    3 * usize::from(scaled)
        + match t {
            Tonemapping::AcesFitted => 0,
            Tonemapping::TonyMcMapface => 1,
            Tonemapping::AgX => 2,
        }
}

impl Renderer {
    /// Creates the pipelines on the consumer's device for frames written to `color_format` (tone
    /// mapped; an sRGB format encodes the output) and uploads the tone-mapping LUTs. Unclipped
    /// sun shadow depth uses `DEPTH_CLIP_CONTROL` where the device has it enabled; the sky
    /// blends with `DUAL_SOURCE_BLENDING` where enabled (as Bevy does) and needs
    /// `FLOAT32_FILTERABLE`.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        color_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lit"),
            source: wgpu::ShaderSource::Wgsl(
                lit_source(include_str!("../shaders/lit.wgsl")).into(),
            ),
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Every skinned instance's joint palette (Bevy `joint_matrices`).
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let cube = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        };
        // Main pass: lights, shadow maps and the environment map.
        let lighting_entries = [
            cube(3),
            cube(4),
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::CubeArray,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                // The blocker search's depth sampler: linear natively (Bevy's). WebGPU rejects a
                // filtering sampler on a depth texture, so the browser point-samples it.
                ty: wgpu::BindingType::Sampler(if cfg!(target_arch = "wasm32") {
                    wgpu::SamplerBindingType::NonFiltering
                } else {
                    wgpu::SamplerBindingType::Filtering
                }),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // The screen-space ambient occlusion (#232), loaded per pixel; a 1×1 texture the
            // shader never reads while it is off.
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ];
        let lighting_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lighting"),
            entries: &lighting_entries,
        });
        // The water part's group 1: the same plus the scene depth and colour behind the surface.
        let water_lighting_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("water lighting"),
                entries: &water_lighting_entries(&lighting_entries),
            });
        // A material: its uniform, then six texture/sampler pairs (base colour, emissive,
        // metallic-roughness, occlusion, normal map, wear mask).
        let mut material_entries = vec![wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        for i in 0..6 {
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 1 + 2 * i,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            material_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2 + 2 * i,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material"),
            entries: &material_entries,
        });
        // A shadow pass picks its view's matrix through a dynamic offset.
        let shadow_view_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("shadow view"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(64),
                    },
                    count: None,
                }],
            });
        let (unskinned_streams, skinned_streams) = (unskinned_streams(), skinned_streams());
        let vertex_streams = |skinned: bool| -> &[Option<wgpu::VertexBufferLayout<'_>>] {
            if skinned {
                &skinned_streams
            } else {
                &unskinned_streams
            }
        };

        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("shadow"),
                bind_group_layouts: &[
                    Some(&frame_layout),
                    Some(&shadow_view_layout),
                    Some(&material_layout),
                ],
                immediate_size: 0,
            });
        // An opaque caster's shadow reads only its positions (and joints and weights): no material
        // group, and the normal and surface streams' slots left empty (#174).
        let opaque_shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("opaque shadow"),
            bind_group_layouts: &[Some(&frame_layout), Some(&shadow_view_layout)],
            immediate_size: 0,
        });
        let opaque_streams = |skinned: bool| -> Vec<Option<wgpu::VertexBufferLayout<'_>>> {
            let all = vertex_streams(skinned);
            let mut streams_list = vec![all[0].clone(), None, None];
            streams_list.extend(all[3..].iter().cloned());
            streams_list
        };
        // Unclipped depth like Bevy's directional shadow views: natively where the device has
        // `DEPTH_CLIP_CONTROL`, else clamped in a fragment shader (see `lit.wgsl`).
        let unclipped_depth = device
            .features()
            .contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        let mut shadow_pipelines = Vec::new();
        for (skinned, local) in [(false, false), (false, true), (true, false), (true, true)] {
            for face in 0..FACE_VARIANTS {
                for masked in [false, true] {
                    let emulated = !local && !unclipped_depth;
                    let fragment = match (emulated, masked) {
                        (false, false) => None,
                        (false, true) => Some("shadow_masked_fs"),
                        (true, false) => Some("shadow_emulated_fs"),
                        (true, true) => Some("shadow_emulated_masked_fs"),
                    };
                    let opaque = opaque_streams(skinned);
                    shadow_pipelines.push(device.create_render_pipeline(
                        &wgpu::RenderPipelineDescriptor {
                            label: Some(if local { "local shadow" } else { "sun shadow" }),
                            layout: Some(if masked {
                                &shadow_pipeline_layout
                            } else {
                                &opaque_shadow_layout
                            }),
                            vertex: wgpu::VertexState {
                                module: &shader,
                                entry_point: Some(match (masked, emulated, skinned) {
                                    (true, false, false) => "shadow_vs",
                                    (true, true, false) => "shadow_emulated_vs",
                                    (true, false, true) => "shadow_skinned_vs",
                                    (true, true, true) => "shadow_emulated_skinned_vs",
                                    (false, false, false) => "shadow_opaque_vs",
                                    (false, true, false) => "shadow_opaque_emulated_vs",
                                    (false, false, true) => "shadow_opaque_skinned_vs",
                                    (false, true, true) => "shadow_opaque_emulated_skinned_vs",
                                }),
                                compilation_options: Default::default(),
                                buffers: if masked {
                                    vertex_streams(skinned)
                                } else {
                                    &opaque
                                },
                            },
                            primitive: wgpu::PrimitiveState {
                                unclipped_depth: !local && unclipped_depth,
                                ..primitive(face)
                            },
                            depth_stencil: Some(depth(true)),
                            multisample: wgpu::MultisampleState::default(),
                            fragment: fragment.map(|entry_point| wgpu::FragmentState {
                                module: &shader,
                                entry_point: Some(entry_point),
                                compilation_options: Default::default(),
                                targets: &[],
                            }),
                            multiview_mask: None,
                            cache: None,
                        },
                    ));
                }
            }
        }

        let lit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lit"),
            bind_group_layouts: &[
                Some(&frame_layout),
                Some(&lighting_layout),
                Some(&material_layout),
            ],
            immediate_size: 0,
        });
        let lit_pipelines = lit_pipelines(device, &lit_pipeline_layout, &shader, SAMPLE_COUNT);
        let water_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("water"),
                bind_group_layouts: &[
                    Some(&frame_layout),
                    Some(&water_lighting_layout),
                    Some(&material_layout),
                ],
                immediate_size: 0,
            });
        let water_pipelines = water_pipelines(device, &water_pipeline_layout, &shader);

        let tonemap_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/tonemap.wgsl"));
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap"),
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
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let tonemap_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tonemap"),
                bind_group_layouts: &[Some(&tonemap_layout)],
                immediate_size: 0,
            });
        // Per operator, at the output's size and then scaled (`tonemap_index`).
        let tonemap_pipelines = std::array::from_fn(|i| {
            let constants = [("METHOD", (i % 3) as f64)];
            let (vs, fs) = if i < 3 {
                ("tonemap_vs", "tonemap_fs")
            } else {
                ("tonemap_scaled_vs", "tonemap_scaled_fs")
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tonemap"),
                layout: Some(&tonemap_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &tonemap_shader,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &tonemap_shader,
                    entry_point: Some(fs),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    targets: &[Some(HDR_FORMAT.into())],
                }),
                multiview_mask: None,
                cache: None,
            })
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("blit"),
                    bind_group_layouts: &[Some(&blit_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &tonemap_shader,
                entry_point: Some("tonemap_vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tonemap_shader,
                entry_point: Some("blit_fs"),
                compilation_options: Default::default(),
                targets: &[Some(color_format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        // The particle pass's texture layout doubles as the overlay image's: the world builds one
        // bind group per texture for both.
        let particles = ParticlePipelines::new(device, &frame_layout, &lighting_layout);
        let overlay_shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/overlay.wgsl"));
        let overlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(
                &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("overlay"),
                    bind_group_layouts: &[Some(&particles.texture_layout)],
                    immediate_size: 0,
                }),
            ),
            vertex: wgpu::VertexState {
                module: &overlay_shader,
                entry_point: Some("overlay_vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<OverlayVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x2, 1 => Float32x4, 2 => Float32x2, 3 => Float32x4, 4 => Float32x2
                    ],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &overlay_shader,
                entry_point: Some("overlay_fs"),
                compilation_options: Default::default(),
                // Bevy UI's blending: straight alpha, source-over.
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        // Bevy's tone-mapping LUT sampler: trilinear, clamped.
        let lut_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tonemapping lut"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Hardware 2×2 PCF; the Gaussian filter combines 9 of these taps.
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sun shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });
        let shadow_blocker_filter = if cfg!(target_arch = "wasm32") {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        };
        let shadow_linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow linear"),
            mag_filter: shadow_blocker_filter,
            min_filter: shadow_blocker_filter,
            ..Default::default()
        });

        // Bevy `ImageSamplerDescriptor::linear()`.
        let environment_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("environment map"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let no_environment = upload_cube(
            device,
            queue,
            &Cubemap {
                size: 1,
                format: wgpu::TextureFormat::Rgba16Float,
                levels: vec![vec![0; 6 * 8]],
            },
        );

        Self {
            device: device.clone(),
            queue: queue.clone(),
            frame_layout,
            shadow_view_layout,
            lighting_layout,
            water_lighting_layout,
            material_layout,
            tonemap_layout,
            blit_layout,
            blit_pipeline,
            overlay_pipeline,
            shadow_pipelines,
            lit_pipelines,
            water_pipelines,
            tonemap_pipelines,
            shadow_sampler,
            shadow_linear_sampler,
            environment_sampler,
            no_environment,
            tony_mc_mapface_lut: load_lut(device, queue, TONY_MC_MAPFACE_LUT),
            agx_lut: load_lut(device, queue, AGX_LUT),
            lut_sampler,
            sky: SkyPipelines::new(device, queue),
            particles,
            sim: SimPipelines::new(device),
            clustered_pipelines: std::sync::OnceLock::new(),
            bloom_pipelines: std::sync::OnceLock::new(),
            ssao_format: std::sync::OnceLock::new(),
            ssao_pipelines: std::sync::OnceLock::new(),
            underwater_pipelines: std::sync::OnceLock::new(),
            no_ambient_occlusion: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no ambient occlusion"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::R32Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &1f32.to_le_bytes(),
                )
                .create_view(&Default::default()),
            no_transmittance: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no transmittance"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &[0; 8],
                )
                .create_view(&Default::default()),
            no_reflection: device
                .create_texture_with_data(
                    queue,
                    &wgpu::TextureDescriptor {
                        label: Some("no water reflection"),
                        size: wgpu::Extent3d::default(),
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba16Float,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    wgpu::util::TextureDataOrder::LayerMajor,
                    &[0; 8],
                )
                .create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                }),
            reflection_pipelines: std::sync::OnceLock::new(),
        }
    }
}
