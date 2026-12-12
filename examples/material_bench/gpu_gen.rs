//! GPU generation of procedural materials, evaluated against the prebuilt KTX2 path (#214):
//! asset-tooling's `stone` family ported to WGSL (`stone.wgsl`), run as fragment passes that write
//! the same base colour, normal and ORM maps the CPU generator bakes into the kit, with a mip
//! chain, and the same function evaluated per screen pixel. Shared by the native
//! `material_bench --gpu-gen` and the browser's WebGPU page; the WebGL 2 page runs the same WGSL
//! translated by naga. A prototype for the evaluation: no engine API, no game uses it.
#![allow(dead_code)] // The native and the browser benches each use a part.

use render_engine::{
    material::{Sampler, TextureData},
    wgpu::{self, util::DeviceExt},
};
use serde_json::{Value as Json, json};

/// The materials the port covers: the kit's two `stone` presets.
pub const KEYS: [&str; 2] = ["procedural.stone.rock", "procedural.stone.cobble"];
/// Map sizes, with the kit variant whose three maps are all at that size.
pub const SIZES: [(u32, &str); 2] = [(1024, "1024"), (2048, "2048-normal")];
/// The maps compared, as the kit's descriptor names them.
pub const MAPS: [&str; 3] = ["baseColor", "normal", "orm"];
pub const SHADER: &str = include_str!("stone.wgsl");
/// The per-pixel evaluation's view, the benchmark's.
pub const EVAL_SIZE: (u32, u32) = (1280, 720);
/// Timestamp queries a generation writes: generate, normal, mips (begin and end each).
pub const QUERIES: u32 = 6;

/// `key`'s preset at `size` from the kit's descriptor, as `stone.wgsl`'s `Params` (80 bytes).
pub fn params(descriptor: &Json, key: &str, size: u32) -> Vec<u8> {
    let m = descriptor["materials"]
        .as_array()
        .expect("materials")
        .iter()
        .find(|m| m["key"] == key)
        .unwrap_or_else(|| panic!("the descriptor has no {key}"));
    let preset = &m["preset"];
    assert_eq!(
        preset["family"], "stone",
        "{key}: the port covers the stone family"
    );
    let p = &preset["params"];
    let num = |k: &str| p[k].as_f64().unwrap_or_else(|| panic!("{key}: {k}")) as f32;
    let rgb = |k: &str| {
        let hex = p[k].as_str().expect("a colour");
        let byte = |i: usize| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex") as f64 / 255.0;
        [byte(1) as f32, byte(3) as f32, byte(5) as f32]
    };
    let pattern = match p["pattern"].as_str() {
        Some("cobble") => 0u32,
        Some("rock") => 1,
        Some("slate") => 2,
        other => panic!("{key}: pattern {other:?}"),
    };
    let seed = preset["seed"].as_u64().expect("seed") as u32;
    let stream =
        hash_kernels::derive_key(seed.into(), b"asset-tooling/procedural-materials", b"stone")
            as u32;
    let percentiles = &m["heightPercentiles"][size.to_string()];
    let low = percentiles["low"].as_u64().expect("low height percentile") as u32;
    let high = percentiles["high"]
        .as_u64()
        .expect("high height percentile") as u32;
    let [r, g, b] = rgb("colour");
    let [gr, gg, gb] = rgb("gapColour");
    let mut out = Vec::with_capacity(80);
    for v in [size, stream, pattern, low] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        num("cells"),
        num("gap"),
        num("rounding"),
        num("cracks"),
        num("layers"),
        num("variation"),
        num("moss"),
        num("roughness"),
        r,
        g,
        b,
        num("normalStrength"),
        gr,
        gg,
        gb,
        high.saturating_sub(low).max(1) as f32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// The pipelines, made once per device (the shader compiles here).
pub struct Generator {
    generate: wgpu::RenderPipeline,
    normal: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    down_srgb: wgpu::RenderPipeline,
    down_normal: wgpu::RenderPipeline,
    evaluate: wgpu::RenderPipeline,
    uniform_layout: wgpu::BindGroupLayout,
    height_layout: wgpu::BindGroupLayout,
    down_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

/// A generated material: the three maps with their full mip chains, as the engine samples them.
pub struct Maps {
    pub size: u32,
    pub levels: u32,
    /// `Rgba8Unorm`, sampled through an `Rgba8UnormSrgb` view.
    pub base_color: wgpu::Texture,
    pub normal: wgpu::Texture,
    pub orm: wgpu::Texture,
    /// Only while generating: the height the normal is taken from.
    pub height: wgpu::Texture,
}

impl Maps {
    /// Bytes of the three maps' mip chains (RGBA8), what stays resident.
    pub fn resident_bytes(&self) -> u64 {
        3 * mip_bytes(self.size, self.levels, 4)
    }
    /// Bytes held only during generation: the f32 height.
    pub fn transient_bytes(&self) -> u64 {
        u64::from(self.size) * u64::from(self.size) * 4
    }
    pub fn textures(&self) -> [&wgpu::Texture; 3] {
        [&self.base_color, &self.normal, &self.orm]
    }
}

/// Bytes of a square mip chain of `levels` levels at `texel` bytes a texel.
pub fn mip_bytes(size: u32, levels: u32, texel: u64) -> u64 {
    (0..levels)
        .map(|l| u64::from((size >> l).max(1)).pow(2) * texel)
        .sum()
}

fn full_screen(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::BindGroupLayout,
    entry: &str,
    formats: &[wgpu::TextureFormat],
) -> wgpu::RenderPipeline {
    let targets: Vec<Option<wgpu::ColorTargetState>> = formats
        .iter()
        .map(|f| Some(wgpu::ColorTargetState::from(*f)))
        .collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(entry),
        layout: Some(
            &device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            }),
        ),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_full"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

const UNIFORM: wgpu::BindGroupLayoutEntry = wgpu::BindGroupLayoutEntry {
    binding: 0,
    visibility: wgpu::ShaderStages::FRAGMENT,
    ty: wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    },
    count: None,
};

const fn texture(filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    targets: &[&wgpu::TextureView],
    timestamps: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    let attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = targets
        .iter()
        .map(|view| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: timestamps,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

fn stamps(
    query_set: Option<&wgpu::QuerySet>,
    begin: Option<u32>,
    end: Option<u32>,
) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
    query_set.map(|query_set| wgpu::RenderPassTimestampWrites {
        query_set,
        beginning_of_pass_write_index: begin,
        end_of_pass_write_index: end,
    })
}

impl Generator {
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stone generator"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform_layout = layout(device, "generate", &[UNIFORM]);
        let height_layout = layout(device, "normal", &[UNIFORM, texture(false)]);
        let down_layout = layout(
            device,
            "down",
            &[
                texture(true),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        );
        use wgpu::TextureFormat::{R32Float, Rgba8Unorm, Rgba8UnormSrgb};
        Self {
            generate: full_screen(
                device,
                &module,
                &uniform_layout,
                "fs_generate",
                &[Rgba8Unorm, Rgba8Unorm, R32Float],
            ),
            normal: full_screen(device, &module, &height_layout, "fs_normal", &[Rgba8Unorm]),
            down: full_screen(device, &module, &down_layout, "fs_down", &[Rgba8Unorm]),
            down_srgb: full_screen(device, &module, &down_layout, "fs_down", &[Rgba8UnormSrgb]),
            down_normal: full_screen(
                device,
                &module,
                &down_layout,
                "fs_down_normal",
                &[Rgba8Unorm],
            ),
            evaluate: full_screen(
                device,
                &module,
                &uniform_layout,
                "fs_evaluate",
                &[Rgba8Unorm],
            ),
            uniform_layout,
            height_layout,
            down_layout,
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("mip down"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    fn uniforms(&self, device: &wgpu::Device, params: &[u8]) -> wgpu::Buffer {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("stone params"),
            contents: params,
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// Encodes the generation of the material `params` describes (its size is in them): the
    /// generate and normal passes, then each map's mip chain. `query_set` takes [`QUERIES`]
    /// timestamps from `first`.
    pub fn generate(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        params: &[u8],
        timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) -> Maps {
        let size = u32::from_le_bytes(params[0..4].try_into().unwrap());
        let levels = size.ilog2() + 1;
        let texture = |label, format, mips, view_formats: &[wgpu::TextureFormat]| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats,
            })
        };
        use wgpu::TextureFormat::{R32Float, Rgba8Unorm, Rgba8UnormSrgb};
        let maps = Maps {
            size,
            levels,
            base_color: texture("base colour", Rgba8Unorm, levels, &[Rgba8UnormSrgb]),
            normal: texture("normal", Rgba8Unorm, levels, &[]),
            orm: texture("orm", Rgba8Unorm, levels, &[]),
            height: texture("height", R32Float, 1, &[]),
        };
        let level = |t: &wgpu::Texture, mip: u32, format: Option<wgpu::TextureFormat>| {
            t.create_view(&wgpu::TextureViewDescriptor {
                format,
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let uniforms = self.uniforms(device, params);
        let query_set = timestamps.map(|(q, _)| q);
        let first = timestamps.map_or(0, |(_, f)| f);

        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("generate"),
            layout: &self.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        {
            let views = [
                level(&maps.base_color, 0, None),
                level(&maps.orm, 0, None),
                level(&maps.height, 0, None),
            ];
            let mut p = pass(
                encoder,
                "generate",
                &views.each_ref(),
                stamps(query_set, Some(first), Some(first + 1)),
            );
            p.set_pipeline(&self.generate);
            p.set_bind_group(0, &group, &[]);
            p.draw(0..3, 0..1);
        }
        let height_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("normal"),
            layout: &self.height_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&level(&maps.height, 0, None)),
                },
            ],
        });
        {
            let view = level(&maps.normal, 0, None);
            let mut p = pass(
                encoder,
                "normal",
                &[&view],
                stamps(query_set, Some(first + 2), Some(first + 3)),
            );
            p.set_pipeline(&self.normal);
            p.set_bind_group(0, &height_group, &[]);
            p.draw(0..3, 0..1);
        }
        let chains = [
            (&maps.base_color, &self.down_srgb, Some(Rgba8UnormSrgb)),
            (&maps.normal, &self.down_normal, None),
            (&maps.orm, &self.down, None),
        ];
        let total = chains.len() as u32 * (levels - 1);
        let mut n = 0;
        for (texture, pipeline, format) in chains {
            for mip in 1..levels {
                let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("down"),
                    layout: &self.down_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&level(
                                texture,
                                mip - 1,
                                format,
                            )),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                let view = level(texture, mip, format);
                let ts = stamps(
                    query_set,
                    (n == 0).then_some(first + 4),
                    (n + 1 == total).then_some(first + 5),
                );
                let mut p = pass(
                    encoder,
                    "mip",
                    &[&view],
                    ts.filter(|t| {
                        t.beginning_of_pass_write_index.is_some()
                            || t.end_of_pass_write_index.is_some()
                    }),
                );
                p.set_pipeline(pipeline);
                p.set_bind_group(0, &group, &[]);
                p.draw(0..3, 0..1);
                n += 1;
            }
        }
        maps
    }

    /// Encodes the per-pixel evaluation of `params`'s material over an [`EVAL_SIZE`] target.
    pub fn evaluate(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        params: &[u8],
        target: &wgpu::TextureView,
        timestamps: Option<(&wgpu::QuerySet, u32)>,
    ) {
        let uniforms = self.uniforms(device, params);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("evaluate"),
            layout: &self.uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        let mut p = pass(
            encoder,
            "evaluate",
            &[target],
            timestamps.map(|(query_set, first)| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(first),
                end_of_pass_write_index: Some(first + 1),
            }),
        );
        p.set_pipeline(&self.evaluate);
        p.set_bind_group(0, &group, &[]);
        p.draw(0..3, 0..1);
    }
}

/// The per-pixel evaluation's target.
pub fn eval_target(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("evaluate"),
        size: wgpu::Extent3d {
            width: EVAL_SIZE.0,
            height: EVAL_SIZE.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// Read a staging buffer after its copy was submitted.
pub fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let bytes = buffer
        .slice(..)
        .get_mapped_range()
        .expect("mapped")
        .to_vec();
    buffer.unmap();
    bytes
}

/// A level of a generated RGBA8 map being copied out.
pub struct Readback {
    pub buffer: wgpu::Buffer,
    pub width: u32,
    pub height: u32,
    row: u32,
}

impl Readback {
    /// The level's texels, rows top first, without the copy's row padding.
    pub fn texels(&self, mapped: &[u8]) -> Vec<u8> {
        (0..self.height)
            .flat_map(|y| {
                let at = (y * self.row) as usize;
                mapped[at..at + self.width as usize * 4].iter().copied()
            })
            .collect()
    }
}

/// Encodes copies of `texture`'s `levels` (each level of an RGBA8 map) into mappable buffers.
pub fn read_levels(
    device: &wgpu::Device,
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    levels: std::ops::Range<u32>,
) -> Vec<Readback> {
    levels
        .map(|mip| {
            let (width, height) = (
                (texture.width() >> mip).max(1),
                (texture.height() >> mip).max(1),
            );
            let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("generated readback"),
                size: u64::from(row * height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: mip,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: None,
                    },
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            Readback {
                buffer,
                width,
                height,
                row,
            }
        })
        .collect()
}

/// Read-back levels as the engine's `TextureData` (for drawing the generated maps through
/// `World::add_texture`, which takes texels: the engine cannot adopt a texture made elsewhere).
pub fn texture_data(levels: Vec<Vec<u8>>, size: u32, srgb: bool) -> TextureData {
    TextureData {
        width: size,
        height: size,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// How far `a` is from `b` (RGBA8 texels of the same image), over the colour channels: mean and
/// largest absolute difference in 8-bit steps, the share of channel values that differ at all,
/// and the PSNR (null when equal). Report alpha separately because the kit packs height there.
pub fn diff(a: &[u8], b: &[u8]) -> Json {
    assert_eq!(a.len(), b.len(), "images of one size");
    let (mut sum, mut max, mut differ, mut sq) = (0u64, 0u8, 0u64, 0u64);
    let (mut alpha_sum, mut alpha_max) = (0u64, 0u8);
    let mut n = 0u64;
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let alpha = x[3].abs_diff(y[3]);
        alpha_sum += u64::from(alpha);
        alpha_max = alpha_max.max(alpha);
        for c in 0..3 {
            let d = x[c].abs_diff(y[c]);
            sum += u64::from(d);
            sq += u64::from(d) * u64::from(d);
            max = max.max(d);
            differ += u64::from(d > 0);
            n += 1;
        }
    }
    let mse = sq as f64 / n as f64;
    json!({
        "mean_abs": (sum as f64 / n as f64 * 1e5).round() / 1e5,
        "max_abs": max,
        "alpha_mean_abs": (alpha_sum as f64 / (n / 3) as f64 * 1e5).round() / 1e5,
        "alpha_max_abs": alpha_max,
        "differing": (differ as f64 / n as f64 * 1e6).round() / 1e6,
        "psnr_db": if mse == 0.0 { Json::Null } else { json!(((10.0 * (255.0f64.powi(2) / mse).log10()) * 100.0).round() / 100.0) },
    })
}

/// FNV-1a (64-bit) of `bytes` as hex: whether two backends produced identical maps.
pub fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// Median and 95th percentile of `v`.
pub fn median_p95(mut v: Vec<f64>) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| {
        v.get(((v.len() as f64 - 1.0) * q).round() as usize)
            .copied()
            .unwrap_or(f64::NAN)
    };
    (at(0.5), at(0.95))
}
