//! The procedural material benchmark's content (#213), shared by the native example
//! `material_bench`, the browser's WebGPU page (`web/examples/material_bench`) and, through that
//! page's wasm, the WebGL 2 fallback page: asset-tooling's pinned `procedural-materials` kit
//! (asset-tooling #866, `scripts/fetch-kits.sh`), its KTX2 maps transcoded by `basisu`, and the
//! workloads the materials are timed on.
//!
//! The kit's six opaque metallic-roughness materials ship as flat swatch quads in three variants
//! (`default`: 2048 px colour and ORM with a 1024 px normal; `2048-normal`: everything at
//! 2048 px; `1024`). Each variant is transcoded to one of the [`Encoding`]s and drawn in each
//! [`Workload`] under a sun and Bevy's sky, in Bevy's physical units, without shadows: the
//! materials, not the sun's cascades, are what is measured.
//!
//! Consumer code, like `kit_showcase`: the engine reads no files (technical decisions D7). The
//! kit is read through a `read(path)` callback over kit-relative paths, so the same code runs
//! natively on the files and in the browser on what the page fetched.
#![allow(dead_code)] // The native and the browser benches each use a part.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    material::{Sampler, StandardMaterial, TextureData},
    mesh::MeshData,
    scene::*,
    wgpu,
    world::{Instance, InstanceId, MaterialId, MeshId, ShadowCasting, World},
};
use serde_json::Value as Json;

/// The kit's materials, in its descriptor's order.
pub const MATERIALS: [&str; 6] = [
    "procedural.stone.rock",
    "procedural.stone.cobble",
    "procedural.wood.bark.oak",
    "procedural.wood.planks.oak",
    "procedural.cloth.linen",
    "procedural.cloth.wool",
];
/// The kit's variants.
pub const VARIANTS: [&str; 3] = ["default", "2048-normal", "1024"];

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const FRAMES: u32 = 300;

/// The texture anisotropy levels to time (#262; `World::set_texture_anisotropy`) from a
/// comma-separated list (`1,4,8,16`); 1 alone, the default sampling, without one.
pub fn anisotropy_levels(list: Option<&str>) -> Vec<u16> {
    list.map_or_else(
        || vec![1],
        |l| {
            l.split(',')
                .map(|n| n.trim().parse().expect("anisotropy levels: 1,4,8,16"))
                .collect()
        },
    )
}
/// Swatches are scaled to this many metres a side, so every material covers the same area.
const CELL: f32 = 4.0;
/// The `field` workload's grid: `FIELD × FIELD` swatches.
const FIELD: u32 = 64;

/// What the KTX2 (Basis Universal) maps are transcoded to before upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Uncompressed, 4 bytes a texel: what the mmorpg clients upload today.
    Rgba8,
    /// BC7, 1 byte a texel; needs `TEXTURE_COMPRESSION_BC` (desktop GPUs).
    Bc7,
}

impl Encoding {
    pub const ALL: [Self; 2] = [Self::Rgba8, Self::Bc7];

    pub fn name(self) -> &'static str {
        match self {
            Self::Rgba8 => "rgba8",
            Self::Bc7 => "bc7",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|e| e.name() == name)
    }

    /// Whether a device with `features` can sample it.
    pub fn supported(self, features: wgpu::Features) -> bool {
        match self {
            Self::Rgba8 => true,
            Self::Bc7 => features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
        }
    }

    fn target(self) -> basisu::TargetFormat {
        match self {
            Self::Rgba8 => basisu::TargetFormat::Rgba32,
            Self::Bc7 => basisu::TargetFormat::Bc7Rgba,
        }
    }

    fn format(self, srgb: bool) -> wgpu::TextureFormat {
        match (self, srgb) {
            (Self::Rgba8, true) => wgpu::TextureFormat::Rgba8UnormSrgb,
            (Self::Rgba8, false) => wgpu::TextureFormat::Rgba8Unorm,
            (Self::Bc7, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
            (Self::Bc7, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
        }
    }
}

/// How the materials are drawn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workload {
    /// One material's swatch filling the view: its per-pixel cost at full texture detail.
    Swatch(usize),
    /// The six swatches side by side, one draw each.
    Grid,
    /// `FIELD²` swatches of the six materials over a 256 m plane, seen from 2 m up toward the
    /// horizon: the whole mip chain sampled, six instanced draws.
    Field,
}

impl Workload {
    /// Every workload: each material's swatch, the grid and the field.
    pub fn all() -> Vec<Self> {
        (0..MATERIALS.len())
            .map(Self::Swatch)
            .chain([Self::Grid, Self::Field])
            .collect()
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Swatch(_) => "swatch",
            Self::Grid => "grid",
            Self::Field => "field",
        }
    }

    /// The material a `swatch` workload draws.
    pub fn material(self) -> Option<&'static str> {
        match self {
            Self::Swatch(m) => Some(MATERIALS[m]),
            _ => None,
        }
    }

    pub fn parse(id: &str, material: Option<&str>) -> Option<Self> {
        match id {
            "swatch" => Some(Self::Swatch(
                MATERIALS.iter().position(|m| Some(*m) == material)?,
            )),
            "grid" => Some(Self::Grid),
            "field" => Some(Self::Field),
            _ => None,
        }
    }
}

/// A map of a swatch: which role it plays and where the kit keeps it.
#[derive(Clone, Debug)]
pub struct MapSource {
    /// `baseColor`, `normal` or `orm`, as the kit's descriptor names them.
    pub role: &'static str,
    /// Kit-relative path of the KTX2 file.
    pub path: String,
    pub srgb: bool,
}

/// One material of a variant as the kit ships it.
#[derive(Clone)]
pub struct Swatch {
    pub key: String,
    pub mesh: MeshData,
    /// Edge length of the quad in metres.
    pub size: f32,
    pub maps: Vec<MapSource>,
}

/// A transcoded map and what it cost.
pub struct Map {
    pub role: &'static str,
    pub path: String,
    pub data: TextureData,
    pub ktx2_bytes: u64,
    /// Bytes of its mip chain as uploaded (before any driver padding).
    pub gpu_bytes: u64,
}

fn manifest(read: &dyn Fn(&str) -> Vec<u8>) -> Json {
    serde_json::from_slice(&read("manifest.json")).expect("the kit's manifest.json")
}

/// Kit-relative paths `variant` reads: its six scenes and their buffers and maps. What a page
/// must fetch before calling [`swatches`].
pub fn files(manifest: &Json, variant: &str) -> Vec<String> {
    let mut out = vec!["manifest.json".to_owned()];
    for a in manifest["assets"].as_array().expect("assets") {
        if a["variant"] == variant && MATERIALS.contains(&a["key"].as_str().unwrap_or_default()) {
            out.push(a["path"].as_str().expect("path").to_owned());
            for r in a["resources"].as_array().expect("resources") {
                out.push(r["path"].as_str().expect("path").to_owned());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// `base`'s directory joined with a relative `uri`, kit-relative.
fn resolve(base: &str, uri: &str) -> String {
    let mut parts: Vec<&str> = base.split('/').collect();
    parts.pop();
    for part in uri.split('/') {
        match part {
            ".." => {
                parts.pop();
            }
            "." | "" => {}
            p => parts.push(p),
        }
    }
    parts.join("/")
}

/// The floats of accessor `index` (normalized integers scaled to 0–1, indices as is).
fn accessor(json: &Json, buffers: &[Vec<u8>], index: &Json) -> Vec<f32> {
    let a = &json["accessors"][index.as_u64().expect("accessor index") as usize];
    let view = &json["bufferViews"][a["bufferView"].as_u64().expect("bufferView") as usize];
    let buffer = &buffers[view["buffer"].as_u64().unwrap_or(0) as usize];
    let components = match a["type"].as_str().expect("type") {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        t => panic!("accessor type {t}"),
    };
    let (size, normalized) = (
        match a["componentType"].as_u64().expect("componentType") {
            5121 => 1,
            5123 => 2,
            5125 | 5126 => 4,
            t => panic!("component type {t}"),
        },
        a["normalized"].as_bool().unwrap_or(false),
    );
    let start = view["byteOffset"].as_u64().unwrap_or(0) + a["byteOffset"].as_u64().unwrap_or(0);
    let stride = view["byteStride"]
        .as_u64()
        .unwrap_or((size * components) as u64);
    let mut out = Vec::new();
    for i in 0..a["count"].as_u64().expect("count") {
        let at = (start + i * stride) as usize;
        for c in 0..components {
            let b = &buffer[at + c * size..at + (c + 1) * size];
            out.push(match (a["componentType"].as_u64().unwrap(), normalized) {
                (5126, _) => f32::from_le_bytes(b.try_into().unwrap()),
                (5121, true) => f32::from(b[0]) / 255.0,
                (5123, true) => f32::from(u16::from_le_bytes([b[0], b[1]])) / 65535.0,
                (5121, false) => f32::from(b[0]),
                (5123, false) => f32::from(u16::from_le_bytes([b[0], b[1]])),
                (5125, _) => u32::from_le_bytes(b.try_into().unwrap()) as f32,
                (t, _) => panic!("component type {t}"),
            });
        }
    }
    out
}

/// The six swatches of `variant`, in [`MATERIALS`] order.
pub fn swatches(read: &dyn Fn(&str) -> Vec<u8>, variant: &str) -> Vec<Swatch> {
    let manifest = manifest(read);
    MATERIALS
        .iter()
        .map(|key| {
            let asset = manifest["assets"]
                .as_array()
                .expect("assets")
                .iter()
                .find(|a| a["key"] == *key && a["variant"] == variant)
                .unwrap_or_else(|| panic!("the kit has no {key} {variant}"));
            let path = asset["path"].as_str().expect("path");
            let json: Json = serde_json::from_slice(&read(path)).expect("glTF");
            let buffers: Vec<Vec<u8>> = json["buffers"]
                .as_array()
                .expect("buffers")
                .iter()
                .map(|b| read(&resolve(path, b["uri"].as_str().expect("external buffers"))))
                .collect();
            let primitive = &json["meshes"][0]["primitives"][0];
            let attr = |name: &str| accessor(&json, &buffers, &primitive["attributes"][name]);
            let positions: Vec<Vec3> = attr("POSITION")
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| Vec3::from_array(*c))
                .collect();
            let (min, max) = positions
                .iter()
                .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
                    (lo.min(*p), hi.max(*p))
                });
            let mesh = MeshData {
                positions,
                normals: attr("NORMAL")
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| Vec3::from_array(*c))
                    .collect(),
                uvs: attr("TEXCOORD_0")
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| Vec2::from_array(*c))
                    .collect(),
                tangents: attr("TANGENT")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| Vec4::from_array(*c))
                    .collect(),
                colors: attr("COLOR_0")
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| Vec4::from_array(*c))
                    .collect(),
                indices: accessor(&json, &buffers, &primitive["indices"])
                    .into_iter()
                    .map(|i| i as u32)
                    .collect(),
                ..MeshData::default()
            };
            let material = &json["materials"][0];
            let map = |texture: &Json, role, srgb| {
                let t = &json["textures"][texture["index"].as_u64().expect("texture") as usize];
                let source = t["extensions"]["KHR_texture_basisu"]["source"]
                    .as_u64()
                    .expect("KHR_texture_basisu");
                let uri = json["images"][source as usize]["uri"]
                    .as_str()
                    .expect("uri");
                MapSource {
                    role,
                    path: resolve(path, uri),
                    srgb,
                }
            };
            let pbr = &material["pbrMetallicRoughness"];
            Swatch {
                key: (*key).to_owned(),
                mesh,
                size: (max - min).max_element(),
                maps: vec![
                    map(&pbr["baseColorTexture"], "baseColor", true),
                    map(&material["normalTexture"], "normal", false),
                    map(&pbr["metallicRoughnessTexture"], "orm", false),
                ],
            }
        })
        .collect()
}

/// `bytes` (a Basis Universal KTX2 file with its mip chain) transcoded to `encoding`, sampled
/// the glTF way (repeat, trilinear), as the kit's samplers ask.
pub fn transcode(bytes: &[u8], srgb: bool, encoding: Encoding) -> TextureData {
    let t = basisu::Transcoder::new(bytes).expect("a Basis Universal KTX2");
    let (width, height) = t.base_dimensions();
    let levels = (0..t.level_count())
        .map(|l| {
            t.transcode(l, encoding.target(), basisu::DecodeFlags::NONE)
                .expect("transcodes")
        })
        .collect();
    TextureData {
        width,
        height,
        format: encoding.format(srgb),
        levels,
        sampler: Sampler::default(),
    }
}

/// Every map of `swatches`, transcoded to `encoding`; `now` is the caller's clock in
/// milliseconds, and the second value is how long the transcoding took on it.
pub fn transcode_all(
    read: &dyn Fn(&str) -> Vec<u8>,
    swatches: &[Swatch],
    encoding: Encoding,
    now: &dyn Fn() -> f64,
) -> (Vec<Vec<Map>>, f64) {
    let mut ms = 0.0;
    let maps = swatches
        .iter()
        .map(|s| {
            s.maps
                .iter()
                .map(|m| {
                    let bytes = read(&m.path);
                    let t0 = now();
                    let data = transcode(&bytes, m.srgb, encoding);
                    ms += now() - t0;
                    Map {
                        role: m.role,
                        path: m.path.clone(),
                        gpu_bytes: data.levels.iter().map(|l| l.len() as u64).sum(),
                        ktx2_bytes: bytes.len() as u64,
                        data,
                    }
                })
                .collect()
        })
        .collect();
    (maps, ms)
}

/// The median GPU time per pass label over `frames` (each frame's passes in the order of
/// `labels`, `Viewport::pass_labels`): passes of one label (the sky's several, the shadow views)
/// are summed per frame first. Labels in first-seen order.
pub fn pass_medians(labels: &[&'static str], frames: &[Vec<f64>]) -> Vec<(&'static str, f64)> {
    let mut unique: Vec<&'static str> = Vec::new();
    for l in labels {
        if !unique.contains(l) {
            unique.push(l);
        }
    }
    unique
        .into_iter()
        .map(|label| {
            let mut sums: Vec<f64> = frames
                .iter()
                .map(|spans| {
                    labels
                        .iter()
                        .zip(spans)
                        .filter(|(l, _)| **l == label)
                        .map(|(_, ms)| ms)
                        .sum()
                })
                .collect();
            sums.sort_by(f64::total_cmp);
            (label, sums.get(sums.len() / 2).copied().unwrap_or(f64::NAN))
        })
        .collect()
}

/// One placed swatch: which of the six materials, and where.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub material: usize,
    pub world_from_local: Mat4,
}

/// The view and lights of `workload` and where its swatches go.
pub struct Layout {
    pub scene: Scene,
    pub placements: Vec<Placement>,
}

fn place(material: usize, swatch_size: f32, at: Vec3, turn: f32) -> Placement {
    Placement {
        material,
        world_from_local: Mat4::from_scale_rotation_translation(
            Vec3::splat(CELL / swatch_size),
            Quat::from_rotation_y(turn),
            at,
        ),
    }
}

/// `workload`'s camera, sun, sky and placements, for `swatches` (their sizes scale each to the
/// same cell).
pub fn layout(swatches: &[Swatch], workload: Workload) -> Layout {
    let size = |m: usize| swatches[m].size;
    let (eye, target, placements) = match workload {
        // A 4 m swatch filling the 16:9 view from 2.2 m above, tilted a little.
        Workload::Swatch(m) => (
            Vec3::new(0.0, 2.2, 0.35),
            Vec3::new(0.0, 0.0, 0.0),
            vec![place(m, size(m), Vec3::ZERO, 0.0)],
        ),
        // Three by two cells, 12 × 8 m, filling the view.
        Workload::Grid => (
            Vec3::new(0.0, 8.2, 3.0),
            Vec3::new(0.0, 0.0, 0.4),
            (0..MATERIALS.len())
                .map(|m| {
                    let (x, z) = ((m % 3) as f32 - 1.0, (m / 3) as f32 - 0.5);
                    place(m, size(m), Vec3::new(x * CELL, 0.0, z * CELL), 0.0)
                })
                .collect(),
        ),
        // Neighbours hashed to different materials and quarter turns, so no two rows repeat.
        Workload::Field => (
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.0, 0.0, -40.0),
            (0..FIELD * FIELD)
                .map(|i| {
                    let h = i.wrapping_mul(2_654_435_761) >> 7;
                    let m = (h % MATERIALS.len() as u32) as usize;
                    let (x, z) = (i % FIELD, i / FIELD);
                    let at = Vec3::new(
                        (x as f32 - FIELD as f32 / 2.0 + 0.5) * CELL,
                        0.0,
                        8.0 - (z as f32 + 0.5) * CELL,
                    );
                    place(
                        m,
                        size(m),
                        at,
                        (h / 7 % 4) as f32 * std::f32::consts::FRAC_PI_2,
                    )
                })
                .collect(),
        ),
    };
    let to_sun = Vec3::new(-0.4, 1.0, 0.6).normalize();
    Layout {
        scene: Scene {
            camera: Camera {
                eye,
                target,
                fov_y: 50f32.to_radians(),
                near: 0.1,
                ev100: 14.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::ZERO,
            sun: Some(Sun {
                direction: -to_sun,
                color: Vec3::ONE,
                // Bevy `lux::RAW_SUNLIGHT`: the light above the atmosphere.
                illuminance: 130_000.0,
                shadows: None,
            }),
            moon: None,
            sky: Some(Sky::default()),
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
        },
        placements,
    }
}

/// The world's handles for the six materials.
pub struct Added {
    pub parts: Vec<(MeshId, MaterialId)>,
    /// The materials of `parts`, as added (plain sampling).
    pub materials: Vec<StandardMaterial>,
}

/// Uploads the swatch meshes and `maps` (per material: base colour, normal, ORM) into `world`.
pub fn add(world: &mut World, swatches: &[Swatch], maps: &[Vec<Map>]) -> Added {
    let parts = swatches
        .iter()
        .zip(maps)
        .map(|(s, maps)| {
            let mesh = world.add_mesh(&s.mesh);
            let [base, normal, orm] = [0, 1, 2].map(|i| Some(world.add_texture(&maps[i].data)));
            let material = StandardMaterial {
                base_color_texture: base,
                normal_map_texture: normal,
                metallic_roughness_texture: orm,
                // glTF's factors: the maps carry the values.
                metallic: 1.0,
                perceptual_roughness: 1.0,
                ..StandardMaterial::default()
            };
            (mesh, world.add_material(&material), material)
        })
        .collect::<Vec<_>>();
    Added {
        parts: parts.iter().map(|&(mesh, id, _)| (mesh, id)).collect(),
        materials: parts.into_iter().map(|(_, _, m)| m).collect(),
    }
}

/// The material sampling modes to time (#263; `--sampling`, `?sampling=`): `plain` (none), `macro`
/// (macro noise), `hex` (hex tiling at the research defaults, on the swatches' UVs) and
/// `hex_macro`, and `specular_aa` (plain with geometric specular anti-aliasing, #264), from a
/// comma-separated list; `plain` alone without one.
pub fn sampling_modes(list: Option<&str>) -> Vec<String> {
    list.map_or_else(
        || vec!["plain".to_owned()],
        |l| l.split(',').map(|s| s.trim().to_owned()).collect(),
    )
}

/// Switches every material of `added` to the sampling `mode` (uniform writes only).
pub fn set_sampling(world: &mut World, added: &Added, mode: &str) {
    use render_engine::material::{HexTiling, MacroVariation, Sampling, Stochastic};
    let hex = Stochastic::Hex(HexTiling::default());
    let sampling = match mode {
        "plain" => None,
        "macro" => Some(Sampling {
            macro_variation: MacroVariation::NOISE,
            ..Sampling::default()
        }),
        "hex" => Some(Sampling {
            stochastic: hex,
            ..Sampling::default()
        }),
        "hex_macro" => Some(Sampling {
            stochastic: hex,
            macro_variation: MacroVariation::NOISE,
            ..Sampling::default()
        }),
        "specular_aa" => None,
        other => panic!("unknown mode {other}: plain, macro, hex, hex_macro or specular_aa"),
    };
    // Geometric specular anti-aliasing (#264) at its defaults, on plain sampling.
    let specular_anti_aliasing =
        (mode == "specular_aa").then(render_engine::material::SpecularAntiAliasing::default);
    for (&(_, id), m) in added.parts.iter().zip(&added.materials) {
        world.set_material(
            id,
            &StandardMaterial {
                sampling,
                specular_anti_aliasing,
                ..*m
            },
        );
    }
}

/// Retains `placements` in `world` as instances that cast no shadows; [`remove_all`] takes them
/// out again, so one upload of the maps serves every workload.
pub fn place_all(world: &mut World, added: &Added, placements: &[Placement]) -> Vec<InstanceId> {
    placements
        .iter()
        .map(|p| {
            let (mesh, material) = added.parts[p.material];
            world.add_instance(Instance {
                mesh,
                material,
                world_from_local: p.world_from_local,
                skin: None,
                shadow: ShadowCasting {
                    casts: false,
                    ..ShadowCasting::default()
                },
                appearance: Default::default(),
            })
        })
        .collect()
}

pub fn remove_all(world: &mut World, instances: Vec<InstanceId>) {
    for id in instances {
        world.remove_instance(id);
    }
}
