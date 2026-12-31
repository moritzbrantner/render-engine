//! The procedural material benchmark's content (#213), shared by the native example
//! `material_bench`, the browser's WebGPU page (`web/examples/material_bench`) and, through that
//! page's wasm, the WebGL 2 fallback page: asset-tooling's pinned `procedural-materials` kit
//! (asset-tooling #866, `scripts/fetch-kits.sh`) read through `render-engine-kits` (#347), its
//! KTX2 maps transcoded by `basisu`, and the workloads the materials are timed on.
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

use glam::{Mat4, Quat, Vec3};
use render_engine::{
    material::{Sampler, StandardMaterial, TextureData},
    mesh::MeshData,
    scene::*,
    world::{Instance, InstanceId, MaterialId, MeshId, ShadowCasting, World},
};
pub use render_engine_kits::texture::Encoding;
use render_engine_kits::{FromFn, Kit};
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

/// Kit-relative paths `variant` reads: the kit's descriptor, its six scenes and their buffers and
/// maps. What a page must fetch before calling [`swatches`].
pub fn files(manifest: &Json, variant: &str) -> Vec<String> {
    let mut out = vec!["manifest.json".to_owned()];
    out.extend(
        Kit::<FromFn<fn(&str) -> Option<Vec<u8>>>>::descriptor_paths(
            manifest.to_string().as_bytes(),
        )
        .expect("the kit's manifest"),
    );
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

/// The kit's descriptor, an attachment of its bundle: its `generator`, `materials` and `variants`.
pub fn descriptor(read: &dyn Fn(&str) -> Vec<u8>) -> Json {
    Kit::open(FromFn(|path: &str| Some(read(path))))
        .unwrap_or_else(|e| panic!("{e}"))
        .descriptor()
        .expect("the kit's descriptor")
        .clone()
}

/// The six swatches of `variant`, in [`MATERIALS`] order.
pub fn swatches(read: &dyn Fn(&str) -> Vec<u8>, variant: &str) -> Vec<Swatch> {
    let kit = Kit::open(FromFn(|path: &str| Some(read(path)))).unwrap_or_else(|e| panic!("{e}"));
    MATERIALS
        .iter()
        .map(|key| {
            let mut scene = kit.scene(key, variant).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(scene.parts.len(), 1, "{key}: one swatch quad");
            let part = scene.parts.swap_remove(0);
            let (min, max) = part
                .mesh
                .positions
                .iter()
                .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| {
                    (lo.min(*p), hi.max(*p))
                });
            let m = &part.material;
            let map = |texture: &Option<render_engine_kits::scene::TextureRef>, role| {
                let t = texture
                    .as_ref()
                    .unwrap_or_else(|| panic!("{key}: no {role} map"));
                MapSource {
                    role,
                    path: t.path.clone(),
                    srgb: t.srgb,
                }
            };
            Swatch {
                key: (*key).to_owned(),
                mesh: part.mesh,
                size: (max - min).max_element(),
                maps: vec![
                    map(&m.base_color_texture, "baseColor"),
                    map(&m.normal_map_texture, "normal"),
                    map(&m.metallic_roughness_texture, "orm"),
                ],
            }
        })
        .collect()
}

/// `bytes` (a Basis Universal KTX2 file with its mip chain) transcoded to `encoding`, sampled
/// the glTF way (repeat, trilinear), as the kit's samplers ask.
pub fn transcode(bytes: &[u8], srgb: bool, encoding: Encoding) -> TextureData {
    render_engine_kits::texture::decode(bytes, srgb, Sampler::default(), encoding)
        .expect("a Basis Universal KTX2")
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
                up: Vec3::Y,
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
                previous_world_from_local: None,
            })
        })
        .collect()
}

pub fn remove_all(world: &mut World, instances: Vec<InstanceId>) {
    for id in instances {
        world.remove_instance(id);
    }
}
