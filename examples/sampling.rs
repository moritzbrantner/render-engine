//! Non-repetitive material sampling, evidence scenes (#263; evidence, not a gate, like water and
//! wear): a 600 m ground of a kit material repeating every few metres, from a standing eye
//! height (1.7 m), from 45 m straight down and close up, sampled four ways:
//!
//! - `plain`: the mesh's UVs (world x and z over the material's metres per tile), as today;
//! - `macro`: plain with `MacroVariation::NOISE` (9 m at ±18 %);
//! - `hex`: `Mapping::WorldPlanar` with hex tiling at the research defaults;
//! - `hex_macro`: both;
//! - `hex_offsets`: `hex_macro` with offsets only (`HexRotation::None`), for comparison: a normal
//!   map that leans on average (the grass scan did by 7.5° before asset-tooling#951 removed it)
//!   lights freely turned copies differently, cell by cell.
//!
//! Hex copies are weighted by height (`HexWeight::HeightAlpha`), which both kits keep in base-colour
//! alpha (asset-tooling `docs/material-sampling.md`).
//!
//! The aerial view sees the ground at a constant texel density (the plane is parallel to the
//! image), about 96 pixels a repeat, like the report's texture-space renders; its 512 × 512
//! centre is measured with the report's repetition and identity metrics
//! (`sampling/metrics.rs`): the autocorrelation peak beyond three correlation lengths, the share
//! of 24 probe patches duplicated elsewhere (NCC > 0.94), and contrast and histogram W1 against
//! `plain`. Materials: asset-tooling's Greyhaven grass (`greyhaven-terrain`, 3 m in mmorpg) and
//! the procedural kit's rock (`procedural-materials`, 3 m) and cobbles (2 m, structured: hex
//! tiling cuts its stones, which is why the mode is per material).
//!
//! ```text
//! bash scripts/fetch-kits.sh greyhaven-terrain procedural-materials
//! cargo run --release --example sampling -- target/sampling       # shots and metrics.json
//! ```
//!
//! Writes `<out>/<material>.<variant>.<camera>.png` and prints (and writes) the metrics as JSON.

#[path = "sampling/metrics.rs"]
mod metrics;

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    headless::Headless,
    material::{
        HexTiling, HexWeight, MacroVariation, Mapping, Sampler, Sampling, StandardMaterial,
        Stochastic, TextureData,
    },
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    wgpu,
    world::{Instance, TextureId, World},
};
use serde_json::{Value as Json, json};
use std::path::{Path, PathBuf};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

struct Material {
    name: &'static str,
    kit: &'static str,
    entry: &'static str,
    metres_per_tile: f32,
    weight: HexWeight,
}

const MATERIALS: [Material; 3] = [
    Material {
        name: "grass",
        kit: "greyhaven-terrain",
        entry: "scenes/greyhaven.terrain.grass/default.gltf",
        metres_per_tile: 3.0,
        weight: HexWeight::HeightAlpha,
    },
    Material {
        name: "rock",
        kit: "procedural-materials",
        entry: "scenes/procedural.stone.rock/default.gltf",
        metres_per_tile: 3.0,
        weight: HexWeight::HeightAlpha,
    },
    Material {
        name: "cobble",
        kit: "procedural-materials",
        entry: "scenes/procedural.stone.cobble/default.gltf",
        metres_per_tile: 2.0,
        weight: HexWeight::HeightAlpha,
    },
];

const VARIANTS: [&str; 5] = ["plain", "macro", "hex", "hex_macro", "hex_offsets"];

fn read(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (run `bash scripts/fetch-kits.sh greyhaven-terrain procedural-materials`)",
            path.display()
        )
    })
}

/// A KTX2 (Basis Universal) map with its mip chain, as RGBA8.
fn ktx2(bytes: &[u8], srgb: bool) -> TextureData {
    let t = basisu::Transcoder::new(bytes).expect("a Basis Universal KTX2");
    let (width, height) = t.base_dimensions();
    let levels = (0..t.level_count())
        .map(|l| {
            t.transcode(l, basisu::TargetFormat::Rgba32, basisu::DecodeFlags::NONE)
                .expect("transcodes")
        })
        .collect();
    TextureData {
        width,
        height,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        levels,
        sampler: Sampler::default(),
    }
}

/// The entry's first material: its base colour, normal and metallic-roughness (ORM) maps.
fn load(world: &mut World, kits: &Path, m: &Material) -> StandardMaterial {
    let path = kits.join(m.kit).join(m.entry);
    let json: Json = serde_json::from_slice(&read(&path)).expect("glTF JSON");
    let dir = path.parent().unwrap();
    let mut texture = |index: &Json, srgb: bool| -> Option<TextureId> {
        let t = &json["textures"][index.as_u64()? as usize];
        let source = t["extensions"]["KHR_texture_basisu"]["source"]
            .as_u64()
            .or_else(|| t["source"].as_u64())?;
        let uri = json["images"][source as usize]["uri"].as_str()?;
        Some(world.add_texture(&ktx2(&read(&dir.join(uri)), srgb)))
    };
    let g = &json["materials"][0];
    let pbr = &g["pbrMetallicRoughness"];
    let orm = texture(&pbr["metallicRoughnessTexture"]["index"], false);
    StandardMaterial {
        base_color_texture: texture(&pbr["baseColorTexture"]["index"], true),
        normal_map_texture: texture(&g["normalTexture"]["index"], false),
        metallic_roughness_texture: orm,
        occlusion_texture: orm,
        metallic: 0.0,
        perceptual_roughness: 1.0,
        ..StandardMaterial::default()
    }
}

fn sampling(variant: &str, m: &Material) -> Option<Sampling> {
    let hex = Stochastic::Hex(HexTiling {
        weight: m.weight,
        seed: 1,
        ..HexTiling::default()
    });
    let world = Mapping::WorldPlanar {
        up: render_engine::material::Axis::Y,
        metres_per_tile: m.metres_per_tile,
    };
    match variant {
        "plain" => None,
        "macro" => Some(Sampling {
            macro_variation: MacroVariation::NOISE,
            ..Sampling::default()
        }),
        "hex" => Some(Sampling {
            mapping: world,
            stochastic: hex,
            ..Sampling::default()
        }),
        "hex_offsets" => Some(Sampling {
            mapping: world,
            stochastic: Stochastic::Hex(HexTiling {
                rotation: render_engine::material::HexRotation::None,
                weight: m.weight,
                seed: 1,
                ..HexTiling::default()
            }),
            macro_variation: MacroVariation::NOISE,
        }),
        _ => Some(Sampling {
            mapping: world,
            stochastic: hex,
            macro_variation: MacroVariation::NOISE,
        }),
    }
}

fn scene(camera: &str) -> Scene {
    let (eye, target, fov_y) = match camera {
        // Standing on the ground, looking towards the horizon.
        "eye" => (Vec3::new(0.0, 1.7, 0.0), Vec3::new(0.0, 0.9, -12.0), 60f32),
        // Straight down from 45 m: about 22.5 m of ground in the frame's height.
        "aerial" => (Vec3::new(0.0, 45.0, 0.0), Vec3::new(0.0, 0.0, -0.001), 28.1),
        // Crouching: the texels themselves.
        _ => (Vec3::new(0.0, 0.6, 0.0), Vec3::new(0.0, 0.0, -0.6), 60.0),
    };
    Scene {
        camera: Camera {
            eye,
            target,
            up: Vec3::Y,
            fov_y: fov_y.to_radians(),
            near: 0.05,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.55, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.55, -0.72, -0.42).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            illuminance: 30_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 3_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
        moon: None,
        sky: None,
    }
}

fn main() {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/sampling".into()),
    );
    std::fs::create_dir_all(&out).expect("output directory");
    let kits = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/kits");
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let mut report = Vec::new();
    for m in &MATERIALS {
        let mut world = World::new(gpu.renderer());
        world.set_texture_anisotropy(16);
        let base = load(&mut world, &kits, m);
        // 600 m of ground, its UVs world x and z over the metres per tile.
        let mut ground = MeshData::shape(Shape::Plane(Vec2::splat(600.0)));
        ground.uvs = ground
            .positions
            .iter()
            .map(|p| Vec2::new(p.x, p.z) / m.metres_per_tile)
            .collect();
        ground.generate_tangents().expect("tangents");
        let mesh = world.add_mesh(&ground);
        let mut aerial = Vec::new();
        for variant in VARIANTS {
            let material = world.add_material(&StandardMaterial {
                sampling: sampling(variant, m),
                ..base
            });
            let instance = Instance {
                mesh,
                material,
                world_from_local: Mat4::IDENTITY,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            };
            for camera in ["eye", "aerial", "close"] {
                let frame = gpu
                    .render(&mut viewport, &world, &scene(camera), &[instance])
                    .expect("a frame");
                let file = out.join(format!("{}.{variant}.{camera}.png", m.name));
                image::save_buffer(
                    &file,
                    &frame.rgba,
                    frame.width,
                    frame.height,
                    image::ExtendedColorType::Rgba8,
                )
                .expect("PNG");
                if camera == "aerial" {
                    aerial.push((
                        variant,
                        metrics::Grey::centre(
                            &frame.rgba,
                            frame.width as usize,
                            frame.height as usize,
                            512,
                        ),
                    ));
                }
            }
        }
        let plain = &aerial[0].1;
        for (variant, g) in &aerial {
            let row = json!({
                "material": m.name,
                "variant": variant,
                "acf_peak": round(metrics::acf_peak(g)),
                "duplicate_patches": round(metrics::duplicate_share(g, 24, 0.94)),
                "contrast": round(metrics::contrast(g, plain)),
                "histogram_w1": round(metrics::histogram_w1(g, plain)),
            });
            eprintln!("{row}");
            report.push(row);
        }
    }
    let a = &gpu.adapter;
    let result = json!({
        "adapter": a.name,
        "backend": format!("{:?}", a.backend),
        "metrics": report,
    });
    std::fs::write(
        out.join("metrics.json"),
        serde_json::to_string_pretty(&result).unwrap(),
    )
    .expect("metrics.json");
    println!("{result}");
}

fn round(v: f64) -> Json {
    json!((v * 1000.0).round() / 1000.0)
}
