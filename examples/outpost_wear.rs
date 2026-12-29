//! Outpost kit wear (#215) on the kit's own roof modules and wear masks: a long shingle roof and a
//! slate one, eight 2 m modules each, at wear 0, 0.5 and 1, from a Greyhaven-like game camera
//! and close up; and, with `--time`, what the wear costs the main pass.
//!
//! ```text
//! bash scripts/fetch-kits.sh outpost-kit                     # the current kit into target/kits/
//! cargo run --release --example outpost_wear                 # target/outpost-wear/*.png
//! cargo run --release --example outpost_wear -- --time       # main-pass GPU time, wear off and on
//! ```
//!
//! Each shot writes `<roof>-<view>.png`: wear 0 | 0.5 | 1 side by side. The kit is read through
//! `render-engine-kits` (#347); it is consumer code, the engine reads no files (technical
//! decisions D7). Materials age by their name, as mmorpg's browser client maps them
//! (`web/src/world/outpost-wear.ts`).

use glam::{Mat4, Vec3};
use render_engine::{
    headless::Headless,
    material::{StandardMaterial, Wear, WearKind},
    renderer::Viewport,
    scene::*,
    world::{Instance, MaterialId, MeshId, TextureId, World},
};
use render_engine_kits::{Dir, Kit, Loader, scene::TextureRef};
use std::{collections::HashMap, path::PathBuf};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 640;
const WEARS: [f32; 3] = [0.0, 0.5, 1.0];
/// Modules per roof: the kit's roof modules are 2 m long (x), their ridge along x.
const MODULES: usize = 8;

/// A glTF scene's primitives: mesh, material and the material's name.
struct Module {
    parts: Vec<(MeshId, StandardMaterial, String)>,
}

/// A variant of the kit's roof module.
fn load(world: &mut World, loader: &mut Loader, kit: &Kit<Dir>, variant: &str) -> Module {
    let model = loader
        .model(world, kit, "outpost.kit.roof", variant)
        .unwrap_or_else(|e| panic!("{e}"));
    Module {
        parts: model
            .parts
            .into_iter()
            .map(|p| (p.mesh, p.standard, p.name))
            .collect(),
    }
}

/// The kit's wear masks by texture (`outpost-wear-<texture>`'s base colour), as data.
fn wear_masks(
    world: &mut World,
    loader: &mut Loader,
    kit: &Kit<Dir>,
) -> HashMap<String, TextureId> {
    let path = kit
        .scene_path("outpost.kit.wear-masks", "default")
        .expect("the kit's wear masks");
    let materials = render_engine_kits::scene::read_materials(kit.files(), path)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut masks = HashMap::new();
    for m in materials {
        let (Some(name), Some(texture)) =
            (m.name.strip_prefix("outpost-wear-"), &m.base_color_texture)
        else {
            continue;
        };
        let data = TextureRef {
            srgb: false,
            ..texture.clone()
        };
        let id = loader
            .texture(world, kit, &data)
            .unwrap_or_else(|e| panic!("{e}"));
        masks.insert(name.to_owned(), id);
    }
    masks
}

/// How a kit material ages, and which texture's mask it reads (mmorpg's `KINDS`).
fn wear_of(name: &str) -> Option<(WearKind, &'static str)> {
    Some(match name {
        "outpost-plaster" => (WearKind::Plaster, "plaster"),
        "outpost-timber" | "outpost-wood" => (WearKind::Wood, "wood"),
        "outpost-stone" => (WearKind::Stone, "stone"),
        "outpost-shingle" => (WearKind::Roof, "shingle"),
        "outpost-slate" => (WearKind::Roof, "slate"),
        _ => return None,
    })
}

/// A roof of [`MODULES`] modules along x, at `origin`, each part's material at `wear`.
fn roof(
    world: &mut World,
    module: &Module,
    masks: &HashMap<String, TextureId>,
    origin: Vec3,
    wear: f32,
) -> Vec<Instance> {
    let materials: Vec<MaterialId> = module
        .parts
        .iter()
        .map(|(_, material, name)| {
            let wear = wear_of(name).map(|(kind, mask)| Wear {
                mask: masks[mask],
                kind,
                amount: wear,
            });
            world.add_material(&StandardMaterial { wear, ..*material })
        })
        .collect();
    (0..MODULES)
        .flat_map(|i| {
            let at = origin + Vec3::X * (2.0 * i as f32 - MODULES as f32 + 1.0);
            module
                .parts
                .iter()
                .zip(&materials)
                .map(move |((mesh, _, _), &material)| Instance {
                    mesh: *mesh,
                    material,
                    world_from_local: Mat4::from_translation(at),
                    skin: None,
                    shadow: Default::default(),
                    appearance: Default::default(),
                    previous_world_from_local: None,
                })
        })
        .collect()
}

fn scene(eye: Vec3, target: Vec3) -> Scene {
    Scene {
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
            direction: -DayCycle::default().to_sun(10.0),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: Some(Sky::default()),
        point_lights: vec![],
        spot_lights: vec![],
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 0.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// A game-like camera (about 15 m off, 25° down, along the roof) and a close-up of two modules.
fn views() -> [(&'static str, Vec3, Vec3); 2] {
    [
        (
            "game",
            Vec3::new(-7.0, 10.5, 11.0),
            Vec3::new(-0.5, 4.2, 0.5),
        ),
        ("close", Vec3::new(3.2, 6.9, 5.2), Vec3::new(0.6, 4.4, 1.2)),
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kit = Kit::open(Dir(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/kits/outpost-kit")
    ))
    .unwrap_or_else(|e| panic!("{e} (run `bash scripts/fetch-kits.sh outpost-kit` first)"));
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/outpost-wear");
    std::fs::create_dir_all(&out).unwrap();
    let gpu = Headless::new().expect("an adapter");
    eprintln!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    let mut world = World::new(gpu.renderer());
    let mut loader = Loader::default();
    let masks = wear_masks(&mut world, &mut loader, &kit);
    let roofs = [
        ("shingle", load(&mut world, &mut loader, &kit, "default")),
        ("slate", load(&mut world, &mut loader, &kit, "slate")),
    ];
    // Placed off the metre grid, as a town places its buildings.
    let origin = Vec3::new(0.37, 0.0, -0.21);

    if args.iter().any(|a| a == "--time") {
        let frames = if gpu.adapter.device_type == wgpu::DeviceType::Cpu {
            20
        } else {
            240
        };
        let mut rows = Vec::new();
        let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
        for ((name, eye, target), (roof_name, module)) in views()
            .into_iter()
            .flat_map(|v| roofs.iter().map(move |r| (v, r)))
        {
            let scene = scene(eye, target);
            for wear in [None, Some(0.0), Some(1.0)] {
                let instances = match wear {
                    None => {
                        let no_masks = HashMap::new();
                        let plain = Module {
                            parts: module
                                .parts
                                .iter()
                                .map(|(m, mat, _)| (*m, *mat, String::new()))
                                .collect(),
                        };
                        roof(&mut world, &plain, &no_masks, origin, 0.0)
                    }
                    Some(w) => roof(&mut world, module, &masks, origin, w),
                };
                let times = gpu
                    .gpu_frame_times(&mut viewport, &mut world, &scene, &instances, frames, None)
                    .expect("timestamp queries");
                let labels = viewport.pass_labels();
                let main = labels.iter().position(|l| *l == "lit opaque").unwrap_or(0);
                let median = |mut v: Vec<f64>| {
                    v.sort_by(f64::total_cmp);
                    v[v.len() / 2]
                };
                let total = median(times.total.clone());
                let main_ms = median(times.passes.iter().map(|p| p[main]).collect());
                let label = wear.map_or("no wear".to_owned(), |w| format!("wear {w}"));
                println!(
                    "{roof_name} {name} {label:>8}: frame {total:.3} ms, {} {main_ms:.3} ms",
                    labels[main]
                );
                rows.push(serde_json::json!({
                    "roof": roof_name, "view": name, "wear": wear, "frame_ms": total,
                    "main_pass": labels[main], "main_pass_ms": main_ms,
                }));
            }
        }
        std::fs::write(
            out.join("timing.json"),
            serde_json::to_string_pretty(&rows).unwrap(),
        )
        .unwrap();
        return;
    }

    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    for (roof_name, module) in &roofs {
        let levels: Vec<Vec<Instance>> = WEARS
            .iter()
            .map(|&w| roof(&mut world, module, &masks, origin, w))
            .collect();
        for (view, eye, target) in views() {
            let scene = scene(eye, target);
            let mut strip = image::RgbaImage::new(WIDTH * WEARS.len() as u32, HEIGHT);
            for (k, instances) in levels.iter().enumerate() {
                let frame = gpu
                    .render(&mut viewport, &world, &scene, instances)
                    .unwrap();
                let shot = image::RgbaImage::from_raw(WIDTH, HEIGHT, frame.rgba).unwrap();
                image::imageops::replace(&mut strip, &shot, i64::from(WIDTH) * k as i64, 0);
            }
            let path = out.join(format!("{roof_name}-{view}.png"));
            strip.save(&path).unwrap();
            println!("{}", path.display());
        }
    }
}
