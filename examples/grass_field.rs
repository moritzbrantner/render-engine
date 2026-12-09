//! The procedural grass field (#298) on a synthetic meadow, natively and as the scene
//! three-lighting's WebGL 2 port draws (#304, `examples/grass_web/`): 8 × 8 tiles of 32 m of
//! rolling ground with meadow, short and tall dry grass and a clearing, under Bevy's atmosphere,
//! seen from three poses at each `GrassView`.
//!
//! ```text
//! cargo run --release --example grass_field            # stills, the scene for the web
//! cargo run --release --example grass_field -- --time  # + GPU time with and without grass
//! node examples/grass_web/run.mjs                      # the same frames on WebGL 2
//! ```
//!
//! Writes `target/grass_field/<pose>.<view>.native.png`, `target/grass_field/scene.{json,bin}`
//! (tiles, ground, poses and lights for the web page) and `target/grass_field/native.json`.
//! Evidence, not a gate.

use glam::{Vec2, Vec3, Vec4};
use render_engine::{
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    headless::Headless,
    material::StandardMaterial,
    mesh::MeshData,
    renderer::Viewport,
    scene::*,
    wind::Wind,
    world::{Instance, World},
};
use serde_json::json;
use std::path::Path;

const TILES: i32 = 8;
const TILE: f32 = 32.0;
const SAMPLES: u32 = 33;
const SPECIES: [GrassSpecies; 3] = [
    GrassSpecies::MEADOW,
    GrassSpecies::SHORT,
    GrassSpecies::TALL_DRY,
];
const SOIL: Vec3 = Vec3::new(0.06, 0.045, 0.03);
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The wind's clock for every frame.
const TIME: f32 = 2.0;

fn height(p: Vec2) -> f32 {
    1.2 * (p.x * 0.035).sin() + 0.9 * (p.y * 0.03).cos() + 0.3 * ((p.x + p.y) * 0.11).sin()
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Meadow, short and tall dry grass at `p`: a mix that drifts across the field, tall dry grass in
/// bands, a clearing of bare soil.
fn coverage(p: Vec2) -> [u8; 4] {
    let base = (0.5 + 0.6 * (p.x * 0.031 + 1.3).sin() * (p.y * 0.027).cos()).clamp(0.0, 1.0);
    let dry = ((((p.x * 0.012 - 0.7).sin() - 0.3) * 2.0).clamp(0.0, 1.0)) * (1.0 - base);
    let open = smoothstep(5.0, 9.0, (p - Vec2::new(20.0, 10.0)).length());
    let byte = |v: f32| (v * open * 255.0).round() as u8;
    [
        byte(base * (1.0 - dry)),
        byte((1.0 - base) * 0.85 * (1.0 - dry)),
        byte(dry),
        0,
    ]
}

fn tile(tx: i32, tz: i32) -> GrassTile {
    let origin = Vec2::new(tx as f32, tz as f32) * TILE;
    let spacing = TILE / (SAMPLES - 1) as f32;
    let mut heights = Vec::new();
    let mut cover = Vec::new();
    for r in 0..SAMPLES {
        for c in 0..SAMPLES {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(height(p));
            cover.push(coverage(p));
        }
    }
    GrassTile {
        origin,
        size: TILE,
        samples: SAMPLES,
        heights,
        coverage: cover,
        scatter: Vec::new(),
        // As `ground` splits its cells.
        split: TileSplit::MainDiagonal,
    }
}

/// The whole field's ground: one vertex a metre, split along the grass's diagonals, coloured by
/// what grows there (each species' `ground_color`).
fn ground() -> MeshData {
    let n = (TILES as u32) * (SAMPLES - 1) + 1;
    let first = Vec2::splat(-(TILES as f32) * TILE / 2.0);
    let mut m = MeshData::default();
    for r in 0..n {
        for c in 0..n {
            let p = first + Vec2::new(c as f32, r as f32);
            let e = 0.5;
            let dx = (height(p + Vec2::X * e) - height(p - Vec2::X * e)) / (2.0 * e);
            let dz = (height(p + Vec2::Y * e) - height(p - Vec2::Y * e)) / (2.0 * e);
            m.positions.push(Vec3::new(p.x, height(p), p.y));
            m.normals.push(Vec3::new(-dx, 1.0, -dz).normalize());
            let k = coverage(p);
            let mut color = SOIL;
            for (s, species) in SPECIES.iter().enumerate() {
                color = color.lerp(species.ground_color() * 0.85, f32::from(k[s]) / 255.0);
            }
            m.colors.push(color.extend(1.0));
        }
    }
    for r in 0..n - 1 {
        for c in 0..n - 1 {
            let i = r * n + c;
            m.indices.extend([i, i + n + 1, i + 1, i, i + n, i + n + 1]);
        }
    }
    m
}

struct Pose {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    hour: f32,
}

fn at(x: f32, z: f32, above: f32) -> Vec3 {
    Vec3::new(x, height(Vec2::new(x, z)) + above, z)
}

fn poses() -> Vec<Pose> {
    vec![
        Pose {
            name: "meadow",
            eye: at(-60.0, -20.0, 1.7),
            target: at(40.0, 10.0, 0.0),
            hour: 10.0,
        },
        Pose {
            name: "close",
            eye: at(-20.0, 30.0, 0.7),
            target: at(0.0, 10.0, 0.2),
            hour: 15.5,
        },
        Pose {
            name: "elevated",
            eye: at(70.0, 70.0, 22.0),
            target: at(-10.0, -10.0, 0.0),
            hour: 9.0,
        },
    ]
}

fn scene(pose: &Pose) -> Scene {
    Scene {
        camera: Camera {
            eye: pose.eye,
            target: pose.target,
            fov_y: 50f32.to_radians(),
            near: 0.05,
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -DayCycle::default().to_sun(pose.hour),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows::DEFAULT),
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
        time: TIME,
    }
}

fn views() -> [(&'static str, GrassView); 3] {
    [
        ("high", GrassView::HIGH),
        ("medium", GrassView::MEDIUM),
        ("low", GrassView::LOW),
    ]
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The scene as `examples/grass_web/main.js` builds it: metadata in JSON, arrays in a binary file.
fn export(dir: &Path, tiles: &[GrassTile], ground: &MeshData) {
    let mut bin: Vec<u8> = Vec::new();
    let mut put = |bytes: &[u8]| {
        let offset = bin.len();
        bin.extend_from_slice(bytes);
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        offset
    };
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let tiles_json: Vec<_> = tiles
        .iter()
        .map(|t| {
            let heights = put(&f32s(&t.heights));
            let coverage = put(&t.coverage.concat());
            json!({ "origin": [t.origin.x, t.origin.y], "size": t.size, "samples": t.samples,
                    "heights": heights, "coverage": coverage })
        })
        .collect();
    let flat3 = |v: &[Vec3]| f32s(&v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>());
    let flat4 = |v: &[Vec4]| f32s(&v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>());
    let positions = put(&flat3(&ground.positions));
    let normals = put(&flat3(&ground.normals));
    let colors = put(&flat4(&ground.colors));
    let indices = put(&ground
        .indices
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect::<Vec<_>>());
    let species: Vec<_> = SPECIES
        .iter()
        .map(|s| {
            json!({
                "density": s.density, "height": s.height, "width": s.width, "curvature": s.curvature,
                "lean": s.lean, "clumpSize": s.clump_size, "clumping": s.clumping,
                "coverClumping": s.cover_clumping,
                "rootColor": s.root_color.to_array(), "tipColor": s.tip_color.to_array(),
                "dryColor": s.dry_color.to_array(), "dryness": s.dryness, "variation": s.variation,
                "perceptualRoughness": s.perceptual_roughness, "translucency": s.translucency,
                "rootOcclusion": s.root_occlusion, "stiffness": s.stiffness, "edgeNoise": s.edge_noise,
                "broadBlades": s.broad_blades,
            })
        })
        .collect();
    let poses: Vec<_> = poses()
        .iter()
        .map(|p| {
            json!({ "name": p.name, "eye": p.eye.to_array(), "target": p.target.to_array(),
                    "toSun": DayCycle::default().to_sun(p.hour).to_array() })
        })
        .collect();
    let doc = json!({
        "width": WIDTH, "height": HEIGHT, "time": TIME, "fovY": 50f32.to_radians(), "near": 0.05,
        "ev100": 14.0, "illuminance": RAW_SUNLIGHT, "species": species, "tiles": tiles_json,
        "ground": { "positions": positions, "normals": normals, "colors": colors, "indices": indices,
                    "vertices": ground.positions.len(), "count": ground.indices.len() },
        "poses": poses,
    });
    std::fs::write(dir.join("scene.json"), serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(dir.join("scene.bin"), bin).unwrap();
}

fn main() {
    let time = std::env::args().any(|a| a == "--time");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/grass_field");
    std::fs::create_dir_all(&dir).unwrap();
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&SPECIES);
    let half = TILES / 2;
    let tiles: Vec<GrassTile> = (-half..half)
        .flat_map(|tz| (-half..half).map(move |tx| tile(tx, tz)))
        .collect();
    for t in &tiles {
        world.add_grass_tile(t);
    }
    let ground = ground();
    export(&dir, &tiles, &ground);
    let mesh = world.add_mesh(&ground);
    let material = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.9,
        ..StandardMaterial::color(Vec3::ONE)
    });
    let instances = [Instance {
        mesh,
        material,
        world_from_local: Default::default(),
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_wind(Some(Wind::default()));
    let mut report = Vec::new();
    for pose in poses() {
        let s = scene(&pose);
        for (name, view) in views() {
            viewport.set_grass(Some(view));
            let frame = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
            let file = dir.join(format!("{}.{name}.native.png", pose.name));
            image::save_buffer(
                &file,
                &frame.rgba,
                WIDTH,
                HEIGHT,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            let counts = pollster::block_on(gpu.renderer().read_grass_counts(&viewport));
            let mut entry = json!({
                "pose": pose.name, "view": name,
                "near_blades": counts.map(|c| c.near), "far_blades": counts.map(|c| c.far),
            });
            if time {
                // With and without the grass in alternating rounds, so a busy machine slows both
                // alike; the medians of the rounds.
                let mut frame_ms = |viewport: &mut Viewport| {
                    gpu.gpu_frame_times(viewport, &mut world, &s, &instances, 30, None)
                        .map(|t| median(t.total))
                        .ok()
                };
                let (mut with, mut without, mut grass) = (Vec::new(), Vec::new(), Vec::new());
                for _ in 0..7 {
                    viewport.set_grass(Some(view));
                    let a = frame_ms(&mut viewport);
                    viewport.set_grass(None);
                    let b = frame_ms(&mut viewport);
                    if let (Some(a), Some(b)) = (a, b) {
                        with.push(a);
                        without.push(b);
                        grass.push(a - b);
                    }
                }
                if !grass.is_empty() {
                    entry["gpu_ms"] = json!({ "frame": median(with), "without_grass": median(without),
                        "grass": median(grass) });
                }
            }
            println!("{entry}");
            report.push(entry);
        }
    }
    std::fs::write(
        dir.join("native.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
}
