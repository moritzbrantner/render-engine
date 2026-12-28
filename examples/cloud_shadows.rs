//! Cloud shadows (#374) over a landscape: 2.4 km of rolling hills, a meadow of procedural grass
//! and a forest edge of simple trees (translucent crowns) under Bevy's atmosphere, each pose drawn
//! with and without `CloudShadows::default()`, and a short sequence from a fixed camera as the
//! clouds drift. Each pose's clock is the time at which, by the CPU reference
//! (`cloud_shadows::visibility`), a cloud's edge crosses the point the camera looks at.
//!
//! ```text
//! cargo run --release --example cloud_shadows                         # stills and the sequence
//! bash scripts/gpu-timing.sh run -- target/release/examples/cloud_shadows --time
//!                                                  # + GPU time with and without, alternating
//! bash scripts/gpu-timing.sh ab --rounds 3 \
//!   --a 'target/release/examples/cloud_shadows --time-only off' \
//!   --b 'target/release/examples/cloud_shadows --time-only on'
//! ```
//!
//! Writes `target/cloud_shadows/<pose>.{clear,clouds}.png`, `sequence.<k>.png` and
//! `report.json`. Evidence, not a gate.

use glam::{Mat4, Vec2, Vec3};
use render_engine::{
    cloud_shadows::{CloudShadows, visibility},
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    headless::Headless,
    material::{StandardMaterial, Translucency},
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    wind::Wind,
    world::{Instance, MaterialId, MeshId, World},
};
use serde_json::json;
use std::path::Path;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The terrain's half size (m) and grid spacing.
const HALF: f32 = 1200.0;
const SPACING: f32 = 8.0;
/// The meadow's grass tiles: 12 × 12 of 32 m around the origin.
const TILES: i32 = 12;
const TILE: f32 = 32.0;
const SAMPLES: u32 = 33;
/// The forest's edge (m, z): north of it, trees.
const EDGE: f32 = -60.0;
const SPECIES: [GrassSpecies; 2] = [GrassSpecies::MEADOW, GrassSpecies::SHORT];

fn height(p: Vec2) -> f32 {
    let hills = 28.0 * (p.x * 0.0031 + 0.4).sin() * (p.y * 0.0027 - 0.8).cos()
        + 14.0 * ((p.x + 0.6 * p.y) * 0.0071).sin()
        + 5.0 * (p.x * 0.019).sin() * (p.y * 0.023).cos();
    // The meadow lies gentler.
    let meadow = (p.length() / 250.0).clamp(0.0, 1.0);
    hills * (0.25 + 0.75 * meadow) + 1.2 * (p.x * 0.035).sin() + 0.9 * (p.y * 0.03).cos()
}

fn at(x: f32, z: f32, above: f32) -> Vec3 {
    Vec3::new(x, height(Vec2::new(x, z)) + above, z)
}

/// A number in [0, 1) for a cell.
fn hash(i: i32, j: i32, salt: u32) -> f32 {
    let mut v = (i as u32).wrapping_mul(0x8da6_b343) ^ (j as u32).wrapping_mul(0xd816_3841) ^ salt;
    v ^= v >> 16;
    v = v.wrapping_mul(0x7feb_352d);
    v ^= v >> 15;
    v = v.wrapping_mul(0x846c_a68b);
    v ^= v >> 16;
    (v >> 8) as f32 / 16_777_216.0
}

fn terrain() -> MeshData {
    let n = (2.0 * HALF / SPACING) as u32 + 1;
    let mut m = MeshData::default();
    for r in 0..n {
        for c in 0..n {
            let p = Vec2::new(c as f32, r as f32) * SPACING - Vec2::splat(HALF);
            let e = 1.0;
            let dx = (height(p + Vec2::X * e) - height(p - Vec2::X * e)) / (2.0 * e);
            let dz = (height(p + Vec2::Y * e) - height(p - Vec2::Y * e)) / (2.0 * e);
            m.positions.push(Vec3::new(p.x, height(p), p.y));
            m.normals.push(Vec3::new(-dx, 1.0, -dz).normalize());
            // Meadow green, browner under the forest.
            let forest = ((EDGE - p.y) / 20.0).clamp(0.0, 1.0);
            let color = Vec3::new(0.11, 0.16, 0.05).lerp(Vec3::new(0.07, 0.06, 0.035), forest);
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

fn tile(tx: i32, tz: i32) -> GrassTile {
    let origin = Vec2::new(tx as f32, tz as f32) * TILE;
    let spacing = TILE / (SAMPLES - 1) as f32;
    let mut heights = Vec::new();
    let mut coverage = Vec::new();
    for r in 0..SAMPLES {
        for c in 0..SAMPLES {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(height(p));
            // Meadow, short grass towards the forest, none under it.
            let open = ((p.y - EDGE) / 12.0).clamp(0.0, 1.0);
            let short = 1.0 - ((p.y - EDGE) / 40.0).clamp(0.0, 1.0);
            coverage.push([
                ((1.0 - short) * open * 255.0) as u8,
                (short * open * 220.0) as u8,
                0,
                0,
            ]);
        }
    }
    GrassTile {
        origin,
        size: TILE,
        samples: SAMPLES,
        heights,
        coverage,
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    }
}

/// The forest north of the edge: trunks and squashed-sphere crowns, jittered on a 7 m grid,
/// thinning out towards the edge.
fn trees(trunk: (MeshId, MaterialId), crown: (MeshId, MaterialId)) -> Vec<Instance> {
    let instance = |(mesh, material): (MeshId, MaterialId), m: Mat4| Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut out = Vec::new();
    for j in 0..40 {
        for i in -40..40 {
            let p = Vec2::new(
                i as f32 * 7.0 + 5.0 * hash(i, j, 1),
                EDGE - j as f32 * 7.0 - 5.0 * hash(i, j, 2),
            );
            if j < 3 && hash(i, j, 3) < 0.5 - 0.15 * j as f32 {
                continue;
            }
            let size = 0.8 + 0.5 * hash(i, j, 4);
            let base = at(p.x, p.y, -0.3);
            out.push(instance(
                trunk,
                Mat4::from_translation(base) * Mat4::from_scale(Vec3::splat(size)),
            ));
            out.push(instance(
                crown,
                Mat4::from_translation(base + Vec3::Y * 8.0 * size)
                    * Mat4::from_scale(Vec3::new(1.0, 1.35, 1.0) * size)
                    * Mat4::from_rotation_y(hash(i, j, 5) * std::f32::consts::TAU),
            ));
        }
    }
    out
}

struct Pose {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    hour: f32,
}

fn poses() -> Vec<Pose> {
    vec![
        Pose {
            name: "noon",
            eye: at(380.0, 520.0, 240.0),
            target: at(-40.0, -120.0, 0.0),
            hour: 12.0,
        },
        Pose {
            name: "meadow",
            eye: at(10.0, 150.0, 1.7),
            target: at(-20.0, -40.0, 3.0),
            hour: 11.0,
        },
        Pose {
            name: "forest_edge",
            eye: at(-90.0, -15.0, 2.0),
            target: at(60.0, -65.0, 5.0),
            hour: 14.5,
        },
        Pose {
            name: "evening",
            eye: at(-160.0, 90.0, 3.0),
            target: at(150.0, -60.0, 10.0),
            hour: 17.3,
        },
    ]
}

fn to_sun(pose: &Pose) -> Vec3 {
    DayCycle::default().to_sun(pose.hour)
}

/// The clock at which a cloud's edge crosses the pose's target, by the CPU reference.
fn edge_time(pose: &Pose, clouds: &CloudShadows) -> f32 {
    let ground = at(pose.target.x, pose.target.z, 0.0);
    let half = 1.0 - 0.5 * clouds.shade;
    (0..1200)
        .map(|k| k as f32 * 0.5)
        .min_by(|a, b| {
            let d = |t: f32| (visibility(clouds, ground, to_sun(pose), t) - half).abs();
            d(*a).total_cmp(&d(*b))
        })
        .unwrap()
}

fn scene(pose: &Pose, time: f32) -> Scene {
    Scene {
        camera: Camera {
            eye: pose.eye,
            target: pose.target,
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 14.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -to_sun(pose),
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
        time,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn save(path: &Path, rgba: &[u8]) {
    image::save_buffer(path, rgba, WIDTH, HEIGHT, image::ExtendedColorType::Rgba8).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let time = args.iter().any(|a| a == "--time");
    let only = args
        .iter()
        .position(|a| a == "--time-only")
        .map(|i| args[i + 1] == "on");
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/cloud_shadows");
    std::fs::create_dir_all(&dir).unwrap();
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(&SPECIES);
    for tz in -TILES / 2..TILES / 2 {
        for tx in -TILES / 2..TILES / 2 {
            world.add_grass_tile(&tile(tx, tz));
        }
    }
    let ground = world.add_mesh(&terrain());
    let ground_material = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.9,
        ..StandardMaterial::color(Vec3::ONE)
    });
    let trunk = world.add_mesh(&{
        let mut m = MeshData::shape(Shape::Cuboid(Vec3::new(0.35, 8.0, 0.35)));
        for p in &mut m.positions {
            p.y += 4.0;
        }
        m
    });
    let bark = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.9,
        ..StandardMaterial::color(Vec3::new(0.12, 0.08, 0.05))
    });
    let crown = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 3.2,
        sectors: 18,
        stacks: 10,
    }));
    let leaves = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.7,
        translucency: Some(Translucency {
            forward_scatter: 1.5,
            forward_scatter_exponent: 4.0,
            ..Translucency::default()
        }),
        ..StandardMaterial::color(Vec3::new(0.05, 0.12, 0.03))
    });
    let mut instances = vec![Instance {
        mesh: ground,
        material: ground_material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    instances.extend(trees((trunk, bark), (crown, leaves)));
    let clouds = CloudShadows::default();
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_grass(Some(GrassView::HIGH));
    viewport.set_wind(Some(Wind::default()));
    let mut report = Vec::new();
    for pose in poses() {
        let t = edge_time(&pose, &clouds);
        let s = scene(&pose, t);
        let mut entry = json!({ "pose": pose.name, "time": t, "hour": pose.hour });
        if only.is_none() {
            for (name, c) in [("clear", None), ("clouds", Some(clouds))] {
                viewport.set_cloud_shadows(c);
                let frame = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
                save(&dir.join(format!("{}.{name}.png", pose.name)), &frame.rgba);
            }
        }
        let mut frame_ms = |viewport: &mut Viewport, on: bool| {
            viewport.set_cloud_shadows(on.then_some(clouds));
            gpu.gpu_frame_times(viewport, &mut world, &s, &instances, 30, None)
                .map(|t| median(t.total))
                .ok()
        };
        if let Some(on) = only {
            let runs: Vec<f64> = (0..5).filter_map(|_| frame_ms(&mut viewport, on)).collect();
            if !runs.is_empty() {
                entry["gpu_ms"] = json!(median(runs));
                entry["clouds"] = json!(on);
            }
        } else if time {
            // With and without in alternating rounds, so a busy machine slows both alike.
            let (mut with, mut without, mut cost) = (Vec::new(), Vec::new(), Vec::new());
            for _ in 0..7 {
                let a = frame_ms(&mut viewport, true);
                let b = frame_ms(&mut viewport, false);
                if let (Some(a), Some(b)) = (a, b) {
                    with.push(a);
                    without.push(b);
                    cost.push(a - b);
                }
            }
            if !cost.is_empty() {
                entry["gpu_ms"] = json!({ "with": median(with), "without": median(without),
                    "clouds": median(cost) });
            }
        }
        println!("{entry}");
        report.push(entry);
    }
    if only.is_none() {
        // The sequence: the meadow from a fixed camera, a frame every 5 s as the edge crosses.
        let pose = &poses()[1];
        let t0 = edge_time(pose, &clouds) - 20.0;
        viewport.set_cloud_shadows(Some(clouds));
        for k in 0..8 {
            let s = scene(pose, t0 + 5.0 * k as f32);
            let frame = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
            save(&dir.join(format!("sequence.{k}.png")), &frame.rgba);
        }
        report.push(json!({ "sequence": pose.name, "from": t0, "step": 5.0, "frames": 8 }));
    }
    let name = match only {
        Some(true) => "report.on.json",
        Some(false) => "report.off.json",
        None => "report.json",
    };
    std::fs::write(
        dir.join(name),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
}
