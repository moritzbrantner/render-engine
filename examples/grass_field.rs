//! The procedural grass field (#298) on a synthetic meadow, natively and as the scene
//! three-lighting's WebGL 2 port draws (#304, `examples/grass_web/`): 8 × 8 tiles of 32 m of
//! rolling ground with meadow, short and tall dry grass and a clearing, with yellow and white
//! flowers and stones scattered through it (#368, #369; `--no-scatter` leaves them out), under
//! Bevy's atmosphere, seen from three poses at each `GrassView`.
//!
//! ```text
//! cargo run --release --example grass_field            # stills, the scene for the web
//! cargo run --release --example grass_field -- --time  # + GPU time with and without grass
//! cargo run --release --example grass_field -- --scatter-prepare # CPU cost as draw lists grow
//! cargo run --release --example grass_field -- --tile-prepare # CPU cost after streaming tiles out
//! node examples/grass_web/run.mjs                      # the same frames on WebGL 2
//! cargo run --release --example grass_field -- --clouds # under cloud shadows (#374), for run.mjs too
//! cargo run --release --example grass_field -- --lawn  # a mown lawn (#591, species 4) in the meadow, for run.mjs too
//! cargo run --release --example grass_field -- --trample [--time] # a ball rolling through it (#590)
//! GRASS_TRAMPLE=1 node examples/grass_web/run.mjs       # the same sequence on WebGL 2
//! ```
//!
//! Writes `target/grass_field/<pose>.<view>.native.png`, `target/grass_field/scene.{json,bin}`
//! (tiles, ground, poses and lights for the web page) and `target/grass_field/native.json`.
//! Evidence, not a gate.

use glam::{Vec2, Vec3, Vec4};
use render_engine::{
    cloud_shadows::CloudShadows,
    grass::{
        GrassInteractor, GrassSpecies, GrassTile, GrassView, ScatterLevel, ScatterSpecies,
        TileSplit,
    },
    headless::Headless,
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    wind::{FoliageWind, Wind},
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
/// `--lawn` (#591): worldgen's four slots taken (plains, short, dry and a bank meadow that grows
/// nowhere here) and a mown lawn in the fifth, in the second coverage set.
const LAWN_SPECIES: [GrassSpecies; 5] = [
    GrassSpecies::MEADOW,
    GrassSpecies::SHORT,
    GrassSpecies::TALL_DRY,
    GrassSpecies::MEADOW,
    GrassSpecies::LAWN,
];
/// `--lawn`: the garden lawn's centre and half extents (m), a mown rectangle in the meadow.
const GARDEN: (Vec2, Vec2) = (Vec2::new(-30.0, 10.0), Vec2::new(14.0, 9.0));
const SOIL: Vec3 = Vec3::new(0.06, 0.045, 0.03);
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
/// The wind's clock for every frame.
const TIME: f32 = 2.0;
/// `--clouds` (#374): smaller, lower clouds than the default, so their edges cross the meadow.
const MEADOW_CLOUDS: CloudShadows = CloudShadows {
    height: 400.0,
    scale: 110.0,
    coverage: 0.45,
    softness: 0.25,
    shade: 0.7,
    velocity: Vec2::new(4.0, 1.5),
};

fn height(p: Vec2) -> f32 {
    1.2 * (p.x * 0.035).sin() + 0.9 * (p.y * 0.03).cos() + 0.3 * ((p.x + p.y) * 0.11).sin()
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Meadow, short and tall dry grass at `p`: a mix that drifts across the field, tall dry grass in
/// bands, a clearing of bare soil; with `lawn` (#591) a mown garden lawn (species 4, the second
/// set) in place of the meadow inside [`GARDEN`], its edge cut over 20 cm.
fn coverage(p: Vec2, lawn: bool) -> ([u8; 4], [u8; 4]) {
    let base = (0.5 + 0.6 * (p.x * 0.031 + 1.3).sin() * (p.y * 0.027).cos()).clamp(0.0, 1.0);
    let dry = ((((p.x * 0.012 - 0.7).sin() - 0.3) * 2.0).clamp(0.0, 1.0)) * (1.0 - base);
    let open = smoothstep(5.0, 9.0, (p - Vec2::new(20.0, 10.0)).length());
    let mown = if lawn {
        let d = ((p - GARDEN.0).abs() - GARDEN.1).max_element();
        1.0 - smoothstep(-0.1, 0.1, d)
    } else {
        0.0
    };
    let byte = |v: f32| (v * open * 255.0).round() as u8;
    let wild = 1.0 - mown;
    (
        [
            byte(base * (1.0 - dry) * wild),
            byte((1.0 - base) * 0.85 * (1.0 - dry) * wild),
            byte(dry * wild),
            0,
        ],
        [byte(mown), 0, 0, 0],
    )
}

fn tile(tx: i32, tz: i32, scatter: bool, lawn: bool) -> GrassTile {
    let origin = Vec2::new(tx as f32, tz as f32) * TILE;
    let spacing = TILE / (SAMPLES - 1) as f32;
    let mut heights = Vec::new();
    let (mut cover, mut cover_1) = (Vec::new(), Vec::new());
    let mut channels = Vec::new();
    for r in 0..SAMPLES {
        for c in 0..SAMPLES {
            let p = origin + Vec2::new(c as f32, r as f32) * spacing;
            heights.push(height(p));
            let (k, k_1) = coverage(p, lawn);
            cover.push(k);
            cover_1.push(k_1);
            if scatter {
                channels.push(scatter_channels(p, lawn));
            }
        }
    }
    // Species 4 to 7 only where they grow (#591): a tile without the lawn carries no second set.
    if cover_1.iter().all(|k| *k == [0; 4]) {
        cover_1.clear();
    }
    GrassTile {
        origin,
        size: TILE,
        samples: SAMPLES,
        heights,
        coverage: cover,
        coverage_1: cover_1,
        scatter: channels,
        // As `ground` splits its cells.
        split: TileSplit::MainDiagonal,
    }
}

/// The scatter's channels at `p` (#368, #369): flowers (channel 0) where the meadow grows,
/// stones (channel 1) in a ring around the clearing and along the dry bands.
fn scatter_channels(p: Vec2, lawn: bool) -> [u8; 4] {
    let (k, _) = coverage(p, lawn);
    let d = (p - Vec2::new(20.0, 10.0)).length();
    let ring = smoothstep(5.0, 8.0, d) * (1.0 - smoothstep(10.0, 18.0, d));
    let stony = (ring + 0.5 * f32::from(k[2]) / 255.0).min(1.0);
    [
        (f32::from(k[0]) * 0.9).round() as u8,
        (stony * 255.0).round() as u8,
        0,
        0,
    ]
}

/// `mesh` moved by `offset` and scaled by `scale`, its normals renormalised, coloured `color`.
fn placed(mut mesh: MeshData, offset: Vec3, scale: Vec3, color: Vec3) -> MeshData {
    for p in &mut mesh.positions {
        *p = *p * scale + offset;
    }
    for n in &mut mesh.normals {
        *n = (*n / scale).normalize();
    }
    mesh.colors = vec![color.extend(1.0); mesh.positions.len()];
    mesh.uvs.clear();
    mesh.tangents.clear();
    mesh
}

/// Two meshes as one.
fn merged(mut a: MeshData, b: MeshData) -> MeshData {
    let first = a.positions.len() as u32;
    a.positions.extend(b.positions);
    a.normals.extend(b.normals);
    a.colors.extend(b.colors);
    a.indices.extend(b.indices.iter().map(|i| i + first));
    a
}

/// The scatter's species with their meshes and materials (#369): yellow and white flowers (a stem
/// and a head as two parts near, one merged mesh beyond 12 m) sharing the meadow's channel, and
/// stones (two levels) around the clearing.
struct Scatter {
    meshes: Vec<MeshData>,
    /// Base colour, perceptual roughness and whether the material sways in the wind.
    materials: Vec<(Vec3, f32, bool)>,
    /// Per species, its parts per level as (mesh, material) indices.
    parts: Vec<Vec<Vec<(usize, usize)>>>,
    species: Vec<ScatterSpecies>,
}

fn scatter() -> Scatter {
    const STEM: Vec3 = Vec3::new(0.05, 0.16, 0.03);
    let stem = || {
        placed(
            MeshData::shape(Shape::Cuboid(Vec3::new(0.012, 0.56, 0.012))),
            Vec3::new(0.0, 0.28, 0.0),
            Vec3::ONE,
            Vec3::ONE,
        )
    };
    let head = |sectors, stacks| {
        placed(
            MeshData::shape(Shape::Sphere {
                radius: 0.045,
                sectors,
                stacks,
            }),
            Vec3::new(0.0, 0.57, 0.0),
            Vec3::new(1.0, 0.45, 1.0),
            Vec3::ONE,
        )
    };
    let coarse = |color: Vec3| {
        merged(
            placed(
                MeshData::shape(Shape::Cuboid(Vec3::new(0.014, 0.56, 0.014))),
                Vec3::new(0.0, 0.28, 0.0),
                Vec3::ONE,
                STEM,
            ),
            placed(head(5, 3), Vec3::ZERO, Vec3::ONE, color),
        )
    };
    let stone = |sectors, stacks| {
        placed(
            MeshData::shape(Shape::Sphere {
                radius: 0.14,
                sectors,
                stacks,
            }),
            Vec3::new(0.0, 0.035, 0.0),
            Vec3::new(1.0, 0.55, 1.0),
            Vec3::ONE,
        )
    };
    let (yellow, white) = (Vec3::new(0.75, 0.55, 0.05), Vec3::new(0.8, 0.8, 0.75));
    let meshes = vec![
        stem(),
        head(10, 6),
        coarse(yellow),
        coarse(white),
        stone(10, 7),
        stone(5, 3),
    ];
    let materials = vec![
        (STEM, 0.6, true),
        (yellow, 0.5, true),
        (white, 0.5, true),
        (Vec3::ONE, 0.6, true),
        (Vec3::splat(0.32), 0.85, false),
    ];
    let level = |distance| ScatterLevel {
        parts: Vec::new(),
        distance,
    };
    let flowers = |head_material, coarse_mesh, density, coverage| {
        (
            vec![vec![(0, 0), (1, head_material)], vec![(coarse_mesh, 3)]],
            ScatterSpecies {
                coverage,
                near: 16.0,
                distance: 45.0,
                ..ScatterSpecies::flowers(vec![level(12.0), level(45.0)], density)
            },
        )
    };
    let stones = (
        vec![vec![(4, 4)], vec![(5, 4)]],
        ScatterSpecies {
            channel: 1,
            near: 20.0,
            distance: 55.0,
            ..ScatterSpecies::stones(vec![level(15.0), level(55.0)], 0.8)
        },
    );
    let (parts, species) = [flowers(1, 2, 2.5, 0.5), flowers(2, 3, 2.0, 0.5), stones]
        .into_iter()
        .unzip();
    Scatter {
        meshes,
        materials,
        parts,
        species,
    }
}

/// The whole field's ground: one vertex a metre, split along the grass's diagonals, coloured by
/// what grows there (each species' `ground_color`).
fn ground(lawn: bool) -> MeshData {
    let n = (TILES as u32) * (SAMPLES - 1) + 1;
    let first = Vec2::splat(-(TILES as f32) * TILE / 2.0);
    let species: &[GrassSpecies] = if lawn { &LAWN_SPECIES } else { &SPECIES };
    let ground_colors: Vec<Vec3> = species.iter().map(|s| s.ground_color() * 0.85).collect();
    let mut m = MeshData::default();
    for r in 0..n {
        for c in 0..n {
            let p = first + Vec2::new(c as f32, r as f32);
            let e = 0.5;
            let dx = (height(p + Vec2::X * e) - height(p - Vec2::X * e)) / (2.0 * e);
            let dz = (height(p + Vec2::Y * e) - height(p - Vec2::Y * e)) / (2.0 * e);
            m.positions.push(Vec3::new(p.x, height(p), p.y));
            m.normals.push(Vec3::new(-dx, 1.0, -dz).normalize());
            let (k, k_1) = coverage(p, lawn);
            let mut color = SOIL;
            for (s, &ground_color) in ground_colors.iter().enumerate() {
                let byte = if s < 4 { k[s] } else { k_1[s - 4] };
                color = color.lerp(ground_color, f32::from(byte) / 255.0);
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

fn poses(lawn: bool) -> Vec<Pose> {
    if lawn {
        // Across the lawn to the meadow beyond its far edge, and low along its east edge.
        return vec![
            Pose {
                name: "lawn",
                eye: at(-30.0, 3.0, 1.6),
                target: at(-30.0, 40.0, 0.2),
                hour: 15.0,
            },
            Pose {
                name: "lawn_edge",
                eye: at(-21.0, 5.0, 0.6),
                target: at(-8.0, 13.0, 0.25),
                hour: 10.5,
            },
        ];
    }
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
            up: Vec3::Y,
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
fn export(
    dir: &Path,
    tiles: &[GrassTile],
    ground: &MeshData,
    scatter: Option<&Scatter>,
    clouds: Option<CloudShadows>,
    lawn: bool,
    suffix: &str,
) {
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
            let coverage_1 = (!t.coverage_1.is_empty()).then(|| put(&t.coverage_1.concat()));
            let channels = (!t.scatter.is_empty()).then(|| put(&t.scatter.concat()));
            json!({ "origin": [t.origin.x, t.origin.y], "size": t.size, "samples": t.samples,
                    "heights": heights, "coverage": coverage, "coverage1": coverage_1,
                    "scatter": channels })
        })
        .collect();
    let flat3 = |v: &[Vec3]| f32s(&v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>());
    let flat4 = |v: &[Vec4]| f32s(&v.iter().flat_map(|p| p.to_array()).collect::<Vec<_>>());
    let mut mesh = |m: &MeshData| {
        json!({
            "positions": put(&flat3(&m.positions)), "normals": put(&flat3(&m.normals)),
            "colors": put(&flat4(&m.colors)),
            "indices": put(&m.indices.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>()),
            "vertices": m.positions.len(), "count": m.indices.len(),
        })
    };
    let ground_json = mesh(ground);
    // The scatter (#369): its meshes, materials and species, the parts as indices into them.
    let wind = FoliageWind::grass(0.55);
    let scatter_json = scatter.map(|s| {
        json!({
            "meshes": s.meshes.iter().map(&mut mesh).collect::<Vec<_>>(),
            "materials": s.materials.iter().map(|(color, roughness, sways)| json!({
                "baseColor": color.to_array(), "perceptualRoughness": roughness,
                "wind": sways.then(|| json!({ "sway": wind.sway, "height": wind.height,
                    "branch": wind.branch, "flutter": wind.flutter })),
            })).collect::<Vec<_>>(),
            "species": s.species.iter().zip(&s.parts).map(|(sp, parts)| json!({
                "levels": sp.levels.iter().zip(parts).map(|(l, p)| json!({
                    "distance": l.distance, "parts": p,
                })).collect::<Vec<_>>(),
                "density": sp.density, "channel": sp.channel, "coverage": sp.coverage,
                "driftSize": sp.drift_size, "drifting": sp.drifting, "grass": sp.grass,
                "lushness": sp.lushness, "scale": sp.scale, "sink": sp.sink, "align": sp.align,
                "tilt": sp.tilt, "tint": sp.tint.to_array(), "variation": sp.variation,
                "near": sp.near, "distance": sp.distance,
            })).collect::<Vec<_>>(),
        })
    });
    let species: Vec<_> = if lawn {
        &LAWN_SPECIES[..]
    } else {
        &SPECIES[..]
    }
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
    let poses: Vec<_> = poses(lawn)
        .iter()
        .map(|p| {
            json!({ "name": p.name, "eye": p.eye.to_array(), "target": p.target.to_array(),
                    "toSun": DayCycle::default().to_sun(p.hour).to_array() })
        })
        .collect();
    let doc = json!({
        "width": WIDTH, "height": HEIGHT, "time": TIME, "fovY": 50f32.to_radians(), "near": 0.05,
        "ev100": 14.0, "illuminance": RAW_SUNLIGHT, "species": species, "tiles": tiles_json,
        "ground": ground_json,
        "scatter": scatter_json,
        "poses": poses,
        "suffix": suffix,
        "clouds": clouds.map(|c| json!({ "height": c.height, "scale": c.scale, "coverage": c.coverage,
            "softness": c.softness, "shade": c.shade, "velocity": c.velocity.to_array() })),
    });
    std::fs::write(dir.join("scene.json"), serde_json::to_string(&doc).unwrap()).unwrap();
    std::fs::write(dir.join("scene.bin"), bin).unwrap();
}

/// Time preparing one tile on a moving camera. Each list has a real mesh and material, and
/// the reset arguments have to stay current when the mesh is edited.
fn time_scatter_prepare() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    world.set_grass_species(&SPECIES[..1]);
    world.add_grass_tile(&tile(0, 0, true, false));
    let mesh_data = MeshData::shape(Shape::Cuboid(Vec3::splat(0.1)));
    let mesh = world.add_mesh(&mesh_data);
    let material = world.add_material(&StandardMaterial::default());
    let mut s = scene(&poses(false)[2]);
    for lists in [1usize, 8, 64, 512] {
        let parts = lists.min(8);
        let levels = (lists / parts).min(4);
        let species = ScatterSpecies::flowers(
            (1..=levels)
                .map(|k| ScatterLevel {
                    parts: vec![(mesh, material); parts],
                    distance: 120.0 * k as f32 / levels as f32,
                })
                .collect(),
            1.0,
        );
        world.set_grass_scatter(&vec![species; lists / (parts * levels)]);
        let mut viewport = Viewport::new(renderer, 128, 128);
        viewport.set_grass(Some(GrassView {
            max_scatter: 128,
            max_blades: 512,
            ..GrassView::HIGH
        }));
        for edited in [false, true] {
            let mut samples = Vec::new();
            for frame in 0..120 {
                if edited {
                    world.set_mesh(mesh, &mesh_data);
                }
                s.time += 0.016;
                s.camera.eye.x = 69.0 + (frame % 3) as f32;
                let start = std::time::Instant::now();
                renderer.prepare(&mut viewport, &world, &s, &[]);
                let micros = start.elapsed().as_secs_f64() * 1e6;
                if frame >= 20 {
                    samples.push(micros);
                }
                renderer.queue().submit([]);
                renderer
                    .device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
            }
            assert!(viewport.grass_work().scatter_candidates > 0);
            samples.sort_by(f64::total_cmp);
            println!(
                "{lists:3} lists, mesh edited {edited:5}: prepare median {:.2} µs, p95 {:.2} µs",
                samples[50], samples[95]
            );
        }
    }
}

/// Time the same view at different tile residencies after streaming the rest out.
/// All tiles lie outside the view so the measurement isolates preparation and culling.
fn time_tile_prepare() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let mut world = World::new(r);
    world.set_grass_species(&SPECIES[..1]);
    let tile = GrassTile {
        origin: Vec2::splat(10_000.0),
        size: 8.0,
        samples: 2,
        heights: vec![0.0; 4],
        coverage: vec![[255, 0, 0, 0]; 4],
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: Default::default(),
    };
    let s = scene(&poses(false)[2]);
    let mut v = Viewport::new(r, 128, 128);
    v.set_grass(Some(GrassView {
        max_blades: 512,
        ..GrassView::HIGH
    }));
    let mut handles = Vec::new();
    for peak in [64, 4096, 16384] {
        handles.extend((0..peak).map(|_| world.add_grass_tile(&tile)));
        for live in [peak, 4, 0] {
            // Keep the last slots, where the old empty check had its longest walk.
            for id in handles.drain(..handles.len() - live) {
                world.remove_grass_tile(id);
            }
            let mut times = Vec::new();
            for frame in 0..120 {
                let start = std::time::Instant::now();
                r.prepare(&mut v, &world, &s, &[]);
                let micros = start.elapsed().as_secs_f64() * 1e6;
                if frame >= 20 {
                    times.push(micros);
                }
                r.queue().submit([]);
                r.device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
            }
            assert_eq!(v.grass_work().tiles, 0);
            times.sort_by(f64::total_cmp);
            println!(
                "{peak} peak, {live} resident: prepare median {:.2} µs, p95 {:.2} µs",
                times[50], times[95]
            );
        }
    }
}

/// Time the consumer-side ground mesh built before uploading the meadow to the renderer.
fn time_ground() {
    use std::{hint::black_box, time::Instant};

    let mut timings = Vec::new();
    let mut checksum = 0u64;
    for trial in 0..14 {
        let start = Instant::now();
        let mesh = black_box(ground(false));
        let elapsed = start.elapsed();
        if trial >= 3 {
            timings.push(elapsed);
        }
        checksum = mesh
            .colors
            .iter()
            .flat_map(|v| v.to_array())
            .fold(0u64, |sum, value| {
                sum.wrapping_mul(31)
                    .wrapping_add(u64::from(value.to_bits()))
            });
    }
    timings.sort();
    println!(
        "meadow ground median {:.3} ms, colour checksum {checksum:016x}",
        timings[5].as_secs_f64() * 1e3
    );
}

/// `--trample` (#590): a ball of 1.2 m rolling across the meadow in front of the camera at
/// 4 m/s, its underside a little in the ground, seen from 4 m up.
const BALL: f32 = 0.6;
const TRAMPLE_FPS: f32 = 30.0;
/// The seconds whose frames are kept: the ball in the meadow with its trail behind it, leaving
/// the view, the trail standing up again (the meadow's recovery is 4 s), and the meadow as it was.
const TRAMPLE_STILLS: [f32; 4] = [1.5, 3.0, 5.0, 9.0];

fn trample_pose() -> Pose {
    Pose {
        name: "trample",
        eye: at(-5.0, -23.0, 4.0),
        target: at(-5.0, -14.0, 0.0),
        hour: 15.5,
    }
}

fn ball_at(t: f32) -> Vec3 {
    at(-14.0 + 4.0 * t, -16.0, BALL - 0.05)
}

/// The trample sequence (#590): every frame of the ball rolling through the meadow at
/// `TRAMPLE_FPS`, keeping `trample.<t>.native.png` at `TRAMPLE_STILLS`; `trample.json` holds the
/// sequence for `examples/grass_web` (`GRASS_TRAMPLE=1`). With `time`, the GPU time of a frame
/// with the trail fresh against the same frame once it has recovered (no trample map), in
/// alternating rounds; `native.trample.json` keeps both.
fn trample(gpu: &Headless, world: &mut World, ground: Instance, dir: &Path, time: bool) {
    let ball_mesh = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: BALL,
        sectors: 32,
        stacks: 16,
    }));
    let ball_material = world.add_material(&StandardMaterial {
        perceptual_roughness: 0.4,
        ..StandardMaterial::color(Vec3::new(0.7, 0.12, 0.08))
    });
    let instances = |t: f32| {
        [
            ground,
            Instance {
                mesh: ball_mesh,
                material: ball_material,
                world_from_local: glam::Mat4::from_translation(ball_at(t)),
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            },
        ]
    };
    let pose = trample_pose();
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_wind(Some(Wind::default()));
    viewport.set_grass(Some(GrassView::HIGH));
    let frames = (TRAMPLE_STILLS[3] * TRAMPLE_FPS).round() as u32;
    let mut sequence = Vec::new();
    let mut report = Vec::new();
    for k in 0..=frames {
        let t = k as f32 / TRAMPLE_FPS;
        let ball = ball_at(t);
        world.set_grass_interactors(&[GrassInteractor::sphere(ball, BALL)]);
        let mut s = scene(&pose);
        s.time = TIME + t;
        let frame = gpu.render(&mut viewport, world, &s, &instances(t)).unwrap();
        sequence.push(json!([t, ball.x, ball.y, ball.z]));
        if let Some(still) = TRAMPLE_STILLS
            .iter()
            .find(|&&x| (x * TRAMPLE_FPS).round() as u32 == k)
        {
            let name = format!("t{still:.1}");
            let file = dir.join(format!("trample.{name}.native.png"));
            image::save_buffer(
                &file,
                &frame.rgba,
                WIDTH,
                HEIGHT,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            let counts = pollster::block_on(gpu.renderer().read_grass_counts(&viewport));
            let entry = json!({ "pose": "trample", "view": name,
                "near_blades": counts.map(|c| c.near), "far_blades": counts.map(|c| c.far) });
            println!("{entry}");
            report.push(entry);
        }
    }
    let doc = json!({
        "pose": { "name": pose.name, "eye": pose.eye.to_array(), "target": pose.target.to_array(),
                  "toSun": DayCycle::default().to_sun(pose.hour).to_array() },
        "time": TIME, "fps": TRAMPLE_FPS, "radius": BALL, "stills": TRAMPLE_STILLS,
        "color": [0.7, 0.12, 0.08], "frames": sequence,
    });
    std::fs::write(
        dir.join("trample.json"),
        serde_json::to_string(&doc).unwrap(),
    )
    .unwrap();
    if time {
        // The ball in mid-meadow, its trail fresh behind it, against the same frame once every
        // trail has recovered (the trample map dropped): alternating rounds, medians of each.
        let t = 1.5;
        let grass_pass = |v: &Viewport| v.pass_labels().iter().position(|l| *l == "grass");
        let (mut with, mut without, mut stamp, mut stamp_off) = (vec![], vec![], vec![], vec![]);
        for round in 0..7 {
            // The ball rolls in again, every frame drawn, so the trail behind it is fresh.
            let start = TIME + 100.0 * (round + 1) as f32;
            let mut s = scene(&pose);
            for k in 0..=(t * TRAMPLE_FPS) as u32 {
                let at = k as f32 / TRAMPLE_FPS;
                world.set_grass_interactors(&[GrassInteractor::sphere(ball_at(at), BALL)]);
                s.time = start + at;
                gpu.render(&mut viewport, world, &s, &instances(at))
                    .unwrap();
            }
            let a = gpu.gpu_frame_times(&mut viewport, world, &s, &instances(t), 60, None);
            let pass = grass_pass(&viewport);
            // A minute on, nothing touching: the map is dropped, the blades read none.
            world.set_grass_interactors(&[]);
            s.time += 60.0;
            let b = gpu.gpu_frame_times(&mut viewport, world, &s, &instances(t), 60, None);
            if let (Ok(a), Ok(b), Some(p)) = (a, b, pass) {
                with.push(median(a.total.clone()));
                without.push(median(b.total.clone()));
                stamp.push(median(a.passes.iter().map(|f| f[p]).collect()));
                stamp_off.push(median(b.passes.iter().map(|f| f[p]).collect()));
            }
        }
        if !with.is_empty() {
            // Each side's rounds: the fastest and the spread (slowest − fastest), as the shared
            // machine's timing asks (#349).
            let fastest = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
            let spread =
                |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max) - fastest(v);
            let entry = json!({ "pose": "trample", "view": "time", "gpu_ms": {
                "frame": median(with.clone()), "without_trample": median(without.clone()),
                "trample": median(with.iter().zip(&without).map(|(a, b)| a - b).collect()),
                "grass_pass": median(stamp.clone()),
                "grass_pass_without_trample": median(stamp_off.clone()),
                "fastest": { "frame": fastest(&with), "without_trample": fastest(&without),
                    "grass_pass": fastest(&stamp), "grass_pass_without_trample": fastest(&stamp_off) },
                "spread": { "frame": spread(&with), "without_trample": spread(&without),
                    "grass_pass": spread(&stamp), "grass_pass_without_trample": spread(&stamp_off) },
            }});
            println!("{entry}");
            report.push(entry);
        }
    }
    std::fs::write(
        dir.join("native.trample.json"),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
}

fn main() {
    if std::env::args().any(|a| a == "--time-ground") {
        time_ground();
        return;
    }
    if std::env::args().any(|a| a == "--tile-prepare") {
        time_tile_prepare();
        return;
    }
    if std::env::args().any(|a| a == "--scatter-prepare") {
        time_scatter_prepare();
        return;
    }
    let time = std::env::args().any(|a| a == "--time");
    // The scatter (#369) through the grass, unless `--no-scatter`.
    let scattered = !std::env::args().any(|a| a == "--no-scatter");
    // Cloud shadows (#374) over the meadow with `--clouds`; their frames and report are `.clouds`.
    let clouds = std::env::args()
        .any(|a| a == "--clouds")
        .then_some(MEADOW_CLOUDS);
    // A mown garden lawn (#591, species 4) in the meadow with `--lawn`, seen from its own poses;
    // its frames and report are `.lawn`.
    let lawn = std::env::args().any(|a| a == "--lawn");
    let suffix = format!(
        "{}{}",
        if lawn { ".lawn" } else { "" },
        if clouds.is_some() { ".clouds" } else { "" }
    );
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/grass_field");
    std::fs::create_dir_all(&dir).unwrap();
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_grass_species(if lawn { &LAWN_SPECIES } else { &SPECIES });
    let half = TILES / 2;
    let tiles: Vec<GrassTile> = (-half..half)
        .flat_map(|tz| (-half..half).map(move |tx| tile(tx, tz, scattered, lawn)))
        .collect();
    for t in &tiles {
        world.add_grass_tile(t);
    }
    let ground = ground(lawn);
    let plants = scattered.then(scatter);
    if let Some(s) = &plants {
        let meshes: Vec<_> = s.meshes.iter().map(|m| world.add_mesh(m)).collect();
        let wind = FoliageWind::grass(0.55);
        let materials: Vec<_> = s
            .materials
            .iter()
            .map(|&(color, roughness, sways)| {
                world.add_material(&StandardMaterial {
                    perceptual_roughness: roughness,
                    wind: sways.then_some(wind),
                    ..StandardMaterial::color(color)
                })
            })
            .collect();
        let species: Vec<_> = s
            .species
            .iter()
            .zip(&s.parts)
            .map(|(sp, parts)| ScatterSpecies {
                levels: sp
                    .levels
                    .iter()
                    .zip(parts)
                    .map(|(l, p)| ScatterLevel {
                        parts: p.iter().map(|&(m, k)| (meshes[m], materials[k])).collect(),
                        distance: l.distance,
                    })
                    .collect(),
                ..sp.clone()
            })
            .collect();
        world.set_grass_scatter(&species);
    }
    export(
        &dir,
        &tiles,
        &ground,
        plants.as_ref(),
        clouds,
        lawn,
        &suffix,
    );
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
    if std::env::args().any(|a| a == "--trample") {
        let [ground] = instances;
        trample(&gpu, &mut world, ground, &dir, time);
        return;
    }
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_wind(Some(Wind::default()));
    viewport.set_cloud_shadows(clouds);
    let mut report = Vec::new();
    for pose in poses(lawn) {
        let s = scene(&pose);
        for (name, view) in views() {
            viewport.set_grass(Some(view));
            let frame = gpu.render(&mut viewport, &world, &s, &instances).unwrap();
            let file = dir.join(format!("{}.{name}{suffix}.native.png", pose.name));
            image::save_buffer(
                &file,
                &frame.rgba,
                WIDTH,
                HEIGHT,
                image::ExtendedColorType::Rgba8,
            )
            .unwrap();
            let counts = pollster::block_on(gpu.renderer().read_grass_counts(&viewport));
            let rows = pollster::block_on(gpu.renderer().read_grass_scatter(&viewport));
            let mut entry = json!({
                "pose": pose.name, "view": name,
                "near_blades": counts.map(|c| c.near), "far_blades": counts.map(|c| c.far),
                "scatter_instances": rows.as_ref().map(|r| r.rows),
                "scatter_share": rows.as_ref().map(|r| r.share),
            });
            if time {
                // With and without the grass in alternating rounds, so a busy machine slows both
                // alike; the medians of the rounds.
                // The frame, and its placement (the grass's compute pass).
                let mut frame_ms = |viewport: &mut Viewport| {
                    let t = gpu
                        .gpu_frame_times(viewport, &mut world, &s, &instances, 30, None)
                        .ok()?;
                    let place = viewport
                        .pass_labels()
                        .iter()
                        .position(|l| *l == "grass")
                        .map(|i| median(t.passes.iter().map(|p| p[i]).collect()));
                    Some((median(t.total), place))
                };
                let (mut with, mut without, mut grass) = (Vec::new(), Vec::new(), Vec::new());
                let mut placement = Vec::new();
                for _ in 0..7 {
                    viewport.set_grass(Some(view));
                    let a = frame_ms(&mut viewport);
                    viewport.set_grass(None);
                    let b = frame_ms(&mut viewport);
                    if let (Some((a, place)), Some((b, _))) = (a, b) {
                        with.push(a);
                        without.push(b);
                        grass.push(a - b);
                        placement.extend(place);
                    }
                }
                if !grass.is_empty() {
                    entry["gpu_ms"] = json!({ "frame": median(with), "without_grass": median(without),
                        "grass": median(grass),
                        "placement": (!placement.is_empty()).then(|| median(placement)) });
                }
            }
            println!("{entry}");
            report.push(entry);
        }
    }
    std::fs::write(
        dir.join(format!("native{suffix}.json")),
        serde_json::to_string_pretty(&report).unwrap(),
    )
    .unwrap();
}
