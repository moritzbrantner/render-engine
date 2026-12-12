//! The mirrored frames of a world at worldgen's scale (#551, slices 2 and 4), for
//! `scripts/mirror-bench.mjs` to replay on WebGL 2: a 7 × 7 ring of 64 m terrain chunks with a
//! forest (two parts a tree), rocks and buildings in each (about 38 000 retained instances), a
//! grass field of three species on every chunk, a sky, a shadowed sun and view settings with wind
//! and cloud shadows. The camera walks along +x at 12 m/s; each time it crosses a chunk the ring
//! streams a column out behind and a column in ahead (meshes, instances and grass tiles). Every
//! frame goes through `World::mirror_frame`, as a page's WebGL 2 lane takes it.
//!
//! Writes `first.json`/`first.bin` (the world's first frame), `frames.json` (each later frame's
//! commands and its bytes' range in `frames.bin`, and whether it streams) and prints the Rust
//! side's time per kind of frame. CPU only; evidence, not a gate.
//!
//!   cargo run --release --example mirror_bench -- [out dir, default target/mirror-bench] [frames, default 700]

use glam::{IVec2, Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    cloud_shadows::CloudShadows,
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    material::{AlphaMode, StandardMaterial},
    mesh::{MeshData, Shape},
    renderer::ViewSettings,
    scene::{
        Ambient, Camera, Scene, ShadowFilter, ShadowMapSizes, Sky, Sun, SunShadows, Tonemapping,
    },
    wind::{FoliageWind, Wind},
    world::{GrassTileId, Instance, InstanceId, MaterialId, MeshId, World},
};
use std::{collections::HashMap, io::Write, time::Instant};

const CHUNK: f32 = 64.0;
/// Lattice cells per chunk side (65 samples, worldgen's terrain resolution class).
const CELLS: u32 = 64;
const RING: i32 = 3;
const TREES: u32 = 300;
const ROCKS: u32 = 160;
const BUILDINGS: u32 = 4;
const SPEED: f32 = 0.2;

/// A deterministic hash in [0, 1).
fn hash(a: i32, b: i32, c: u32) -> f32 {
    let mut h = (a as u32).wrapping_mul(0x9e37_79b9)
        ^ (b as u32).wrapping_mul(0x85eb_ca6b)
        ^ c.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    (h >> 8) as f32 / (1 << 24) as f32
}

fn height(x: f32, z: f32) -> f32 {
    3.0 * (x * 0.021).sin() * (z * 0.017).cos() + 1.2 * (x * 0.07 + z * 0.05).sin()
}

/// A chunk's terrain mesh on its own lattice.
fn terrain(c: IVec2) -> MeshData {
    let n = CELLS + 1;
    let origin = c.as_vec2() * CHUNK;
    let step = CHUNK / CELLS as f32;
    let mut mesh = MeshData::default();
    for j in 0..n {
        for i in 0..n {
            let (x, z) = (origin.x + i as f32 * step, origin.y + j as f32 * step);
            mesh.positions
                .push(Vec3::new(x - origin.x, height(x, z), z - origin.y));
            let dx = height(x + 0.1, z) - height(x - 0.1, z);
            let dz = height(x, z + 0.1) - height(x, z - 0.1);
            mesh.normals
                .push(Vec3::new(-dx / 0.2, 1.0, -dz / 0.2).normalize());
            mesh.uvs.push(Vec2::new(x, z) / 8.0);
        }
    }
    for j in 0..CELLS {
        for i in 0..CELLS {
            let a = j * n + i;
            let (b, c, d) = (a + 1, a + n, a + n + 1);
            mesh.indices.extend([a, c, b, b, c, d]);
        }
    }
    mesh
}

/// A chunk's grass tile: plains, short grass under the trees' clearings and dry grass by patches.
fn tile(c: IVec2) -> GrassTile {
    let n = CELLS + 1;
    let origin = c.as_vec2() * CHUNK;
    let step = CHUNK / CELLS as f32;
    let (mut heights, mut coverage) = (Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..n {
            let (x, z) = (origin.x + i as f32 * step, origin.y + j as f32 * step);
            heights.push(height(x, z));
            let plains = (0.5 + 0.5 * (x * 0.05).sin() * (z * 0.04).cos()).clamp(0.0, 1.0);
            let dry = (0.5 + 0.5 * (x * 0.013 + z * 0.02).sin() - 0.4).clamp(0.0, 1.0);
            coverage.push([
                (255.0 * plains) as u8,
                (120.0 * (1.0 - plains)) as u8,
                (255.0 * dry) as u8,
                0,
            ]);
        }
    }
    GrassTile {
        origin,
        size: CHUNK,
        samples: n,
        heights,
        coverage,
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    }
}

struct Kit {
    terrain: MaterialId,
    trunks: [MeshId; 3],
    crowns: [MeshId; 3],
    bark: MaterialId,
    leaves: MaterialId,
    rocks: [MeshId; 2],
    stone: MaterialId,
    walls: MeshId,
    roof: MeshId,
    plaster: MaterialId,
}

struct Chunk {
    mesh: MeshId,
    instances: Vec<InstanceId>,
    grass: GrassTileId,
}

fn instance(mesh: MeshId, material: MaterialId, m: Mat4) -> Instance {
    Instance {
        mesh,
        material,
        world_from_local: m,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    }
}

fn add_chunk(world: &mut World, kit: &Kit, c: IVec2) -> Chunk {
    let mesh = world.add_mesh(&terrain(c));
    let origin = c.as_vec2() * CHUNK;
    let mut instances = vec![world.add_instance(instance(
        mesh,
        kit.terrain,
        Mat4::from_translation(Vec3::new(origin.x, 0.0, origin.y)),
    ))];
    let place = |k: u32, salt: u32| {
        let (x, z) = (
            origin.x + CHUNK * hash(c.x, c.y, k * 4 + salt),
            origin.y + CHUNK * hash(c.x, c.y, k * 4 + salt + 1),
        );
        (
            Vec3::new(x, height(x, z), z),
            hash(c.x, c.y, k * 4 + salt + 2),
        )
    };
    for k in 0..TREES {
        let (p, r) = place(k, 0);
        let v = (r * 3.0) as usize % 3;
        let scale = 0.8 + 0.5 * r;
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(r * std::f32::consts::TAU),
            p,
        );
        instances.push(world.add_instance(instance(kit.trunks[v], kit.bark, m)));
        instances.push(world.add_instance(instance(kit.crowns[v], kit.leaves, m)));
    }
    for k in 0..ROCKS {
        let (p, r) = place(k, 1000);
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(0.4 + r),
            Quat::from_rotation_y(r * 9.0),
            p,
        );
        instances.push(world.add_instance(instance(kit.rocks[k as usize % 2], kit.stone, m)));
    }
    for k in 0..BUILDINGS {
        let (p, r) = place(k, 2000);
        let m =
            Mat4::from_rotation_translation(Quat::from_rotation_y(r * std::f32::consts::TAU), p);
        instances.push(world.add_instance(instance(kit.walls, kit.plaster, m)));
        instances.push(world.add_instance(instance(
            kit.roof,
            kit.stone,
            m * Mat4::from_translation(Vec3::Y * 3.5),
        )));
    }
    let grass = world.add_grass_tile(&tile(c));
    Chunk {
        mesh,
        instances,
        grass,
    }
}

fn remove_chunk(world: &mut World, chunk: Chunk) {
    for id in chunk.instances {
        world.remove_instance(id);
    }
    world.remove_mesh(chunk.mesh);
    world.remove_grass_tile(chunk.grass);
}

fn scene(eye: Vec3, time: f32) -> Scene {
    Scene {
        camera: Camera {
            eye,
            target: eye + Vec3::new(10.0, -1.0, 2.0),
            fov_y: 55f32.to_radians(),
            near: 0.1,
            ev100: 13.5,
            tonemapping: Tonemapping::TonyMcMapface,
            shadow_filter: ShadowFilter::Gaussian,
        },
        clear_color: Vec3::new(0.5, 0.65, 0.9),
        sun: Some(Sun {
            direction: Vec3::new(-0.3, -0.8, -0.5).normalize(),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows {
                num_cascades: 3,
                max_distance: 150.0,
                ..SunShadows::default()
            }),
        }),
        sky: Some(Sky::default()),
        shadow_maps: ShadowMapSizes {
            directional: 2048,
            point: 256,
        },
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 1500.0,
        },
        time,
        moon: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        environment: None,
        fog: None,
        overlay: Vec::new(),
    }
}

fn main() {
    let out = std::path::PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/mirror-bench".into()),
    );
    let frames: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(700);
    std::fs::create_dir_all(&out).expect("the output directory");
    let mut world = World::mirrored();
    let cuboid = |s: Vec3| MeshData::shape(Shape::Cuboid(s));
    let ball = |r: f32| {
        MeshData::shape(Shape::Sphere {
            radius: r,
            sectors: 12,
            stacks: 8,
        })
    };
    let kit = Kit {
        terrain: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.25, 0.3, 0.15, 1.0),
            perceptual_roughness: 0.95,
            ..StandardMaterial::default()
        }),
        trunks: [0.25, 0.3, 0.35].map(|w| {
            let mut m = cuboid(Vec3::new(w, 5.0, w));
            m.positions.iter_mut().for_each(|p| p.y += 2.5);
            world.add_mesh(&m)
        }),
        crowns: [2.0, 2.5, 3.0].map(|r| {
            let mut m = ball(r);
            m.positions.iter_mut().for_each(|p| p.y += 5.0 + r * 0.5);
            world.add_mesh(&m)
        }),
        bark: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.3, 0.22, 0.15, 1.0),
            perceptual_roughness: 0.9,
            ..StandardMaterial::default()
        }),
        leaves: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.15, 0.35, 0.1, 1.0),
            alpha_mode: AlphaMode::Mask(0.5),
            double_sided: true,
            wind: Some(FoliageWind::grass(6.0)),
            ..StandardMaterial::default()
        }),
        rocks: [0.6, 1.0].map(|s| world.add_mesh(&cuboid(Vec3::new(s * 1.4, s, s)))),
        stone: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.5, 0.5, 0.48, 1.0),
            perceptual_roughness: 0.7,
            ..StandardMaterial::default()
        }),
        walls: {
            let mut m = cuboid(Vec3::new(6.0, 3.5, 5.0));
            m.positions.iter_mut().for_each(|p| p.y += 1.75);
            world.add_mesh(&m)
        },
        roof: world.add_mesh(&cuboid(Vec3::new(6.6, 1.2, 5.6))),
        plaster: world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.8, 0.75, 0.65, 1.0),
            ..StandardMaterial::default()
        }),
    };
    world.set_grass_species(&[
        GrassSpecies::MEADOW,
        GrassSpecies::SHORT,
        GrassSpecies::TALL_DRY,
    ]);
    let view = ViewSettings {
        wind: Some(Wind::default()),
        grass: Some(GrassView::MEDIUM),
        cloud_shadows: Some(CloudShadows::default()),
        deband_dither: true,
        ..ViewSettings::default()
    };

    let mut chunks = HashMap::new();
    let mut centre = IVec2::ZERO;
    let ring = |centre: IVec2| {
        (-RING..=RING).flat_map(move |j| (-RING..=RING).map(move |i| centre + IVec2::new(i, j)))
    };
    let t = Instant::now();
    for c in ring(centre) {
        chunks.insert(c, add_chunk(&mut world, &kit, c));
    }
    let eye = |f: usize| {
        let x = 32.0 + f as f32 * SPEED;
        Vec3::new(x, height(x, 32.0) + 1.8, 32.0)
    };
    let first = world.mirror_frame(&scene(eye(0), 0.0), &view, &[]);
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    std::fs::write(out.join("first.json"), &first.commands).unwrap();
    std::fs::write(out.join("first.bin"), &first.data).unwrap();
    println!(
        "first frame: {first_ms:.1} ms (building included), {} batches, {} rows, {} KB commands, {} KB data ({} KB grass)",
        world.mirror_batches(),
        first.work.rows,
        first.work.command_bytes / 1024,
        first.work.data_bytes / 1024,
        first.work.grass_bytes / 1024
    );

    let mut index = Vec::new();
    let mut bin = std::fs::File::create(out.join("frames.bin")).unwrap();
    let mut offset = 0usize;
    let (mut steady, mut stream) = (Vec::new(), Vec::new());
    for f in 1..frames {
        let e = eye(f);
        let now = IVec2::new((e.x / CHUNK).floor() as i32, (e.z / CHUNK).floor() as i32);
        let t = Instant::now();
        let streams = now != centre;
        if streams {
            let wanted: std::collections::HashSet<IVec2> = ring(now).collect();
            let gone: Vec<IVec2> = chunks
                .keys()
                .filter(|c| !wanted.contains(c))
                .copied()
                .collect();
            for c in gone {
                let chunk = chunks.remove(&c).expect("a chunk in the ring");
                remove_chunk(&mut world, chunk);
            }
            for c in ring(now) {
                chunks
                    .entry(c)
                    .or_insert_with(|| add_chunk(&mut world, &kit, c));
            }
            centre = now;
        }
        let changes = world.mirror_frame(&scene(e, f as f32 / 60.0), &view, &[]);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        if streams { &mut stream } else { &mut steady }.push(ms);
        bin.write_all(&changes.data).unwrap();
        index.push(format!(
            "{{\"commands\":{},\"offset\":{offset},\"length\":{},\"streams\":{streams}}}",
            changes.commands,
            changes.data.len()
        ));
        offset += changes.data.len();
    }
    std::fs::write(out.join("frames.json"), format!("[{}]", index.join(","))).unwrap();
    let p50 = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    println!(
        "{} steady frames: {:.3} ms p50 (the scene alone); {} streaming frames: {:.1} ms p50 (a column of 7 chunks out and in, edits included)",
        steady.len(),
        p50(&mut steady),
        stream.len(),
        p50(&mut stream)
    );
    println!(
        "{} instances, {} batches; frames in {}",
        (1 + 2 * TREES + ROCKS + 2 * BUILDINGS) as usize * chunks.len(),
        world.mirror_batches(),
        out.display()
    );
}
