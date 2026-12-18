//! The mirrored frames of a world at worldgen's scale (#551, slices 2 and 4), for
//! `scripts/mirror-bench.mjs` to replay on WebGL 2: a 7 × 7 ring of 64 m terrain chunks with a
//! forest (two parts a tree), rocks and buildings in each (about 38 000 retained instances), a
//! grass field of three species on every chunk, a sky, a shadowed sun and view settings with wind
//! and cloud shadows. The kit's materials sample 2048² BC7 maps (bark and leaves per tree variant,
//! stone, plaster and roofing: about 120 MB with their mips, as worldgen's kits arrive), each
//! chunk's ground its own 512² RGBA8 map, and a third of the crowns cross-fade, drawing the
//! materials' fading variants (#558: what the first frames compile and upload). The camera walks
//! along +x at 12 m/s; each time it crosses a chunk the ring streams a column out behind and a
//! column in ahead (meshes, ground maps and materials, instances and grass tiles). Every frame goes
//! through `World::mirror_frame`, as a page's WebGL 2 lane takes it.
//!
//! As worldgen's forests do (#564), each crown has two levels of detail and switches to the coarser
//! one past [`LOD_DISTANCE`] (an instance moving between batches as the camera walks), casts its
//! own mesh into the near cascades and a shell proxy (positions only) into the
//! far ones, and trunks cast into the two nearest cascades only. With a batching cell of `inf`
//! (`World::set_mirror_cell(f32::INFINITY)`, worldgen's, #560) a batch spans the ring and every
//! crossing and level change edits batches already on screen.
//!
//! With `kits-first` the late kit's maps, meshes and materials cross with the first changes, as
//! worldgen loads its kits at startup, and only its instances arrive at [`LATE_KIT_FRAME`] (#575:
//! the programs its materials draw with can link before any batch of them arrives).
//!
//! Writes `first.json`/`first.bin` (the world's first frame), `frames.json` (each later frame's
//! commands and its bytes' range in `frames.bin`, and whether it streams) and prints the Rust
//! side's time per kind of frame. CPU only; evidence, not a gate.
//!
//!   cargo run --release --example mirror_bench -- [out dir, default target/mirror-bench] [frames, default 700] [cell: metres or inf, default 64] [kits-first]

use glam::{IVec2, Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    cloud_shadows::CloudShadows,
    grass::{GrassSpecies, GrassTile, GrassView, TileSplit},
    material::{AlphaMode, Sampler, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    renderer::ViewSettings,
    scene::{
        Ambient, Camera, Scene, ShadowFilter, ShadowMapSizes, Sky, Sun, SunShadows, Tonemapping,
    },
    wind::{FoliageWind, Wind},
    world::{Appearance, GrassTileId, Instance, InstanceId, MaterialId, MeshId, TextureId, World},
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
/// The kit's maps' side (texels).
const KIT_MAP: u32 = 2048;
/// The frame the late kit arrives at, and its instances a chunk.
const LATE_KIT_FRAME: usize = 300;
const LATE_KIT_INSTANCES: u32 = 40;
/// Past this distance from the eye (metres, on the ground) a crown draws its coarser level.
const LOD_DISTANCE: f32 = 48.0;
/// The cascade from which crowns cast their shell, and up to which trunks cast (worldgen's
/// `FAR_SHADOW_CASCADE`).
const FAR_SHADOW_CASCADE: usize = 2;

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

/// A kit map: `size`² BC7 with every mip, its blocks hashed from `seed` (only their bytes matter
/// here: what crosses and uploads).
fn kit_map(world: &mut World, size: u32, seed: u32, colour: bool) -> TextureId {
    let mut levels = Vec::new();
    let mut side = size;
    loop {
        let blocks = side.div_ceil(4).pow(2);
        levels.push(
            (0..blocks * 16)
                .map(|i| (hash(seed as i32, levels.len() as i32, i) * 256.0) as u8)
                .collect(),
        );
        if side == 1 {
            break;
        }
        side /= 2;
    }
    world.add_texture(&TextureData {
        width: size,
        height: size,
        format: if colour {
            wgpu::TextureFormat::Bc7RgbaUnormSrgb
        } else {
            wgpu::TextureFormat::Bc7RgbaUnorm
        },
        levels,
        sampler: Sampler::default(),
    })
}

/// A chunk's ground map: 512² RGBA8 with every mip.
fn ground_map(c: IVec2) -> TextureData {
    let mut levels = Vec::new();
    let mut side = 512u32;
    loop {
        let level: Vec<u8> = (0..side * side)
            .flat_map(|i| {
                let v = hash(c.x, c.y, i ^ side);
                [(90.0 + 60.0 * v) as u8, (100.0 + 50.0 * v) as u8, 60, 255]
            })
            .collect();
        levels.push(level);
        if side == 1 {
            break;
        }
        side /= 2;
    }
    TextureData {
        width: 512,
        height: 512,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels,
        sampler: Sampler::default(),
    }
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
        coverage_1: Vec::new(),
        scatter: Vec::new(),
        split: TileSplit::MainDiagonal,
    }
}

struct Kit {
    trunks: [MeshId; 3],
    crowns: [MeshId; 3],
    /// Each crown's coarser level, and the shell it casts into the far cascades.
    coarse_crowns: [MeshId; 3],
    shells: [MeshId; 3],
    bark: [MaterialId; 3],
    leaves: [MaterialId; 3],
    rocks: [MeshId; 2],
    stone: MaterialId,
    walls: MeshId,
    roof: MeshId,
    plaster: MaterialId,
    roofing: MaterialId,
}

/// The kit that arrives mid-flight (at [`LATE_KIT_FRAME`]), as worldgen's kits arrive after its
/// first chunks: lamps (emissive), glass (blended), shrubs (masked, wind, cross-fading) and crates
/// (occlusion), each with 2048² BC7 maps, placed in every chunk.
struct LateKit {
    meshes: [MeshId; 4],
    materials: [MaterialId; 4],
}

fn late_kit(world: &mut World) -> LateKit {
    let mut seed = 1000;
    let mut map = |world: &mut World, colour: bool| {
        seed += 1;
        Some(kit_map(world, KIT_MAP, seed, colour))
    };
    let lamp = StandardMaterial {
        base_color_texture: map(world, true),
        normal_map_texture: map(world, false),
        emissive: Vec3::new(4000.0, 3000.0, 1500.0),
        emissive_texture: map(world, true),
        ..StandardMaterial::default()
    };
    let glass = StandardMaterial {
        base_color: Vec4::new(0.6, 0.8, 0.9, 0.4),
        base_color_texture: map(world, true),
        normal_map_texture: map(world, false),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.1,
        ..StandardMaterial::default()
    };
    let shrub = StandardMaterial {
        base_color_texture: map(world, true),
        normal_map_texture: map(world, false),
        alpha_mode: AlphaMode::Mask(0.4),
        double_sided: true,
        wind: Some(FoliageWind::grass(3.0)),
        ..StandardMaterial::default()
    };
    let crate_ = StandardMaterial {
        base_color_texture: map(world, true),
        normal_map_texture: map(world, false),
        metallic_roughness_texture: map(world, false),
        occlusion_texture: map(world, false),
        ..StandardMaterial::default()
    };
    let cuboid = |s: f32| world_mesh(MeshData::shape(Shape::Cuboid(Vec3::splat(s))));
    LateKit {
        meshes: [cuboid(0.4), cuboid(1.2), cuboid(0.9), cuboid(0.7)].map(|m| world.add_mesh(&m)),
        materials: [lamp, glass, shrub, crate_].map(|m| world.add_material(&m)),
    }
}

/// A mesh lifted onto the ground.
fn world_mesh(mut m: MeshData) -> MeshData {
    let lowest = m
        .positions
        .iter()
        .map(|p| p.y)
        .fold(f32::INFINITY, f32::min);
    m.positions.iter_mut().for_each(|p| p.y -= lowest);
    m
}

/// The late kit's instances in chunk `c`.
fn add_late(world: &mut World, late: &LateKit, c: IVec2, instances: &mut Vec<InstanceId>) {
    let origin = c.as_vec2() * CHUNK;
    for k in 0..LATE_KIT_INSTANCES {
        let (x, z) = (
            origin.x + CHUNK * hash(c.x, c.y, 5000 + k * 3),
            origin.y + CHUNK * hash(c.x, c.y, 5001 + k * 3),
        );
        let r = hash(c.x, c.y, 5002 + k * 3);
        let part = k as usize % 4;
        let mut i = instance(
            late.meshes[part],
            late.materials[part],
            Mat4::from_rotation_translation(
                Quat::from_rotation_y(r * 6.0),
                Vec3::new(x, height(x, z), z),
            ),
        );
        // Half the shrubs mid cross-fade.
        if part == 2 && k % 8 < 4 {
            i.appearance = Appearance {
                fade: 0.5,
                ..Appearance::DEFAULT
            };
        }
        instances.push(world.add_instance(i));
    }
}

struct Chunk {
    mesh: MeshId,
    ground: TextureId,
    material: MaterialId,
    instances: Vec<InstanceId>,
    grass: GrassTileId,
    /// Its crowns: the instance, its variant, where it stands, and whether it draws coarse.
    crowns: Vec<(InstanceId, Instance, usize, Vec2, bool)>,
}

/// Each crown of `chunk` at the level its distance from `eye` wants.
fn levels(world: &mut World, kit: &Kit, chunk: &mut Chunk, eye: Vec3) {
    for (id, i, v, at, coarse) in &mut chunk.crowns {
        let far = at.distance(Vec2::new(eye.x, eye.z)) > LOD_DISTANCE;
        if far != *coarse {
            *coarse = far;
            i.mesh = if far {
                kit.coarse_crowns[*v]
            } else {
                kit.crowns[*v]
            };
            world.set_instance(*id, *i);
        }
    }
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

fn add_chunk(world: &mut World, kit: &Kit, c: IVec2, eye: Vec3) -> Chunk {
    let mesh = world.add_mesh(&terrain(c));
    let ground = world.add_texture(&ground_map(c));
    let material = world.add_material(&StandardMaterial {
        base_color_texture: Some(ground),
        perceptual_roughness: 0.95,
        ..StandardMaterial::default()
    });
    let origin = c.as_vec2() * CHUNK;
    let mut instances = vec![world.add_instance(instance(
        mesh,
        material,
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
    let mut crowns = Vec::new();
    for k in 0..TREES {
        let (p, r) = place(k, 0);
        let v = (r * 3.0) as usize % 3;
        let scale = 0.8 + 0.5 * r;
        let m = Mat4::from_scale_rotation_translation(
            Vec3::splat(scale),
            Quat::from_rotation_y(r * std::f32::consts::TAU),
            p,
        );
        let mut trunk = instance(kit.trunks[v], kit.bark[v], m);
        trunk.shadow.sun_cascades = FAR_SHADOW_CASCADE as u8;
        instances.push(world.add_instance(trunk));
        let far = Vec2::new(p.x, p.z).distance(Vec2::new(eye.x, eye.z)) > LOD_DISTANCE;
        let level = if far {
            kit.coarse_crowns[v]
        } else {
            kit.crowns[v]
        };
        let mut crown = instance(level, kit.leaves[v], m);
        for proxy in &mut crown.shadow.proxies[FAR_SHADOW_CASCADE..] {
            *proxy = Some(kit.shells[v]);
        }
        // A third mid cross-fade, as a forest's levels of detail.
        if k % 3 == 0 {
            crown.appearance = Appearance {
                fade: 0.5,
                ..Appearance::DEFAULT
            };
        }
        let id = world.add_instance(crown);
        instances.push(id);
        crowns.push((id, crown, v, Vec2::new(p.x, p.z), far));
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
            kit.roofing,
            m * Mat4::from_translation(Vec3::Y * 3.5),
        )));
    }
    let grass = world.add_grass_tile(&tile(c));
    Chunk {
        mesh,
        ground,
        material,
        instances,
        grass,
        crowns,
    }
}

fn remove_chunk(world: &mut World, chunk: Chunk) {
    for id in chunk.instances {
        world.remove_instance(id);
    }
    world.remove_mesh(chunk.mesh);
    world.remove_material(chunk.material);
    world.remove_texture(chunk.ground);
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
    let cell: f32 = match std::env::args().nth(3).as_deref() {
        None => render_engine::mirror::MIRROR_CELL,
        Some("inf") => f32::INFINITY,
        Some(m) => m.parse().expect("a cell in metres, or inf"),
    };
    let kits_first = std::env::args().nth(4).as_deref() == Some("kits-first");
    std::fs::create_dir_all(&out).expect("the output directory");
    let mut world = World::mirrored();
    world.set_mirror_cell(cell);
    let cuboid = |s: Vec3| MeshData::shape(Shape::Cuboid(s));
    // A crown's level: a ball lifted onto its trunk, with normals and a second UV set (baked maps,
    // #337); the shell it casts with has only what the shadow pass reads (positions).
    let crown = |r: f32, sectors: u32, stacks: u32, shell: bool| {
        let mut m = MeshData::shape(Shape::Sphere {
            radius: r,
            sectors,
            stacks,
        });
        m.positions.iter_mut().for_each(|p| p.y += 5.0 + r * 0.5);
        if shell {
            m.normals.clear();
        } else {
            m.uvs_1 = m
                .positions
                .iter()
                .map(|p| Vec2::new(p.x, p.z) / r)
                .collect();
        }
        m
    };
    // The kit's maps: colour, normal and (for bark, stone and roofing) metallic-roughness.
    let mut seed = 0;
    let mut maps = |world: &mut World, mr: bool| {
        seed += 3;
        (
            Some(kit_map(world, KIT_MAP, seed, true)),
            Some(kit_map(world, KIT_MAP, seed + 1, false)),
            mr.then(|| kit_map(world, KIT_MAP, seed + 2, false)),
        )
    };
    let mut textured = |world: &mut World, mr: bool, material: StandardMaterial| {
        let (base, normal, metallic_roughness) = maps(world, mr);
        world.add_material(&StandardMaterial {
            base_color_texture: base,
            normal_map_texture: normal,
            metallic_roughness_texture: metallic_roughness,
            ..material
        })
    };
    let kit = Kit {
        trunks: [0.25, 0.3, 0.35].map(|w| {
            let mut m = cuboid(Vec3::new(w, 5.0, w));
            m.positions.iter_mut().for_each(|p| p.y += 2.5);
            world.add_mesh(&m)
        }),
        crowns: [2.0, 2.5, 3.0].map(|r| world.add_mesh(&crown(r, 12, 8, false))),
        coarse_crowns: [2.0, 2.5, 3.0].map(|r| world.add_mesh(&crown(r, 8, 6, false))),
        shells: [2.0, 2.5, 3.0].map(|r| world.add_mesh(&crown(r, 6, 4, true))),
        bark: [0.9, 0.85, 0.8].map(|roughness| {
            textured(
                &mut world,
                true,
                StandardMaterial {
                    base_color: Vec4::new(0.3, 0.22, 0.15, 1.0),
                    perceptual_roughness: roughness,
                    ..StandardMaterial::default()
                },
            )
        }),
        leaves: [0.5, 0.45, 0.4].map(|cutoff| {
            textured(
                &mut world,
                false,
                StandardMaterial {
                    base_color: Vec4::new(0.15, 0.35, 0.1, 1.0),
                    alpha_mode: AlphaMode::Mask(cutoff),
                    double_sided: true,
                    wind: Some(FoliageWind::grass(6.0)),
                    ..StandardMaterial::default()
                },
            )
        }),
        rocks: [0.6, 1.0].map(|s| world.add_mesh(&cuboid(Vec3::new(s * 1.4, s, s)))),
        stone: textured(
            &mut world,
            true,
            StandardMaterial {
                base_color: Vec4::new(0.5, 0.5, 0.48, 1.0),
                perceptual_roughness: 0.7,
                ..StandardMaterial::default()
            },
        ),
        walls: {
            let mut m = cuboid(Vec3::new(6.0, 3.5, 5.0));
            m.positions.iter_mut().for_each(|p| p.y += 1.75);
            world.add_mesh(&m)
        },
        roof: world.add_mesh(&cuboid(Vec3::new(6.6, 1.2, 5.6))),
        plaster: textured(
            &mut world,
            false,
            StandardMaterial {
                base_color: Vec4::new(0.8, 0.75, 0.65, 1.0),
                ..StandardMaterial::default()
            },
        ),
        roofing: textured(
            &mut world,
            true,
            StandardMaterial {
                base_color: Vec4::new(0.45, 0.2, 0.15, 1.0),
                ..StandardMaterial::default()
            },
        ),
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
    let eye = |f: usize| {
        let x = 32.0 + f as f32 * SPEED;
        Vec3::new(x, height(x, 32.0) + 1.8, 32.0)
    };
    let t = Instant::now();
    // `kits-first`: the late kit registered now, its instances placed at `LATE_KIT_FRAME`.
    let mut registered = kits_first.then(|| late_kit(&mut world));
    for c in ring(centre) {
        chunks.insert(c, add_chunk(&mut world, &kit, c, eye(0)));
    }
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
    let mut late = None;
    for f in 1..frames {
        let e = eye(f);
        let now = IVec2::new((e.x / CHUNK).floor() as i32, (e.z / CHUNK).floor() as i32);
        let t = Instant::now();
        let arrives = f == LATE_KIT_FRAME;
        if arrives {
            let kit = registered.take().unwrap_or_else(|| late_kit(&mut world));
            for (c, chunk) in chunks.iter_mut() {
                add_late(&mut world, &kit, *c, &mut chunk.instances);
            }
            late = Some(kit);
        }
        let streams = now != centre || arrives;
        if now != centre {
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
                chunks.entry(c).or_insert_with(|| {
                    let mut chunk = add_chunk(&mut world, &kit, c, e);
                    if let Some(late) = &late {
                        add_late(&mut world, late, c, &mut chunk.instances);
                    }
                    chunk
                });
            }
            centre = now;
        }
        for chunk in chunks.values_mut() {
            levels(&mut world, &kit, chunk, e);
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
        "{} steady frames: {:.3} ms p50 (the scene alone); {} streaming frames: {:.1} ms p50 (a column of 7 chunks out and in, edits included, or the late kit arriving)",
        steady.len(),
        p50(&mut steady),
        stream.len(),
        p50(&mut stream)
    );
    println!(
        "{} instances, {} batches; frames in {}",
        (1 + 2 * TREES + ROCKS + 2 * BUILDINGS + LATE_KIT_INSTANCES) as usize * chunks.len(),
        world.mirror_batches(),
        out.display()
    );
}
