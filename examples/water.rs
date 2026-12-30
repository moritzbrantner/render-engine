//! The water material's evidence scenes (#200): a shallow woodland stream over gravel, flowing
//! around exposed stones, and a calm lake with clear margins over a deepening bowl, built through
//! the public API and rendered from fixed cameras by day and at dusk, at two animation times.
//!
//!   cargo run --release --locked --example water                # target/water/<shot>.native.png
//!   cargo run --release --locked --example water -- --time      # also GPU/CPU cost with and without water
//!   cargo run --release --locked --example water -- --time-hidden  # only hidden water and slivers of it (#357)
//!   node examples/water_web/run.mjs                              # the same shots on three-lighting (WebGL 2)
//!
//! It also writes `target/water/scenes.json` and `scenes.bin`, the same meshes, texture,
//! materials and shots for `examples/water_web/`. Evidence, not a gate; the scenes are
//! synthetic, not a consumer's.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless, material::*, mesh::*, renderer::Viewport, scene::*, world::*,
};
use serde_json::{Value, json};
use std::{path::Path, time::Instant};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// The stream's centre line (x at z) and half width.
fn stream_centre(z: f32) -> f32 {
    1.3 * (0.22 * z).sin() + 0.3 * (0.61 * z + 1.0).sin()
}

fn stream_slope(z: f32) -> f32 {
    1.3 * 0.22 * (0.22 * z).cos() + 0.3 * 0.61 * (0.61 * z + 1.0).cos()
}

fn stream_half_width(z: f32) -> f32 {
    1.5 + 0.3 * (0.4 * z).sin()
}

/// A small, smooth value noise for pebbly relief (deterministic).
fn noise(p: Vec2) -> f32 {
    let hash = |x: i32, y: i32| {
        let mut n = (x as u32).wrapping_mul(1_597_334_677) ^ (y as u32).wrapping_mul(3_812_015_801);
        n = (n ^ (n >> 16)).wrapping_mul(2_246_822_519);
        n ^= n >> 13;
        (n >> 8) as f32 / 16_777_216.0
    };
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec2::splat(3.0) - 2.0 * f);
    let (x, y) = (i.x as i32, i.y as i32);
    let a = hash(x, y);
    let b = hash(x + 1, y);
    let c = hash(x, y + 1);
    let d = hash(x + 1, y + 1);
    a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The stream bed and banks: a channel 0.15 to 0.45 m deep along the centre line, banks rising
/// beside it, pebbly relief everywhere. The water surface is at y = 0.
fn stream_height(x: f32, z: f32) -> f32 {
    let d = (x - stream_centre(z)).abs();
    let w = stream_half_width(z);
    let depth = 0.3 + 0.15 * (0.5 * z).sin();
    let relief = 0.04 * (noise(Vec2::new(x, z) * 2.5) - 0.5);
    if d < w {
        let t = d / w;
        -depth * (1.0 - t * t) + relief
    } else {
        0.55 * smoothstep(w, w + 2.8, d) + relief + 0.15 * smoothstep(w + 2.0, w + 6.0, d)
    }
}

/// The lake bed: zero at an irregular shore about 12 m out, a shallow shelf, then 3 m deep.
fn lake_height(x: f32, z: f32) -> f32 {
    let r = Vec2::new(x, z).length();
    let angle = z.atan2(x);
    let shore = 12.0 + 1.2 * (3.0 * angle).sin() + 0.6 * (5.0 * angle + 1.0).sin();
    let relief = 0.05 * (noise(Vec2::new(x, z) * 1.5) - 0.5);
    if r < shore {
        let t = r / shore;
        -(0.35 * smoothstep(1.0, 0.8, t) + 2.65 * smoothstep(0.75, 0.25, t)) + relief
    } else {
        0.7 * smoothstep(shore, shore + 7.0, r) + relief
    }
}

/// A heightfield grid over `[min, max]` with `cells` per side, its texture coordinates in
/// metres / `tile`, and its vertex colour green-brown above the water line.
fn heightfield(
    min: Vec2,
    max: Vec2,
    cells: (u32, u32),
    tile: f32,
    h: impl Fn(f32, f32) -> f32,
) -> MeshData {
    let (nx, nz) = cells;
    let mut mesh = MeshData::default();
    let step = (max - min) / Vec2::new(nx as f32, nz as f32);
    for j in 0..=nz {
        for i in 0..=nx {
            let p = min + step * Vec2::new(i as f32, j as f32);
            let y = h(p.x, p.y);
            let e = 0.05;
            let dx = (h(p.x + e, p.y) - h(p.x - e, p.y)) / (2.0 * e);
            let dz = (h(p.x, p.y + e) - h(p.x, p.y - e)) / (2.0 * e);
            mesh.positions.push(Vec3::new(p.x, y, p.y));
            mesh.normals.push(Vec3::new(-dx, 1.0, -dz).normalize());
            mesh.uvs.push(p / tile);
            // Wet gravel below the water line, a mossy bank above it.
            let bank = smoothstep(0.02, 0.25, y);
            let tint = Vec3::ONE.lerp(Vec3::new(0.42, 0.5, 0.28), bank);
            mesh.colors.push(tint.extend(1.0));
        }
    }
    let row = nx + 1;
    for j in 0..nz {
        for i in 0..nx {
            let a = j * row + i;
            let (b, c, d) = (a + 1, a + row, a + row + 1);
            mesh.indices.extend([a, c, b, b, c, d]);
        }
    }
    mesh
}

/// The stream's water surface: a ribbon along the centre line, wider than the channel (the banks
/// hide its edges), its `TEXCOORD_0` in metres downstream (u) and across (v).
fn stream_ribbon(z0: f32, z1: f32, segments: u32) -> MeshData {
    let mut mesh = MeshData::default();
    let across = 6;
    let mut arc = 0.0;
    let mut last: Option<Vec2> = None;
    for s in 0..=segments {
        let z = z0 + (z1 - z0) * s as f32 / segments as f32;
        let centre = Vec2::new(stream_centre(z), z);
        if let Some(prev) = last {
            arc += centre.distance(prev);
        }
        last = Some(centre);
        let along = Vec2::new(stream_slope(z), 1.0).normalize();
        let side = Vec2::new(along.y, -along.x);
        let half = stream_half_width(z) + 0.8;
        for k in 0..=across {
            let v = -half + 2.0 * half * k as f32 / across as f32;
            let p = centre + side * v;
            mesh.positions.push(Vec3::new(p.x, 0.0, p.y));
            mesh.normals.push(Vec3::Y);
            mesh.uvs.push(Vec2::new(arc, v));
            // Water v2 inputs (#229): r the local current, fastest mid-channel and slack at the
            // margins; g foam allowed everywhere; a the fallback depth's factor.
            let across_share = (v / half).clamp(-1.0, 1.0);
            let speed = 0.3 + (1.3 - 0.3) * (1.0 - across_share * across_share);
            mesh.colors.push(Vec4::new(speed, 1.0, 1.0, 1.0));
        }
    }
    let row = across + 1;
    for s in 0..segments {
        for k in 0..across {
            let a = s * row + k;
            let (b, c, d) = (a + 1, a + row, a + row + 1);
            // Counter-clockwise seen from above (+Y), like the heightfield.
            mesh.indices.extend([a, c, b, b, c, d]);
        }
    }
    mesh
}

/// A tileable gravel texture: pebbles of varied tone in a darker matrix, sRGB, with mips.
fn gravel() -> TextureData {
    let size = 256u32;
    let cells = 14.0;
    let mut level = vec![0u8; (size * size * 4) as usize];
    let hash = |x: i32, y: i32, k: u32| {
        let x = x.rem_euclid(cells as i32);
        let y = y.rem_euclid(cells as i32);
        let mut n = (x as u32).wrapping_mul(1_597_334_677)
            ^ (y as u32).wrapping_mul(3_812_015_801)
            ^ k.wrapping_mul(2_654_435_761);
        n = (n ^ (n >> 16)).wrapping_mul(2_246_822_519);
        n ^= n >> 13;
        (n >> 8) as f32 / 16_777_216.0
    };
    for y in 0..size {
        for x in 0..size {
            let p = Vec2::new(x as f32, y as f32) / size as f32 * cells;
            let cell = p.floor();
            // Nearest and second-nearest jittered points (Worley): pebbles and their gaps.
            let (mut f1, mut f2, mut id) = (9.0f32, 9.0f32, (0, 0));
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let c = (cell.x as i32 + ox, cell.y as i32 + oy);
                    let jitter = Vec2::new(hash(c.0, c.1, 1), hash(c.0, c.1, 2)) * 0.8 + 0.1;
                    let d = (Vec2::new(c.0 as f32, c.1 as f32) + jitter).distance(p);
                    if d < f1 {
                        f2 = f1;
                        f1 = d;
                        id = c;
                    } else if d < f2 {
                        f2 = d;
                    }
                }
            }
            let edge = smoothstep(0.02, 0.14, f2 - f1);
            let tone = hash(id.0, id.1, 3);
            let warm = hash(id.0, id.1, 4);
            let pebble = Vec3::new(0.42, 0.38, 0.32) * (0.6 + 0.7 * tone)
                + Vec3::new(0.08, 0.03, -0.02) * warm;
            let shade = 1.0 - 0.35 * (f1 / 0.7).clamp(0.0, 1.0);
            let matrix = Vec3::new(0.14, 0.12, 0.1);
            let c = matrix.lerp(pebble * shade, edge);
            let i = ((y * size + x) * 4) as usize;
            for k in 0..3 {
                let linear = c[k].clamp(0.0, 1.0);
                let srgb = if linear <= 0.003_130_8 {
                    linear * 12.92
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                level[i + k] = (srgb * 255.0 + 0.5) as u8;
            }
            level[i + 3] = 255;
        }
    }
    // A box-filtered mip chain (in sRGB bytes; close enough for evidence).
    let mut levels = vec![level];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = vec![0u8; (half * half * 4) as usize];
        for y in 0..half {
            for x in 0..half {
                for k in 0..4 {
                    let at = |xx: u32, yy: u32| u32::from(prev[((yy * s + xx) * 4 + k) as usize]);
                    let sum = at(2 * x, 2 * y)
                        + at(2 * x + 1, 2 * y)
                        + at(2 * x, 2 * y + 1)
                        + at(2 * x + 1, 2 * y + 1);
                    next[((y * half + x) * 4 + k) as usize] = (sum / 4) as u8;
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: size,
        height: size,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        levels,
        sampler: Sampler::default(),
    }
}

/// One object of a scene: a mesh (index into the example's list), a material and a transform.
struct Object {
    mesh: usize,
    material: usize,
    transform: Mat4,
}

enum Material {
    Lit(Box<StandardMaterial>),
    Water(WaterMaterial),
}

struct Shot {
    name: &'static str,
    scene: &'static str,
    eye: Vec3,
    target: Vec3,
    dusk: bool,
    time: f32,
}

const SHOTS: &[Shot] = &[
    Shot {
        name: "stream_close_day",
        scene: "stream",
        eye: Vec3::new(1.2, 0.75, -9.0),
        target: Vec3::new(0.0, -0.15, -3.0),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "stream_close_day_t2",
        scene: "stream",
        eye: Vec3::new(1.2, 0.75, -9.0),
        target: Vec3::new(0.0, -0.15, -3.0),
        dusk: false,
        time: 2.0,
    },
    Shot {
        name: "stream_close_dusk",
        scene: "stream",
        eye: Vec3::new(1.2, 0.75, -9.0),
        target: Vec3::new(0.0, -0.15, -3.0),
        dusk: true,
        time: 0.0,
    },
    Shot {
        name: "stream_above_day",
        scene: "stream",
        eye: Vec3::new(-2.6, 3.0, -2.5),
        target: Vec3::new(0.6, -0.25, 1.5),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "lake_shore_day",
        scene: "lake",
        eye: Vec3::new(1.0, 1.3, 14.5),
        target: Vec3::new(0.0, -0.4, 4.0),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "lake_shore_day_t2",
        scene: "lake",
        eye: Vec3::new(1.0, 1.3, 14.5),
        target: Vec3::new(0.0, -0.4, 4.0),
        dusk: false,
        time: 2.0,
    },
    Shot {
        name: "lake_shore_dusk",
        scene: "lake",
        eye: Vec3::new(1.0, 1.3, 14.5),
        target: Vec3::new(0.0, -0.4, 4.0),
        dusk: true,
        time: 0.0,
    },
    Shot {
        name: "lake_above_day",
        scene: "lake",
        eye: Vec3::new(10.0, 7.5, 13.0),
        target: Vec3::new(0.0, -1.0, 0.0),
        dusk: false,
        time: 0.0,
    },
];

/// The lake from inside its water volume (#230): under water towards the shelf and its stones,
/// up at the surface (Snell's window and the reflection beyond it), and half in, half out.
const UNDERWATER_SHOTS: &[Shot] = &[
    Shot {
        name: "lake_under_day",
        scene: "lake",
        eye: Vec3::new(-0.4, -1.1, 10.5),
        target: Vec3::new(0.0, -1.0, 4.0),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "lake_under_dusk",
        scene: "lake",
        eye: Vec3::new(-0.4, -1.1, 10.5),
        target: Vec3::new(0.0, -1.0, 4.0),
        dusk: true,
        time: 0.0,
    },
    Shot {
        name: "lake_up_day",
        scene: "lake",
        eye: Vec3::new(0.2, -2.0, 8.5),
        target: Vec3::new(0.0, 0.6, 5.0),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "lake_waterline_day",
        scene: "lake",
        eye: Vec3::new(-0.4, 0.01, 10.5),
        target: Vec3::new(0.0, -0.4, 4.0),
        dusk: false,
        time: 0.0,
    },
    Shot {
        name: "lake_waterline_dusk",
        scene: "lake",
        eye: Vec3::new(-0.4, 0.01, 10.5),
        target: Vec3::new(0.0, -0.4, 4.0),
        dusk: true,
        time: 0.0,
    },
];

/// The shot's scene: Bevy's atmosphere and its sun, mid-morning or low at dusk.
fn scene(shot: &Shot) -> Scene {
    let hour = if shot.dusk { 17.4 } else { 10.5 };
    Scene {
        camera: Camera {
            eye: shot.eye,
            target: shot.target,
            up: Vec3::Y,
            fov_y: 55f32.to_radians(),
            near: 0.1,
            ev100: if shot.dusk { 12.0 } else { 14.0 },
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: -DayCycle::default().to_sun(hour),
            color: Vec3::ONE,
            illuminance: RAW_SUNLIGHT,
            shadows: Some(SunShadows {
                max_distance: 60.0,
                ..SunShadows::default()
            }),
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
        time: shot.time,
    }
}

fn main() {
    let timing = std::env::args().any(|a| a == "--time");
    // Only the hidden water table (#301, #357), for A/B timing.
    let time_hidden = std::env::args().any(|a| a == "--time-hidden");
    let out = Path::new("target/water");
    std::fs::create_dir_all(out).unwrap();

    // Content: meshes, the gravel texture, materials, then the two scenes' objects.
    let stone = MeshData::shape(Shape::Sphere {
        radius: 1.0,
        sectors: 24,
        stacks: 16,
    });
    let meshes = vec![
        heightfield(
            Vec2::new(-9.0, -13.0),
            Vec2::new(9.0, 13.0),
            (144, 208),
            1.6,
            stream_height,
        ),
        stream_ribbon(-12.0, 12.0, 96),
        heightfield(
            Vec2::new(-24.0, -24.0),
            Vec2::new(24.0, 24.0),
            (160, 160),
            1.6,
            lake_height,
        ),
        MeshData::shape(Shape::Plane(Vec2::new(34.0, 34.0))),
        stone,
    ];
    let (stream_bed, stream_water, lake_bed, lake_water, stone) = (0, 1, 2, 3, 4);
    let gravel_texture = gravel();
    let gpu = Headless::new().expect("an adapter");
    println!("adapter: {} ({:?})", gpu.adapter.name, gpu.adapter.backend);
    let mut world = World::new(gpu.renderer());
    let texture = world.add_texture(&gravel_texture);
    let materials = vec![
        Material::Lit(Box::new(StandardMaterial {
            base_color_texture: Some(texture),
            perceptual_roughness: 0.85,
            ..StandardMaterial::default()
        })),
        Material::Lit(Box::new(StandardMaterial {
            perceptual_roughness: 0.7,
            ..StandardMaterial::color(Vec3::new(0.32, 0.31, 0.29))
        })),
        // A clear woodland stream: a little tannin (blue absorbed too), a slight current-driven
        // chop, following the ribbon's UVs downstream.
        Material::Water(WaterMaterial {
            absorption: Vec3::new(1.1, 0.55, 0.7),
            scattering: Vec3::new(0.012, 0.016, 0.008),
            flow: Vec2::new(0.45, 0.0),
            flow_space: FlowSpace::Uv,
            ripple_scale: 0.7,
            ripple_strength: 0.14,
            ripple_drift: 0.05,
            perceptual_roughness: 0.08,
            refraction: 0.035,
            fallback_depth: 0.5,
            // Water v2 (#229): small wavelets riding the current, foam in the shallowest
            // margins and around the stones, caustics on the gravel, the current from the
            // ribbon's vertex colour.
            waves: 0.035,
            wave_length: 0.25,
            wave_direction: Vec2::ZERO,
            foam: 0.6,
            foam_depth: 0.05,
            foam_width: 0.35,
            caustics: 0.2,
            caustic_scale: 0.3,
            vertex_inputs: true,
            ..WaterMaterial::default()
        }),
        // A calm lake: clear water that darkens and reflects with depth, faint wind ripples.
        Material::Water(WaterMaterial {
            absorption: Vec3::new(0.6, 0.32, 0.28),
            scattering: Vec3::new(0.004, 0.01, 0.011),
            flow: Vec2::ZERO,
            ripple_scale: 1.6,
            ripple_strength: 0.025,
            ripple_drift: 0.05,
            perceptual_roughness: 0.05,
            refraction: 0.015,
            fallback_depth: 3.0,
            // Glassy: barely any waves, a thin broken line of foam at the water's edge,
            // caustics on the shelf.
            waves: 0.006,
            wave_length: 0.5,
            foam: 0.35,
            foam_depth: 0.03,
            foam_width: 0.25,
            caustics: 0.15,
            caustic_scale: 0.45,
            ..WaterMaterial::default()
        }),
    ];
    let (bed_material, stone_material, stream_material, lake_material) = (0, 1, 2, 3);
    let mesh_ids: Vec<MeshId> = meshes.iter().map(|m| world.add_mesh(m)).collect();
    let material_ids: Vec<MaterialId> = materials
        .iter()
        .map(|m| match m {
            Material::Lit(m) => world.add_material(m),
            Material::Water(w) => world.add_water_material(w),
        })
        .collect();
    let placed = |mesh, material, transform| Object {
        mesh,
        material,
        transform,
    };
    let stone_at = |x: f32, y: f32, z: f32, size: Vec3, turn: f32| {
        placed(
            stone,
            stone_material,
            Mat4::from_scale_rotation_translation(
                size,
                Quat::from_rotation_y(turn),
                Vec3::new(x, y, z),
            ),
        )
    };
    let c = stream_centre;
    let stream = vec![
        placed(stream_bed, bed_material, Mat4::IDENTITY),
        placed(stream_water, stream_material, Mat4::IDENTITY),
        // Exposed stones the current passes, and one just under the surface.
        stone_at(c(-4.0) + 0.3, -0.12, -4.0, Vec3::new(0.45, 0.3, 0.38), 0.4),
        stone_at(c(-1.5) - 0.6, -0.15, -1.5, Vec3::new(0.35, 0.24, 0.3), 1.1),
        stone_at(c(1.0) + 0.5, -0.1, 1.0, Vec3::new(0.55, 0.32, 0.42), 2.0),
        stone_at(c(-6.0) - 0.2, -0.36, -6.0, Vec3::new(0.3, 0.2, 0.26), 0.7),
        stone_at(c(3.5) - 0.4, -0.08, 3.5, Vec3::new(0.3, 0.22, 0.3), 0.2),
    ];
    let lake = vec![
        placed(lake_bed, bed_material, Mat4::IDENTITY),
        placed(lake_water, lake_material, Mat4::IDENTITY),
        stone_at(-6.0, 0.1, 11.0, Vec3::new(0.9, 0.6, 0.8), 0.5),
        stone_at(5.5, -0.2, 9.5, Vec3::new(0.6, 0.35, 0.5), 1.3),
        stone_at(-2.0, -0.55, 8.0, Vec3::new(0.4, 0.3, 0.4), 2.1),
        stone_at(10.5, 0.4, -6.0, Vec3::new(1.4, 1.0, 1.2), 0.9),
    ];
    let objects = |name: &str| if name == "stream" { &stream } else { &lake };
    let instances = |objects: &[Object], water: bool| -> Vec<Instance> {
        objects
            .iter()
            .filter(|o| water || !matches!(materials[o.material], Material::Water(_)))
            .map(|o| Instance {
                mesh: mesh_ids[o.mesh],
                material: material_ids[o.material],
                world_from_local: o.transform,
                skin: None,
                shadow: Default::default(),
                appearance: Default::default(),
                previous_world_from_local: None,
            })
            .collect()
    };

    // Every shot with all the water effects (`<shot>.native.png`) and with none of them, the low
    // quality tier's water (`<shot>.low.png`, #229).
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let save = |path: &Path, rgba: &[u8]| {
        image::save_buffer(path, rgba, WIDTH, HEIGHT, image::ExtendedColorType::Rgba8).unwrap();
        println!("{}", path.display());
    };
    for shot in SHOTS {
        for (effects, suffix) in [(WaterEffects::ALL, "native"), (WaterEffects::NONE, "low")] {
            viewport.set_water_effects(effects);
            let frame = gpu
                .render(
                    &mut viewport,
                    &world,
                    &scene(shot),
                    &instances(objects(shot.scene), true),
                )
                .unwrap();
            save(
                &out.join(format!("{}.{suffix}.png", shot.name)),
                &frame.rgba,
            );
        }
    }
    viewport.set_water_effects(WaterEffects::ALL);

    // Under the lake's surface (#230): the lake's water volume, a translucent pane straddling the
    // surface and one under it, and a column of bubbles (alpha-blended, lit) rising through the
    // surface beside additive sparks above and below it; each shot with the volume
    // (`<shot>.native.png`) and without it, as before #230 (`<shot>.before.png`).
    let lake_volume = match &materials[lake_material] {
        Material::Water(w) => {
            WaterVolume::new(Vec3::new(-17.0, -3.2, -17.0), Vec3::new(17.0, 0.0, 17.0), w)
        }
        Material::Lit(_) => unreachable!(),
    };
    let pane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::new(1.2, 1.6))));
    let tinted = world.add_material(&StandardMaterial {
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 0.3,
        double_sided: true,
        ..StandardMaterial {
            base_color: Vec4::new(0.35, 0.75, 0.3, 0.45),
            ..StandardMaterial::default()
        }
    });
    let mut underwater_instances = instances(&lake, true);
    for (x, y, z) in [(-1.6, -0.1, 6.5), (1.2, -1.3, 5.0)] {
        underwater_instances.push(Instance {
            mesh: pane,
            material: tinted,
            world_from_local: Mat4::from_rotation_translation(
                Quat::from_rotation_y(0.5) * Quat::from_rotation_x(90f32.to_radians()),
                Vec3::new(x, y, z),
            ),
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    }
    let particle_emitter = |blend, lighting| render_engine::particles::Emitter {
        capacity: 64,
        spawner: render_engine::particles::Spawner::rate(64.0),
        seed: 1,
        init: vec![],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: render_engine::particles::Orient::CameraPlane,
        texture: None,
        roundness: 1.0,
        depth_fade: 0.0,
        blend,
        lighting,
        fog: false,
        active: false,
        cosmetic: false,
    };
    let bubbles = world.add_emitter(&particle_emitter(
        render_engine::particles::ParticleBlend::Alpha,
        Some(Default::default()),
    ));
    let sparks = world.add_emitter(&particle_emitter(
        render_engine::particles::ParticleBlend::Add,
        None,
    ));
    let feed = |world: &mut World| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let state =
            |position: Vec3, size: f32, color: Vec4| render_engine::particles::ParticleState {
                position,
                age: 0.0,
                lifetime: 1.0e6,
                size,
                color,
                ..Default::default()
            };
        let column: Vec<_> = (0..24)
            .map(|i| {
                let y = -2.4 + 0.12 * i as f32;
                let x = 0.15 * (1.7 * i as f32).sin();
                state(
                    Vec3::new(x - 0.2, y, 6.0),
                    0.08,
                    Vec4::new(0.8, 0.9, 0.95, 0.6),
                )
            })
            .collect();
        world.set_particles(&mut encoder, bubbles, &column);
        let lights: Vec<_> = (0..12)
            .map(|i| {
                let y = -0.9 + 0.18 * i as f32;
                let x = 2.0 + 0.3 * (2.3 * i as f32).cos();
                state(Vec3::new(x, y, 6.8), 0.06, Vec4::new(6.0, 3.0, 0.8, 1.0))
            })
            .collect();
        world.set_particles(&mut encoder, sparks, &lights);
        gpu.queue.submit([encoder.finish()]);
    };
    feed(&mut world);
    for shot in UNDERWATER_SHOTS {
        for (volume, suffix) in [(Some(lake_volume), "native"), (None, "before")] {
            viewport.set_water_volume(volume);
            let frame = gpu
                .render(&mut viewport, &world, &scene(shot), &underwater_instances)
                .unwrap();
            save(
                &out.join(format!("{}.{suffix}.png", shot.name)),
                &frame.rgba,
            );
        }
    }
    // `--dive`: the camera swims along the lake, crossing its surface four times, 12 frames a
    // second of scene time, with the volume and without it (`lake_dive[_before]_NNN.png`).
    if std::env::args().any(|a| a == "--dive") {
        for (volume, name) in [(Some(lake_volume), "lake_dive"), (None, "lake_dive_before")] {
            viewport.set_water_volume(volume);
            for i in 0..192 {
                let t = i as f32 / 12.0;
                let z = 11.0 - 0.55 * t;
                // At most 2.3 cm a frame, so a crossing (the near plane's ±5 cm) takes several frames.
                let y = -0.15 + 0.35 * (t * std::f32::consts::TAU / 8.0).sin();
                let shot = Shot {
                    name,
                    scene: "lake",
                    eye: Vec3::new(-0.6, y, z),
                    target: Vec3::new(0.0, y - 0.35, z - 4.0),
                    dusk: false,
                    time: t,
                };
                let frame = gpu
                    .render(&mut viewport, &world, &scene(&shot), &underwater_instances)
                    .unwrap();
                save(&out.join(format!("{name}_{i:03}.png")), &frame.rgba);
            }
        }
    }
    viewport.set_water_volume(None);
    world.remove_emitter(bubbles);
    world.remove_emitter(sparks);

    // Local reflections (#228): the stream and lake with trees on their banks, a figure walking
    // along the lake's shore and a raised stone pool beside the lake (a second water plane),
    // each shot with reflections (`<shot>.reflect.png`) and with the material's environment
    // reflection alone (`<shot>.props.png`); `--reflections` adds 48 frames of a camera moving
    // along the lake's shore while the figure walks, both ways (`lake_reflect[_env]_NNN.png`).
    let trunk = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::new(0.28, 2.4, 0.28))));
    let ball = world.add_mesh(&MeshData::shape(Shape::Sphere {
        radius: 1.0,
        sectors: 20,
        stacks: 12,
    }));
    let block = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let pool_surface = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(2.8))));
    let lit = |color: Vec3, roughness: f32| StandardMaterial {
        perceptual_roughness: roughness,
        ..StandardMaterial::color(color)
    };
    let bark = world.add_material(&lit(Vec3::new(0.18, 0.12, 0.08), 0.9));
    let leaves = world.add_material(&lit(Vec3::new(0.1, 0.22, 0.06), 0.85));
    let clothes = world.add_material(&lit(Vec3::new(0.55, 0.12, 0.08), 0.7));
    let skin = world.add_material(&lit(Vec3::new(0.6, 0.42, 0.32), 0.6));
    let rim = world.add_material(&lit(Vec3::new(0.42, 0.4, 0.37), 0.8));
    let pool_water = material_ids[lake_material];
    let instance = |mesh, material, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let tree = |ground: Vec3, size: f32| {
        [
            instance(
                trunk,
                bark,
                Mat4::from_scale_rotation_translation(
                    Vec3::splat(size),
                    Quat::IDENTITY,
                    ground + Vec3::Y * 1.2 * size,
                ),
            ),
            instance(
                ball,
                leaves,
                Mat4::from_scale_rotation_translation(
                    Vec3::new(1.3, 1.7, 1.3) * size,
                    Quat::IDENTITY,
                    ground + Vec3::Y * 3.2 * size,
                ),
            ),
        ]
    };
    let figure = |at: Vec3, facing: f32| {
        let turn = Quat::from_rotation_y(facing);
        [
            instance(
                block,
                clothes,
                Mat4::from_scale_rotation_translation(
                    Vec3::new(0.45, 1.25, 0.28),
                    turn,
                    at + Vec3::Y * 0.65,
                ),
            ),
            instance(
                ball,
                skin,
                Mat4::from_scale_rotation_translation(Vec3::splat(0.13), turn, at + Vec3::Y * 1.45),
            ),
        ]
    };
    // Where the figure walks at `t` seconds: along the lake's north-east shore.
    let walker = |t: f32| {
        let a = 0.95 + 0.06 * t;
        let r = 13.4;
        let (x, z) = (r * a.cos(), r * a.sin());
        (Vec3::new(x, lake_height(x, z).max(0.0), z), -a)
    };
    let mut stream_props = Vec::new();
    for (i, z) in [-8.0f32, -5.5, -2.0, 1.5, 4.5, 8.0].into_iter().enumerate() {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let x =
            stream_centre(z) + side * (stream_half_width(z) + 1.6 + 0.4 * (i as f32 * 1.7).sin());
        stream_props.extend(tree(
            Vec3::new(x, stream_height(x, z) - 0.05, z),
            0.9 + 0.1 * (i % 3) as f32,
        ));
    }
    let mut lake_props = Vec::new();
    for i in 0..9 {
        let a = 0.3 + i as f32 * 0.62;
        // None in front of the shore shots' camera (south, at 1.5 rad).
        if (a - 1.5).abs() < 0.4 {
            continue;
        }
        let r = 15.5 + 1.5 * (i as f32 * 2.3).sin();
        let (x, z) = (r * a.cos(), r * a.sin());
        lake_props.extend(tree(
            Vec3::new(x, lake_height(x, z) - 0.05, z),
            1.1 + 0.15 * (i % 3) as f32,
        ));
    }
    // A raised stone pool south-east of the lake: its water 0.75 m up, a second plane.
    let pool_at = Vec3::new(12.0, 0.0, -9.0);
    lake_props.push(instance(
        block,
        rim,
        Mat4::from_scale_rotation_translation(
            Vec3::new(3.0, 0.3, 3.0),
            Quat::IDENTITY,
            pool_at + Vec3::Y * 0.15,
        ),
    ));
    for (offset, size) in [
        (Vec3::new(1.55, 0.45, 0.0), Vec3::new(0.3, 0.9, 3.4)),
        (Vec3::new(-1.55, 0.45, 0.0), Vec3::new(0.3, 0.9, 3.4)),
        (Vec3::new(0.0, 0.45, 1.55), Vec3::new(3.4, 0.9, 0.3)),
        (Vec3::new(0.0, 0.45, -1.55), Vec3::new(3.4, 0.9, 0.3)),
    ] {
        lake_props.push(instance(
            block,
            rim,
            Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, pool_at + offset),
        ));
    }
    lake_props.push(instance(
        pool_surface,
        pool_water,
        Mat4::from_translation(pool_at + Vec3::Y * 0.75),
    ));
    let reflect_instances = |scene_name: &str, t: f32| {
        let mut list = instances(objects(scene_name), true);
        if scene_name == "stream" {
            list.extend_from_slice(&stream_props);
        } else {
            list.extend_from_slice(&lake_props);
            let (at, facing) = walker(t);
            list.extend(figure(at, facing));
        }
        list
    };
    for shot in SHOTS.iter().filter(|s| s.time == 0.0) {
        for (reflections, suffix) in [
            (Some(WaterReflections::default()), "reflect"),
            (None, "props"),
        ] {
            viewport.set_water_reflections(gpu.renderer(), reflections);
            let frame = gpu
                .render(
                    &mut viewport,
                    &world,
                    &scene(shot),
                    &reflect_instances(shot.scene, 0.0),
                )
                .unwrap();
            save(
                &out.join(format!("{}.{suffix}.png", shot.name)),
                &frame.rgba,
            );
        }
    }
    if std::env::args().any(|a| a == "--reflections") {
        for (reflections, name) in [
            (Some(WaterReflections::default()), "lake_reflect"),
            (None, "lake_reflect_env"),
        ] {
            viewport.set_water_reflections(gpu.renderer(), reflections);
            for i in 0..48 {
                let t = i as f32 / 12.0;
                let a = 0.55 + 0.05 * t;
                let shot = Shot {
                    name,
                    scene: "lake",
                    eye: Vec3::new(10.5 * a.cos(), 1.2, 10.5 * a.sin()) - Vec3::new(4.0, 0.0, 4.0),
                    target: Vec3::new(12.0 * (a + 0.5).cos(), 0.6, 12.0 * (a + 0.5).sin()),
                    dusk: false,
                    time: t,
                };
                let frame = gpu
                    .render(
                        &mut viewport,
                        &world,
                        &scene(&shot),
                        &reflect_instances("lake", t),
                    )
                    .unwrap();
                save(&out.join(format!("{name}_{i:03}.png")), &frame.rgba);
            }
        }
    }
    viewport.set_water_reflections(gpu.renderer(), None);

    // `--sequence`: a moving camera down the stream and over the lake's shore, 12 frames a second
    // of scene time, for recordings (`<scene>_moving_NNN.png`).
    if std::env::args().any(|a| a == "--sequence") {
        let frames = 48;
        for (name, scene_name) in [("stream_moving", "stream"), ("lake_moving", "lake")] {
            for i in 0..frames {
                let t = i as f32 / 12.0;
                let shot = if scene_name == "stream" {
                    let z = -9.0 + 1.1 * t;
                    Shot {
                        name,
                        scene: scene_name,
                        eye: Vec3::new(stream_centre(z) + 1.4, 0.9, z),
                        target: Vec3::new(stream_centre(z + 5.0), -0.2, z + 5.0),
                        dusk: false,
                        time: t,
                    }
                } else {
                    let a = 1.2 + 0.08 * t;
                    Shot {
                        name,
                        scene: scene_name,
                        eye: Vec3::new(14.0 * a.cos(), 1.4, 14.0 * a.sin()),
                        target: Vec3::new(4.0 * a.cos(), -0.4, 4.0 * a.sin()),
                        dusk: false,
                        time: t,
                    }
                };
                let frame = gpu
                    .render(
                        &mut viewport,
                        &world,
                        &scene(&shot),
                        &instances(objects(scene_name), true),
                    )
                    .unwrap();
                save(&out.join(format!("{name}_{i:03}.png")), &frame.rgba);
            }
        }
    }

    export(
        out,
        &meshes,
        &gravel_texture,
        &materials,
        &[("stream", &stream), ("lake", &lake)],
    );

    if timing || time_hidden {
        let (w, h) = (1920, 1080);
        // Hidden water (#301) and slivers of it (#357): the lake from its shore behind a ruin's
        // wall that hides all of its water (the trees above it stay in view), the same wall
        // with a 5 mm slit that shows a strip of the water a few pixels wide, and the lake from
        // its shore (`lake_shore_day`), with `skip_hidden` off (every plane draws, as before
        // #301) and on, after a few frames for the counts to arrive: GPU p50 / p95 of 200
        // frames, the reflection passes' p50, their count and whether the frames match.
        println!("\n| view | skip_hidden | GPU ms p50 / p95 | reflection passes p50 | planes |");
        println!("| --- | --- | --- | --- | --- |");
        // From behind the lake's shore (its water reaches 17 m from the centre), looking as
        // `lake_shore_day` does.
        let behind = scene(&Shot {
            name: "lake_hidden",
            scene: "lake",
            eye: Vec3::new(1.0, 1.3, 22.0),
            target: Vec3::new(0.0, -0.4, 11.5),
            dusk: false,
            time: 0.0,
        });
        // From 20 m left of the eye to `to` and from `from` to 20 m right of it, from 2 m under
        // the water to 1.6 m above it (over the eye), 2.5 m in front, past the water's edge.
        let wall = |from: f32, to: f32| {
            [(-19.0, to), (from, 21.0)].map(|(a, b)| {
                instance(
                    block,
                    rim,
                    Mat4::from_scale_rotation_translation(
                        Vec3::new(b - a, 3.6, 0.5),
                        Quat::IDENTITY,
                        Vec3::new(0.5 * (a + b), -0.2, 19.5),
                    ),
                )
            })
        };
        let lake_list = reflect_instances("lake", 0.0);
        let with = |walls: [Instance; 2]| {
            let mut list = lake_list.clone();
            list.extend(walls);
            list
        };
        let open = scene(SHOTS.iter().find(|s| s.name == "lake_shore_day").unwrap());
        let views = [
            ("lake_hidden", &behind, with(wall(1.0, 1.0))),
            ("lake_sliver", &behind, with(wall(1.0025, 0.9975))),
            ("lake_shore_day", &open, lake_list.clone()),
        ];
        for (name, s, list) in &views {
            let mut frames = Vec::new();
            for skip_hidden in [false, true] {
                let mut v = Viewport::new(gpu.renderer(), w, h);
                v.set_water_reflections(
                    gpu.renderer(),
                    Some(WaterReflections {
                        skip_hidden,
                        ..WaterReflections::default()
                    }),
                );
                let mut frame = None;
                for _ in 0..6 {
                    frame = Some(gpu.render(&mut v, &world, s, list).unwrap());
                }
                let frame = frame.expect("rendered");
                save_sized(
                    &out.join(format!("{name}.skip-{skip_hidden}.png")),
                    &frame.rgba,
                    w,
                    h,
                );
                frames.push(frame.rgba);
                let Ok(times) = gpu.gpu_frame_times(&mut v, &mut world, s, list, 200, None) else {
                    return;
                };
                let mut total = times.total.clone();
                total.sort_by(f64::total_cmp);
                let labels = v.pass_labels();
                let mut passes: Vec<f64> = times
                    .passes
                    .iter()
                    .map(|p| {
                        labels
                            .iter()
                            .zip(p)
                            .filter(|(l, _)| **l == "water reflection")
                            .map(|(_, t)| t)
                            .sum()
                    })
                    .collect();
                passes.sort_by(f64::total_cmp);
                println!(
                    "| {name} | {skip_hidden} | {:.3} / {:.3} | {:.3} | {} |",
                    total[total.len() / 2],
                    total[total.len() * 95 / 100],
                    passes[passes.len() / 2] + 0.0,
                    labels.iter().filter(|l| **l == "water reflection").count()
                );
            }
            let differ = frames[0]
                .chunks(4)
                .zip(frames[1].chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            println!("{name} pixels that differ: {differ}");
        }
    }

    if timing {
        // At the consumer's resolution: each view with its water and without it.
        let (w, h) = (1920, 1080);
        let mut viewport = Viewport::new(gpu.renderer(), w, h);
        println!(
            "\n| view | GPU ms with water | without | water's share | CPU prepare+encode µs with / without | water texture |"
        );
        println!("| --- | --- | --- | --- | --- | --- |");
        for name in ["stream_close_day", "lake_shore_day", "lake_above_day"] {
            let shot = SHOTS.iter().find(|s| s.name == name).unwrap();
            let s = scene(shot);
            let mut row = Vec::new();
            let mut cpu = Vec::new();
            let mut memory = 0;
            for water in [true, false] {
                let list = instances(objects(shot.scene), water);
                let times = gpu.gpu_frame_times(&mut viewport, &mut world, &s, &list, 200, None);
                let mut total = match times {
                    Ok(t) => t.total,
                    Err(e) => {
                        println!("no GPU timing: {e}");
                        return;
                    }
                };
                total.sort_by(f64::total_cmp);
                row.push(total[total.len() / 2]);
                if water {
                    memory = viewport.memory().water_texture_bytes;
                }
                // CPU: prepare and encode, the consumer's per-frame calls, without submitting.
                let renderer = gpu.renderer();
                let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: render_engine::headless::COLOR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = target.create_view(&Default::default());
                let runs = 300;
                let start = Instant::now();
                for _ in 0..runs {
                    renderer.prepare(&mut viewport, &world, &s, &list);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.encode(&mut encoder, &viewport, &world, &view, None);
                    drop(encoder.finish());
                }
                cpu.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(runs));
            }
            println!(
                "| {name} | {:.3} | {:.3} | {:+.3} ms | {:.0} / {:.0} | {:.1} MiB |",
                row[0],
                row[1],
                row[0] - row[1],
                cpu[0],
                cpu[1],
                memory as f64 / (1024.0 * 1024.0)
            );
        }

        // The view from inside the lake (#230): each view with its water volume and without it
        // (as before #230), GPU p50 / p95 of 200 frames, the underwater part's own p50, and
        // the CPU's prepare + encode.
        println!(
            "\n| view | GPU ms p50 / p95 with volume | without | underwater part p50 | CPU µs with / without |"
        );
        println!("| --- | --- | --- | --- | --- |");
        for shot in UNDERWATER_SHOTS.iter().filter(|s| !s.dusk) {
            let s = scene(shot);
            let mut cells = Vec::new();
            let mut part = 0.0;
            let mut cpu = Vec::new();
            for volume in [Some(lake_volume), None] {
                viewport.set_water_volume(volume);
                let Ok(times) = gpu.gpu_frame_times(
                    &mut viewport,
                    &mut world,
                    &s,
                    &underwater_instances,
                    200,
                    None,
                ) else {
                    return;
                };
                let mut total = times.total.clone();
                total.sort_by(f64::total_cmp);
                cells.push(format!(
                    "{:.3} / {:.3}",
                    total[total.len() / 2],
                    total[total.len() * 95 / 100]
                ));
                if let Some(i) = viewport
                    .pass_labels()
                    .iter()
                    .position(|l| *l == "underwater")
                {
                    let mut own: Vec<f64> = times.passes.iter().map(|p| p[i]).collect();
                    own.sort_by(f64::total_cmp);
                    part = own[own.len() / 2];
                }
                let renderer = gpu.renderer();
                let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: render_engine::headless::COLOR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = target.create_view(&Default::default());
                let runs = 300;
                let start = Instant::now();
                for _ in 0..runs {
                    renderer.prepare(&mut viewport, &world, &s, &underwater_instances);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.encode(&mut encoder, &viewport, &world, &view, None);
                    drop(encoder.finish());
                }
                cpu.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(runs));
            }
            println!(
                "| {} | {} | {} | {part:.3} | {:.0} / {:.0} |",
                shot.name, cells[0], cells[1], cpu[0], cpu[1]
            );
        }
        viewport.set_water_volume(None);

        // Local reflections (#228): each view with its trees, figure and pool, with the
        // environment only, with reflections at their defaults (half size, two planes, every
        // frame) and at quarter size: GPU p50 / p95 of 200 frames, the
        // reflection passes' own p50 (summed), CPU prepare + encode, and their memory.
        println!(
            "\n| view | reflections | GPU ms p50 / p95 | reflection passes p50 | planes | CPU µs | memory |"
        );
        println!("| --- | --- | --- | --- | --- | --- | --- |");
        let variants = [
            ("environment only", None),
            ("default (½ size)", Some(WaterReflections::default())),
            (
                "¼ size",
                Some(WaterReflections {
                    scale: 0.25,
                    ..WaterReflections::default()
                }),
            ),
        ];
        for name in [
            "stream_close_day",
            "stream_above_day",
            "lake_shore_day",
            "lake_above_day",
        ] {
            let shot = SHOTS.iter().find(|s| s.name == name).unwrap();
            let s = scene(shot);
            let list = reflect_instances(shot.scene, 0.0);
            for (label, reflections) in variants {
                viewport.set_water_reflections(gpu.renderer(), reflections);
                let Ok(times) =
                    gpu.gpu_frame_times(&mut viewport, &mut world, &s, &list, 200, None)
                else {
                    return;
                };
                let mut total = times.total.clone();
                total.sort_by(f64::total_cmp);
                let labels = viewport.pass_labels();
                let mut passes: Vec<f64> = times
                    .passes
                    .iter()
                    .map(|p| {
                        labels
                            .iter()
                            .zip(p)
                            .filter(|(l, _)| **l == "water reflection")
                            .map(|(_, t)| t)
                            .sum()
                    })
                    .collect();
                passes.sort_by(f64::total_cmp);
                let planes = labels.iter().filter(|l| **l == "water reflection").count();
                let renderer = gpu.renderer();
                let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: render_engine::headless::COLOR_FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                let view = target.create_view(&Default::default());
                let runs = 300;
                let start = Instant::now();
                for _ in 0..runs {
                    renderer.prepare(&mut viewport, &world, &s, &list);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    renderer.encode(&mut encoder, &viewport, &world, &view, None);
                    drop(encoder.finish());
                }
                let cpu = start.elapsed().as_secs_f64() * 1e6 / f64::from(runs);
                println!(
                    "| {name} | {label} | {:.3} / {:.3} | {:.3} | {planes} | {cpu:.0} | {:.1} MiB |",
                    total[total.len() / 2],
                    total[total.len() * 95 / 100],
                    passes[passes.len() / 2],
                    viewport.memory().water_reflection_texture_bytes as f64 / (1024.0 * 1024.0)
                );
            }
        }
        viewport.set_water_reflections(gpu.renderer(), None);

        // of them, the same views: GPU p50 / p95 of 200 frames.
        let tiers = [
            ("none (low)", WaterEffects::NONE),
            (
                "local flow",
                WaterEffects {
                    local_flow: true,
                    ..WaterEffects::NONE
                },
            ),
            (
                "waves",
                WaterEffects {
                    waves: true,
                    ..WaterEffects::NONE
                },
            ),
            (
                "foam",
                WaterEffects {
                    foam: true,
                    ..WaterEffects::NONE
                },
            ),
            (
                "caustics",
                WaterEffects {
                    caustics: true,
                    ..WaterEffects::NONE
                },
            ),
            (
                "medium (all but caustics)",
                WaterEffects {
                    caustics: false,
                    ..WaterEffects::ALL
                },
            ),
            ("all (high)", WaterEffects::ALL),
        ];
        println!("\n| view | water effects | GPU ms p50 | p95 | vs none p50 |");
        println!("| --- | --- | --- | --- | --- |");
        for name in ["stream_close_day", "stream_above_day", "lake_shore_day"] {
            let shot = SHOTS.iter().find(|s| s.name == name).unwrap();
            let s = scene(shot);
            let list = instances(objects(shot.scene), true);
            let mut none = 0.0;
            for (label, effects) in tiers {
                viewport.set_water_effects(effects);
                let Ok(times) =
                    gpu.gpu_frame_times(&mut viewport, &mut world, &s, &list, 200, None)
                else {
                    return;
                };
                let mut total = times.total;
                total.sort_by(f64::total_cmp);
                let p50 = total[total.len() / 2];
                let p95 = total[total.len() * 95 / 100];
                if effects == WaterEffects::NONE {
                    none = p50;
                }
                println!(
                    "| {name} | {label} | {p50:.3} | {p95:.3} | {:+.3} ms |",
                    p50 - none
                );
            }
        }
    }
}

fn v3(v: Vec3) -> Value {
    json!([v.x, v.y, v.z])
}

/// The meshes, texture, materials, scenes and shots for `examples/water_web/main.js`.
fn export(
    out: &Path,
    meshes: &[MeshData],
    texture: &TextureData,
    materials: &[Material],
    scenes: &[(&str, &Vec<Object>)],
) {
    let mut bin: Vec<u8> = Vec::new();
    let push = |bin: &mut Vec<u8>, data: &[f32]| {
        let offset = bin.len();
        for v in data {
            bin.extend_from_slice(&v.to_le_bytes());
        }
        json!({ "offset": offset, "count": data.len() })
    };
    let meshes: Vec<Value> = meshes
        .iter()
        .map(|m| {
            let positions = push(
                &mut bin,
                &m.positions
                    .iter()
                    .flat_map(|v| v.to_array())
                    .collect::<Vec<_>>(),
            );
            let normals = push(
                &mut bin,
                &m.normals
                    .iter()
                    .flat_map(|v| v.to_array())
                    .collect::<Vec<_>>(),
            );
            let uvs = (!m.uvs.is_empty()).then(|| {
                push(
                    &mut bin,
                    &m.uvs.iter().flat_map(|v| v.to_array()).collect::<Vec<_>>(),
                )
            });
            let colors = (!m.colors.is_empty()).then(|| {
                push(
                    &mut bin,
                    &m.colors
                        .iter()
                        .flat_map(|v| v.to_array())
                        .collect::<Vec<_>>(),
                )
            });
            let offset = bin.len();
            for i in &m.indices {
                bin.extend_from_slice(&i.to_le_bytes());
            }
            json!({
                "positions": positions,
                "normals": normals,
                "uvs": uvs,
                "colors": colors,
                "indices": { "offset": offset, "count": m.indices.len() },
            })
        })
        .collect();
    let levels: Vec<Value> = texture
        .levels
        .iter()
        .map(|l| {
            let offset = bin.len();
            bin.extend_from_slice(l);
            json!({ "offset": offset, "length": l.len() })
        })
        .collect();
    let materials: Vec<Value> = materials
        .iter()
        .map(|m| match m {
            Material::Lit(m) => json!({
                "kind": "lit",
                "baseColor": v3(m.base_color.truncate()),
                "perceptualRoughness": m.perceptual_roughness,
                "baseColorTexture": m.base_color_texture.map(|_| 0),
            }),
            Material::Water(w) => json!({
                "kind": "water",
                "absorption": v3(w.absorption),
                "scattering": v3(w.scattering),
                "flow": [w.flow.x, w.flow.y],
                "flowSpace": match w.flow_space { FlowSpace::World => "world", FlowSpace::Uv => "uv" },
                "rippleScale": w.ripple_scale,
                "rippleStrength": w.ripple_strength,
                "rippleDrift": w.ripple_drift,
                "perceptualRoughness": w.perceptual_roughness,
                "refraction": w.refraction,
                "fallbackDepth": w.fallback_depth,
                "waves": w.waves,
                "waveLength": w.wave_length,
                "waveDirection": [w.wave_direction.x, w.wave_direction.y],
                "foam": w.foam,
                "foamDepth": w.foam_depth,
                "foamWidth": w.foam_width,
                "caustics": w.caustics,
                "causticScale": w.caustic_scale,
                "vertexInputs": w.vertex_inputs,
                "doubleSided": w.double_sided,
            }),
        })
        .collect();
    let scenes: serde_json::Map<String, Value> = scenes
        .iter()
        .map(|(name, objects)| {
            let list: Vec<Value> = objects
                .iter()
                .map(|o| {
                    json!({
                        "mesh": o.mesh,
                        "material": o.material,
                        "matrix": o.transform.to_cols_array(),
                    })
                })
                .collect();
            (name.to_string(), Value::Array(list))
        })
        .collect();
    let shots: Vec<Value> = SHOTS
        .iter()
        .map(|shot| {
            let s = scene(shot);
            let sun = s.sun.unwrap();
            let shadows = sun.shadows.unwrap();
            let sky = s.sky.unwrap();
            let disk =
                |d: SunDisk| json!({ "angularSize": d.angular_size, "intensity": d.intensity });
            json!({
                "name": shot.name,
                "scene": shot.scene,
                "time": s.time,
                "camera": {
                    "eye": v3(s.camera.eye),
                    "target": v3(s.camera.target),
                    "fovY": s.camera.fov_y,
                    "near": s.camera.near,
                    "ev100": s.camera.ev100,
                },
                "sun": {
                    "direction": v3(sun.direction),
                    "color": v3(sun.color),
                    "illuminance": sun.illuminance,
                    "shadows": {
                        "numCascades": shadows.num_cascades,
                        "minDistance": shadows.min_distance,
                        "firstCascadeFarBound": shadows.first_cascade_far_bound,
                        "maxDistance": shadows.max_distance,
                        "overlapProportion": shadows.overlap_proportion,
                        "depthBias": shadows.depth_bias,
                        "normalBias": shadows.normal_bias,
                    },
                },
                "sky": {
                    "groundAlbedo": v3(sky.ground_albedo),
                    "sunDisk": disk(sky.sun_disk),
                    "moonDisk": disk(sky.moon_disk),
                    "environmentIntensity": sky.environment_intensity,
                },
                "ambient": { "color": v3(s.ambient.color), "brightness": s.ambient.brightness },
            })
        })
        .collect();
    let doc = json!({
        "width": WIDTH,
        "height": HEIGHT,
        "meshes": meshes,
        "texture": { "width": texture.width, "height": texture.height, "srgb": true, "levels": levels },
        "materials": materials,
        "scenes": scenes,
        "shots": shots,
    });
    std::fs::write(out.join("scenes.json"), doc.to_string()).unwrap();
    std::fs::write(out.join("scenes.bin"), bin).unwrap();
    println!("{}", out.join("scenes.json").display());
}

/// Writes an RGBA8 frame of `width` × `height` to `path`.
fn save_sized(path: &Path, rgba: &[u8], width: u32, height: u32) {
    image::save_buffer(path, rgba, width, height, image::ExtendedColorType::Rgba8).unwrap();
    println!("{}", path.display());
}
