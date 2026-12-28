//! Temporal anti-aliasing, temporal stability evidence (#356; evidence, not a gate): a slow pan
//! past the oracle's `taa_tufts` (tufts of thin, double-sided blade cards over bare ground under a
//! low sun from behind them; `foliage_cards_keep`'s), rendered with the main pass's 4× MSAA
//! (`msaa`), with one sample (`off`), with temporal anti-aliasing and one sample (`taa`, Bevy's
//! configuration; `taa-sharpened` with RCAS at 0.5) and over MSAA (`taa-msaa`), and as a
//! 64×-supersampled reference (4 × 4 the size, box-filtered down, each with 4× MSAA).
//!
//! ```text
//! cargo run --release --example temporal_aa -- target/temporal_aa    # frames as PNG
//! bash scripts/temporal-aa.sh                                        # and their FLIP
//! ```
//!
//! Writes `<out>/<variant>.<frame>.png` and `<out>/reference.<frame>.png` (`FRAMES` frames, the
//! camera moving a quarter pixel a frame at the tufts; the temporal variants settle `SETTLE` frames
//! at the first pose) and prints, per variant, the mean absolute error against the reference over
//! all frames and the frame-to-frame change beyond the reference's (shimmer), in 8-bit levels per
//! channel. `scripts/temporal-aa.sh` adds the oracle's FLIP of each frame against the reference
//! and of consecutive frames.

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{BackFaceNormals, StandardMaterial},
    mesh::{MeshData, Shape},
    renderer::{Msaa, TemporalAntiAliasing, Viewport},
    scene::*,
    world::{Instance, World},
};
use std::path::PathBuf;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const SUPERSAMPLE: u32 = 4;
const FRAMES: usize = 24;
/// Frames the temporal variants draw at the first pose before the pan.
const SETTLE: usize = 96;

/// The oracle's `taa_tufts` view, moved sideways by `frame` quarter pixels at the tufts (4.2 m
/// away: 360 px span 2 · 4.2 · tan(22.5°) ≈ 3.48 m).
fn scene(frame: usize) -> Scene {
    let step = 0.25 * 3.48 / HEIGHT as f32;
    let offset = Vec3::new(-step * frame as f32, 0.0, 0.0);
    Scene {
        camera: Camera {
            eye: Vec3::new(0.4, 1.3, 4.2) + offset,
            target: Vec3::new(0.0, 0.35, 0.0) + offset,
            up: Vec3::Y,
            fov_y: 45f32.to_radians(),
            near: 0.1,
            ev100: 11.5,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.55, 0.70),
        sun: Some(Sun {
            direction: Vec3::new(0.3, -0.35, 1.0).normalize(),
            color: Vec3::new(1.0, 0.85, 0.65),
            illuminance: 20_000.0,
            shadows: Some(SunShadows::single_cascade(12.0)),
        }),
        ambient: Ambient {
            color: Vec3::new(0.75, 0.85, 1.0),
            brightness: 800.0,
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

/// `foliage_cards_keep`'s tufts: three crossed blade cards each, normals up, on bare ground.
fn tufts(world: &mut World) -> Vec<Instance> {
    let mut blade = MeshData::default();
    for k in 0..3 {
        let (s, c) = (k as f32 * 60f32.to_radians()).sin_cos();
        let side = Vec3::new(c, 0.0, s);
        let base = blade.positions.len() as u32;
        for (x, y) in [(-0.14, 0.0), (0.14, 0.0), (0.03, 0.85), (-0.03, 0.85)] {
            blade.positions.push(side * x + Vec3::Y * y);
            blade.normals.push(Vec3::Y);
            blade.uvs.push(Vec2::new(x + 0.5, 1.0 - y));
        }
        blade.indices.extend([0, 1, 2, 0, 2, 3].map(|i| base + i));
    }
    let blade = world.add_mesh(&blade);
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(20.0))));
    let soil = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.20, 0.16, 0.10, 1.0),
        perceptual_roughness: 0.9,
        ..StandardMaterial::default()
    });
    let grass = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.16, 0.36, 0.07, 1.0),
        perceptual_roughness: 0.75,
        double_sided: true,
        back_face_normals: BackFaceNormals::Keep,
        ..StandardMaterial::default()
    });
    let instance = |mesh, material, world_from_local| Instance {
        mesh,
        material,
        world_from_local,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut out = vec![instance(ground, soil, Mat4::IDENTITY)];
    for i in 0..45usize {
        let (col, row) = ((i % 9) as f32, (i / 9) as f32);
        let jitter = ((i * 37 % 11) as f32 / 11.0 - 0.5) * 0.3;
        out.push(instance(
            blade,
            grass,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(0.8 + 0.4 * ((i * 13 % 7) as f32 / 7.0)),
                Quat::from_rotation_y((i * 47 % 360) as f32 * 1f32.to_radians()),
                Vec3::new((col - 4.0) * 0.55 + jitter, 0.0, (row - 2.5) * 0.6),
            ),
        ));
    }
    out
}

/// `rgba` (`SUPERSAMPLE`× the size per axis) box-filtered down, in linear light.
fn downsample(rgba: &[u8]) -> Vec<u8> {
    let s = SUPERSAMPLE as usize;
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let to_linear = |v: u8| (f32::from(v) / 255.0).powf(2.2);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                let mut sum = 0.0;
                for dy in 0..s {
                    for dx in 0..s {
                        let i = ((y * s + dy) * w * s + x * s + dx) * 4 + c;
                        sum += if c == 3 {
                            f32::from(rgba[i]) / 255.0
                        } else {
                            to_linear(rgba[i])
                        };
                    }
                }
                let mean = sum / (s * s) as f32;
                let v = if c == 3 { mean } else { mean.powf(1.0 / 2.2) };
                out[(y * w + x) * 4 + c] = (v * 255.0).round() as u8;
            }
        }
    }
    out
}

fn mean_abs(a: &[u8], b: &[u8]) -> f64 {
    let (sum, n) = a
        .chunks(4)
        .zip(b.chunks(4))
        .flat_map(|(p, q)| (0..3).map(move |c| f64::from(p[c].abs_diff(q[c]))))
        .fold((0.0, 0), |(s, n), d| (s + d, n + 1));
    sum / f64::from(n)
}

fn main() {
    let out = PathBuf::from(
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "target/temporal_aa".into()),
    );
    std::fs::create_dir_all(&out).expect("output directory");
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let mut world = World::new(renderer);
    let instances = tufts(&mut world);
    let variants: [(&str, Msaa, Option<TemporalAntiAliasing>); 5] = [
        ("msaa", Msaa::Sample4, None),
        ("off", Msaa::Off, None),
        ("taa", Msaa::Off, Some(TemporalAntiAliasing::DEFAULT)),
        (
            "taa-sharpened",
            Msaa::Off,
            Some(TemporalAntiAliasing {
                sharpening: 0.5,
                ..TemporalAntiAliasing::DEFAULT
            }),
        ),
        (
            "taa-msaa",
            Msaa::Sample4,
            Some(TemporalAntiAliasing::DEFAULT),
        ),
    ];
    let mut frames: Vec<Vec<Vec<u8>>> = vec![Vec::new(); variants.len() + 1];
    let save = |name: &str, f: usize, rgba: &[u8]| {
        image::save_buffer(
            out.join(format!("{name}.{f:02}.png")),
            rgba,
            WIDTH,
            HEIGHT,
            image::ExtendedColorType::Rgba8,
        )
        .expect("PNG");
    };
    for (k, (name, msaa, taa)) in variants.iter().enumerate() {
        let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
        viewport.set_msaa(renderer, *msaa);
        viewport.set_temporal_anti_aliasing(renderer, *taa);
        if taa.is_some() {
            for _ in 0..SETTLE {
                gpu.render(&mut viewport, &world, &scene(0), &instances)
                    .expect("a frame");
            }
        }
        for f in 0..FRAMES {
            let rgba = gpu
                .render(&mut viewport, &world, &scene(f), &instances)
                .expect("a frame")
                .rgba;
            save(name, f, &rgba);
            frames[k].push(rgba);
        }
    }
    let mut large = Viewport::new(renderer, WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
    for f in 0..FRAMES {
        let big = gpu
            .render(&mut large, &world, &scene(f), &instances)
            .expect("a frame");
        let rgba = downsample(&big.rgba);
        save("reference", f, &rgba);
        frames[variants.len()].push(rgba);
    }
    let reference = &frames[variants.len()];
    for (k, (name, ..)) in variants.iter().enumerate() {
        let frames = &frames[k];
        let error = (0..FRAMES)
            .map(|f| mean_abs(&frames[f], &reference[f]))
            .sum::<f64>()
            / FRAMES as f64;
        let shimmer = (1..FRAMES)
            .map(|f| {
                mean_abs(&frames[f], &frames[f - 1]) - mean_abs(&reference[f], &reference[f - 1])
            })
            .sum::<f64>()
            / (FRAMES - 1) as f64;
        println!(
            "{{\"variant\": \"{name}\", \"error_vs_reference\": {error:.3}, \"shimmer_beyond_reference\": {shimmer:.3}}}"
        );
    }
}
