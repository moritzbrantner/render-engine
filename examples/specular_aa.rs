//! Geometric specular anti-aliasing, temporal stability evidence (#264; evidence, not a gate):
//! a slow pan over a glossy, finely normal-mapped ground under a low sun ahead, its reflection
//! coming towards the camera, rendered without and with `StandardMaterial::specular_anti_aliasing`
//! and as a 16×-supersampled reference (4 × 4 the size, box-filtered down; each with the
//! renderer's 4× MSAA).
//!
//! ```text
//! cargo run --release --example specular_aa -- target/specular_aa       # frames as PNG
//! bash scripts/specular-aa.sh                                           # and their FLIP
//! ```
//!
//! Writes `<out>/{off,on,reference}.<frame>.png` (`FRAMES` frames, the camera moving a quarter
//! pixel at 10 m a frame) and prints, per variant, the mean absolute error against the reference
//! over all frames and the frame-to-frame change beyond the reference's (shimmer), in 8-bit
//! levels per channel. `scripts/specular-aa.sh` adds the oracle's FLIP of each frame against the
//! reference and of consecutive frames.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{Sampler, SpecularAntiAliasing, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    renderer::Viewport,
    scene::*,
    wgpu,
    world::{Instance, World},
};
use std::path::PathBuf;

const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
const SUPERSAMPLE: u32 = 4;
const FRAMES: usize = 24;

/// A PNG under the repository's `assets/` with its box-filtered mip chain.
fn texture(path: &str, srgb: bool) -> TextureData {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(path);
    let image = image::open(&file)
        .unwrap_or_else(|e| panic!("{}: {e}", file.display()))
        .to_rgba8();
    let (mut w, mut h) = image.dimensions();
    let (width, height) = (w, h);
    let mut levels = vec![image.into_raw()];
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev = levels.last().unwrap();
        let mut next = Vec::with_capacity((nw * nh * 4) as usize);
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                        sum += u32::from(prev[((sy * w + sx) * 4 + c) as usize]);
                    }
                    next.push(((sum + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        (w, h) = (nw, nh);
    }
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

fn scene(frame: usize) -> Scene {
    // A quarter pixel at 10 m a frame: 480 px span 2 · 10 · tan(25°) · 16/9 ≈ 16.6 m.
    let x = frame as f32 * 0.25 * 16.6 / WIDTH as f32;
    Scene {
        camera: Camera {
            eye: Vec3::new(x, 1.7, 0.0),
            target: Vec3::new(x, 0.6, -10.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.35, 0.45, 0.6),
        sun: Some(Sun {
            direction: Vec3::new(0.15, -0.3, 1.0).normalize(),
            color: Vec3::new(1.0, 0.95, 0.88),
            illuminance: 50_000.0,
            shadows: None,
        }),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 1_500.0,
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
            .unwrap_or_else(|| "target/specular_aa".into()),
    );
    std::fs::create_dir_all(&out).expect("output directory");
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    world.set_texture_anisotropy(16);
    // asset-tooling's rock (the oracle's copy, 256 px from the kit's mip chain), every 0.2 m, at a
    // perceptual roughness of 0.1 (`SAA_TILE`, `SAA_ROUGHNESS`; `SAA_VARIANCE`, `SAA_THRESHOLD`
    // for the filter).
    let env = |name: &str, default: f32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (tile, roughness) = (env("SAA_TILE", 0.2), env("SAA_ROUGHNESS", 0.1));
    let normal = world.add_texture(&texture("materials/textures/stone.rock.normal.png", false));
    let mut plane = MeshData::shape(Shape::Plane(Vec2::splat(400.0)));
    plane.uvs = plane
        .positions
        .iter()
        .map(|p| Vec2::new(p.x, p.z) / tile)
        .collect();
    plane.generate_tangents().expect("tangents");
    let mesh = world.add_mesh(&plane);
    let material = |world: &mut World, aa| {
        world.add_material(&StandardMaterial {
            base_color: Vec4::new(0.25, 0.24, 0.22, 1.0),
            perceptual_roughness: roughness,
            normal_map_texture: Some(normal),
            specular_anti_aliasing: aa,
            ..StandardMaterial::default()
        })
    };
    let off = material(&mut world, None);
    let on = material(
        &mut world,
        Some(SpecularAntiAliasing {
            variance: env("SAA_VARIANCE", 0.03),
            threshold: env("SAA_THRESHOLD", 0.05),
        }),
    );
    let mut small = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    let mut large = Viewport::new(gpu.renderer(), WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE);
    let instance = |material| Instance {
        mesh,
        material,
        world_from_local: Mat4::IDENTITY,
        skin: None,
        shadow: Default::default(),
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let mut frames: [Vec<Vec<u8>>; 3] = Default::default();
    for f in 0..FRAMES {
        let s = scene(f);
        for (k, (name, material)) in [("off", off), ("on", on), ("reference", off)]
            .into_iter()
            .enumerate()
        {
            let rgba = if name == "reference" {
                let big = gpu
                    .render(&mut large, &world, &s, &[instance(material)])
                    .expect("a frame");
                downsample(&big.rgba)
            } else {
                gpu.render(&mut small, &world, &s, &[instance(material)])
                    .expect("a frame")
                    .rgba
            };
            image::save_buffer(
                out.join(format!("{name}.{f:02}.png")),
                &rgba,
                WIDTH,
                HEIGHT,
                image::ExtendedColorType::Rgba8,
            )
            .expect("PNG");
            frames[k].push(rgba);
        }
    }
    let [off, on, reference] = &frames;
    for (name, frames) in [("off", off), ("on", on)] {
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
