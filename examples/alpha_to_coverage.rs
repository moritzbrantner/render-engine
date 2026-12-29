//! Cost of alpha-to-coverage (#276) against alpha masking on a meadow of about 30 000 textured
//! grass cards at 1920×1080 under the profile's sun cascades: per quality profile, the median GPU
//! ms over 300 frames (all passes) with `AlphaMode::Mask(0.5)` and with
//! `AlphaMode::AlphaToCoverage`, and each frame in `target/alpha_to_coverage/<profile>-<mode>.png`.
//! Evidence, not a gate.
//!
//! `cargo run --release --example alpha_to_coverage [-- --quality low|medium|high]`

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{AlphaMode, Sampler, StandardMaterial, TextureData},
    mesh::{MeshData, Shape},
    quality::QualityProfile,
    renderer::Viewport,
    scene::*,
    world::{Instance, World},
};

const FRAMES: usize = 300;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn hash(i: u32, stream: u32) -> f32 {
    let mut v = i.wrapping_mul(0x9e37_79b9) ^ stream.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 16_777_216.0
}

/// Seven soft-edged blades on 128² texels, with a box-filtered mip chain.
fn blades() -> TextureData {
    let size = 128usize;
    let mut level = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let (u, v) = (
                (x as f32 + 0.5) / size as f32,
                (y as f32 + 0.5) / size as f32,
            );
            let up = 1.0 - v;
            let mut alpha = 0.0f32;
            for b in 0..7 {
                let centre = (b as f32 + 0.5) / 7.0 + (b as f32 - 3.0) * 0.04 * up * up;
                let height = 0.65 + 0.3 * ((b * 5 % 7) as f32 / 7.0);
                let width = 0.045 * (1.0 - up / height).max(0.0);
                let a = ((width - (u - centre).abs()) * size as f32 / 2.5 + 0.5).clamp(0.0, 1.0);
                alpha = alpha.max(if up < height { a } else { 0.0 });
            }
            let shade = 0.55 + 0.45 * up;
            level.extend([
                (60.0 * shade) as u8,
                (130.0 * shade) as u8,
                (35.0 * shade) as u8,
                (alpha * 255.0).round() as u8,
            ]);
        }
    }
    let mut levels = vec![level];
    let mut s = size;
    while s > 1 {
        let prev = levels.last().unwrap();
        let half = s / 2;
        let mut next = Vec::with_capacity(half * half * 4);
        for y in 0..half {
            for x in 0..half {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| {
                        u32::from(prev[((2 * y + dy) * s + 2 * x + dx) * 4 + c])
                    };
                    next.push(((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) / 4) as u8);
                }
            }
        }
        levels.push(next);
        s = half;
    }
    TextureData {
        width: size as u32,
        height: size as u32,
        format: render_engine::wgpu::TextureFormat::Rgba8UnormSrgb,
        levels,
        sampler: Sampler {
            address_mode_u: render_engine::wgpu::AddressMode::ClampToEdge,
            address_mode_v: render_engine::wgpu::AddressMode::ClampToEdge,
            ..Sampler::default()
        },
    }
}

fn build(world: &mut World, alpha_mode: AlphaMode) {
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(240.0))));
    let soil = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.16, 0.13, 0.08, 1.0),
        perceptual_roughness: 0.95,
        ..StandardMaterial::default()
    });
    let mut card = MeshData::shape(Shape::Plane(Vec2::splat(1.0)));
    card.uvs = card
        .positions
        .iter()
        .map(|p| Vec2::new(p.x + 0.5, p.z + 0.5))
        .collect();
    for p in &mut card.positions {
        *p = Vec3::new(p.x, 0.5 - p.z, 0.0);
    }
    card.normals = vec![Vec3::Y; card.positions.len()];
    let card = world.add_mesh(&card);
    let texture = world.add_texture(&blades());
    let grass = world.add_material(&StandardMaterial {
        base_color_texture: Some(texture),
        perceptual_roughness: 0.8,
        double_sided: true,
        alpha_mode,
        ..StandardMaterial::default()
    });
    let mut add = |mesh, material, m| {
        world.add_instance(Instance {
            mesh,
            material,
            world_from_local: m,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    };
    add(ground, soil, Mat4::IDENTITY);
    for i in 0..30_000u32 {
        let (x, z) = ((i % 173) as f32, (i / 173) as f32);
        let p = Vec3::new(
            (x - 86.0) * 0.6 + hash(i, 1) * 0.5,
            0.0,
            -z * 0.6 - hash(i, 2) * 0.5 + 3.0,
        );
        add(
            card,
            grass,
            Mat4::from_scale_rotation_translation(
                Vec3::splat(0.5 + 0.4 * hash(i, 3)),
                Quat::from_rotation_y(hash(i, 4) * std::f32::consts::TAU),
                p,
            ),
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let profiles: Vec<QualityProfile> = match args.iter().skip_while(|a| *a != "--quality").nth(1) {
        Some(name) => {
            vec![QualityProfile::from_name(name).expect("--quality low, medium or high")]
        }
        None => QualityProfile::ALL.to_vec(),
    };
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let out = std::path::Path::new("target/alpha_to_coverage");
    std::fs::create_dir_all(out).expect("target/alpha_to_coverage");
    for profile in profiles {
        let mut scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 1.6, 0.0),
                target: Vec3::new(0.0, 1.0, -10.0),
                up: Vec3::Y,
                fov_y: 55f32.to_radians(),
                near: 0.1,
                ev100: 12.0,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::new(0.45, 0.58, 0.75),
            sun: Some(Sun {
                direction: Vec3::new(0.5, -0.4, -0.7).normalize(),
                color: Vec3::new(1.0, 0.9, 0.78),
                illuminance: 30_000.0,
                shadows: Some(SunShadows::default()),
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
        };
        profile.resolve(&renderer.capabilities()).apply(&mut scene);
        let mut result = serde_json::json!({ "profile": profile.name() });
        for (name, mode) in [
            ("mask", AlphaMode::Mask(0.5)),
            ("coverage", AlphaMode::AlphaToCoverage),
        ] {
            let mut world = World::new(renderer);
            build(&mut world, mode);
            let mut viewport = Viewport::new(renderer, 1920, 1080);
            let frame = gpu
                .render(&mut viewport, &world, &scene, &[])
                .expect("frame");
            image::save_buffer(
                out.join(format!("{}-{name}.png", profile.name())),
                &frame.rgba,
                frame.width,
                frame.height,
                image::ColorType::Rgba8,
            )
            .expect("png");
            if let Ok(times) =
                gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &[], FRAMES, None)
            {
                result[name] = serde_json::json!(median(times.total.clone()));
            }
        }
        println!("{result}");
    }
}
