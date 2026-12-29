//! Cost of foliage translucency (#274): about 24 000 double-sided leaf cards in bushes over a
//! 120 m field at 1920×1080, a low sun behind them under the profile's cascades and four point
//! lights, timed per quality profile (median GPU ms over 300 frames, all passes) without
//! translucency, with Bevy's diffuse transmission and with the forward scatter
//! (`Translucency::FOLIAGE`). Renders `target/translucency/<profile>-<case>.png`. Evidence, not a
//! gate.
//!
//! `cargo run --release --example translucency [-- --quality low|medium|high]`

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::{StandardMaterial, Translucency},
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

fn build(world: &mut World, translucency: Option<Translucency>) {
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(240.0))));
    let soil = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.16, 0.13, 0.08, 1.0),
        perceptual_roughness: 0.95,
        ..StandardMaterial::default()
    });
    let mut card = MeshData::shape(Shape::Plane(Vec2::splat(0.4)));
    for p in &mut card.positions {
        *p = Vec3::new(p.x, -p.z, 0.0);
    }
    card.normals.fill(Vec3::Z);
    let card = world.add_mesh(&card);
    let leaves = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.2, 0.42, 0.08, 1.0),
        perceptual_roughness: 0.6,
        double_sided: true,
        translucency,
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
    // 300 bushes of 80 cards each.
    for b in 0..300u32 {
        let centre = Vec3::new(hash(b, 1) * 120.0 - 60.0, 0.9, -hash(b, 2) * 120.0 + 2.0);
        for c in 0..80u32 {
            let i = b * 80 + c;
            let offset = Vec3::new(hash(i, 3) - 0.5, hash(i, 4) - 0.5, hash(i, 5) - 0.5) * 1.6;
            add(
                card,
                leaves,
                Mat4::from_rotation_translation(
                    Quat::from_euler(
                        glam::EulerRot::YXZ,
                        hash(i, 6) * std::f32::consts::TAU,
                        hash(i, 7) - 0.5,
                        0.0,
                    ),
                    centre + offset,
                ),
            );
        }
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
    let out = std::path::Path::new("target/translucency");
    std::fs::create_dir_all(out).expect("target/translucency");
    for profile in profiles {
        let mut scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 1.6, 4.0),
                target: Vec3::new(0.0, 1.0, -10.0),
                up: Vec3::Y,
                fov_y: 55f32.to_radians(),
                near: 0.1,
                ev100: 11.5,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::new(0.5, 0.6, 0.72),
            sun: Some(Sun {
                direction: Vec3::new(-0.2, -0.3, 1.0).normalize(),
                color: Vec3::new(1.0, 0.82, 0.6),
                illuminance: 25_000.0,
                shadows: Some(SunShadows::default()),
            }),
            ambient: Ambient {
                color: Vec3::new(0.7, 0.8, 1.0),
                brightness: 800.0,
            },
            point_lights: (0..4)
                .map(|k| PointLight {
                    position: Vec3::new(k as f32 * 6.0 - 9.0, 1.2, -6.0 - k as f32 * 3.0),
                    color: Vec3::new(1.0, 0.6, 0.3),
                    intensity: 30_000.0,
                    range: 8.0,
                    radius: 0.0,
                    shadows: None,
                })
                .collect(),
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
        for (name, translucency) in [
            ("none", None),
            ("transmission", Some(Translucency::default())),
            ("foliage", Some(Translucency::FOLIAGE)),
        ] {
            let mut world = World::new(renderer);
            build(&mut world, translucency);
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
