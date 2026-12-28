//! Cost of per-instance tint and dither fade (#277): about 20 000 retained rocks (cubes) on a
//! 200 m field at 1920×1080 under the profile's sun cascades, timed per quality profile (median
//! GPU ms over 300 frames, all passes and the shadow passes alone) as plain instances, tinted
//! ones, and with every fourth rock mid cross-fade (two copies at `t` and `t − 1`, drawn through
//! the masked pipelines). Renders `target/instance_fade/<profile>-<case>.png`. Evidence, not a
//! gate.
//!
//! `cargo run --release --example instance_fade [-- --quality low|medium|high]`

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::Headless,
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    quality::QualityProfile,
    renderer::Viewport,
    scene::*,
    world::{Appearance, Instance, World},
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

fn build(world: &mut World, case: &str) {
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(400.0))));
    let rock = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let stone = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.45, 0.43, 0.40, 1.0),
        perceptual_roughness: 0.85,
        ..StandardMaterial::default()
    });
    let mut add = |mesh, m: Mat4, appearance| {
        world.add_instance(Instance {
            mesh,
            material: stone,
            world_from_local: m,
            skin: None,
            shadow: Default::default(),
            appearance,
            previous_world_from_local: None,
        });
    };
    add(ground, Mat4::IDENTITY, Appearance::DEFAULT);
    for i in 0..20_000u32 {
        let p = Vec3::new(hash(i, 1) * 200.0 - 100.0, 0.0, -hash(i, 2) * 200.0 + 5.0);
        let s = 0.3 + 1.2 * hash(i, 3);
        let m = Mat4::from_scale_rotation_translation(
            Vec3::new(s, s * (0.5 + hash(i, 4)), s),
            Quat::from_rotation_y(hash(i, 5) * std::f32::consts::TAU),
            p + Vec3::Y * s * 0.3,
        );
        let tint = Vec3::new(0.8 + 0.4 * hash(i, 6), 0.8 + 0.4 * hash(i, 7), 0.9);
        match case {
            "plain" => add(rock, m, Appearance::DEFAULT),
            "tinted" => add(rock, m, Appearance { tint, fade: 1.0 }),
            _ if i % 4 == 0 => {
                let t = hash(i, 8);
                add(rock, m, Appearance { tint, fade: t });
                add(
                    rock,
                    m,
                    Appearance {
                        tint,
                        fade: t - 1.0,
                    },
                );
            }
            _ => add(rock, m, Appearance { tint, fade: 1.0 }),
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
    let out = std::path::Path::new("target/instance_fade");
    std::fs::create_dir_all(out).expect("target/instance_fade");
    for profile in profiles {
        let mut scene = Scene {
            camera: Camera {
                eye: Vec3::new(0.0, 2.0, 6.0),
                target: Vec3::new(0.0, 0.5, -20.0),
                up: Vec3::Y,
                fov_y: 55f32.to_radians(),
                near: 0.1,
                ev100: 12.5,
                shadow_filter: ShadowFilter::Gaussian,
                tonemapping: Tonemapping::TonyMcMapface,
            },
            clear_color: Vec3::new(0.45, 0.58, 0.75),
            sun: Some(Sun {
                direction: Vec3::new(0.4, -0.45, -0.8).normalize(),
                color: Vec3::new(1.0, 0.92, 0.82),
                illuminance: 40_000.0,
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
        for case in ["plain", "tinted", "crossfade"] {
            let mut world = World::new(renderer);
            build(&mut world, case);
            let mut viewport = Viewport::new(renderer, 1920, 1080);
            let frame = gpu
                .render(&mut viewport, &world, &scene, &[])
                .expect("frame");
            image::save_buffer(
                out.join(format!("{}-{case}.png", profile.name())),
                &frame.rgba,
                frame.width,
                frame.height,
                image::ColorType::Rgba8,
            )
            .expect("png");
            let Ok(times) =
                gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &[], FRAMES, None)
            else {
                eprintln!("no timestamp queries: rendered, not timed");
                continue;
            };
            let labels = viewport.pass_labels();
            let shadow = median(
                times
                    .passes
                    .iter()
                    .map(|p| {
                        p.iter()
                            .zip(&labels)
                            .filter(|(_, l)| **l == "shadow")
                            .map(|(ms, _)| ms)
                            .sum()
                    })
                    .collect(),
            );
            result[case] = serde_json::json!({
                "gpu_ms": median(times.total.clone()),
                "shadow_ms": shadow,
            });
        }
        println!("{result}");
    }
}
