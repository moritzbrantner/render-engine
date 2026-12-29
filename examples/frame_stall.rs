//! CPU and synchronisation cost of a frame (#285): a lit courtyard at 1920×1080 with the sun's
//! four cascades, timed frame by frame as a game drives it (particle step, `prepare`, `encode`,
//! `submit`, then waiting for the GPU), against the sum of the frame's GPU pass timestamps, for
//! four cases: plain, screen-space ambient occlusion, lit soft dust (alpha-blended, depth-faded
//! particles shaded by the lights) and both. A frame whose wall time far exceeds its GPU time
//! stalls on the CPU side. Evidence, not a gate.
//!
//! `cargo run --release --example frame_stall [-- --frames 300] [--rescale] [--blocks N]`

use glam::{Mat4, Quat, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{COLOR_FORMAT, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    particles::*,
    renderer::{AmbientOcclusion, Viewport},
    scene::*,
    wgpu,
    world::{Instance, World},
};
use std::time::Instant;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;
const DT: f32 = 1.0 / 60.0;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn percentile(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 3.0, 9.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y: 55f32.to_radians(),
            near: 0.1,
            ev100: 11.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::new(0.45, 0.55, 0.7),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -0.6, -0.5).normalize(),
            color: Vec3::ONE,
            illuminance: 20_000.0,
            shadows: Some(SunShadows::default()),
        }),
        ambient: Ambient {
            color: Vec3::new(0.7, 0.8, 1.0),
            brightness: 1_500.0,
        },
        point_lights: vec![PointLight {
            position: Vec3::new(-2.0, 1.5, 1.0),
            color: Vec3::new(1.0, 0.7, 0.4),
            intensity: 40_000.0,
            range: 8.0,
            radius: 0.1,
            shadows: Some(LightShadows::POINT),
        }],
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

fn dust() -> Emitter {
    Emitter {
        capacity: 4_000,
        spawner: Spawner::rate(600.0),
        seed: 7,
        init: vec![
            InitModifier::PositionSphere {
                center: Vec3::new(0.0, 1.5, 0.0),
                radius: 4.0,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::Velocity(Value::Uniform {
                min: Vec3::new(-0.1, -0.05, -0.1),
                max: Vec3::new(0.1, 0.1, 0.1),
            }),
            InitModifier::Lifetime(Value::Const(6.0)),
            InitModifier::Color(Value::Const(Vec4::new(1.0, 0.95, 0.85, 0.35))),
        ],
        accel: Vec3::ZERO,
        size_over_life: Some(Gradient::new(vec![
            (0.0, Vec2::splat(0.05)),
            (1.0, Vec2::splat(0.08)),
        ])),
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: None,
        roundness: 1.0,
        depth_fade: 0.3,
        lighting: Some(ParticleLighting::diffuse()),
        fog: false,
        blend: ParticleBlend::Alpha,
        active: true,
        cosmetic: true,
    }
}

fn build(world: &mut World, particles: bool, blocks: u32) {
    let plane = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(30.0))));
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let stone = world.add_material(&StandardMaterial {
        base_color: Vec4::new(0.5, 0.48, 0.45, 1.0),
        perceptual_roughness: 0.85,
        ..StandardMaterial::default()
    });
    let mut add = |mesh, m| {
        world.add_instance(Instance {
            mesh,
            material: stone,
            world_from_local: m,
            skin: None,
            shadow: Default::default(),
            appearance: Default::default(),
            previous_world_from_local: None,
        });
    };
    add(plane, Mat4::IDENTITY);
    let side = (blocks as f32).sqrt().ceil() as u32;
    for i in 0..blocks {
        let (x, z) = (
            (i % side) as f32 - side as f32 / 2.0,
            (i / side) as f32 - side as f32 / 2.0,
        );
        add(
            cube,
            Mat4::from_scale_rotation_translation(
                Vec3::new(0.8, 0.5 + (i * 7 % 5) as f32 * 0.4, 0.8),
                Quat::from_rotation_y(i as f32),
                Vec3::new(x * 1.5, 0.5, z * 1.5),
            ),
        );
    }
    if particles {
        world.add_emitter(&dust());
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let frames: usize = args
        .iter()
        .skip_while(|a| *a != "--frames")
        .nth(1)
        .map_or(300, |n| n.parse().expect("--frames N"));
    // `--rescale`: the render scale alternates between 1 and 0.9 every frame, as a resize or a
    // dynamic-resolution controller changes it, so each frame reallocates the scene's targets.
    let rescale = args.iter().any(|a| a == "--rescale");
    // `--blocks N`: how many blocks stand in the courtyard (200), to load the GPU like a game's
    // frame.
    let blocks: u32 = args
        .iter()
        .skip_while(|a| *a != "--blocks")
        .nth(1)
        .map_or(200, |n| n.parse().expect("--blocks N"));
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    println!("adapter: {}", gpu.adapter.name);
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("frame"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut scene = scene();
    for (name, ssao, particles) in [
        ("plain", false, false),
        ("ssao", true, false),
        ("lit soft dust", false, true),
        ("both", true, true),
    ] {
        let mut world = World::new(renderer);
        build(&mut world, particles, blocks);
        let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
        if ssao {
            viewport
                .set_ambient_occlusion(renderer, Some(AmbientOcclusion::DEFAULT))
                .expect("ssao");
        }
        let (mut wall, mut step, mut prepare, mut encode, mut submit, mut wait) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for f in 0..frames + 30 {
            scene.time = f as f32 * DT;
            let t0 = Instant::now();
            if rescale {
                viewport.set_render_scale(renderer, if f % 2 == 0 { 1.0 } else { 0.9 });
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.step_particles(&mut encoder, DT, None);
            let t1 = Instant::now();
            renderer.prepare(&mut viewport, &world, &scene, &[]);
            let t2 = Instant::now();
            renderer.encode(&mut encoder, &viewport, &world, &view, None);
            let buffer = encoder.finish();
            let t3 = Instant::now();
            gpu.queue.submit([buffer]);
            let t4 = Instant::now();
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            let t5 = Instant::now();
            if f >= 30 {
                let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
                wall.push(ms(t0, t5));
                step.push(ms(t0, t1));
                prepare.push(ms(t1, t2));
                encode.push(ms(t2, t3));
                submit.push(ms(t3, t4));
                wait.push(ms(t4, t5));
            }
        }
        let gpu_ms = gpu
            .gpu_frame_times(&mut viewport, &mut world, &scene, &[], 120, Some(DT))
            .map(|t| median(t.total))
            .unwrap_or(f64::NAN);
        println!(
            "{name:<14} wall median {:6.2} p90 {:6.2} max {:6.2} | step {:5.2} prepare {:5.2} encode {:5.2} submit {:5.2} wait {:6.2} | gpu {:5.2}",
            median(wall.clone()),
            percentile(wall.clone(), 0.9),
            percentile(wall, 1.0),
            median(step),
            median(prepare),
            median(encode),
            median(submit),
            median(wait),
            gpu_ms,
        );
    }
}
