//! Microbenchmark for the per-emitter CPU cost of particles (render-engine#85): `n` small burst
//! emitters (10 particles every 0.6 s, the asset-tooling combat spark), the case of hit effects
//! in a crowd fight. Each frame steps them, prepares and encodes a 640×360 frame with no meshes,
//! and submits; the wait for the GPU is outside the timed spans.
//!
//! `cargo run --release --example emitter_cost`
//! With `-- --saturated`, time a step receiving repeated bursts after its capacity is spoken for.

//! With `-- --allocate`, time the first simulation step and teardown of a batch of new emitters.

//! With `-- --feed`, time replacing live rows in an already allocated emitter.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{COLOR_FORMAT, Headless},
    material::{Sampler, TextureData},
    particles::*,
    renderer::Viewport,
    scene::*,
    world::World,
};
use std::time::Instant;

const DT: f32 = 1.0 / 60.0;
const FRAMES: usize = 120;

fn spark(texture: Option<render_engine::world::TextureId>, seed: u32) -> Emitter {
    Emitter {
        capacity: 20,
        spawner: Spawner::burst(10.0, 0.6),
        seed,
        init: vec![
            InitModifier::PositionSphere {
                center: Vec3::ZERO,
                radius: 0.04,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::Velocity(Value::Uniform {
                min: Vec3::new(-2.7, 0.7, -2.7),
                max: Vec3::new(2.7, 3.0, 2.7),
            }),
            InitModifier::Lifetime(Value::Const(0.28)),
            InitModifier::Color(Value::Const(Vec4::ONE)),
        ],
        accel: Vec3::new(0.0, -6.0, 0.0),
        size_over_life: Some(Gradient::new(vec![
            (0.0, Vec2::splat(0.16)),
            (1.0, Vec2::splat(0.064)),
        ])),
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: texture.map(|texture| ParticleTexture {
            texture,
            mapping: TextureMapping::Modulate,
            flipbook: Some(Flipbook {
                grid: glam::UVec2::new(4, 4),
                frames: 16,
            }),
        }),
        roundness: 0.0,
        depth_fade: 0.0,
        blend: ParticleBlend::Add,
        lighting: None,
        fog: false,
        active: true,
        cosmetic: false,
    }
}

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 6.0, 12.0),
            target: Vec3::new(0.0, 0.0, -6.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 12.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: None,
        moon: None,
        sky: None,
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
        time: 0.0,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let gpu = Headless::new().expect("a wgpu adapter");
    println!("adapter: {}", gpu.adapter.name);
    if std::env::args().skip(1).any(|s| s == "--saturated") {
        saturated(&gpu);
        return;
    }
    if std::env::args().skip(1).any(|s| s == "--allocate") {
        allocate(&gpu);
        return;
    }
    if std::env::args().skip(1).any(|s| s == "--feed") {
        feed(&gpu);
        return;
    }
    let r = gpu.renderer();
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 640,
            height: 360,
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
    let scene = scene();
    println!(
        "{:>9} {:>9} {:>9} {:>9} {:>9} {:>11}",
        "emitters", "step ms", "prepare", "encode", "submit", "µs/emitter"
    );
    for n in [1u32, 10, 100, 500, 1000, 2000] {
        let mut world = World::new(r);
        // Four textures, as a game's handful of hit effects would share.
        let textures: Vec<_> = (0..4)
            .map(|i| {
                world.add_texture(&TextureData {
                    width: 4,
                    height: 4,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    levels: vec![vec![255 - i * 40; 64]],
                    sampler: Sampler::default(),
                })
            })
            .collect();
        let side = (n as f32).sqrt().ceil() as u32;
        for i in 0..n {
            let id = world.add_emitter(&spark(Some(textures[(i % 4) as usize]), i));
            let at = Vec3::new(
                (i % side) as f32 * 0.6 - side as f32 * 0.3,
                0.3,
                -((i / side) as f32) * 0.6,
            );
            world.set_emitter_transform(id, Mat4::from_translation(at));
        }
        let mut viewport = Viewport::new(r, 640, 360);
        let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for frame in 0..FRAMES + 20 {
            let t0 = Instant::now();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.step_particles(&mut encoder, DT, None);
            let t1 = Instant::now();
            r.prepare(&mut viewport, &world, &scene, &[]);
            let t2 = Instant::now();
            r.encode(&mut encoder, &viewport, &world, &view, None);
            let t3 = Instant::now();
            gpu.queue.submit([encoder.finish()]);
            let t4 = Instant::now();
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            if frame >= 20 {
                for (k, (a, b)) in [(t0, t1), (t1, t2), (t2, t3), (t3, t4)].iter().enumerate() {
                    times[k].push((*b - *a).as_secs_f64() * 1e3);
                }
            }
        }
        let [s, p, e, u] = times.map(median);
        println!(
            "{n:>9} {s:>9.3} {p:>9.3} {e:>9.3} {u:>9.3} {:>11.2}",
            (s + p + e + u) * 1e3 / f64::from(n)
        );
    }
}

fn saturated(gpu: &Headless) {
    for bursts in [1, 16, 256] {
        let mut world = World::new(gpu.renderer());
        let id = world.add_emitter(&Emitter {
            capacity: 20,
            spawner: Spawner::once(0.0),
            ..spark(None, 0)
        });
        let mut samples = Vec::new();
        for frame in 0..FRAMES + 20 {
            for _ in 0..bursts {
                world.burst(id, 20, Mat4::IDENTITY);
            }
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let start = Instant::now();
            world.step_particles(&mut encoder, DT, None);
            if frame >= 20 {
                samples.push(start.elapsed().as_secs_f64() * 1e6);
            }
            gpu.queue.submit([encoder.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        println!(
            "{bursts:>3} bursts of 20, capacity 20: step median {:.2} µs",
            median(samples)
        );
    }
}

/// Reuse the GPU buffers after the first batch. Removing in creation order models a wave of
/// short-lived effects expiring as they were spawned.
fn allocate(gpu: &Headless) {
    for n in [32, 512, 4096] {
        let mut world = World::new(gpu.renderer());
        let effect = Emitter {
            capacity: 4,
            spawner: Spawner::once(1.0),
            ..spark(None, 0)
        };
        let mut steps = Vec::new();
        let mut removals = Vec::new();
        for batch in 0..15 {
            let ids: Vec<_> = (0..n).map(|_| world.add_emitter(&effect)).collect();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let start = Instant::now();
            world.step_particles(&mut encoder, DT, None);
            let step = start.elapsed();
            gpu.queue.submit([encoder.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let start = Instant::now();
            for id in ids {
                world.remove_emitter(id);
            }
            if batch >= 3 {
                removals.push(start.elapsed().as_secs_f64() * 1e3);
                steps.push(step.as_secs_f64() * 1e3);
            }
        }
        println!(
            "{n:>4} new emitters: first step {:.3} ms, removal {:.3} ms",
            median(steps),
            median(removals)
        );
    }
}

fn feed(gpu: &Headless) {
    println!("capacity live median CPU µs/set_particles");
    for capacity in [16, 1024, 65536] {
        let mut world = World::new(gpu.renderer());
        let id = world.add_emitter(&Emitter {
            capacity,
            ..spark(None, 1)
        });
        for live in [0, 1, 16] {
            let states = vec![ParticleState::default(); live];
            let mut times = Vec::new();
            for frame in 0..FRAMES + 20 {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let start = Instant::now();
                world.set_particles(&mut encoder, id, &states);
                let elapsed = start.elapsed();
                gpu.queue.submit([encoder.finish()]);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if frame >= 20 {
                    times.push(elapsed.as_secs_f64() * 1e6);
                }
            }
            assert_eq!(
                pollster::block_on(world.read_alive_particles()),
                [(id, live as u32)]
            );
            println!("{capacity:8} {live:4} {:.2}", median(times));
        }
    }
}
