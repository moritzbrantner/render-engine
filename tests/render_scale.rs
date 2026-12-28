//! Dynamic render resolution (#203): `Viewport::set_render_scale` renders the scene into smaller
//! targets and tone maps it up to the output size. At 1 the frame is unchanged, the overlay keeps
//! the output's resolution at any scale, and the scale survives a resize.

use glam::{Mat4, Vec2, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    material::StandardMaterial,
    mesh::{MeshData, Shape},
    renderer::{MIN_RENDER_SCALE, Viewport},
    scene::*,
    world::{Instance, ShadowCasting, World},
};

const SIZE: (u32, u32) = (320, 180);

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(3.0, 2.5, 5.0),
            target: Vec3::new(0.0, 0.5, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 13.0,
            shadow_filter: ShadowFilter::Gaussian,
            tonemapping: Tonemapping::default(),
        },
        clear_color: Vec3::new(0.2, 0.3, 0.5),
        sun: Some(Sun {
            direction: Vec3::new(0.4, -1.0, -0.3),
            color: Vec3::ONE,
            illuminance: 60_000.0,
            shadows: Some(SunShadows::default()),
        }),
        moon: None,
        sky: None,
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 2_000.0,
        },
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        environment: None,
        fog: None,
        // An opaque HUD bar: drawn at the output's resolution whatever the scene's scale.
        overlay: vec![OverlayQuad::new(
            Vec2::new(10.0, 150.0),
            Vec2::new(101.0, 17.0),
            Vec4::new(0.9, 0.1, 0.1, 1.0),
        )],
        time: 0.0,
    }
}

struct Fixture {
    gpu: Headless,
    world: World,
    instances: Vec<Instance>,
}

fn fixture() -> Option<Fixture> {
    let Ok(gpu) = Headless::new() else {
        eprintln!("skipped: no wgpu adapter");
        return None;
    };
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial::default());
    let cube = world.add_mesh(&MeshData::shape(Shape::Cuboid(Vec3::ONE)));
    let ground = world.add_mesh(&MeshData::shape(Shape::Plane(Vec2::splat(10.0))));
    let instance = |mesh, at| Instance {
        mesh,
        material,
        world_from_local: Mat4::from_translation(at),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    };
    let instances = vec![
        instance(cube, Vec3::new(0.0, 0.5, 0.0)),
        instance(ground, Vec3::ZERO),
    ];
    Some(Fixture {
        gpu,
        world,
        instances,
    })
}

fn render(f: &Fixture, viewport: &mut Viewport) -> Frame {
    f.gpu
        .render(viewport, &f.world, &scene(), &f.instances)
        .unwrap()
}

fn pixels(frame: &Frame) -> &[[u8; 4]] {
    frame.rgba.as_chunks::<4>().0
}

#[test]
fn full_scale_is_the_unscaled_frame_and_lower_scales_render_smaller() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut plain = Viewport::new(renderer, SIZE.0, SIZE.1);
    let reference = render(&f, &mut plain);
    let mut scaled = Viewport::new(renderer, SIZE.0, SIZE.1);
    scaled.set_render_scale(renderer, 1.0);
    assert_eq!(scaled.render_size(), SIZE);
    assert_eq!(render(&f, &mut scaled).rgba, reference.rgba);

    scaled.set_render_scale(renderer, 0.5);
    assert_eq!(scaled.render_scale(), 0.5);
    assert_eq!(scaled.render_size(), (160, 90));
    let half = render(&f, &mut scaled);
    assert_eq!((half.width, half.height), SIZE, "the output keeps its size");
    // The same picture, softer: close on average, not equal.
    let (a, b) = (pixels(&reference), pixels(&half));
    let mean = a
        .iter()
        .zip(b)
        .map(|(x, y)| (0..3).map(|c| x[c].abs_diff(y[c]) as u64).sum::<u64>())
        .sum::<u64>() as f64
        / (a.len() * 3) as f64;
    assert!(mean > 0.0 && mean < 6.0, "mean difference {mean}");
}

#[test]
fn the_overlay_keeps_the_output_resolution() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut full = Viewport::new(renderer, SIZE.0, SIZE.1);
    let reference = render(&f, &mut full);
    let mut quarter = Viewport::new(renderer, SIZE.0, SIZE.1);
    quarter.set_render_scale(renderer, MIN_RENDER_SCALE);
    let low = render(&f, &mut quarter);
    // Every pixel of the opaque bar, edges included, exactly as at full scale.
    for y in 150..167 {
        for x in 10..111 {
            let i = (y * SIZE.0 + x) as usize;
            assert_eq!(pixels(&low)[i], pixels(&reference)[i], "({x}, {y})");
        }
    }
    // And the pixels just outside it are the scene's, not the bar's.
    let outside = (149 * SIZE.0 + 50) as usize;
    assert_ne!(
        pixels(&low)[outside],
        pixels(&low)[(150 * SIZE.0 + 50) as usize]
    );
}

#[test]
fn the_scale_is_clamped_and_survives_a_resize() {
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    viewport.set_render_scale(renderer, 0.01);
    assert_eq!(viewport.render_scale(), MIN_RENDER_SCALE);
    viewport.set_render_scale(renderer, 3.0);
    assert_eq!(viewport.render_scale(), 1.0);
    viewport.set_render_scale(renderer, f32::NAN);
    assert_eq!(viewport.render_scale(), 1.0);
    viewport.set_render_scale(renderer, 0.75);
    viewport.resize(renderer, 640, 360);
    assert_eq!(viewport.render_scale(), 0.75);
    assert_eq!(viewport.render_size(), (480, 270));
    let frame = render(&f, &mut viewport);
    assert_eq!((frame.width, frame.height), (640, 360));
}

fn timer_target(device: &render_engine::wgpu::Device) -> render_engine::wgpu::TextureView {
    use render_engine::wgpu;
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE.0,
                height: SIZE.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_engine::headless::COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// The live loop: a `GpuFrameTimer` reads real frames' GPU time back without waiting, and a
/// controller with a target no frame can meet drives the viewport down to its minimum.
#[test]
fn a_timer_measures_live_frames_and_the_controller_scales_down() {
    use render_engine::{
        render_scale::{GpuFrameTimer, RenderScaleConfig, RenderScaleController},
        wgpu,
    };
    let Some(f) = fixture() else { return };
    let renderer = f.gpu.renderer();
    let Some(mut timer) = GpuFrameTimer::new(renderer) else {
        eprintln!("skipped: no timestamp queries");
        return;
    };
    let config = RenderScaleConfig {
        target_ms: 1e-6,
        smoothing_frames: 2,
        cooldown_frames: 0,
        ..RenderScaleConfig::default()
    };
    let mut control = RenderScaleController::new(config);
    let mut viewport = Viewport::new(renderer, SIZE.0, SIZE.1);
    let device = renderer.device();
    let target = timer_target(device);
    let scene = scene();
    let mut measured = 0;
    for _ in 0..120 {
        renderer.prepare(&mut viewport, &f.world, &scene, &f.instances);
        let mut encoder = device.create_command_encoder(&Default::default());
        let stamps = timer.begin(&viewport);
        renderer.encode(&mut encoder, &viewport, &f.world, &target, stamps);
        timer.end(&mut encoder);
        renderer.queue().submit([encoder.finish()]);
        timer.submitted();
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(gpu_ms) = timer.poll(device) {
            assert!(gpu_ms > 0.0 && gpu_ms < 1e4, "{gpu_ms} ms");
            measured += 1;
            viewport.set_render_scale(renderer, control.update(gpu_ms));
        }
    }
    assert!(measured >= 60, "{measured} frames measured");
    assert_eq!(viewport.render_scale(), config.min);
    assert_eq!(viewport.render_size(), (160, 90));
}

/// CPU time per frame-time sample. The live-frame test above covers GPU submission and readback.
#[test]
#[ignore = "release CPU benchmark"]
fn time_render_scale_controller() {
    use render_engine::render_scale::{RenderScaleConfig, RenderScaleController};
    use std::{hint::black_box, time::Instant};

    let config = RenderScaleConfig::default();
    for (name, fast, slow) in [
        ("upper", 5.0, 5.0),
        ("lower", 100.0, 100.0),
        ("in_band", 14.5, 15.5),
        ("changing", 5.0, 60.0),
        ("fixed", 5.0, 60.0),
    ] {
        let trace: Vec<_> = (0..4096)
            .map(|i| if i / 128 % 2 == 0 { fast } else { slow })
            .collect();
        let mut controller = RenderScaleController::new(black_box(config));
        if name == "fixed" {
            controller.set_fixed(Some(0.75));
        }
        if name == "in_band" {
            for _ in 0..controller.config().smoothing_frames {
                controller.update(25.0);
            }
            assert!(controller.scale() > config.min && controller.scale() < config.max);
        }
        for &ms in &trace {
            controller.update(ms);
        }
        let mut batches = [0.0; 15];
        let mut changes = 0;
        for batch in &mut batches {
            let start = Instant::now();
            let mut last = controller.scale();
            for &ms in &trace {
                let scale = black_box(controller.update(black_box(ms)));
                changes += usize::from(scale != last);
                last = scale;
            }
            *batch = start.elapsed().as_secs_f64() * 1e9 / trace.len() as f64;
        }
        assert_eq!(changes > 0, name == "changing");
        batches.sort_by(f64::total_cmp);
        println!("trace={name} changes={changes} ns={:.2}", batches[7]);
    }
}

/// Live timestamp writes, queue submission and mapping, both at normal client cadence and
/// after delayed polling lets several readbacks finish together.
#[test]
#[ignore = "release GPU frame-timer benchmark"]
fn time_live_frame_timer() {
    use render_engine::{render_scale::GpuFrameTimer, wgpu};
    use std::time::{Duration, Instant};
    let f = fixture().expect("benchmark needs a GPU");
    let r = f.gpu.renderer();
    let mut timer = GpuFrameTimer::new(r).expect("benchmark needs timestamp queries");
    let mut viewport = Viewport::new(r, SIZE.0, SIZE.1);
    let target = timer_target(r.device());
    let scene = scene();
    for batch in [0, 1, 4] {
        let mut submit_frame = |timer: &mut GpuFrameTimer| {
            r.prepare(&mut viewport, &f.world, &scene, &f.instances);
            let mut encoder = r.device().create_command_encoder(&Default::default());
            r.encode(
                &mut encoder,
                &viewport,
                &f.world,
                &target,
                timer.begin(&viewport),
            );
            timer.end(&mut encoder);
            r.queue().submit([encoder.finish()]);
            timer.submitted();
        };
        for _ in 0..4 {
            submit_frame(&mut timer);
        }
        r.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        assert!(timer.poll(r.device()).is_some());
        let start = Instant::now();
        let mut poll_time = Duration::ZERO;
        let mut polls = 0;
        let mut samples = 0;
        for i in 1..=240 {
            submit_frame(&mut timer);
            if batch > 0 && i % batch != 0 {
                continue;
            }
            if batch > 0 {
                r.device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
            }
            let start_poll = Instant::now();
            let newest = timer.poll(r.device());
            poll_time += start_poll.elapsed();
            samples += usize::from(newest.is_some());
            polls += 1;
        }
        r.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let _ = timer.poll(r.device());
        if batch > 0 {
            assert_eq!(samples, polls);
        }
        println!(
            "batch={batch} polls={polls} samples={samples} {:.2} us/poll {:.3} ms/frame",
            poll_time.as_secs_f64() * 1e6 / polls as f64,
            start.elapsed().as_secs_f64() * 1000. / 240.
        );
    }
}
