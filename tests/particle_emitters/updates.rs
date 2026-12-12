use super::*;
use glam::Vec2;
use std::time::Instant;

// Like the MMORPG's ambient-life descriptions, these own five init modifiers and both gradients.
fn ambient(active: bool) -> Emitter {
    let mut emitter = puffs(Spawner::rate(8.0), 2.0, 16, Vec3::Y);
    emitter.active = active;
    emitter
        .init
        .push(InitModifier::Velocity(Value::Const(Vec3::Y * 0.1)));
    emitter.size_over_life = Some(Gradient::new(vec![
        (0.0, Vec2::splat(0.3)),
        (1.0, Vec2::splat(0.1)),
    ]));
    emitter.color_over_life = Some(ColorOverLife {
        gradient: Gradient::new(vec![(0.0, Vec4::ONE), (1.0, Vec4::ZERO)]),
        blend: ColorBlend::Multiply,
    });
    emitter
}

#[test]
fn resident_description_allocations() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let initial = ambient(true);
    let next = ambient(false);
    let mut counts = Vec::new();
    for emitters in [1, 16, 128] {
        let ids: Vec<_> = (0..emitters).map(|_| world.add_emitter(&initial)).collect();
        let allocation = allocation_counter::measure(|| {
            for id in &ids {
                world.set_emitter(*id, &next);
            }
        });
        evidence::record(
            "particle-description-updates",
            serde_json::json!({ "emitters": emitters }),
            serde_json::json!({ "heap_allocations": allocation.count_total }),
        );
        counts.push(allocation.count_total);
        for id in ids {
            world.remove_emitter(id);
        }
    }
    assert_eq!(counts, [0, 0, 0]);
}

#[test]
fn replaced_description_matches_a_fresh_emitter() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut original = ambient(true);
    original.init[0] = InitModifier::Position(Value::Const(Vec3::Y));
    original.size_over_life.as_mut().unwrap().keys[0].1 = Vec2::splat(0.7);
    let mut resident = World::new(gpu.renderer());
    let id = resident.add_emitter(&original);
    let mut changed = original.clone();
    changed.init[0] = InitModifier::Position(Value::Const(Vec3::new(1.0, 1.0, 0.0)));
    changed.size_over_life.as_mut().unwrap().keys[0].1 = Vec2::splat(1.2);
    changed.color_over_life.as_mut().unwrap().gradient.keys[0].1 = Vec4::new(0.2, 1.0, 0.4, 1.0);
    changed.color_over_life.as_mut().unwrap().blend = ColorBlend::Overwrite;
    let mut simpler = changed.clone();
    simpler.init.pop();
    simpler.size_over_life = None;
    simpler
        .color_over_life
        .as_mut()
        .unwrap()
        .gradient
        .keys
        .truncate(1);
    let mut no_gradients = simpler.clone();
    no_gradients.color_over_life = None;
    let mut previous = None;
    for desc in [&original, &changed, &simpler, &no_gradients, &original] {
        resident.set_emitter(id, desc);
        let mut reference = World::new(gpu.renderer());
        let reference_id = reference.add_emitter(desc);
        for (world, emitter) in [(&mut resident, id), (&mut reference, reference_id)] {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.set_particles(&mut encoder, emitter, &[]);
            gpu.queue.submit([encoder.finish()]);
            world.burst(emitter, 1, Mat4::IDENTITY);
            step(&gpu, world);
        }
        let actual = render(&gpu, &resident).rgba;
        assert_eq!(actual, render(&gpu, &reference).rgba);
        if let Some(before) = previous {
            assert_ne!(before, actual, "each change alters the rendered particle");
        }
        previous = Some(actual);
    }
}

/// At an ambient-life activity transition the game constructs each description anew.
/// Time that batch, its setter alone, and the frame through simulation, draw and GPU completion.
#[test]
#[ignore = "release particle emitter update benchmark"]
fn time_resident_description_updates() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let scene = scene();
    let target = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 320,
                height: 180,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: render_engine::headless::COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&Default::default());
    for n in [1, 16, 128] {
        let mut world = World::new(r);
        let mut view = Viewport::new(r, 320, 180);
        let initial = ambient(true);
        let inactive = ambient(false);
        let ids: Vec<_> = (0..n).map(|_| world.add_emitter(&initial)).collect();
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for frame in 0..96 {
            let active = frame % 2 == 0;
            let source = if active { &initial } else { &inactive };
            let start = Instant::now();
            for id in &ids {
                world.set_emitter(*id, source);
            }
            if frame >= 16 {
                samples[0].push(start.elapsed().as_secs_f64() * 1e6);
            }
        }
        for frame in 0..96 {
            let active = frame % 2 == 0;
            let start = Instant::now();
            for id in &ids {
                world.set_emitter(*id, &ambient(active));
            }
            let update = start.elapsed();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.step_particles(&mut encoder, DT, None);
            r.prepare(&mut view, &world, &scene, &[]);
            r.encode(&mut encoder, &view, &world, &target, None);
            gpu.queue.submit([encoder.finish()]);
            gpu.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let elapsed = start.elapsed();
            if frame >= 16 {
                for (series, duration) in samples[1..].iter_mut().zip([update, elapsed]) {
                    series.push(duration.as_secs_f64() * 1e6);
                }
            }
        }
        let [setter, update, frame] = samples.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        });
        println!(
            "emitters={n} setter_us={setter:.3} construct_and_set_us={update:.3} frame_us={frame:.3}"
        );
    }
}
