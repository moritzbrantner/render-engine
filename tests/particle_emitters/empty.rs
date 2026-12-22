use super::*;

/// A step can spawn particles between prepare and encode. Check the commands that frame,
/// including a later empty frame with a prepared draw list still in the viewport.
#[test]
fn empty_emitters_skip_gpu_work_until_the_first_real_spawn() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let r = gpu.renderer();
    let mut world = World::new(r);
    let mut viewport = Viewport::new(r, 64, 64);
    let target = gpu
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 64,
                height: 64,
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
    let mut frame = |world: &mut World, rows: u64| {
        let before = world.work();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        r.prepare(&mut viewport, world, &scene(), &[]);
        world.step_particles(&mut encoder, DT, None);
        let work = r.encode(&mut encoder, &viewport, world, &target, None);
        gpu.queue.submit([encoder.finish()]);
        let step = world.work() - before;
        assert_eq!(step.particle_step_rows, rows);
        if rows == 0 {
            assert_eq!(step.particle_upload_bytes, 0);
        }
        work.draws
    };
    let baseline = frame(&mut world, 0);
    let mut effect = puffs(Spawner::once(0.0), 2.0, 16, Vec3::Y);
    effect.active = false;
    let id = world.add_emitter(&effect);
    for _ in 0..23 {
        world.add_emitter(&effect);
    }
    assert_eq!(frame(&mut world, 0), baseline);
    world.set_cosmetic_particle_scale(0.5);
    world.burst(id, 1, Mat4::IDENTITY);
    assert_eq!(frame(&mut world, 0), baseline);
    world.burst(id, 1, Mat4::IDENTITY);
    assert_eq!(frame(&mut world, 2), baseline + 1);
    assert_eq!(frame(&mut world, 1), baseline + 1);
    assert_eq!(pollster::block_on(world.read_alive_particles())[0], (id, 1));

    let feed = |world: &mut World, states: &[ParticleState]| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.set_particles(&mut encoder, id, states);
        gpu.queue.submit([encoder.finish()]);
    };
    feed(
        &mut world,
        &[ParticleState {
            lifetime: 0.0,
            ..Default::default()
        }],
    );
    assert_eq!(frame(&mut world, 0), baseline);
    feed(&mut world, &[ParticleState::default()]);
    assert_eq!(frame(&mut world, 1), baseline + 1);
    effect.capacity *= 2;
    world.set_emitter(id, &effect);
    assert_eq!(frame(&mut world, 0), baseline);
    assert_eq!(pollster::block_on(world.read_alive_particles())[0], (id, 0));

    if gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        let before = world.work();
        let times = gpu
            .gpu_frame_times(&mut viewport, &mut world, &scene(), &[], 2, Some(DT))
            .unwrap();
        assert_eq!(times.particles.len(), 2);
        assert!(
            times
                .particles
                .iter()
                .all(|ms| ms.is_finite() && *ms >= 0.0)
        );
        assert_eq!((world.work() - before).particle_upload_bytes, 0);
    }
}

#[test]
fn a_delayed_spawner_keeps_its_clock_and_seed_while_empty() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut delayed = World::new(gpu.renderer());
    let mut reference = World::new(gpu.renderer());
    let desc = puffs(Spawner::rate(0.25 / DT), 2.0, 16, Vec3::Y);
    let id = delayed.add_emitter(&desc);
    let other = reference.add_emitter(&desc);
    // The reference takes the GPU path throughout. Its extra particle dies
    // on step one, so both effects spawn into the same row on step four.
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    reference.set_particles(
        &mut encoder,
        other,
        &[ParticleState {
            lifetime: DT,
            ..Default::default()
        }],
    );
    gpu.queue.submit([encoder.finish()]);
    for tick in 1..=4 {
        let before = delayed.work();
        step(&gpu, &mut delayed);
        assert_eq!(
            (delayed.work() - before).particle_step_rows,
            u64::from(tick == 4)
        );
        assert_eq!(delayed.spawn_count(id), u32::from(tick == 4));
        step(&gpu, &mut reference);
    }
    assert_eq!(
        pollster::block_on(delayed.read_alive_particles()),
        [(id, 1)]
    );
    let actual = render(&gpu, &delayed).rgba;
    assert_eq!(actual, render(&gpu, &reference).rgba);
    assert_ne!(actual, render(&gpu, &World::new(gpu.renderer())).rgba);
}
