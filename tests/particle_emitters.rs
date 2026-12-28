//! Emitters are independent (#289): an emitter's particles do not depend on other emitters of
//! the world. Their counts never did; what did was which particles it spawned: each spawn's
//! random stream was seeded by the pool slot it took, and which freed slot a spawn takes follows
//! the order in which the GPU's atomics returned dying particles' slots, which other emitters'
//! work in the same dispatches shifts (mmorpg's lake mist looked thinner once ambient-life
//! emitters, even idle ones, joined its steps). Spawns are now seeded by their dead-stack row.

use glam::{Mat4, Vec3, Vec4};
use render_engine::{
    headless::{Frame, Headless},
    particles::*,
    renderer::Viewport,
    scene::*,
    world::*,
};

const DT: f32 = 1.0 / 64.0;

fn scene() -> Scene {
    Scene {
        camera: Camera {
            eye: Vec3::new(0.0, 1.0, 6.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            up: Vec3::Y,
            fov_y: 50f32.to_radians(),
            near: 0.1,
            ev100: 9.0,
            shadow_filter: ShadowFilter::Hardware2x2,
            tonemapping: Tonemapping::TonyMcMapface,
        },
        clear_color: Vec3::ZERO,
        sun: Some(Sun {
            direction: Vec3::new(0.3, -1.0, -0.4).normalize(),
            color: Vec3::ONE,
            illuminance: 2000.0,
            shadows: None,
        }),
        moon: None,
        sky: None,
        point_lights: Vec::new(),
        spot_lights: Vec::new(),
        shadow_maps: ShadowMapSizes::default(),
        ambient: Ambient {
            color: Vec3::ONE,
            brightness: 500.0,
        },
        environment: None,
        fog: None,
        overlay: Vec::new(),
        time: 0.0,
    }
}

/// Unlit, additive puffs in a sphere around `at`, so draw order does not change a frame.
fn puffs(spawner: Spawner, lifetime: f32, capacity: u32, at: Vec3) -> Emitter {
    Emitter {
        capacity,
        spawner,
        seed: 11,
        init: vec![
            InitModifier::PositionSphere {
                center: at,
                radius: 1.5,
                dimension: ShapeDimension::Volume,
            },
            InitModifier::Lifetime(Value::Const(lifetime)),
            InitModifier::Size(Value::Const(0.3)),
            InitModifier::Color(Value::Const(Vec4::new(2.0, 1.0, 0.5, 1.0))),
        ],
        accel: Vec3::ZERO,
        size_over_life: None,
        color_over_life: None,
        orient: Orient::CameraPlane,
        texture: None,
        roundness: 1.0,
        depth_fade: 0.0,
        blend: ParticleBlend::Add,
        lighting: None,
        fog: false,
        active: true,
        cosmetic: true,
    }
}

fn step(gpu: &Headless, world: &mut World) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    world.step_particles(&mut encoder, DT, None);
    gpu.queue.submit([encoder.finish()]);
}

fn render(gpu: &Headless, world: &World) -> Frame {
    let mut viewport = Viewport::new(gpu.renderer(), 96, 64);
    gpu.render(&mut viewport, world, &scene(), &[]).unwrap()
}

/// Timestamp batches include each render pass and, when requested, the simulation's own pass.
#[test]
fn gpu_timings_cover_only_requested_samples_and_report_the_simulation_separately() {
    let gpu = Headless::new().expect("a wgpu adapter");
    if !gpu
        .device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
    {
        return;
    }
    let mut world = World::new(gpu.renderer());
    let id = world.add_emitter(&puffs(Spawner::rate(1.0 / DT), 100.0, 4, Vec3::ZERO));
    let mut viewport = Viewport::new(gpu.renderer(), 32, 32);
    let s = scene();
    for (frames, dt) in [(0, Some(DT)), (1, None), (65, Some(DT))] {
        let times = gpu
            .gpu_frame_times(&mut viewport, &mut world, &s, &[], frames, dt)
            .unwrap();
        assert_eq!(
            (times.total.len(), times.particles.len(), times.passes.len()),
            (frames, frames, frames)
        );
        if frames == 0 || dt.is_none() {
            assert_eq!(world.spawn_count(id), 0);
        } else {
            assert_eq!(world.spawn_count(id), 1);
            assert!(times.particles.iter().any(|ms| *ms > 0.0));
        }
        let labels = viewport.pass_labels();
        for ((total, simulation), passes) in
            times.total.iter().zip(times.particles).zip(times.passes)
        {
            assert_eq!(passes.len(), labels.len());
            assert!(passes.iter().all(|ms| ms.is_finite() && *ms >= 0.0));
            assert!(simulation.is_finite() && simulation >= 0.0);
            if dt.is_none() {
                assert_eq!(simulation, 0.0);
            }
            assert!((total - simulation - passes.iter().sum::<f64>()).abs() < 1e-8);
        }
    }
}

/// A spawn takes the same particle whichever freed slot it lands in: two worlds hold the same
/// two particles in swapped slots; the short-lived one dies, freeing slot 0 in one world and
/// slot 1 in the other, and a burst then spawns into that slot.
#[test]
fn a_spawn_does_not_depend_on_the_slot_it_reuses() {
    let gpu = Headless::new().expect("an adapter");
    let long = ParticleState {
        position: Vec3::new(-0.8, 1.0, 0.0),
        lifetime: 100.0,
        size: 0.3,
        color: Vec4::new(0.5, 2.0, 0.5, 1.0),
        ..Default::default()
    };
    let short = ParticleState {
        position: Vec3::new(0.8, 1.0, 0.0),
        lifetime: 0.5 * DT,
        size: 0.3,
        color: Vec4::new(0.5, 0.5, 2.0, 1.0),
        ..Default::default()
    };
    let frames = [[short, long], [long, short]].map(|states| {
        let mut world = World::new(gpu.renderer());
        let mut emitter = puffs(Spawner::rate(0.0), 100.0, 4, Vec3::new(0.0, 1.0, 0.0));
        emitter.active = false;
        let id = world.add_emitter(&emitter);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.set_particles(&mut encoder, id, &states);
        gpu.queue.submit([encoder.finish()]);
        // The short-lived particle dies; its slot goes back on the dead stack.
        step(&gpu, &mut world);
        world.burst(id, 1, Mat4::IDENTITY);
        step(&gpu, &mut world);
        let alive = pollster::block_on(world.read_alive_particles());
        assert_eq!(alive, [(id, 2)]);
        render(&gpu, &world)
    });
    assert_eq!(
        frames[0].rgba, frames[1].rgba,
        "the burst's particle follows its row, not the slot it reuses"
    );
}

/// The issue's scene: a mist that recycles its slots, alone and with other emitters (spawning
/// or idle, added before or later), keeps its alive counts and its look.
#[test]
fn an_emitter_does_not_depend_on_other_emitters() {
    const STEPS: usize = 192;
    let gpu = Headless::new().expect("an adapter");
    let run = |with: &[Emitter], later: &[Emitter]| {
        let mut world = World::new(gpu.renderer());
        for e in with {
            world.add_emitter(e);
        }
        let mist = world.add_emitter(&puffs(
            Spawner::rate(200.0),
            0.5,
            128,
            Vec3::new(0.0, 1.0, 0.0),
        ));
        let mut alive = Vec::new();
        for s in 0..STEPS {
            if s == STEPS / 2 {
                for e in later {
                    world.add_emitter(e);
                }
            }
            step(&gpu, &mut world);
            let counts = pollster::block_on(world.read_alive_particles());
            alive.push(counts.iter().find(|c| c.0 == mist).unwrap().1);
        }
        (alive, render(&gpu, &world))
    };
    let (alone, alone_frame) = run(&[], &[]);
    let away = |k: u32, rate: f32| {
        let mut e = puffs(
            Spawner::rate(rate),
            0.3,
            64,
            Vec3::new(-40.0 - 5.0 * k as f32, 1.0, 0.0),
        );
        e.seed = 100 + k;
        e
    };
    let spawning: Vec<Emitter> = (0..4).map(|k| away(k, 120.0)).collect();
    let idle: Vec<Emitter> = (0..12).map(|k| away(k, 0.0)).collect();
    for (label, with, later) in [
        ("spawning, added before", spawning.clone(), Vec::new()),
        ("spawning, added later", Vec::new(), spawning.clone()),
        ("idle, added later", Vec::new(), idle.clone()),
    ] {
        let (alive, frame) = run(&with, &later);
        assert_eq!(alive, alone, "{label}: the mist's alive counts");
        assert_eq!(frame.rgba, alone_frame.rgba, "{label}: the mist's frame");
    }
}

/// Spawns past an emitter's capacity are dropped before they are dispatched: a burst (or a
/// rate over a long step) far beyond what a compute dispatch covers still fills the emitter, and
/// its particles are those a burst of exactly the capacity spawns.
#[test]
fn spawns_beyond_the_capacity_are_not_dispatched() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let frames: Vec<_> = [5_000_000, 48, 64]
        .into_iter()
        .map(|count| {
            let mut world = World::new(gpu.renderer());
            let cloud = world.add_emitter(&puffs(Spawner::once(0.0), 1000.0, 64, Vec3::ZERO));
            // 16 alive, then a burst that overruns the rest, then one after it that finds no room.
            world.burst(cloud, 16, Mat4::IDENTITY);
            step(&gpu, &mut world);
            world.burst(cloud, count, Mat4::IDENTITY);
            world.burst(cloud, 7, Mat4::from_translation(Vec3::X));
            step(&gpu, &mut world);
            let alive = pollster::block_on(world.read_alive_particles());
            assert_eq!(alive, [(cloud, 64)]);
            render(&gpu, &world).rgba
        })
        .collect();
    assert!(frames[0] == frames[1] && frames[1] == frames[2]);
}

#[path = "work/evidence.rs"]
mod evidence;

/// Once a burst occupies every possible spawn row, later bursts still count as requests.
/// They neither replace the first burst's transform nor add parameters to the compute pass.
#[test]
fn queued_bursts_over_capacity_do_not_grow_the_gpu_step() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut reference = None;
    for bursts in [1, 16, 256] {
        let mut world = World::new(gpu.renderer());
        let id = world.add_emitter(&puffs(Spawner::once(0.0), 10.0, 20, Vec3::ZERO));
        world.burst(id, 20, Mat4::IDENTITY);
        for _ in 1..bursts {
            world.burst(id, 20, Mat4::from_translation(Vec3::X * 100.0));
        }
        let before = world.work();
        step(&gpu, &mut world);
        assert_eq!(world.spawn_count(id), bursts * 20);
        assert_eq!(pollster::block_on(world.read_alive_particles()), [(id, 20)]);
        let rows = (world.work() - before).particle_step_rows;
        assert_eq!(rows, 2);
        evidence::record(
            "particle-bursts",
            serde_json::json!({ "bursts": bursts }),
            serde_json::json!({ "step_rows": rows }),
        );
        let frame = render(&gpu, &world);
        assert_eq!(
            &frame.rgba,
            reference.get_or_insert_with(|| frame.rgba.clone())
        );
    }
}

#[test]
fn replacing_an_emitters_capacity_resets_only_its_particles() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut cloud = puffs(Spawner::rate(0.0), 100.0, 8, Vec3::ZERO);
    let first = world.add_emitter(&cloud);
    let other = world.add_emitter(&cloud);
    world.burst(first, 8, Mat4::IDENTITY);
    world.burst(other, 3, Mat4::IDENTITY);
    step(&gpu, &mut world);

    // Updating a modifier at the same capacity keeps the particles already alive.
    cloud.accel = Vec3::Y;
    world.set_emitter(first, &cloud);
    step(&gpu, &mut world);
    let counts = |world: &World| pollster::block_on(world.read_alive_particles());
    assert_eq!(counts(&world), [(first, 8), (other, 3)]);

    cloud.capacity = 2;
    world.set_emitter(first, &cloud);
    world.burst(first, 5, Mat4::IDENTITY);
    step(&gpu, &mut world);
    assert_eq!(counts(&world), [(first, 2), (other, 3)]);
    world.remove_emitter(first);
    step(&gpu, &mut world);
    assert_eq!(counts(&world), [(other, 3)]);
}

#[test]
fn moving_an_emitter_moves_future_spawns_and_keeps_live_particles_in_place() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut cloud = puffs(Spawner::rate(1.0 / DT), 100.0, 4, Vec3::ZERO);
    cloud.init[0] = InitModifier::PositionSphere {
        center: Vec3::Y,
        radius: 0.0,
        dimension: ShapeDimension::Volume,
    };
    let emitter = world.add_emitter(&cloud);
    let bare = render(&gpu, &world);
    let mut previous = bare.rgba;
    for x in [-1.0, 1.0] {
        world.set_emitter_transform(emitter, Mat4::from_translation(Vec3::X * x));
        step(&gpu, &mut world);
        let frame = render(&gpu, &world);
        let halves = frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(previous.as_chunks::<4>().0.iter())
            .enumerate()
            .fold([0, 0], |mut counts, (i, (a, b))| {
                let right = i % frame.width as usize >= frame.width as usize / 2;
                counts[usize::from(right)] += usize::from(a != b);
                counts
            });
        if x < 0.0 {
            assert!(halves[0] > 0 && halves[1] == 0);
        } else {
            assert!(halves[1] > 0 && halves[0] == 0);
        }
        previous = frame.rgba;
    }
}

/// Fresh emitters take consecutive ranges. A second step reuses them all, and the next
/// consumer-fed emitter fits in one of the gaps after alternate emitters are removed.
#[test]
fn allocating_particle_slots_scales_with_new_emitters() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let effect = puffs(Spawner::once(1.0), 100.0, 4, Vec3::ZERO);
    for n in [32, 256, 2048] {
        let mut world = World::new(gpu.renderer());
        let ids: Vec<_> = (0..n).map(|_| world.add_emitter(&effect)).collect();
        let before = world.work();
        step(&gpu, &mut world);
        let fresh = (world.work() - before).particle_allocation_probes;
        assert_eq!(fresh, n);
        let counts = pollster::block_on(world.read_alive_particles());
        assert_eq!(counts.len() as u64, n);
        assert!(counts.iter().all(|(_, count)| *count == 1));
        let before = world.work();
        step(&gpu, &mut world);
        let settled = (world.work() - before).particle_allocation_probes;
        assert_eq!(settled, 0);
        for id in ids.into_iter().step_by(2) {
            world.remove_emitter(id);
        }
        let fed = world.add_emitter(&effect);
        let before = world.work();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.set_particles(&mut encoder, fed, &[]);
        gpu.queue.submit([encoder.finish()]);
        let reused = (world.work() - before).particle_allocation_probes;
        assert_eq!(reused, 1);
        let counts = pollster::block_on(world.read_alive_particles());
        assert_eq!(counts.len() as u64, n / 2 + 1);
        assert!(
            counts
                .iter()
                .all(|&(id, count)| count == u32::from(id != fed))
        );
        // A wider emitter must pass the remaining four-slot gaps to reach the free tail.
        let wide = world.add_emitter(&Emitter {
            capacity: 5,
            ..effect.clone()
        });
        let before = world.work();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.set_particles(&mut encoder, wide, &[]);
        gpu.queue.submit([encoder.finish()]);
        let wide_probes = (world.work() - before).particle_allocation_probes;
        assert_eq!(wide_probes, n / 2);
        evidence::record(
            "particle-allocation",
            serde_json::json!({"emitters": n}),
            serde_json::json!({"first_step_probes": fresh, "settled_step_probes": settled, "first_fit_probes": reused, "wide_probes": wide_probes}),
        );
    }
}

/// CPU bookkeeping on a prepared frame. Scene preparation and GPU work are outside each batch.
#[test]
#[ignore = "release CPU benchmark"]
fn time_frame_timestamp_layout() {
    use std::{hint::black_box, time::Instant};

    fn ns_per_call<T>(mut query: impl FnMut() -> T) -> f64 {
        const BATCH: u32 = 16_384;
        let mut times = [0.0; 11];
        for time in &mut times {
            let start = Instant::now();
            for _ in 0..BATCH {
                black_box(query());
            }
            *time = start.elapsed().as_secs_f64() * 1e9 / f64::from(BATCH);
        }
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    let gpu = Headless::new().expect("a wgpu adapter");
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let mut timer = render_engine::render_scale::GpuFrameTimer::new(gpu.renderer());
    for (lights, emitters) in [(0, 0), (1, 0), (8, 0), (0, 256)] {
        let mut world = World::new(gpu.renderer());
        let mut s = scene();
        s.shadow_maps.point = 32;
        s.point_lights = vec![
            PointLight {
                shadows: Some(LightShadows::POINT),
                ..Default::default()
            };
            lights
        ];
        let emitter = puffs(Spawner::once(1.0), 10.0, 1, Vec3::ZERO);
        for _ in 0..emitters {
            world.add_emitter(&emitter);
        }
        step(&gpu, &mut world);
        gpu.renderer().prepare(&mut viewport, &world, &s, &[]);
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let alive = pollster::block_on(world.read_alive_particles());
        assert_eq!(alive.len(), emitters);
        assert!(alive.iter().all(|(_, count)| *count == 1));
        let passes = viewport.pass_labels().len();
        assert_eq!(passes, 3 + 6 * lights);
        let count_ns = ns_per_call(|| black_box(&viewport).timestamp_queries());
        // Measure begin with a free slot, or its query-limit rejection. Submission and readback
        // are exercised in the live frame timer test.
        let begin_ns = timer
            .as_mut()
            .map(|t| ns_per_call(|| t.begin(black_box(&viewport)).is_some()));
        let labels_ns = ns_per_call(|| black_box(&viewport).pass_labels());
        println!(
            "passes={passes} emitters={emitters} count_ns={count_ns:.2} labels_ns={labels_ns:.2} begin_ns={begin_ns:?}"
        );
    }
}

#[test]
fn timestamp_layout_tracks_only_prepared_soft_draws() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let mut world = World::new(gpu.renderer());
    let mut viewport = Viewport::new(gpu.renderer(), 64, 64);
    let s = scene();
    let mut effect = puffs(Spawner::once(1.0), 10.0, 1, Vec3::ZERO);
    let hard = world.add_emitter(&effect);
    step(&gpu, &mut world);
    effect.depth_fade = 0.5;
    let soft = world.add_emitter(&effect);
    let mut check = |world: &World, labels: &[&str]| {
        gpu.renderer().prepare(&mut viewport, world, &s, &[]);
        assert_eq!(viewport.pass_labels(), labels);
        assert_eq!(viewport.timestamp_queries() as usize, labels.len() * 2);
    };
    let main = ["lit", "tonemap", "blit"];
    check(&world, &main); // The soft emitter has no simulation slots yet.
    step(&gpu, &mut world);
    check(&world, &["lit", "particles", "tonemap", "blit"]);
    world.remove_emitter(soft);
    check(&world, &main);
    world.remove_emitter(hard);
    let last = world.add_emitter(&effect);
    step(&gpu, &mut world);
    check(&world, &["lit", "particles", "tonemap", "blit"]);
    world.remove_emitter(last);
    check(&world, &main);
}

#[test]
fn replacing_particles_uploads_only_live_rows_and_counters() {
    let gpu = Headless::new().expect("a wgpu adapter");
    for capacity in [16, 1024, 65536] {
        let mut world = World::new(gpu.renderer());
        let id = world.add_emitter(&puffs(Spawner::once(0.0), 1.0, capacity, Vec3::ZERO));
        let feed = |world: &mut World, states: &[ParticleState]| {
            let before = world.work();
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            world.set_particles(&mut encoder, id, states);
            gpu.queue.submit([encoder.finish()]);
            (world.work() - before).particle_upload_bytes
        };
        for live in [1, 4, 16] {
            let empty = feed(&mut world, &[]);
            assert_eq!(pollster::block_on(world.read_alive_particles()), [(id, 0)]);
            let states: Vec<_> = (0..live)
                .flat_map(|_| {
                    [
                        ParticleState {
                            lifetime: 0.0,
                            ..Default::default()
                        },
                        ParticleState::default(),
                    ]
                })
                .collect();
            let uploaded = feed(&mut world, &states);
            assert_eq!(
                pollster::block_on(world.read_alive_particles()),
                [(id, live)]
            );
            assert_eq!(empty, 32, "clear at capacity {capacity}");
            assert_eq!(uploaded, 32 + 132 * u64::from(live));
            evidence::record(
                "native-particle-feed",
                serde_json::json!({"capacity":capacity, "live":live}),
                serde_json::json!({"empty_upload_bytes":empty,"live_upload_bytes":uploaded}),
            );
        }
    }
}

/// Slot zero dies first, so free row three names zero. A spawn must use that saved
/// slot until a snapshot or a new emitter takes the range and restores row order.
#[test]
fn recycled_slots_follow_the_snapshot_or_emitter_that_owns_them() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let at = |i: u32| Vec3::new(i as f32 * 0.8 - 1.2, 1.0, 0.0);
    let states = [0, 1, 2, 3].map(|i| ParticleState {
        position: at(i),
        color: Vec4::new(1.0, 0.5, 2.0, 1.0),
        size: 0.3,
        ..Default::default()
    });
    let mut effect = puffs(Spawner::once(0.0), 100.0, 4, Vec3::ZERO);
    effect.init = vec![
        InitModifier::Position(Value::Const(Vec3::ZERO)),
        InitModifier::Size(Value::Const(states[0].size)),
        InitModifier::Color(Value::Const(states[0].color)),
    ];
    let feed = |world: &mut World, id, rows: &[ParticleState]| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.set_particles(&mut encoder, id, rows);
        gpu.queue.submit([encoder.finish()]);
    };
    let mut reference = World::new(gpu.renderer());
    let id = reference.add_emitter(&effect);
    feed(&mut reference, id, &states);
    let expected = render(&gpu, &reference).rgba;
    feed(&mut reference, id, &states[1..]);
    assert!(
        render(&gpu, &reference).rgba != expected,
        "the missing particle is visible"
    );

    for scenario in ["recycle", "replace", "reuse range"] {
        let mut world = World::new(gpu.renderer());
        let mut id = world.add_emitter(&effect);
        let mut initial = states;
        initial[0].lifetime = DT;
        feed(&mut world, id, &initial);
        step(&gpu, &mut world);
        step(&gpu, &mut world);
        assert_eq!(pollster::block_on(world.read_alive_particles()), [(id, 3)]);
        match scenario {
            "recycle" => world.burst(id, 1, Mat4::from_translation(at(0))),
            "replace" => {
                feed(&mut world, id, &states[..3]);
                world.burst(id, 1, Mat4::from_translation(at(3)));
            }
            _ => {
                world.remove_emitter(id);
                id = world.add_emitter(&effect);
                for i in 0..4 {
                    world.burst(id, 1, Mat4::from_translation(at(i)));
                }
            }
        }
        step(&gpu, &mut world);
        assert_eq!(pollster::block_on(world.read_alive_particles()), [(id, 4)]);
        assert!(render(&gpu, &world).rgba == expected, "{scenario}");
    }
}

#[path = "particle_emitters/updates.rs"]
mod updates;

#[path = "particle_emitters/empty.rs"]
mod empty;
