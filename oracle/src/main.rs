//! Bevy oracle (technical decisions D4). For every parity scenario it renders the scene on Bevy
//! and on render-engine headless, compares the images with NVIDIA FLIP and compares GPU frame
//! time. It fails when the mean FLIP error exceeds `FLIP_MEAN_MAX` or its 99th percentile exceeds
//! `FLIP_P99_MAX` (a lighting scenario's own `scenarios::flip_limits`, loosened only for the
//! `ssao` ones), or — on a hardware adapter — when render-engine's GPU frame time is more than
//! `GPU_MARGIN` × Bevy's.
//!
//! GPU frame time is the sum of a frame's pass spans on both sides (Bevy's top-level render
//! diagnostic spans; our per-pass timestamps), measured in alternating rounds, each side's time
//! being its fastest round's median frame.
//!
//! CI runs it on a software adapter (`WGPU_FORCE_FALLBACK_ADAPTER=1`, lavapipe): the image gate is
//! enforced there with `--no-timing` (software GPU times gate nothing). Locally on a GPU both
//! gates apply.
//!
//! ```text
//! oracle                         every scenario, both gates
//! oracle --list                  scenario names
//! oracle --only sun_shadows      run only these scenarios
//! oracle --shard 2/4             run the second of four contiguous slices of the scenario list
//!                                (CI runs the slices in parallel and joins their report.json)
//! oracle --no-timing             image gate only
//! oracle --out DIR               write <scenario>.{bevy,engine,flip}.png and report.json (default target/oracle)
//! oracle --no-three              skip the three.js side (D8: headless Chromium, needs node + bun install)
//! oracle --calibrate             particle scenarios only: Bevy against itself (rerun, other seed,
//!                                gravity ×1.25), to calibrate the particle gates (D9)
//! oracle --flip-images REF TEST HEATMAP
//!                                FLIP of two same-sized images, no scenario and no gate: prints
//!                                the mean and p99 and writes the heat map (Greyhaven, #74)
//! ```
//!
//! Particle scenarios (`particles.rs`, D9) are judged per capture: exact captures by the FLIP
//! gate, statistical captures by `particles::StatDistance`, every frame by the alive count.

mod bevy_side;
mod content;
mod forward_plus_bench;
mod forward_plus_scenes;
mod gpu_driven_bench;
mod occlusion_bench;
mod particles;
mod quality_bench;
mod scenarios;
mod three_side;

use render_engine::{headless::Headless, renderer::Viewport};
use std::{path::PathBuf, process::ExitCode};

/// Mean FLIP error (0 = identical, 1 = maximally different) above which a scenario fails.
const FLIP_MEAN_MAX: f32 = 0.005;
/// 99th-percentile per-pixel FLIP error above which a scenario fails.
const FLIP_P99_MAX: f32 = 0.05;
/// render-engine may be at most this much slower than Bevy (median GPU ms per frame).
const GPU_MARGIN: f64 = 1.10;
/// Frames timed per side and round.
const TIMED_FRAMES: u32 = 300;
/// Frames timed per side on a software adapter, where GPU time is only advisory.
const SOFTWARE_TIMED_FRAMES: u32 = 20;
/// Timing rounds per scenario on a hardware adapter (each side once per round, alternating).
const TIMING_ROUNDS: u32 = 2;
/// Extra rounds for a scenario still over the margin before it fails.
const RETRIES: u32 = 2;

struct Options {
    only: Vec<String>,
    /// Slice `k` (1-based) of `n` of every scenario, lighting then particles, in list order.
    shard: Option<(usize, usize)>,
    timing: bool,
    list: bool,
    out: PathBuf,
    bevy_side: Option<String>,
    frames: u32,
    calibrate: bool,
    variant: bevy_side::ParticleVariant,
    /// Also render each lighting scenario through the three.js port (D8).
    three: bool,
    /// Separate, non-gating Bevy Hi-Z experiment (#59).
    occlusion_bench: bool,
    /// Internal child process: scene, mode, view, round.
    occlusion_child: Option<(String, String, String, u32)>,
    occlusion_rounds: u32,
    occlusion_sweep: bool,
    /// Separate, non-gating GPU-driven culling experiment (#71).
    gpu_driven_bench: bool,
    forward_plus_bench: bool,
    /// Separate, non-gating captures of each quality profile (#202).
    quality_bench: bool,
    gpu_rounds: u32,
    /// Reference, test and heat-map paths of a standalone image comparison.
    flip_images: Option<[PathBuf; 3]>,
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        only: Vec::new(),
        shard: None,
        timing: true,
        list: false,
        out: PathBuf::from("target/oracle"),
        bevy_side: None,
        frames: TIMED_FRAMES,
        calibrate: false,
        variant: bevy_side::ParticleVariant::default(),
        three: true,
        occlusion_bench: false,
        occlusion_child: None,
        occlusion_rounds: 2,
        occlusion_sweep: false,
        gpu_driven_bench: false,
        forward_plus_bench: false,
        quality_bench: false,
        gpu_rounds: 2,
        flip_images: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--only" => o
                .only
                .push(args.next().ok_or("--only needs a scenario name")?),
            "--shard" => {
                o.shard = args
                    .next()
                    .and_then(|s| {
                        let (k, n) = s.split_once('/')?;
                        Some((k.parse().ok()?, n.parse().ok()?))
                    })
                    .filter(|&(k, n)| 1 <= k && k <= n)
                    .map(Some)
                    .ok_or("--shard needs K/N with 1 ≤ K ≤ N")?
            }
            "--no-timing" => o.timing = false,
            "--list" => o.list = true,
            "--out" => o.out = args.next().ok_or("--out needs a directory")?.into(),
            "--bevy-side" => o.bevy_side = Some(args.next().ok_or("--bevy-side needs a name")?),
            "--frames" => {
                o.frames = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("--frames needs a number")?
            }
            "--calibrate" => o.calibrate = true,
            "--no-three" => o.three = false,
            "--occlusion-bench" => o.occlusion_bench = true,
            "--gpu-driven-bench" => o.gpu_driven_bench = true,
            "--forward-plus-bench" => o.forward_plus_bench = true,
            "--quality-bench" => o.quality_bench = true,
            "--flip-images" => {
                let mut path = || {
                    args.next()
                        .map(PathBuf::from)
                        .ok_or("--flip-images needs a reference, a test and a heat-map path")
                };
                o.flip_images = Some([path()?, path()?, path()?]);
            }
            "--gpu-rounds" => {
                o.gpu_rounds = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .filter(|n| *n > 0 && *n <= 10)
                    .ok_or("--gpu-rounds needs a number between 1 and 10")?;
            }
            "--occlusion-sweep" => o.occlusion_sweep = true,
            "--occlusion-child" => {
                let name = args.next().ok_or("--occlusion-child needs a scene")?;
                let mode = args.next().ok_or("--occlusion-child needs a mode")?;
                let view = args.next().ok_or("--occlusion-child needs a view")?;
                let round = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or("--occlusion-child needs a round number")?;
                o.occlusion_child = Some((name, mode, view, round));
            }
            "--occlusion-rounds" => {
                o.occlusion_rounds = args
                    .next()
                    .and_then(|s| s.parse().ok())
                    .filter(|n| *n > 0 && *n <= 10)
                    .ok_or("--occlusion-rounds needs a number between 1 and 10")?;
            }
            "--seed" => {
                o.variant.seed = Some(
                    args.next()
                        .and_then(|n| n.parse().ok())
                        .ok_or("--seed needs a number")?,
                )
            }
            "--gravity-scale" => {
                o.variant.gravity_scale = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .ok_or("--gravity-scale needs a number")?
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(o)
}

/// The fastest of several rounds' medians.
fn fastest(rounds: &[Option<f64>]) -> Option<f64> {
    rounds.iter().flatten().copied().reduce(f64::min)
}

fn median(v: &[f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

fn save_png(path: &std::path::Path, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
    image::save_buffer(path, rgba, w, h, image::ExtendedColorType::Rgba8).map_err(|e| e.to_string())
}

/// `--flip-images`: FLIP of two images of the same size, printed as one line. Records, never gates.
fn flip_images([reference, test, heatmap]: &[PathBuf; 3]) -> Result<(), String> {
    let open = |path: &PathBuf| {
        image::open(path)
            .map(|image| image.to_rgba8())
            .map_err(|e| format!("{}: {e}", path.display()))
    };
    let (reference, test) = (open(reference)?, open(test)?);
    if reference.dimensions() != test.dimensions() {
        return Err(format!(
            "sizes differ: {:?} and {:?}",
            reference.dimensions(),
            test.dimensions()
        ));
    }
    let (w, h) = reference.dimensions();
    let f = flip(w, h, reference.as_raw(), test.as_raw());
    save_png(heatmap, w, h, &f.heatmap)?;
    println!("flip_mean={:.4} flip_p99={:.4}", f.mean, f.p99);
    Ok(())
}

/// Child process: render one scenario on Bevy, write `<name>.bevy.png` and `<name>.bevy.json`.
fn bevy_child(name: &str, o: &Options) -> Result<(), String> {
    if let Some(scenario) = particles::all().into_iter().find(|s| s.name == name) {
        return bevy_particles_child(scenario, o);
    }
    let scenario = scenarios::all()
        .into_iter()
        .chain(forward_plus_scenes::bevy_scenes())
        .find(|s| s.name == name)
        .ok_or_else(|| format!("unknown scenario {name}"))?;
    let run = bevy_side::run(scenario, o.frames);
    let (w, h, rgba) = run.rgba.ok_or("Bevy produced no screenshot")?;
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    save_png(&o.out.join(format!("{name}.bevy.png")), w, h, &rgba)?;
    let json = serde_json::json!({ "gpu_ms": run.gpu_ms, "spans": run.spans });
    std::fs::write(o.out.join(format!("{name}.bevy.json")), json.to_string())
        .map_err(|e| e.to_string())
}

/// Child process for a particle scenario: `<name>.plate.bevy.png`, `<name>.<capture>.bevy.png`
/// and `<name>.bevy.json` (spawns per emitter and frame, GPU times).
fn bevy_particles_child(s: particles::ParticleScenario, o: &Options) -> Result<(), String> {
    let (name, w, h) = (s.name, s.width, s.height);
    let captures = s.captures.clone();
    let run = bevy_side::run_particles(s, o.variant, o.frames);
    std::fs::create_dir_all(&o.out).map_err(|e| e.to_string())?;
    let plate = run.plate.ok_or("Bevy produced no plate")?;
    save_png(&o.out.join(format!("{name}.plate.bevy.png")), w, h, &plate)?;
    for c in &captures {
        let (_, rgba) = run
            .captures
            .iter()
            .find(|(f, _)| *f == c.frame)
            .ok_or_else(|| format!("no capture at frame {}", c.frame))?;
        save_png(
            &o.out.join(format!("{name}.{}.bevy.png", c.label())),
            w,
            h,
            rgba,
        )?;
    }
    let json = serde_json::json!({ "spawns": run.spawns, "gpu_ms": run.gpu_ms, "sim_ms": run.sim_ms, "spans": run.spans, "first_spawn_update": run.first_spawn_update });
    std::fs::write(o.out.join(format!("{name}.bevy.json")), json.to_string())
        .map_err(|e| e.to_string())
}

/// One particle capture compared against the reference: the FLIP numbers always, the statistics
/// always, and the gate of its tier.
struct ParticleCompare {
    flip: Flip,
    stats: particles::StatDistance,
    passed: bool,
}

fn compare_particles(
    s: &particles::ParticleScenario,
    tier: particles::Tier,
    reference: (&[u8], &[u8]),
    test: (&[u8], &[u8]),
) -> ParticleCompare {
    let (w, h) = (s.width, s.height);
    let flip = flip(w, h, reference.1, test.1);
    let stats = particles::StatDistance::new(
        &particles::ImageStats::new(w, h, reference.1, reference.0),
        &particles::ImageStats::new(w, h, test.1, test.0),
    );
    let passed = match tier {
        particles::Tier::Exact => flip.mean <= FLIP_MEAN_MAX && flip.p99 <= FLIP_P99_MAX,
        particles::Tier::Statistical => stats.passes(s.stat_max),
    };
    ParticleCompare {
        flip,
        stats,
        passed,
    }
}

/// Alive count and ages per frame and emitter, as JSON for the report.
fn population_json(s: &particles::ParticleScenario, spawns: &[Vec<u32>]) -> serde_json::Value {
    serde_json::Value::Array(
        s.emitters
            .iter()
            .zip(spawns)
            .map(|(e, spawns)| {
                let p = particles::population(spawns, e.lifetime, e.capacity);
                serde_json::json!({
                    "emitter": e.name,
                    "lifetime": e.lifetime,
                    "capacity": e.capacity,
                    "spawned": spawns,
                    "alive": p.iter().map(|p| p.alive).collect::<Vec<_>>(),
                    "mean_age": p.iter().map(|p| p.mean_age).collect::<Vec<_>>(),
                    "max_age": p.iter().map(|p| p.max_age).collect::<Vec<_>>(),
                })
            })
            .collect(),
    )
}

/// What render-engine's side of a particle scenario produced.
struct EngineParticles {
    plate: Vec<u8>,
    /// The emitters as render-engine got them, and the uploaded textures in asset order (the
    /// three.js side's export).
    descs: Vec<render_engine::particles::Emitter>,
    textures: Vec<render_engine::world::TextureId>,
    /// `(simulation frame, RGBA8)` per capture.
    captures: Vec<(u32, Vec<u8>)>,
    /// Per emitter and simulation frame: the spawner's count and the alive particles after it.
    spawn_counts: Vec<Vec<u32>>,
    alive: Vec<Vec<u32>>,
    /// The state after the last capture, for GPU timing.
    world: render_engine::world::World,
    instances: Vec<render_engine::world::Instance>,
    viewport: Viewport,
}

/// Runs a particle scenario on render-engine at `particles::DT`. The emitters are added before
/// the first step, like hanabi compiling them on update 1, and stepped inactive until Bevy's
/// first spawn update, so both sides' seed chains are at the same link when spawning starts.
/// Triggered and consumer-fed emitters ([`particles::Driver`]) stay inactive: a trigger bursts
/// on frame 1, a snapshot is set after every step from the replay of `spawns` (Bevy's counts).
fn run_engine_particles(
    gpu: &Headless,
    s: &particles::ParticleScenario,
    first_spawn_update: u32,
    spawns: &[Vec<u32>],
) -> Result<EngineParticles, String> {
    use particles::Driver;
    use render_engine::glam::Mat4;
    let (mut world, instances, textures) = content::upload(gpu.renderer(), &s.assets, &s.objects);
    let emitters: Vec<_> = s
        .emitters
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let desc = e.engine(s.seed.wrapping_add(i as u32), &textures);
            let id = world.add_emitter(&desc);
            world.set_emitter_transform(id, Mat4::from_translation(e.translation));
            (id, desc)
        })
        .collect();
    let scene = &s.scene;
    let mut viewport = Viewport::new(gpu.renderer(), s.width, s.height);
    let plate = gpu
        .render(&mut viewport, &world, scene, &instances)
        .map_err(|e| e.to_string())?
        .rgba;
    let step = |world: &mut render_engine::world::World| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, particles::DT, None);
        gpu.queue.submit([encoder.finish()]);
    };
    for _ in 1..first_spawn_update {
        step(&mut world);
    }
    // The effect seed of frame 1, where a snapshot's replay starts.
    let mut first_seeds: Vec<u32> = (0..emitters.len())
        .map(|i| s.seed.wrapping_add(i as u32))
        .collect();
    for _ in 1..first_spawn_update {
        first_seeds = first_seeds
            .into_iter()
            .map(render_engine::particles::next_seed)
            .collect();
    }
    for ((id, desc), e) in emitters.iter().zip(&s.emitters) {
        world.set_emitter(
            *id,
            &render_engine::particles::Emitter {
                active: e.driver == Driver::Spawner,
                ..desc.clone()
            },
        );
    }
    let last = s.captures.iter().map(|c| c.frame).max().unwrap_or(0);
    let mut out = EngineParticles {
        plate,
        descs: emitters.iter().map(|(_, d)| d.clone()).collect(),
        textures,
        captures: Vec::new(),
        spawn_counts: vec![Vec::new(); emitters.len()],
        alive: vec![Vec::new(); emitters.len()],
        world,
        instances,
        viewport,
    };
    for frame in 1..=last {
        for ((id, _), e) in emitters.iter().zip(&s.emitters) {
            if let (Driver::Trigger, particles::Spawn::Burst { count }, 1) =
                (e.driver, e.spawn, frame)
            {
                out.world
                    .burst(*id, count, Mat4::from_translation(e.translation));
            }
        }
        step(&mut out.world);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for (i, ((id, _), e)) in emitters.iter().zip(&s.emitters).enumerate() {
            if e.driver == Driver::Snapshot {
                let states = e.replay(first_seeds[i], &spawns[i], frame);
                out.world.set_particles(&mut encoder, *id, &states);
            }
        }
        gpu.queue.submit([encoder.finish()]);
        let alive = pollster::block_on(out.world.read_alive_particles());
        for (i, ((id, _), e)) in emitters.iter().zip(&s.emitters).enumerate() {
            out.spawn_counts[i].push(if e.driver == Driver::Snapshot {
                spawns[i][frame as usize - 1]
            } else {
                out.world.spawn_count(*id)
            });
            let n = alive.iter().find(|a| a.0 == *id).map_or(0, |a| a.1);
            out.alive[i].push(n);
        }
        if s.captures.iter().any(|c| c.frame == frame) {
            let f = gpu
                .render(&mut out.viewport, &out.world, scene, &out.instances)
                .map_err(|e| e.to_string())?;
            out.captures.push((frame, f.rgba));
        }
    }
    Ok(out)
}

/// The particle scenarios: Bevy + bevy_hanabi as the reference, render-engine's emitters
/// against it. Each capture is judged by its tier (D9), every frame by the spawn and alive
/// counts, and on a hardware adapter the frame by GPU time.
fn particle_scenarios(
    o: &Options,
    gpu: &Headless,
    gate_timing: bool,
) -> (Vec<serde_json::Value>, bool) {
    let mut report = Vec::new();
    let mut failed = false;
    let software = gpu.adapter.device_type == render_engine::wgpu::DeviceType::Cpu;
    for s in particles::all()
        .iter()
        .filter(|s| o.only.is_empty() || o.only.iter().any(|n| n == s.name))
    {
        let timed = if o.timing { o.frames } else { 0 };
        let run = match bevy_side::run_particles_in_child(s, &o.out, Default::default(), timed) {
            Ok(r) => r,
            Err(e) => {
                println!("{:<24} {:<20} bevy failed: {e}", s.name, "particles");
                failed = true;
                continue;
            }
        };
        let mut ours = match run_engine_particles(gpu, s, run.first_spawn_update, &run.spawns) {
            Ok(r) => r,
            Err(e) => {
                println!(
                    "{:<24} {:<20} render-engine failed: {e}",
                    s.name, "particles"
                );
                failed = true;
                continue;
            }
        };
        let population = population_json(s, &run.spawns);
        // Same spawner counts, and the alive counts the spawns and lifetimes imply.
        let population_ok = s.emitters.iter().enumerate().all(|(i, e)| {
            let expected: Vec<u32> = particles::population(&run.spawns[i], e.lifetime, e.capacity)
                .iter()
                .map(|p| p.alive)
                .collect();
            ours.spawn_counts[i] == run.spawns[i] && ours.alive[i] == expected
        });
        let write = |name: String, rgba: &[u8]| {
            if let Err(e) = save_png(&o.out.join(&name), s.width, s.height, rgba) {
                eprintln!("cannot write {name}: {e}");
            }
        };
        write(format!("{}.plate.engine.png", s.name), &ours.plate);

        // GPU time of simulation plus rendering, both sides stepping on from the last capture:
        // render-engine's frames each step the world (`particle_dt`), Bevy's are the frames
        // after its last capture, the render diagnostic spans plus hanabi's compute passes
        // (`HanabiTimer`). Rounds alternate as for lighting; each side keeps its fastest.
        let bevy_round = |run: &bevy_side::ParticleRun| {
            Some((
                median(&run.gpu_ms)? + median(&run.sim_ms)?,
                median(&run.sim_ms)?,
            ))
        };
        let mut bevy_rounds = vec![bevy_round(&run)];
        let mut engine_rounds = Vec::new();
        let fastest_pair = |rounds: &[Option<(f64, f64)>]| {
            rounds
                .iter()
                .flatten()
                .copied()
                .reduce(|a, b| if b.0 < a.0 { b } else { a })
        };
        let is_slow = |e: Option<(f64, f64)>, b: Option<(f64, f64)>| matches!((e, b), (Some(e), Some(b)) if e.0 > b.0 * GPU_MARGIN);
        while o.timing && engine_rounds.len() < (TIMING_ROUNDS + RETRIES) as usize {
            engine_rounds.push(
                gpu.gpu_frame_times(
                    &mut ours.viewport,
                    &mut ours.world,
                    &s.scene,
                    &ours.instances,
                    o.frames as usize,
                    Some(particles::DT),
                )
                .ok()
                .and_then(|t| Some((median(&t.total)?, median(&t.particles)?))),
            );
            let n = engine_rounds.len() as u32;
            let more = gate_timing
                && (n < TIMING_ROUNDS
                    || (n < TIMING_ROUNDS + RETRIES
                        && is_slow(fastest_pair(&engine_rounds), fastest_pair(&bevy_rounds))));
            if !more {
                break;
            }
            match bevy_side::run_particles_in_child(s, &o.out, Default::default(), timed) {
                Ok(r) => bevy_rounds.push(bevy_round(&r)),
                Err(_) => break,
            }
        }
        let engine_pair = fastest_pair(&engine_rounds);
        let bevy_pair = if o.timing {
            fastest_pair(&bevy_rounds)
        } else {
            None
        };
        let (engine_ms, bevy_ms) = (engine_pair.map(|p| p.0), bevy_pair.map(|p| p.0));
        let (engine_sim_ms, bevy_sim_ms) = (engine_pair.map(|p| p.1), bevy_pair.map(|p| p.1));
        let slow = is_slow(engine_pair, bevy_pair);
        let timing_missing = gate_timing && (engine_ms.is_none() || bevy_ms.is_none());
        let fmt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
        let ratio = match (engine_ms, bevy_ms) {
            (Some(e), Some(b)) => format!("{:.2}", e / b),
            _ => "-".into(),
        };

        let mut captures = Vec::new();
        let mut images_ok = true;
        for c in &s.captures {
            let (Some((_, bevy)), Some((_, engine))) = (
                run.captures.iter().find(|(f, _)| *f == c.frame),
                ours.captures.iter().find(|(f, _)| *f == c.frame),
            ) else {
                println!("{:<24} missing capture at frame {}", s.name, c.frame);
                images_ok = false;
                continue;
            };
            let cmp = compare_particles(
                s,
                c.tier,
                (run.plate.as_deref().unwrap_or_default(), bevy),
                (&ours.plate, engine),
            );
            images_ok &= cmp.passed;
            let stem = format!("{}.{}", s.name, c.label());
            write(format!("{stem}.engine.png"), engine);
            write(format!("{stem}.flip.png"), &cmp.flip.heatmap);
            let alive: u32 = ours.alive.iter().map(|a| a[c.frame as usize - 1]).sum();
            let result = if !cmp.passed {
                match c.tier {
                    particles::Tier::Exact => format!(
                        "IMAGE DIFFERS (FLIP mean > {FLIP_MEAN_MAX} or p99 > {FLIP_P99_MAX})"
                    ),
                    particles::Tier::Statistical => "STATISTICS DIFFER".to_string(),
                }
            } else if !population_ok {
                "POPULATION DIFFERS".to_string()
            } else {
                "ok".to_string()
            };
            println!(
                "{:<24} {:<20} {:>9.4} {:>9.4} {:>12} {:>12} {:>7}  {result}; {} tier, alive {alive}, stats {:.3}/{:.3}/{:.3}, simulation {} vs {} ms",
                format!("{}@{}", s.name, c.label()),
                "particles",
                cmp.flip.mean,
                cmp.flip.p99,
                fmt(engine_ms),
                fmt(bevy_ms),
                ratio,
                c.tier.id(),
                cmp.stats.coverage,
                cmp.stats.spatial,
                cmp.stats.colour,
                fmt(engine_sim_ms),
                fmt(bevy_sim_ms),
            );
            captures.push(serde_json::json!({
                "label": c.label(),
                "frame": c.frame,
                "time": c.time(),
                "tier": c.tier.id(),
                "bevy_coverage": particles::ImageStats::new(
                    s.width,
                    s.height,
                    bevy,
                    run.plate.as_deref().unwrap_or_default(),
                ).coverage,
                "alive": alive,
                "flip_mean": cmp.flip.mean,
                "flip_p99": cmp.flip.p99,
                "stats": {
                    "coverage": cmp.stats.coverage,
                    "spatial": cmp.stats.spatial,
                    "colour": cmp.stats.colour,
                },
                "passed": cmp.passed,
            }));
        }
        let three = o
            .three
            .then(|| three_particles(s, &ours, &run, &o.out, software));
        if let Some(t) = &three {
            failed |= t["blocking"].as_bool().unwrap_or(false);
        }
        let passed = images_ok && population_ok && !timing_missing && !(slow && gate_timing);
        failed |= !passed;
        let result = if !images_ok {
            "image or statistics gate failed".to_string()
        } else if !population_ok {
            "spawn or alive counts differ from Bevy".to_string()
        } else if timing_missing {
            "NO GPU TIMESTAMPS".to_string()
        } else if slow && gate_timing {
            format!("SLOWER THAN BEVY (> {GPU_MARGIN:.2}×)")
        } else if slow {
            "ok (slower, advisory)".to_string()
        } else {
            "ok".to_string()
        };
        report.push(serde_json::json!({
            "scenario": s.name,
            "capability": s.capability,
            "feature": "particles",
            "width": s.width,
            "height": s.height,
            "dt": particles::DT,
            "seed": s.seed,
            "stat_max": {
                "coverage": s.stat_max.coverage,
                "spatial": s.stat_max.spatial,
                "colour": s.stat_max.colour,
            },
            "decision": "d9--particle-parity-seeded-replay-then-statistics",
            "captures": captures,
            "population": population,
            "population_passed": population_ok,
            "engine_gpu_ms": engine_ms,
            "bevy_gpu_ms": bevy_ms,
            "engine_sim_ms": engine_sim_ms,
            "bevy_sim_ms": bevy_sim_ms,
            "timing_rounds": engine_rounds.len(),
            "bevy_timing_rounds": bevy_rounds.len(),
            "bevy_spans": run.spans,
            "result": result,
            "passed": passed,
            "three": three,
        }));
    }
    (report, failed)
}

/// The three.js side of a particle scenario (`packages/three-lighting/src/particles.ts`, #126): the
/// emitters render-engine ran, simulated and drawn on WebGL 2, judged against Bevy like
/// render-engine (each capture by its tier, every frame by the spawn and alive counts). Prints a
/// line per capture; `blocking` when it fails and is not a known gap (`three_side::GAPS`).
fn three_particles(
    s: &particles::ParticleScenario,
    ours: &EngineParticles,
    run: &bevy_side::ParticleRun,
    out: &std::path::Path,
    software: bool,
) -> serde_json::Value {
    use serde_json::json;
    let print = |label: &str, flip: Option<(f32, f32)>, result: &str| {
        let f = |v: Option<f32>| v.map_or("-".to_string(), |v| format!("{v:.4}"));
        println!(
            "{:<24} {:<20} {:>9} {:>9}  three.js: {result}",
            label,
            "",
            f(flip.map(|f| f.0)),
            f(flip.map(|f| f.1))
        );
    };
    let gap = three_side::gap_issue(s.name);
    let fail = |result: String| {
        print("", None, &result);
        json!({
            "status": if gap.is_some() { "gap" } else { "failed" },
            "issue": gap,
            "result": result,
            "passed": false,
            "blocking": gap.is_none(),
        })
    };
    if let Err(e) = three_side::export_particles(
        s,
        &ours.descs,
        &ours.textures,
        run.first_spawn_update,
        &run.spawns,
        out,
    ) {
        return fail(format!("export failed: {e}"));
    }
    if let Err(e) = three_side::render(&[s.name], out, software, 0) {
        let err =
            std::fs::read_to_string(out.join(format!("{}.three.err", s.name))).unwrap_or_default();
        return fail(format!(
            "NOT RENDERED ({e}) {}",
            err.lines().next().unwrap_or_default()
        ));
    }
    let read = |stem: &str| {
        image::open(out.join(format!("{stem}.three.png")))
            .ok()
            .map(|i| i.to_rgba8().into_raw())
    };
    let Some(plate) = read(&format!("{}.plate", s.name)) else {
        return fail("no plate".into());
    };
    let meta: serde_json::Value =
        std::fs::read_to_string(out.join(format!("{}.three.meta.json", s.name)))
            .ok()
            .and_then(|m| serde_json::from_str(&m).ok())
            .unwrap_or_default();
    let counts =
        |key: &str| -> Option<Vec<Vec<u32>>> { serde_json::from_value(meta[key].clone()).ok() };
    let population_ok = match (counts("spawnCounts"), counts("alive")) {
        (Some(spawned), Some(alive)) => s.emitters.iter().enumerate().all(|(i, e)| {
            let expected: Vec<u32> = particles::population(&run.spawns[i], e.lifetime, e.capacity)
                .iter()
                .map(|p| p.alive)
                .collect();
            spawned.get(i) == Some(&run.spawns[i]) && alive.get(i) == Some(&expected)
        }),
        _ => false,
    };
    let mut captures = Vec::new();
    let mut images_ok = true;
    for c in &s.captures {
        let stem = format!("{}.{}", s.name, c.label());
        let (Some((_, bevy)), Some(three)) = (
            run.captures.iter().find(|(f, _)| *f == c.frame),
            read(&stem),
        ) else {
            images_ok = false;
            print(&format!("{}@{}", s.name, c.label()), None, "NOT RENDERED");
            continue;
        };
        let cmp = compare_particles(
            s,
            c.tier,
            (run.plate.as_deref().unwrap_or_default(), bevy),
            (&plate, &three),
        );
        images_ok &= cmp.passed;
        if let Err(e) = save_png(
            &out.join(format!("{stem}.three.flip.png")),
            s.width,
            s.height,
            &cmp.flip.heatmap,
        ) {
            eprintln!("cannot write {stem}.three.flip.png: {e}");
        }
        let result = if cmp.passed {
            "ok".to_string()
        } else {
            match c.tier {
                particles::Tier::Exact => "IMAGE DIFFERS".to_string(),
                particles::Tier::Statistical => "STATISTICS DIFFER".to_string(),
            }
        };
        print(
            &format!("{}@{}", s.name, c.label()),
            Some((cmp.flip.mean, cmp.flip.p99)),
            &format!(
                "{result}; {} tier, stats {:.3}/{:.3}/{:.3}",
                c.tier.id(),
                cmp.stats.coverage,
                cmp.stats.spatial,
                cmp.stats.colour
            ),
        );
        captures.push(json!({
            "label": c.label(),
            "tier": c.tier.id(),
            "flip_mean": cmp.flip.mean,
            "flip_p99": cmp.flip.p99,
            "stats": {
                "coverage": cmp.stats.coverage,
                "spatial": cmp.stats.spatial,
                "colour": cmp.stats.colour,
            },
            "passed": cmp.passed,
        }));
    }
    if !population_ok {
        print("", None, "POPULATION DIFFERS (spawn or alive counts)");
    }
    let ok = images_ok && population_ok;
    json!({
        "status": if ok { "passed" } else if gap.is_some() { "gap" } else { "failed" },
        "captures": captures,
        "population_passed": population_ok,
        "renderer": meta["renderer"],
        "issue": gap,
        "result": if ok { "ok".to_string() } else if !images_ok { "image or statistics gate failed".to_string() } else { "spawn or alive counts differ from Bevy".to_string() },
        "passed": ok,
        "blocking": !ok && gap.is_none(),
    })
}

/// Other seeds `--calibrate` compares each particle scenario against.
const CALIBRATION_SEEDS: u32 = 8;

/// `--calibrate`: each particle scenario on Bevy against itself, to show what the gates accept
/// (a rerun, other seeds) and reject (gravity ×1.25).
fn calibrate(o: &Options) -> ExitCode {
    println!(
        "{:<32} {:<14} {:<12} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7}  result",
        "capture",
        "variant",
        "tier",
        "FLIP mean",
        "FLIP p99",
        "coverage",
        "spatial",
        "colour",
        "alive"
    );
    for s in particles::all()
        .iter()
        .filter(|s| o.only.is_empty() || o.only.iter().any(|n| n == s.name))
    {
        let dir = |tag: &str| o.out.join("calibrate").join(tag);
        let base = match bevy_side::run_particles_in_child(s, &dir("base"), Default::default(), 0) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{}: {e}", s.name);
                return ExitCode::FAILURE;
            }
        };
        let mut variants = vec![("rerun".to_string(), bevy_side::ParticleVariant::default())];
        variants.extend((1..=CALIBRATION_SEEDS).map(|k| {
            (
                format!("seed+{k}"),
                bevy_side::ParticleVariant {
                    seed: Some(s.seed.wrapping_add(k)),
                    gravity_scale: 1.0,
                },
            )
        }));
        variants.push((
            "gravity×1.25".to_string(),
            bevy_side::ParticleVariant {
                seed: None,
                gravity_scale: 1.25,
            },
        ));
        for (tag, variant) in variants {
            let tag = tag.as_str();
            let run = match bevy_side::run_particles_in_child(s, &dir(tag), variant, 0) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{} {tag}: {e}", s.name);
                    return ExitCode::FAILURE;
                }
            };
            let same_population =
                population_json(s, &base.spawns) == population_json(s, &run.spawns);
            let (bp, rp) = (base.plate.as_deref(), run.plate.as_deref());
            for (c, ((_, b), (_, r))) in s
                .captures
                .iter()
                .zip(base.captures.iter().zip(&run.captures))
            {
                let cmp = compare_particles(
                    s,
                    c.tier,
                    (bp.unwrap_or_default(), b),
                    (rp.unwrap_or_default(), r),
                );
                println!(
                    "{:<32} {:<14} {:<12} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>7}  {}",
                    format!("{}@{}", s.name, c.label()),
                    tag,
                    c.tier.id(),
                    cmp.flip.mean,
                    cmp.flip.p99,
                    cmp.stats.coverage,
                    cmp.stats.spatial,
                    cmp.stats.colour,
                    if same_population { "same" } else { "DIFF" },
                    if cmp.passed && same_population {
                        "accepted"
                    } else {
                        "rejected"
                    },
                );
            }
        }
    }
    ExitCode::SUCCESS
}

/// The three.js side of a lighting scenario against Bevy (D8): the same FLIP gate as
/// render-engine. `blocking` is set when it fails and is not a known gap
/// (`three_side::GAPS`); unported scenarios are reported with their follow-up issue.
fn three_result(
    s: &scenarios::Scenario,
    out: &std::path::Path,
    bevy: &image::RgbaImage,
) -> serde_json::Value {
    use serde_json::json;
    if let Some(reason) = three_side::unsupported(s) {
        return json!({
            "status": "unported",
            "reason": reason,
            "issue": three_side::unported_issue(reason),
            "result": format!("not ported ({reason})"),
            "passed": false,
            "blocking": false,
        });
    }
    let gap = three_side::gap_issue(s.name);
    let fail = |result: String| {
        json!({
            "status": if gap.is_some() { "gap" } else { "failed" },
            "issue": gap,
            "result": result,
            "passed": false,
            "blocking": gap.is_none(),
        })
    };
    let three = match image::open(out.join(format!("{}.three.png", s.name))) {
        Ok(i) => i.to_rgba8(),
        Err(_) => {
            let err = std::fs::read_to_string(out.join(format!("{}.three.err", s.name)))
                .unwrap_or_default();
            return fail(format!(
                "NOT RENDERED {}",
                err.lines().next().unwrap_or("(no output)")
            ));
        }
    };
    if three.dimensions() != bevy.dimensions() {
        return fail("size mismatch".into());
    }
    let (w, h) = three.dimensions();
    let f = flip(w, h, bevy.as_raw(), three.as_raw());
    if let Err(e) = save_png(
        &out.join(format!("{}.three.flip.png", s.name)),
        w,
        h,
        &f.heatmap,
    ) {
        eprintln!("cannot write {}.three.flip.png: {e}", s.name);
    }
    let meta: serde_json::Value =
        std::fs::read_to_string(out.join(format!("{}.three.meta.json", s.name)))
            .ok()
            .and_then(|m| serde_json::from_str(&m).ok())
            .unwrap_or_default();
    let ok = f.mean <= FLIP_MEAN_MAX && f.p99 <= FLIP_P99_MAX;
    json!({
        "status": if ok { "passed" } else if gap.is_some() { "gap" } else { "failed" },
        "flip_mean": f.mean,
        "flip_p99": f.p99,
        "gpu_ms": meta["gpuMs"],
        "renderer": meta["renderer"],
        "issue": gap,
        "result": if ok {
            "ok".to_string()
        } else {
            let differs = format!("IMAGE DIFFERS (FLIP mean > {FLIP_MEAN_MAX} or p99 > {FLIP_P99_MAX})");
            match gap {
                Some(n) => format!("known gap #{n}: {differs}"),
                None => differs,
            }
        },
        "passed": ok,
        "blocking": !ok && gap.is_none(),
    })
}

struct Flip {
    mean: f32,
    /// 99th-percentile per-pixel error: catches local defects (a missing shadow) that the
    /// whole-image mean dilutes.
    p99: f32,
    heatmap: Vec<u8>,
}

fn flip(w: u32, h: u32, reference: &[u8], test: &[u8]) -> Flip {
    let rgb = |rgba: &[u8]| -> Vec<u8> {
        rgba.as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect()
    };
    let reference = nv_flip::FlipImageRgb8::with_data(w, h, &rgb(reference));
    let test = nv_flip::FlipImageRgb8::with_data(w, h, &rgb(test));
    let error = nv_flip::flip(&reference, &test, nv_flip::DEFAULT_PIXELS_PER_DEGREE);
    let mut pool = nv_flip::FlipPool::from_image(&error);
    let heatmap = error
        .apply_color_lut(&nv_flip::magma_lut())
        .to_vec()
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    Flip {
        mean: pool.mean(),
        p99: pool.get_percentile(0.99, false),
        heatmap,
    }
}

fn main() -> ExitCode {
    let mut o = match options() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some((name, mode, view, round)) = &o.occlusion_child {
        return match occlusion_bench::child(name, mode, view, *round, &o) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("occlusion child: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if o.occlusion_bench {
        return occlusion_bench::run(&o);
    }
    if o.gpu_driven_bench {
        return gpu_driven_bench::run(&o);
    }
    if o.forward_plus_bench {
        return forward_plus_bench::run(&o);
    }
    if o.quality_bench {
        return quality_bench::run(&o);
    }
    if let Some(paths) = &o.flip_images {
        return match flip_images(paths) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("flip images: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if let Some(name) = &o.bevy_side {
        return match bevy_child(name, &o) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("bevy side: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let scenarios = scenarios::all();
    let particle_names: Vec<&str> = particles::all().iter().map(|s| s.name).collect();
    if let Some((k, n)) = o.shard {
        if !o.only.is_empty() {
            eprintln!("--shard and --only exclude each other");
            return ExitCode::FAILURE;
        }
        // Contiguous slices, so the shards' reports joined in shard order keep the list order.
        let names: Vec<&str> = scenarios
            .iter()
            .map(|s| s.name)
            .chain(particle_names.iter().copied())
            .collect();
        let size = names.len().div_ceil(n);
        o.only = names
            .iter()
            .skip((k - 1) * size)
            .take(size)
            .map(|s| s.to_string())
            .collect();
        if o.only.is_empty() {
            println!("shard {k}/{n}: no scenarios");
            return ExitCode::SUCCESS;
        }
    }
    let listed = |name: &str| o.only.is_empty() || o.only.iter().any(|n| n == name);
    if o.list {
        for s in scenarios.iter().filter(|s| listed(s.name)) {
            println!("{:<24} {}", s.name, s.capability);
        }
        for s in particles::all().into_iter().filter(|s| listed(s.name)) {
            println!("{:<24} {}", s.name, s.capability);
        }
        return ExitCode::SUCCESS;
    }
    if let Some(unknown) = o.only.iter().find(|n| {
        !scenarios.iter().any(|s| s.name == n.as_str()) && !particle_names.contains(&n.as_str())
    }) {
        eprintln!("unknown scenario {unknown} (see --list)");
        return ExitCode::FAILURE;
    }
    if let Err(e) = std::fs::create_dir_all(&o.out) {
        eprintln!("cannot create {}: {e}", o.out.display());
        return ExitCode::FAILURE;
    }
    if o.calibrate {
        return calibrate(&o);
    }

    let gpu = match Headless::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("render-engine: {e}");
            return ExitCode::FAILURE;
        }
    };
    let software = gpu.adapter.device_type == render_engine::wgpu::DeviceType::Cpu;
    let gate_timing = o.timing && !software;
    // Advisory software timings need only a few frames (CPU rasterisation is slow).
    let o = Options {
        frames: if software {
            o.frames.min(SOFTWARE_TIMED_FRAMES)
        } else {
            o.frames
        },
        ..o
    };
    println!(
        "adapter: {} ({:?}, {:?}); GPU-time gate: {}",
        gpu.adapter.name,
        gpu.adapter.device_type,
        gpu.adapter.backend,
        if gate_timing {
            format!("enforced (≤ {GPU_MARGIN:.2}× Bevy)")
        } else {
            "advisory".into()
        }
    );
    println!(
        "{:<24} {:<20} {:>9} {:>9} {:>12} {:>12} {:>7}  result",
        "scenario", "capability", "FLIP mean", "FLIP p99", "engine ms", "bevy ms", "ratio"
    );

    let selected = || {
        scenarios
            .iter()
            .filter(|s| o.only.is_empty() || o.only.iter().any(|n| n == s.name))
    };
    // The three.js side renders every exportable scenario in one headless Chromium run.
    let mut failed = false;
    if o.three {
        let exported: Vec<&str> = selected()
            .filter(|s| three_side::unsupported(s).is_none())
            .filter(|s| match three_side::export(s, &o.out) {
                Ok(()) => true,
                Err(e) => {
                    println!("{:<24} three export failed: {e}", s.name);
                    false
                }
            })
            .map(|s| s.name)
            .collect();
        if !exported.is_empty()
            && let Err(e) = three_side::render(
                &exported,
                &o.out,
                software,
                if o.timing { o.frames } else { 0 },
            )
        {
            println!("three side: {e}");
        }
    }

    let mut report = Vec::new();
    for s in selected() {
        let frames = if o.timing { o.frames } else { 1 };
        let (bevy_png, bevy_ms, spans) = match bevy_side::run_in_child(s.name, &o.out, frames) {
            Ok(r) => r,
            Err(e) => {
                println!("{:<24} {:<20} bevy failed: {e}", s.name, s.capability);
                failed = true;
                continue;
            }
        };
        let bevy = match image::open(&bevy_png) {
            Ok(i) => i.to_rgba8(),
            Err(e) => {
                println!(
                    "{:<24} {:<20} cannot read {}: {e}",
                    s.name,
                    s.capability,
                    bevy_png.display()
                );
                failed = true;
                continue;
            }
        };
        let (mut world, instances, textures) =
            content::upload(gpu.renderer(), &s.assets, &s.objects);
        let mut viewport = Viewport::new(gpu.renderer(), s.width, s.height);
        viewport.set_bloom(gpu.renderer(), scenarios::bloom_settings(s.name));
        if let Some((grading, dither)) = scenarios::color_grading_settings(s.name) {
            viewport.set_color_grading(grading);
            viewport.set_deband_dither(dither);
        }
        if let Err(e) =
            viewport.set_ambient_occlusion(gpu.renderer(), scenarios::ssao_settings(s.name))
        {
            println!(
                "{:<24} {:<20} render-engine failed: {e}",
                s.name, s.capability
            );
            failed = true;
            continue;
        }
        let mut scene = content::engine_scene(&s.scene, &s.assets, &textures).into_owned();
        // Temporal anti-aliasing (#356): Bevy's, without MSAA, over the scenario's camera path;
        // the path's last frame is the one compared (and timed).
        let taa = scenarios::taa_settings(s.name);
        let rendered = if taa.is_some() {
            viewport.set_msaa(gpu.renderer(), render_engine::renderer::Msaa::Off);
            viewport.set_temporal_anti_aliasing(gpu.renderer(), taa);
            let mut last = None;
            for frame in 0..=scenarios::TAA_CAPTURE_FRAME {
                if frame == scenarios::TAA_RESET_FRAME {
                    viewport.reset_temporal_history();
                }
                scene.camera = scenarios::taa_path(s, frame);
                last = Some(gpu.render(&mut viewport, &world, &scene, &instances));
            }
            last.expect("a path of frames")
        } else {
            gpu.render(&mut viewport, &world, &scene, &instances)
        };
        let ours = match rendered {
            Ok(f) => f,
            Err(e) => {
                println!(
                    "{:<24} {:<20} render-engine failed: {e}",
                    s.name, s.capability
                );
                failed = true;
                continue;
            }
        };
        if (bevy.width(), bevy.height()) != (ours.width, ours.height) {
            println!("{:<24} {:<20} size mismatch", s.name, s.capability);
            failed = true;
            continue;
        }
        let f = flip(ours.width, ours.height, bevy.as_raw(), &ours.rgba);
        let write = [
            (format!("{}.engine.png", s.name), &ours.rgba),
            (format!("{}.flip.png", s.name), &f.heatmap),
        ];
        for (file, rgba) in write {
            if let Err(e) = save_png(&o.out.join(&file), ours.width, ours.height, rgba) {
                eprintln!("cannot write {file}: {e}");
            }
        }

        // GPU time, in rounds: Bevy (the child above), then ours, then again. Each side's time
        // is its fastest round's median: other work on a shared GPU and a GPU that dropped to
        // a lower power state only ever slow a round down. A scenario still over the margin
        // gets up to `RETRIES` more rounds before it fails.
        let mut bevy_rounds = vec![median(&bevy_ms)];
        let mut engine_rounds = Vec::new();
        let is_slow = |e: Option<f64>, b: Option<f64>| matches!((e, b), (Some(e), Some(b)) if e > b * GPU_MARGIN);
        while o.timing && engine_rounds.len() < (TIMING_ROUNDS + RETRIES) as usize {
            engine_rounds.push(
                gpu.gpu_frame_times(
                    &mut viewport,
                    &mut world,
                    &scene,
                    &instances,
                    o.frames as usize,
                    None,
                )
                .ok()
                .and_then(|t| median(&t.total)),
            );
            let n = engine_rounds.len() as u32;
            let more = gate_timing
                && (n < TIMING_ROUNDS
                    || (n < TIMING_ROUNDS + RETRIES
                        && is_slow(fastest(&engine_rounds), fastest(&bevy_rounds))));
            if !more {
                break;
            }
            match bevy_side::run_in_child(s.name, &o.out, frames) {
                Ok((_, ms, _)) => bevy_rounds.push(median(&ms)),
                Err(_) => break,
            }
        }
        let rounds = engine_rounds.len();
        let engine_ms = fastest(&engine_rounds);
        let bevy_ms = if o.timing {
            fastest(&bevy_rounds)
        } else {
            None
        };
        let (mean_max, p99_max) = scenarios::flip_limits(s.name);
        let image_ok = f.mean <= mean_max && f.p99 <= p99_max;
        let slow = is_slow(engine_ms, bevy_ms);
        let timing_missing = gate_timing && (engine_ms.is_none() || bevy_ms.is_none());
        let result = if !image_ok {
            format!("IMAGE DIFFERS (FLIP mean > {mean_max} or p99 > {p99_max})")
        } else if timing_missing {
            "NO GPU TIMESTAMPS".into()
        } else if slow && gate_timing {
            format!("SLOWER THAN BEVY (> {GPU_MARGIN:.2}×)")
        } else if slow {
            "ok (slower, advisory)".into()
        } else {
            "ok".into()
        };
        failed |= !image_ok || timing_missing || (slow && gate_timing);
        let three = o.three.then(|| three_result(s, &o.out, &bevy));
        let fmt = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
        let ratio = match (engine_ms, bevy_ms) {
            (Some(e), Some(b)) => format!("{:.2}", e / b),
            _ => "-".into(),
        };
        println!(
            "{:<24} {:<20} {:>9.4} {:>9.4} {:>12} {:>12} {:>7}  {result}",
            s.name,
            s.capability,
            f.mean,
            f.p99,
            fmt(engine_ms),
            fmt(bevy_ms),
            ratio
        );
        report.push(serde_json::json!({
            "scenario": s.name,
            "capability": s.capability,
            "feature": s.feature.id(),
            "width": ours.width,
            "height": ours.height,
            "flip_mean": f.mean,
            "flip_p99": f.p99,
            "flip_limits": [mean_max, p99_max],
            "engine_gpu_ms": engine_ms,
            "bevy_gpu_ms": bevy_ms,
            "timing_rounds": rounds,
            "bevy_spans": spans,
            "result": result,
            "passed": image_ok && !timing_missing && !(slow && gate_timing),
            "three": three.clone(),
        }));
        if let Some(t) = &three {
            failed |= t["blocking"].as_bool().unwrap_or(false);
            println!(
                "{:<24} {:<20} {:>9} {:>9}  three.js: {}",
                "",
                "",
                t["flip_mean"]
                    .as_f64()
                    .map_or("-".into(), |v| format!("{v:.4}")),
                t["flip_p99"]
                    .as_f64()
                    .map_or("-".into(), |v| format!("{v:.4}")),
                t["result"].as_str().unwrap_or("")
            );
        }
    }
    let (particle_report, particles_failed) = particle_scenarios(&o, &gpu, gate_timing);
    failed |= particles_failed;
    let report = serde_json::json!({
        "adapter": gpu.adapter.name,
        "software": software,
        "flip_mean_max": FLIP_MEAN_MAX,
        "flip_p99_max": FLIP_P99_MAX,
        "gpu_margin": GPU_MARGIN,
        "gpu_gate": gate_timing,
        "frames": if o.timing { o.frames } else { 1 },
        "features": scenarios::Feature::ALL.map(|f| serde_json::json!({
            "id": f.id(),
            "label": f.label(),
            "prs": f.prs(),
            "decision": f.decision(),
        })),
        "scenarios": report,
        "particles": particle_report,
    });
    if let Err(e) = std::fs::write(o.out.join("report.json"), format!("{report:#}")) {
        eprintln!("cannot write report.json: {e}");
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::flip;

    #[test]
    fn flip_separates_identical_from_different_images() {
        let (w, h) = (64, 64);
        let grey = vec![128u8; w * h * 4];
        let mut half = grey.clone();
        for px in half.as_chunks_mut::<4>().0.iter_mut().take(w * h / 2) {
            px[..3].copy_from_slice(&[255, 0, 0]);
        }
        assert_eq!(flip(w as u32, h as u32, &grey, &grey).mean, 0.0);
        assert!(flip(w as u32, h as u32, &grey, &half).mean > super::FLIP_MEAN_MAX);
    }
}
