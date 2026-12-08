//! One-time hardware calibration as a consumer runs it (#211, `docs/calibration.md`): measure
//! culling (`Culling::Cpu` against `Culling::GpuIndirect`) on the Greyhaven-scale scene
//! (`scale_scene/scene.rs`) at several sizes, and cut selection (`CutSelection::Cpu` against
//! `CutSelection::Gpu`) on the virtual geometry terrain (`virtual_geometry/heightfield.rs`) at
//! several densities, in interleaved rounds within a time budget; store the profile; and on the
//! next launch reuse it while it still matches the adapter, driver and engine.
//!
//! The example is the consumer here: it owns the file, the budget (the run is cancelled when it
//! runs out, and then keeps the defaults) and the opt-in. Prints one JSON line: the adapter,
//! whether the profile was measured or reused (or why it was stale), the run's duration, the
//! profile's size, every trial's CPU/GPU/frame p50 and p95 and memory, the policies, the
//! selected paths for the 22 000-instance scene and the 2.1 M-triangle terrain against fixed
//! CPU and GPU baselines, and each GPU path's image against its CPU reference.
//!
//! ```sh
//! cargo run --release --example calibrate                        # measure, or reuse target/calibration/profile.txt
//! cargo run --release --example calibrate -- --recalibrate       # measure again
//! cargo run --release --example calibrate -- --quick             # small sweep (software adapters, smoke runs)
//! ```
//!
//! The budget is checked between steps, so a run can overrun it by one step. A cancelled run
//! stores its profile, which reports itself stale (`Stale::Incomplete`): the next launch
//! measures again.
//!
//! ```sh
//! cargo run --release --example calibrate -- --budget-s 60 --allow-gpu-culling --allow-gpu-cut
//! cargo run --release --example calibrate -- --culling gpu --cut cpu   # explicit overrides
//! cargo run --release --example calibrate -- --profile path/to/profile.txt
//! ```

#[path = "virtual_geometry/heightfield.rs"]
mod heightfield;
#[path = "scale_scene/scene.rs"]
mod scene;

use glam::{Mat4, Vec3};
use render_engine::{
    calibration::*,
    headless::Headless,
    material::StandardMaterial,
    renderer::{Culling, Viewport},
    scene::Scene,
    virtual_geometry::{CutSelection, VirtualGeometry},
    world::{Instance, ShadowCasting, World},
};
use std::time::Instant;

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
/// The cut every terrain workload draws at (as `virtual_geometry`'s 1 px runs).
const CUT: VirtualGeometry = VirtualGeometry::Cut { pixels: 1.0 };

/// One measured scene: its world, scene and listed instances.
struct Bench {
    workload: Workload,
    world: World,
    scene: Scene,
    instances: Vec<Instance>,
}

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The Greyhaven-scale scene with `scenery` instances.
fn culling_bench(gpu: &Headless, scenery: u32) -> Bench {
    let mut world = World::new(gpu.renderer());
    let built = scene::build_with(&mut world, scenery);
    let instances = built.units(0);
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    gpu.renderer()
        .prepare(&mut viewport, &world, &built.scene, &instances);
    let work = viewport.work();
    Bench {
        workload: Workload {
            choice: Choice::Culling,
            size: work.instances,
            views: work.views,
        },
        world,
        scene: built.scene,
        instances,
    }
}

/// The terrain at `levels` (1024 × 1024 quads at 7), seen across from its edge.
fn cut_bench(gpu: &Headless, levels: u32) -> Bench {
    let mut world = World::new(gpu.renderer());
    let material = world.add_material(&StandardMaterial {
        base_color: glam::Vec4::new(0.42, 0.38, 0.33, 1.0),
        perceptual_roughness: 0.85,
        ..StandardMaterial::default()
    });
    let data = heightfield::build(8, levels, 0.5);
    let clusters = data.clusters.len() as u32;
    let terrain = world.add_cluster_mesh(&data).expect("a valid hierarchy");
    let half = (8u32 << levels) as f32 * 0.25;
    let instances = vec![Instance {
        mesh: terrain,
        material,
        world_from_local: Mat4::from_scale(Vec3::new(1.0, 5.0, 1.0)),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let mut built = scene::build_with(&mut World::new(gpu.renderer()), 0).scene;
    built.camera.eye = Vec3::new(half * 0.1, 70.0, half * 0.95);
    built.camera.target = Vec3::new(0.0, 20.0, -half);
    built.point_lights.clear();
    let mut viewport = Viewport::new(gpu.renderer(), WIDTH, HEIGHT);
    viewport.set_virtual_geometry(CUT);
    gpu.renderer()
        .prepare(&mut viewport, &world, &built, &instances);
    Bench {
        workload: Workload {
            choice: Choice::Cut,
            size: clusters,
            views: viewport.work().views,
        },
        world,
        scene: built,
        instances,
    }
}

/// A viewport on `path` for `bench`, or `None` where the device lacks it.
fn viewport(gpu: &Headless, bench: &Bench, path: Path) -> Option<Viewport> {
    let renderer = gpu.renderer();
    let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
    let on_gpu = path == Path::Gpu;
    match bench.workload.choice {
        Choice::Culling => viewport
            .set_culling(
                renderer,
                if on_gpu {
                    Culling::GpuIndirect
                } else {
                    Culling::Cpu
                },
            )
            .ok()?,
        Choice::Cut => {
            viewport.set_virtual_geometry(CUT);
            viewport
                .set_cut_selection(
                    renderer,
                    if on_gpu {
                        CutSelection::Gpu
                    } else {
                        CutSelection::Cpu
                    },
                )
                .ok()?;
        }
    }
    Some(viewport)
}

/// The GPU memory only `path` holds.
fn path_memory(viewport: &Viewport, choice: Choice) -> u64 {
    let m = viewport.memory();
    match choice {
        Choice::Culling => m.gpu_culling_bytes,
        Choice::Cut => m.gpu_cut_bytes,
    }
}

/// The GPU path's frame against the CPU reference's: pixels that differ at all, and the
/// largest channel difference.
fn parity(gpu: &Headless, bench: &Bench) -> Option<(usize, u8)> {
    let frame = |path| {
        let mut v = viewport(gpu, bench, path)?;
        gpu.render(&mut v, &bench.world, &bench.scene, &bench.instances)
            .ok()
    };
    let (cpu, on_gpu) = (frame(Path::Cpu)?, frame(Path::Gpu)?);
    let (mut differing, mut largest) = (0, 0u8);
    for (a, b) in cpu
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(on_gpu.rgba.as_chunks::<4>().0)
    {
        let d = a
            .iter()
            .zip(b)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap_or(0);
        if d > 0 {
            differing += 1;
            largest = largest.max(d);
        }
    }
    Some((differing, largest))
}

fn main() {
    let quick = flag("--quick");
    let budget = std::time::Duration::from_secs_f64(
        arg("--budget-s").map_or(if quick { 60.0 } else { 300.0 }, |s| {
            s.parse().expect("--budget-s needs seconds")
        }),
    );
    let path = std::path::PathBuf::from(
        arg("--profile").unwrap_or_else(|| "target/calibration/profile.txt".into()),
    );
    let path_arg = |name: &str| {
        arg(name).map(|v| match v.as_str() {
            "cpu" => Path::Cpu,
            "gpu" => Path::Gpu,
            _ => panic!("{name} cpu or gpu"),
        })
    };
    let overrides = Overrides {
        culling: path_arg("--culling").map(|p| match p {
            Path::Cpu => Culling::Cpu,
            Path::Gpu => Culling::GpuIndirect,
        }),
        cut: path_arg("--cut").map(|p| match p {
            Path::Cpu => CutSelection::Cpu,
            Path::Gpu => CutSelection::Gpu,
        }),
    };
    let allow = Allow {
        gpu_culling: flag("--allow-gpu-culling"),
        gpu_cut: flag("--allow-gpu-cut"),
    };

    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let identity = Identity::of(&gpu.adapter);
    let support = Support::of(&renderer.capabilities());
    eprintln!("adapter: {} ({:?})", identity.name, identity.backend);

    // The consumer's storage: a profile that no longer applies is measured again.
    let stored = std::fs::read_to_string(&path).ok().map(|text| {
        Profile::from_text(&text)
            .map_err(|e| e.to_string())
            .and_then(|p| {
                p.check(&identity, support)
                    .map(|()| p)
                    .map_err(|e| e.to_string())
            })
    });
    let (sizes, levels, frames, rounds) = if quick {
        (vec![250, 1_000, 4_000], vec![3, 4], 30, 2)
    } else {
        (vec![2_000, 8_000, 22_000, 44_000], vec![5, 6, 7], 60, 3)
    };
    let built = Instant::now();
    let benches: Vec<Bench> = sizes
        .iter()
        .map(|&n| culling_bench(&gpu, n))
        .chain(levels.iter().map(|&l| cut_bench(&gpu, l)))
        .collect();
    eprintln!(
        "built {} workloads in {:.1} s",
        benches.len(),
        built.elapsed().as_secs_f64()
    );

    let (profile, status) = match stored {
        Some(Ok(profile)) if !flag("--recalibrate") => (profile, "reused".to_owned()),
        stored => {
            let why = match stored {
                None => "measured: no profile".to_owned(),
                Some(Err(e)) => format!("measured: {e}"),
                Some(Ok(_)) => "measured: --recalibrate".to_owned(),
            };
            let plan = Plan {
                workloads: benches.iter().map(|b| b.workload).collect(),
                rounds,
                frames,
            };
            let mut calibrator = Calibrator::new(plan, support);
            let start = Instant::now();
            while let Some(step) = calibrator.next_step() {
                if start.elapsed() > budget {
                    eprintln!("budget spent: cancelled at {:?}", calibrator.progress());
                    calibrator.cancel();
                    break;
                }
                let bench = benches
                    .iter()
                    .find(|b| b.workload == step.workload)
                    .expect("a bench per workload");
                let mut v = viewport(&gpu, bench, step.path).expect("supported path");
                let measured = gpu
                    .calibration_frames(
                        &mut v,
                        &bench.world,
                        &bench.scene,
                        &bench.instances,
                        frames as usize,
                    )
                    .expect("frames");
                calibrator.record(step, &measured, path_memory(&v, step.workload.choice));
                let (done, all) = calibrator.progress();
                eprintln!(
                    "{done}/{all}: {} {} {} on {}",
                    step.workload.choice.name(),
                    step.workload.size,
                    step.workload.views,
                    step.path.name()
                );
            }
            let profile = calibrator.finish(
                identity.clone(),
                &Rules::default(),
                start.elapsed().as_millis() as u64,
            );
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir).expect("profile directory");
            }
            std::fs::write(&path, profile.to_text()).expect("profile written");
            (profile, why)
        }
    };

    // Each run selects once per scene, from its loaded size.
    let largest = |choice: Choice| {
        benches
            .iter()
            .filter(|b| b.workload.choice == choice)
            .max_by_key(|b| b.workload.work())
            .expect("a workload")
    };
    let scale = benches
        .iter()
        .find(|b| b.workload.choice == Choice::Culling && b.workload.size >= 22_000)
        .unwrap_or_else(|| largest(Choice::Culling));
    let terrain = largest(Choice::Cut);
    let selection = select(
        Some(&profile),
        &identity,
        support,
        allow,
        overrides,
        Work {
            culling: scale.workload.work(),
            cut: terrain.workload.work(),
        },
    );
    let mut applied = Viewport::new(renderer, WIDTH, HEIGHT);
    selection
        .apply(&mut applied, renderer)
        .expect("selected paths are supported");

    // The selected policy against fixed CPU and GPU baselines, per workload: frame p50.
    let p50 = |w: Workload, path: Path| {
        profile
            .trials
            .iter()
            .find(|t| t.workload == w && t.path == path && t.rejected.is_none())
            .map(|t| format!("{:.3}", t.frame.p50))
            .unwrap_or_else(|| "null".into())
    };
    let baselines: Vec<String> = benches
        .iter()
        .map(|b| {
            let w = b.workload;
            let chosen = profile.policy(w.choice).path(w.work());
            format!(
                "{{\"choice\":\"{}\",\"size\":{},\"views\":{},\"cpuMs\":{},\"gpuMs\":{},\"selected\":\"{}\"}}",
                w.choice.name(),
                w.size,
                w.views,
                p50(w, Path::Cpu),
                p50(w, Path::Gpu),
                chosen.name()
            )
        })
        .collect();
    let trials: Vec<String> = profile
        .trials
        .iter()
        .map(|t| {
            format!(
                "{{\"choice\":\"{}\",\"size\":{},\"views\":{},\"path\":\"{}\",\"frames\":{},\"cpuP50\":{:.3},\"cpuP95\":{:.3},\"gpuP50\":{:.3},\"gpuP95\":{:.3},\"frameP50\":{:.3},\"frameP95\":{:.3},\"memoryBytes\":{},\"rejected\":{}}}",
                t.workload.choice.name(),
                t.workload.size,
                t.workload.views,
                t.path.name(),
                t.frames,
                t.cpu.p50,
                t.cpu.p95,
                t.gpu.p50,
                t.gpu.p95,
                t.frame.p50,
                t.frame.p95,
                t.memory_bytes,
                t.rejected.map_or("null".into(), |r| json_str(&format!("{r:?}")))
            )
        })
        .collect();
    let parities: Vec<String> = [scale, terrain]
        .into_iter()
        .map(|b| match parity(&gpu, b) {
            Some((differing, largest)) => format!(
                "{{\"choice\":\"{}\",\"differingPixels\":{differing},\"largestDifference\":{largest}}}",
                b.workload.choice.name()
            ),
            None => format!(
                "{{\"choice\":\"{}\",\"unsupported\":true}}",
                b.workload.choice.name()
            ),
        })
        .collect();
    let policy = |p: Policy| match p {
        Policy::Cpu(reason) => format!("{{\"cpu\":\"{}\"}}", reason.name()),
        Policy::GpuFrom { work } => format!("{{\"gpuFrom\":{work}}}"),
    };
    println!(
        "{{\"adapter\":{},\"backend\":{},\"driver\":{},\"status\":{},\"support\":{{\"gpuCulling\":{},\"gpuCut\":{},\"timestamps\":{}}},\"durationMs\":{},\"profileBytes\":{},\"culling\":{},\"cut\":{},\"selected\":{{\"culling\":\"{:?}\",\"cullingSource\":{},\"cut\":\"{:?}\",\"cutSource\":{}}},\"baselines\":[{}],\"parity\":[{}],\"trials\":[{}]}}",
        json_str(&identity.name),
        json_str(&identity.backend),
        json_str(&format!("{} {}", identity.driver, identity.driver_info)),
        json_str(&status),
        support.gpu_culling,
        support.gpu_cut,
        support.timestamps,
        profile.duration_ms,
        profile.to_text().len(),
        policy(profile.culling),
        policy(profile.cut),
        selection.culling,
        json_str(&format!("{:?}", selection.culling_source)),
        selection.cut,
        json_str(&format!("{:?}", selection.cut_source)),
        baselines.join(","),
        parities.join(","),
        trials.join(","),
    );
}
