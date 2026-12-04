//! Frame cost of the Greyhaven-sized scene in the browser (#172): `examples/scale_scene/scene.rs`
//! through `render_engine_web`'s device and `timing::frame_times`, the protocol of the native
//! `scale_frame` example. `web/scale/` is its page, `scripts/web-scale.sh` runs it.
//!
//! [`calibrate`] is #211's browser run: the culling half of `examples/calibrate.rs` on WebGPU,
//! with the page as the consumer that keeps the profile (`web/scale/calibrate.html`).
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/scale_scene/scene.rs"]
mod scene;

use render_engine::{
    calibration::*,
    renderer::{Culling, Viewport},
    virtual_geometry::CutSelection,
    world::World,
};
use render_engine_web::{Gpu, Options, now, timing};
use wasm_bindgen::prelude::*;

/// Times `frames` frames at `width × height` and resolves to one JSON object: the medians, the
/// frame's `PrepareWork` and `EncodeWork`, the adapter, and how long building the world took.
#[wasm_bindgen]
pub async fn run(width: u32, height: u32, frames: u32) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let gpu = Gpu::new(&Options::default()).await?;
    let start = now();
    let mut world = World::new(&gpu.renderer);
    let built = scene::build(&mut world);
    let world_ms = now() - start;
    let mut viewport = Viewport::new(&gpu.renderer, width, height);
    let units = built.units(0);
    let t = timing::frame_times(
        &gpu,
        &mut viewport,
        &mut world,
        &built.scene,
        &units,
        frames,
        None,
    )
    .await?;
    let w = viewport.work();
    let info = gpu.adapter.get_info();
    let (errors, first_error) = gpu.errors();
    Ok(format!(
        "{{\"adapter\":{:?},\"backend\":\"{:?}\",\"frames\":{},\"gpuMs\":{},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"submitMs\":{:.3},\"wallMs\":{:.3},\"worldMs\":{:.1},\"instances\":{},\"views\":{},\"visible\":{},\"shadowVisible\":{},\"draws\":{},\"shadowDraws\":{},\"triangles\":{},\"shadowTriangles\":{},\"errors\":{},\"firstError\":{:?},\"encodeCalls\":{}}}",
        format!("{} {}", info.name, info.driver).trim(),
        info.backend,
        t.frames,
        t.gpu_ms.map_or("null".into(), |g| format!("{g:.3}")),
        t.prepare_ms,
        t.encode_ms,
        t.submit_ms,
        t.wall_ms,
        world_ms,
        w.instances,
        w.views,
        w.visible,
        w.shadow_visible,
        w.draws,
        w.shadow_draws,
        w.cpu_triangles,
        w.cpu_shadow_triangles,
        errors,
        first_error.unwrap_or_default(),
        timing::encode_calls(&t.encoded),
    ))
}

/// One-time calibration in the browser (#211, `docs/calibration.md`): culling (`Culling::Cpu`
/// against `Culling::GpuIndirect`) on this scene at the native example's sizes, in interleaved
/// rounds within `budget_ms`. The page owns the profile: it passes the stored text (`stored`),
/// which is reused while `Profile::check` passes, and keeps the `profile` this returns. WebGPU
/// has no `CutSelection::Gpu` (no counted multi-draw), so the cut is not measured; its policy
/// records `unsupported`, and a GPU cut override resolves to the CPU path
/// (`Source::Unsupported`). Resolves to one JSON object.
#[wasm_bindgen]
pub async fn calibrate(
    stored: Option<String>,
    budget_ms: f64,
    recalibrate: bool,
) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    const SIZES: [u32; 4] = [2_000, 8_000, 22_000, 44_000];
    const FRAMES: u32 = 60;
    const ROUNDS: u32 = 3;
    let (width, height) = (1280, 720);
    let gpu = Gpu::new(&Options::default()).await?;
    let renderer = &gpu.renderer;
    let identity = Identity::of(&gpu.adapter.get_info());
    let support = Support::of(&renderer.capabilities());
    let checked = stored.as_deref().map(|text| {
        Profile::from_text(text)
            .map_err(|e| e.to_string())
            .and_then(|p| {
                p.check(&identity, support)
                    .map(|()| p)
                    .map_err(|e| e.to_string())
            })
    });

    let mut benches: Vec<_> = SIZES
        .iter()
        .map(|&n| {
            let mut world = World::new(renderer);
            let built = scene::build_with(&mut world, n);
            let units = built.units(0);
            let mut viewport = Viewport::new(renderer, width, height);
            renderer.prepare(&mut viewport, &world, &built.scene, &units);
            let w = viewport.work();
            let workload = Workload {
                choice: Choice::Culling,
                size: w.instances,
                views: w.views,
            };
            (workload, world, built.scene, units)
        })
        .collect();

    let (profile, status) = match checked {
        Some(Ok(profile)) if !recalibrate => (profile, "reused".to_owned()),
        checked => {
            let status = match checked {
                None => "measured: no profile".to_owned(),
                Some(Err(e)) => format!("measured: {e}"),
                Some(Ok(_)) => "measured: recalibrate".to_owned(),
            };
            let plan = Plan {
                workloads: benches.iter().map(|b| b.0).collect(),
                rounds: ROUNDS,
                frames: FRAMES,
            };
            let mut calibrator = Calibrator::new(plan, support);
            let start = now();
            while let Some(step) = calibrator.next_step() {
                if now() - start > budget_ms {
                    calibrator.cancel();
                    break;
                }
                let (_, world, scene, units) = benches
                    .iter_mut()
                    .find(|b| b.0 == step.workload)
                    .expect("a bench per workload");
                let mut viewport = Viewport::new(renderer, width, height);
                let culling = match step.path {
                    Path::Cpu => Culling::Cpu,
                    Path::Gpu => Culling::GpuIndirect,
                };
                viewport
                    .set_culling(renderer, culling)
                    .map_err(|e| JsValue::from_str(&e.to_string()))?;
                let t = timing::frame_times(&gpu, &mut viewport, world, scene, units, FRAMES, None)
                    .await?;
                let frames: Vec<FrameSample> = t
                    .frame_cpu_ms
                    .iter()
                    .enumerate()
                    .map(|(i, &cpu)| FrameSample {
                        cpu_ms: cpu as f32,
                        gpu_ms: t.passes.get(i).map(|p| p.iter().sum::<f64>() as f32),
                    })
                    .collect();
                calibrator.record(step, &frames, viewport.memory().gpu_culling_bytes);
            }
            let duration = (now() - start) as u64;
            let profile = calibrator.finish(identity.clone(), &Rules::default(), duration);
            (profile, status)
        }
    };

    // The 22 000-instance scene, as the native example selects for.
    let work = Work {
        culling: benches[2].0.work(),
        cut: 0,
    };
    let allow = Allow {
        gpu_culling: true,
        gpu_cut: true,
    };
    let selected = select(
        Some(&profile),
        &identity,
        support,
        allow,
        Overrides::default(),
        work,
    );
    let mut applied = Viewport::new(renderer, width, height);
    selected
        .apply(&mut applied, renderer)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let forced = select(
        Some(&profile),
        &identity,
        support,
        allow,
        Overrides {
            culling: None,
            cut: Some(CutSelection::Gpu),
        },
        work,
    );

    let policy = |p: Policy| match p {
        Policy::Cpu(reason) => format!("{{\"cpu\":\"{}\"}}", reason.name()),
        Policy::GpuFrom { work } => format!("{{\"gpuFrom\":{work}}}"),
    };
    let p50 = |w: Workload, path: Path| {
        profile
            .trials
            .iter()
            .find(|t| t.workload == w && t.path == path && t.rejected.is_none())
            .map_or("null".into(), |t| format!("{:.3}", t.frame.p50))
    };
    let baselines: Vec<String> = benches
        .iter()
        .map(|b| {
            let w = b.0;
            format!(
                "{{\"size\":{},\"views\":{},\"cpuMs\":{},\"gpuMs\":{},\"selected\":\"{}\"}}",
                w.size,
                w.views,
                p50(w, Path::Cpu),
                p50(w, Path::Gpu),
                profile.culling.path(w.work()).name()
            )
        })
        .collect();
    let trials: Vec<String> = profile
        .trials
        .iter()
        .map(|t| {
            format!(
                "{{\"size\":{},\"views\":{},\"path\":\"{}\",\"frames\":{},\"cpuP50\":{:.3},\"cpuP95\":{:.3},\"gpuP50\":{:.3},\"gpuP95\":{:.3},\"frameP50\":{:.3},\"frameP95\":{:.3},\"memoryBytes\":{},\"rejected\":{}}}",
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
                t.rejected
                    .map_or("null".into(), |r| format!("{:?}", format!("{r:?}")))
            )
        })
        .collect();
    let text = profile.to_text();
    let (errors, first_error) = gpu.errors();
    Ok(format!(
        "{{\"adapter\":{:?},\"backend\":{:?},\"status\":{:?},\"support\":{{\"gpuCulling\":{},\"gpuCut\":{},\"timestamps\":{}}},\"durationMs\":{},\"profileBytes\":{},\"culling\":{},\"cut\":{},\"selected\":{{\"culling\":\"{:?}\",\"cullingSource\":{:?},\"cut\":\"{:?}\",\"cutSource\":{:?}}},\"gpuCutOverride\":{{\"cut\":\"{:?}\",\"cutSource\":{:?}}},\"baselines\":[{}],\"trials\":[{}],\"profile\":{:?},\"errors\":{},\"firstError\":{:?}}}",
        format!("{} {}", identity.name, identity.driver).trim(),
        identity.backend,
        status,
        support.gpu_culling,
        support.gpu_cut,
        support.timestamps,
        profile.duration_ms,
        text.len(),
        policy(profile.culling),
        policy(profile.cut),
        selected.culling,
        format!("{:?}", selected.culling_source),
        selected.cut,
        format!("{:?}", selected.cut_source),
        forced.cut,
        format!("{:?}", forced.cut_source),
        baselines.join(","),
        trials.join(","),
        text,
        errors,
        first_error.unwrap_or_default(),
    ))
}
