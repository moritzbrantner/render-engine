//! First draws of new pipeline variants in the browser (#335): the native `first_draws`
//! example's scene (`examples/first_draws/scene.rs`), a kit of every kind of variant coming into
//! view at frame 60, drawn into a canvas on every animation frame under one way of compiling
//! (`first-draw`, `warm-up`, `async`, `async-warm-up`, as natively), with 4× MSAA or temporal
//! anti-aliasing (`aa`: `msaa` or `taa`, #371), the ground plain or layered (`ground`: `plain`,
//! `layered` or `hex`, `scene::Ground`, #563). Each frame's length
//! is the time between animation frames; each submission's latency the time until
//! `onSubmittedWorkDone`. `web/first-draws/` is its page, `scripts/web-first-draws.sh` runs it in
//! a fresh browser profile per run.
#![cfg(target_arch = "wasm32")]

#[path = "../../../examples/first_draws/scene.rs"]
mod scene;
mod tickets;

use render_engine::{renderer::Viewport, world::World};
use render_engine_web::{Canvas, Gpu, Options, now};
use std::sync::{Arc, Mutex};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// Resolves at the next animation frame.
async fn animation_frame() {
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        if let Some(w) = web_sys::window() {
            let _ = w.request_animation_frame(&resolve);
        }
    });
    let _ = JsFuture::from(promise).await;
}

fn longest(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

/// Draws at least `frames` frames into `canvas` under `mode`, and on until a frame from the
/// reveal on drew the whole kit (for at most two minutes, or until the device is lost), and
/// resolves to one JSON object.
#[wasm_bindgen]
pub async fn run(
    canvas: web_sys::HtmlCanvasElement,
    mode: String,
    aa: String,
    ground: String,
    frames: u32,
) -> Result<String, JsValue> {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&JsValue::from_str(&info.to_string()))
    }));
    let started = now();
    let (asynchronous, warm) = match mode.as_str() {
        "first-draw" => (false, false),
        "warm-up" => (false, true),
        "async" => (true, false),
        "async-warm-up" => (true, true),
        _ => return Err("mode: first-draw|warm-up|async|async-warm-up".into()),
    };
    let gpu = Gpu::new(&Options::default()).await?;
    canvas.set_attribute(
        "style",
        &format!("width: {}px; height: {}px", scene::WIDTH, scene::HEIGHT),
    )?;
    let mut surface = Canvas::new(&gpu, canvas, 1.0)?;
    let renderer = &gpu.renderer;
    let mut world = World::new(renderer);
    let built = scene::build(&mut world, scene::Ground::parse(&ground));
    let (width, height) = surface.size();
    let mut viewport = Viewport::new(renderer, width, height);
    scene::configure(&mut viewport, renderer, &aa);
    renderer.set_async_pipelines(asynchronous);
    let t = now();
    let warmed = warm.then(|| renderer.warm_up(&viewport, &scene::warmup(&world)));
    let warm_up_ms = now() - t;
    let startup_ms = now() - started;

    // Per frame: when its animation frame began, its CPU time, the draws it left out, and when
    // the GPU finished it.
    let (mut begins, mut cpu, mut left_out, mut counts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let done = Arc::new(Mutex::new(Vec::<f64>::new()));
    let mut frame = 0;
    loop {
        animation_frame().await;
        let begin = now();
        let complete = frame > scene::REVEAL
            && left_out.last() == Some(&0)
            && renderer.pipelines_compiling() == 0;
        let out_of_time = begin - started > 120_000.0;
        if (frame >= frames && complete) || out_of_time || gpu.lost().is_some() {
            begins.push(begin);
            break;
        }
        if frame == scene::REVEAL {
            world.add_emitter(&built.emitter);
            world.add_grass_tile(&built.grass);
        }
        let Some(target) = surface.frame(&gpu) else {
            continue;
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        world.step_particles(&mut encoder, scene::DT, None);
        renderer.prepare(
            &mut viewport,
            &world,
            &scene::scene(frame),
            &built.instances(frame),
        );
        let work = renderer.encode(&mut encoder, &viewport, &world, &target.view, None);
        gpu.queue.submit([encoder.finish()]);
        let sink = done.clone();
        let index = frame as usize;
        gpu.queue.on_submitted_work_done(move || {
            let mut done = sink.lock().expect("single-threaded");
            if done.len() <= index {
                done.resize(index + 1, f64::NAN);
            }
            done[index] = now();
        });
        target.present(&gpu);
        begins.push(begin);
        cpu.push(now() - begin);
        left_out.push(work.compiling);
        counts.push(renderer.compiled_pipelines());
        frame += 1;
    }
    // The last submissions' callbacks.
    for _ in 0..3 {
        animation_frame().await;
    }

    let frames = cpu.len();
    let reveal = scene::REVEAL as usize;
    let intervals: Vec<f64> = begins.windows(2).map(|w| w[1] - w[0]).collect();
    let done = done.lock().expect("single-threaded");
    let latency: Vec<f64> = (0..frames)
        .filter_map(|f| done.get(f).map(|d| d - begins[f]))
        .filter(|l| l.is_finite())
        .collect();
    let mut sorted = intervals.clone();
    sorted.sort_by(f64::total_cmp);
    let first_complete = |from: usize| (from..frames).find(|&f| left_out[f] == 0);
    // From the start to the GPU finishing the first frame (#563): on WebGPU the warm-up only
    // queues the pipelines, and the first frame waits for the browser to compile them.
    let first_done = done.first().map(|d| d - started);
    let json = |v: Option<String>| v.unwrap_or_else(|| "null".into());
    // From the reveal frame's start to the GPU finishing the first frame that drew the whole
    // kit.
    let kit_ms = first_complete(reveal)
        .and_then(|f| done.get(f).map(|d| d - begins[reveal]))
        .filter(|ms| ms.is_finite())
        .map(|ms| format!("{ms:.1}"));
    let info = gpu.adapter.get_info();
    let (errors, first_error) = gpu.errors();
    // Milliseconds, or null where no frame measured them.
    let ms = |v: Option<f64>| v.filter(|v| v.is_finite()).map(|v| format!("{v:.1}"));
    let nonempty = |v: &[f64]| (!v.is_empty()).then(|| longest(v));
    // Frames over 100 ms: frame, length, CPU, compiled variants, draws left out.
    let slow = (0..intervals.len().min(frames))
        .filter(|&f| intervals[f] > 100.0)
        .map(|f| {
            format!(
                "[{f},{:.0},{:.1},{},{}]",
                intervals[f], cpu[f], counts[f], left_out[f]
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let adapter = format!("{} {} {}", info.name, info.driver, info.driver_info);
    Ok(format!(
        "{{\"backend\":\"webgpu\",\"mode\":{mode:?},\"aa\":{aa:?},\"ground\":{ground:?},\"adapter\":{:?},\"frames\":{frames},\"startupMs\":{startup_ms:.1},\"warmUpMs\":{warm_up_ms:.1},\"warmed\":{},\"firstFrameDoneMs\":{},\"firstFrameMs\":{},\"longestBeforeRevealMs\":{},\"longestFromRevealMs\":{},\"medianFrameMs\":{},\"longestCpuMs\":{},\"longestLatencyMs\":{},\"framesLeavingOut\":{},\"firstCompleteFrame\":{},\"kitDrawnAfterMs\":{},\"compiled\":{},\"slow\":{},\"errors\":{errors},\"firstError\":{:?},\"lost\":{}}}",
        adapter.trim(),
        warmed.unwrap_or(0),
        json(ms(first_done)),
        json(ms(intervals.first().copied())),
        json(ms(intervals.get(1..reveal).and_then(nonempty))),
        json(ms(intervals.get(reveal..).and_then(nonempty))),
        json(ms(sorted.get(sorted.len() / 2).copied())),
        json(ms(nonempty(&cpu))),
        json(ms(nonempty(&latency))),
        left_out.iter().filter(|&&n| n > 0).count(),
        json(first_complete(0).map(|f| f.to_string())),
        json(kit_ms),
        renderer.compiled_pipelines(),
        format_args!("[{slow}]"),
        first_error.unwrap_or_default(),
        json(gpu.lost().map(|l| format!("{:?}", l.message))),
    ))
}
