//! Native frame cost of the Greyhaven-sized scene (`scale_scene/scene.rs`, #172), by the protocol
//! the browser's `scale_bench` uses (`render_engine_web::timing::frame_times`): medians over 300
//! frames at 1280×720 of `prepare` (the moving units listed each frame), `encode` plus `finish`,
//! `submit`, the wall time per frame with the waits for the GPU, and the passes' GPU time, with the frame's
//! `PrepareWork` and the calls `encode` made (`EncodeWork`, #221). Prints one JSON line.
//!
//! `cargo run --release --example scale_frame [-- --quality low|medium|high]`: with a quality
//! profile (#202), resolved on the device, applied to the scene; the line names it and counts
//! what the device made it give up.
//!
//! `cargo run --release --example scale_frame [-- --render-scale <0.25–1>]`: with a render scale
//! (#203) the scene renders at that share of 1280×720 and is tone mapped up to it.

#[path = "scale_scene/scene.rs"]
mod scene;

use render_engine::{
    headless::Headless,
    quality::QualityProfile,
    renderer::{EncodeWork, StateCalls, Viewport},
    wgpu,
    world::World,
};
use std::time::Instant;

const FRAMES: usize = 300;
const BATCH: usize = 64;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let (device, queue) = (renderer.device(), renderer.queue());
    let mut world = World::new(renderer);
    let mut built = scene::build(&mut world);
    let quality = std::env::args()
        .skip_while(|a| a != "--quality")
        .nth(1)
        .map(|name| {
            let profile = QualityProfile::from_name(&name).expect("--quality low, medium or high");
            let resolved = profile.resolve(&renderer.capabilities());
            resolved.apply(&mut built.scene);
            resolved
        });
    let mut viewport = Viewport::new(renderer, 1280, 720);
    let render_scale: f32 = std::env::args()
        .skip_while(|a| a != "--render-scale")
        .nth(1)
        .map_or(1.0, |s| s.parse().expect("--render-scale needs a number"));
    viewport.set_render_scale(renderer, render_scale);
    let units = built.units(0);

    let gpu_ms = gpu
        .gpu_frame_times(
            &mut viewport,
            &mut world,
            &built.scene,
            &units,
            FRAMES,
            None,
        )
        .map(|t| median(t.total))
        .ok();

    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("timing target"),
        size: wgpu::Extent3d {
            width: 1280,
            height: 720,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let (mut prepare, mut encode, mut submit) = (Vec::new(), Vec::new(), Vec::new());
    let mut timed = Instant::now();
    let mut encoded = Default::default();
    for f in 0..FRAMES + BATCH {
        if f == BATCH {
            timed = Instant::now();
        }
        let units = built.units(f);
        let t0 = Instant::now();
        renderer.prepare(&mut viewport, &world, &built.scene, &units);
        let t1 = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        encoded = renderer.encode(&mut encoder, &viewport, &world, &view, None);
        let buffer = encoder.finish();
        let t2 = Instant::now();
        queue.submit([buffer]);
        let t3 = Instant::now();
        // The first batch warms up.
        if f >= BATCH {
            prepare.push((t1 - t0).as_secs_f64() * 1e3);
            encode.push((t2 - t1).as_secs_f64() * 1e3);
            submit.push((t3 - t2).as_secs_f64() * 1e3);
        }
        if f % BATCH == BATCH - 1 {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
        }
    }
    let wall_ms = timed.elapsed().as_secs_f64() * 1e3 / FRAMES as f64;
    let w = viewport.work();
    println!(
        "{{\"adapter\":\"{}\",\"quality\":\"{}\",\"degradations\":{},\"renderScale\":{},\"frames\":{FRAMES},\"gpuMs\":{},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"submitMs\":{:.3},\"wallMs\":{wall_ms:.3},\"instances\":{},\"views\":{},\"visible\":{},\"shadowVisible\":{},\"draws\":{},\"shadowDraws\":{},\"triangles\":{},\"shadowTriangles\":{},\"encodeCalls\":{}}}",
        gpu.adapter.name,
        quality.as_ref().map_or("default", |q| q.profile.name()),
        quality.as_ref().map_or(0, |q| q.degradations.len()),
        viewport.render_scale(),
        gpu_ms.map_or("null".into(), |g| format!("{g:.3}")),
        median(prepare),
        median(encode),
        median(submit),
        w.instances,
        w.views,
        w.visible,
        w.shadow_visible,
        w.draws,
        w.shadow_draws,
        w.cpu_triangles,
        w.cpu_shadow_triangles,
        encode_calls(&encoded),
    );
}

/// What `encode` recorded into the frame's render passes, as JSON: draws, and the state calls
/// made and left out by kind, as `render_engine_web::timing::encode_calls` prints them in the
/// browser (`web/scale/` counts the browser's calls into WebGPU besides).
fn encode_calls(e: &EncodeWork) -> String {
    let kinds = |c: &StateCalls| {
        format!(
            "{{\"pipelines\":{},\"bindGroups\":{},\"vertexBuffers\":{},\"indexBuffers\":{},\"total\":{}}}",
            c.pipelines,
            c.bind_groups,
            c.vertex_buffers,
            c.index_buffers,
            c.total()
        )
    };
    format!(
        "{{\"passes\":{},\"draws\":{},\"set\":{},\"skipped\":{}}}",
        e.passes,
        e.draws,
        kinds(&e.set),
        kinds(&e.skipped)
    )
}
