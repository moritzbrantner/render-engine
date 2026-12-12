//! Evidence for the opt-in virtual geometry mode (#165), not a gate: a dense synthetic terrain
//! (`virtual_geometry/heightfield.rs`, a cluster hierarchy the consumer side builds) drawn
//! from three viewpoints as its source (`VirtualGeometry::Off`, the conventional path) and at
//! cuts of 1, 2 and 4 px. Per viewpoint and mode, at 1280×720 under a shadowed sun: medians
//! over 120 frames of `prepare`, of `encode` (with `finish`) and of the passes' GPU time,
//! the triangles submitted to the main and shadow views, the clusters selected, the cut's
//! draws merged, and the image's difference from the source frame (mean absolute difference
//! of the 8-bit channels, share of pixels off by more than 8/255). Writes
//! `target/virtual_geometry/<view>.<mode>.png`. One JSON line per run.
//!
//! Each cut runs twice: selected and culled by the walks in `prepare` (`"select":"cpu"`, the
//! reference) and by the compute pass (`"select":"gpu"`, `CutSelection::Gpu`, #195, where the
//! device can). A GPU run counts its triangles and draws from a readback of what the pass
//! wrote (`indirectDraws`: the draws inside its multi-draws) and adds the pass's own share of
//! the GPU time (`cutPassMs`), its buffers (`gpuCutBytes`) and the pixels that differ at all
//! from the CPU run's frame (`differsFromCpu`).
//!
//! `cargo run --release --example virtual_geometry [-- --levels N]` (default 7: 1024 × 1024
//! quads, 2.1 M source triangles, over 512 m). Use `--grid-build` for CPU timings of full
//! and truncated grid hierarchies.

#[path = "virtual_geometry/grid_build.rs"]
mod grid_build;
#[path = "virtual_geometry/heightfield.rs"]
mod heightfield;
#[path = "virtual_geometry/views.rs"]
mod views;

use render_engine::{
    headless::{Frame, Headless},
    renderer::Viewport,
    virtual_geometry::{CutSelection, VirtualGeometry},
    world::{Instance, ShadowCasting, World},
};
use std::time::Instant;
use views::{HEIGHT, WIDTH, scene};

const FRAMES: usize = 120;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Mean absolute channel difference (of 255) and the share of pixels off by more than 8.
fn difference(a: &Frame, b: &Frame) -> (f64, f64) {
    let (a, b) = (a.rgba.as_chunks::<4>().0, b.rgba.as_chunks::<4>().0);
    let (mut sum, mut off) = (0u64, 0usize);
    for (x, y) in a.iter().zip(b) {
        let d = (0..3).map(|i| x[i].abs_diff(y[i])).max().unwrap_or(0);
        sum += (0..3).map(|i| u64::from(x[i].abs_diff(y[i]))).sum::<u64>();
        off += usize::from(d > 8);
    }
    (
        sum as f64 / (a.len() * 3) as f64,
        off as f64 / a.len() as f64,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--grid-build") {
        grid_build::run();
        return;
    }
    let levels = args
        .iter()
        .position(|a| a == "--levels")
        .and_then(|i| args.get(i + 1)?.parse().ok())
        .unwrap_or(7u32);
    let gpu = Headless::new().expect("a wgpu adapter");
    let renderer = gpu.renderer();
    let (device, queue) = (renderer.device(), renderer.queue());
    let mut world = World::new(renderer);
    let material = world.add_material(&views::material());
    let built = Instant::now();
    let data = heightfield::build(8, levels, 0.5);
    let build_ms = built.elapsed().as_secs_f64() * 1e3;
    let uploaded = Instant::now();
    let terrain = world.add_cluster_mesh(&data).expect("a valid hierarchy");
    let upload_ms = uploaded.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "terrain: {} clusters, {} vertices, {} triangles over every level; built in {build_ms:.0} ms, uploaded in {upload_ms:.0} ms",
        data.clusters.len(),
        data.mesh.positions.len(),
        data.mesh.indices.len() / 3
    );
    let instances = [Instance {
        mesh: terrain,
        material,
        world_from_local: views::terrain(),
        skin: None,
        shadow: ShadowCasting::ALL,
        appearance: Default::default(),
        previous_world_from_local: None,
    }];
    let views = views::views(levels);
    let (cpu, on_gpu) = (CutSelection::Cpu, CutSelection::Gpu);
    let modes = [
        ("source", VirtualGeometry::Off, cpu),
        ("1px", VirtualGeometry::Cut { pixels: 1.0 }, cpu),
        ("1px", VirtualGeometry::Cut { pixels: 1.0 }, on_gpu),
        ("2px", VirtualGeometry::Cut { pixels: 2.0 }, cpu),
        ("2px", VirtualGeometry::Cut { pixels: 2.0 }, on_gpu),
        ("4px", VirtualGeometry::Cut { pixels: 4.0 }, cpu),
        ("4px", VirtualGeometry::Cut { pixels: 4.0 }, on_gpu),
    ];
    if !renderer.supports_gpu_cut() {
        eprintln!("this device cannot select a cut on the GPU: CPU runs only");
    }
    let out = std::path::Path::new("target/virtual_geometry");
    std::fs::create_dir_all(out).expect("output directory");
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("timing target"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let target_view = target.create_view(&Default::default());
    for (name, eye, look) in views {
        let scene = scene(eye, look);
        let mut source: Option<Frame> = None;
        // The CPU run's frame of the same budget.
        let mut reference: Option<Frame> = None;
        for (mode_name, mode, select) in modes {
            let mut viewport = Viewport::new(renderer, WIDTH, HEIGHT);
            viewport.set_virtual_geometry(mode);
            if viewport.set_cut_selection(renderer, select).is_err() {
                continue;
            }
            let frame = gpu
                .render(&mut viewport, &world, &scene, &instances)
                .expect("a frame");
            let work = viewport.work();
            let on_gpu = select == CutSelection::Gpu;
            // What the compute pass drew, per view.
            let drawn = pollster::block_on(renderer.read_gpu_cut(&viewport)).unwrap_or_default();
            let (triangles, shadow_triangles, indirect_draws) = if on_gpu {
                (
                    drawn[0].triangles,
                    drawn[1..].iter().map(|v| v.triangles).sum(),
                    drawn.iter().map(|v| v.draws).sum::<u32>(),
                )
            } else {
                (work.cpu_triangles, work.cpu_shadow_triangles, 0)
            };
            let differs = match (&reference, on_gpu) {
                (Some(cpu), true) => cpu
                    .rgba
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(frame.rgba.as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count(),
                _ => 0,
            };
            let select_name = if on_gpu { "gpu" } else { "cpu" };
            image::save_buffer(
                out.join(format!("{name}.{mode_name}.{select_name}.png")),
                &frame.rgba,
                WIDTH,
                HEIGHT,
                image::ColorType::Rgba8,
            )
            .expect("png");
            let (mean, off) = source
                .as_ref()
                .map_or((0.0, 0.0), |s| difference(s, &frame));
            let (mut prepare, mut encode) = (Vec::new(), Vec::new());
            for f in 0..FRAMES + 8 {
                let t0 = Instant::now();
                renderer.prepare(&mut viewport, &world, &scene, &instances);
                let elapsed = t0.elapsed().as_secs_f64() * 1e3;
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.encode(&mut encoder, &viewport, &world, &target_view, None);
                let buffer = encoder.finish();
                let encoded = t0.elapsed().as_secs_f64() * 1e3 - elapsed;
                queue.submit([buffer]);
                if f >= 8 {
                    prepare.push(elapsed);
                    encode.push(encoded);
                }
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll");
            }
            let times =
                gpu.gpu_frame_times(&mut viewport, &mut world, &scene, &instances, FRAMES, None);
            // The compute pass alone, of the passes' total.
            let cut_pass = viewport.pass_labels().iter().position(|l| *l == "gpu cut");
            let (gpu_ms, cut_pass_ms) = times.map_or(("null".into(), "null".into()), |t| {
                let pass = cut_pass.map_or(0.0, |p| {
                    median(t.passes.iter().map(|frame| frame[p]).collect())
                });
                (format!("{:.3}", median(t.total)), format!("{pass:.3}"))
            });
            println!(
                "{{\"view\":\"{name}\",\"mode\":\"{mode_name}\",\"select\":\"{select_name}\",\"gpuMs\":{gpu_ms},\"cutPassMs\":{cut_pass_ms},\"prepareMs\":{:.3},\"encodeMs\":{:.3},\"clusters\":{},\"cutTriangles\":{},\"sourceTriangles\":{},\"triangles\":{triangles},\"shadowTriangles\":{shadow_triangles},\"draws\":{},\"shadowDraws\":{},\"indirectDraws\":{indirect_draws},\"merged\":{},\"meanDiff\":{mean:.3},\"pixelsOff\":{off:.4},\"differsFromCpu\":{differs},\"gpuCutBytes\":{}}}",
                median(prepare),
                median(encode),
                work.virtual_clusters,
                work.virtual_triangles,
                work.virtual_source_triangles,
                work.draws,
                work.shadow_draws,
                work.virtual_draws_merged,
                viewport.memory().gpu_cut_bytes,
            );
            if source.is_none() {
                source = Some(frame);
            } else if !on_gpu {
                reference = Some(frame);
            }
        }
    }
}
