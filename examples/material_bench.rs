//! Procedural material benchmark, native side (#213): asset-tooling's pinned
//! `procedural-materials` kit (`material_bench/scene.rs`) in each variant, transcoded to each
//! encoding the device samples, drawn in each workload and timed by the protocol of the
//! browser's `render_engine_web::timing::frame_times` (and `scale_frame`): 500 ms of untimed
//! frames, then 300 frames at 1280×720 submitted in batches of 64, the medians of `prepare`,
//! `encode` plus `finish`, `submit` and the passes' GPU time (summed timestamp spans, as Bevy's
//! render diagnostics sum theirs), and the wall time per frame.
//!
//! ```text
//! bash scripts/fetch-kits.sh procedural-materials
//! cargo run --release --example material_bench                          # every combination
//! cargo run --release --example material_bench -- --variant 1024 --encoding rgba8 --workload grid
//! WGPU_FORCE_FALLBACK_ADAPTER=1 cargo run --release --example material_bench -- --frames 30
//! cargo run --release --example material_bench -- --variant 1024 --frames 1 --shots target/material-bench
//! ```
//!
//! `--shots <dir>` also writes each workload's frame to `<dir>/<variant>.<encoding>.<workload>.png`.
//!
//! Prints one JSON object: the adapter, per variant and encoding each map's size and residency
//! and the transcoding time, and per workload the timings and the frame's work. The device is
//! the engine's own (`Headless`'s features) plus `TEXTURE_COMPRESSION_BC` where the adapter has
//! it, for the BC7 encoding. `scripts/material-bench.sh` runs it with the browsers' pages and
//! records `docs/material-bench.json` for the report site. Evidence, not a gate.

#[path = "material_bench/scene.rs"]
mod scene;

use render_engine::{
    renderer::{FrameTimestamps, Renderer, Viewport},
    wgpu,
    world::World,
};
use scene::{Encoding, Workload};
use serde_json::{Value as Json, json};
use std::{path::PathBuf, time::Instant};

const WARMUP_MS: f64 = 500.0;
const BATCH_FRAMES: u32 = 64;

fn arg(name: &str) -> Option<String> {
    std::env::args().skip_while(|a| a != name).nth(1)
}

fn quantile(mut v: Vec<f64>, q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len() as f64 - 1.0) * q).round() as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

fn round3(v: f64) -> Json {
    if v.is_finite() {
        json!((v * 1000.0).round() / 1000.0)
    } else {
        Json::Null
    }
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::AdapterInfo,
    adapter_features: wgpu::Features,
    renderer: Renderer,
}

fn gpu() -> Gpu {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let force_fallback_adapter = std::env::var("WGPU_FORCE_FALLBACK_ADAPTER")
        .is_ok_and(|v| !(v.is_empty() || v == "0" || v == "false"));
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("a wgpu adapter");
    // `Headless::new`'s features, and BC for the BC7 encoding.
    let wanted = wgpu::Features::TIMESTAMP_QUERY
        | wgpu::Features::DEPTH_CLIP_CONTROL
        | wgpu::Features::DUAL_SOURCE_BLENDING
        | wgpu::Features::FLOAT32_FILTERABLE
        | wgpu::Features::INDIRECT_FIRST_INSTANCE
        | wgpu::Features::SHADER_EARLY_DEPTH_TEST
        | wgpu::Features::TEXTURE_COMPRESSION_BC;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("material bench"),
        required_features: adapter.features() & wanted,
        ..Default::default()
    }))
    .expect("a device");
    let renderer = Renderer::new(&device, &queue, wgpu::TextureFormat::Rgba8UnormSrgb);
    Gpu {
        device,
        queue,
        adapter: adapter.get_info(),
        adapter_features: adapter.features(),
        renderer,
    }
}

struct Times {
    /// Median GPU time per pass label (empty without timestamps).
    passes: Vec<(&'static str, f64)>,
    gpu: Option<(f64, f64)>,
    prepare: f64,
    encode: f64,
    submit: f64,
    wall: f64,
}

/// `render_engine_web::timing::frame_times`, natively: the same warm-up, batches, medians and
/// per-pass spans.
fn frame_times(
    gpu: &Gpu,
    viewport: &mut Viewport,
    world: &World,
    scene: &render_engine::scene::Scene,
    frames: u32,
) -> Times {
    let (renderer, device) = (&gpu.renderer, &gpu.device);
    renderer.prepare(viewport, world, scene, &[]);
    let (width, height) = viewport.size();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("timing target"),
        size: wgpu::Extent3d {
            width,
            height,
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
    let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let per_frame = viewport.timestamp_queries();
    let batch = (wgpu::QUERY_SET_MAX_QUERIES / per_frame).clamp(1, BATCH_FRAMES);
    let size = u64::from(per_frame * batch) * 8;
    let stamps = timestamps.then(|| {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: per_frame * batch,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (query_set, resolve)
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let period = f64::from(gpu.queue.get_timestamp_period());
    let wait = || {
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll");
    };

    let warmup = Instant::now();
    while warmup.elapsed().as_secs_f64() * 1e3 < WARMUP_MS {
        for _ in 0..batch {
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode(&mut encoder, viewport, world, &view, None);
            gpu.queue.submit([encoder.finish()]);
        }
        wait();
    }

    let (mut gpu_ms, mut prepare, mut encode, mut submit) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut passes = Vec::new();
    let timed = Instant::now();
    while (prepare.len() as u32) < frames {
        let n = batch.min(frames - prepare.len() as u32);
        for f in 0..n {
            let t0 = Instant::now();
            renderer.prepare(viewport, world, scene, &[]);
            let t1 = Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            let frame_stamps = stamps.as_ref().map(|(query_set, _)| FrameTimestamps {
                query_set,
                first: f * per_frame,
            });
            renderer.encode(&mut encoder, viewport, world, &view, frame_stamps);
            if f + 1 == n
                && let Some((query_set, resolve)) = &stamps
            {
                encoder.resolve_query_set(query_set, 0..n * per_frame, resolve, 0);
                encoder.copy_buffer_to_buffer(resolve, 0, &readback, 0, size);
            }
            let buffer = encoder.finish();
            let t2 = Instant::now();
            gpu.queue.submit([buffer]);
            let t3 = Instant::now();
            prepare.push((t1 - t0).as_secs_f64() * 1e3);
            encode.push((t2 - t1).as_secs_f64() * 1e3);
            submit.push((t3 - t2).as_secs_f64() * 1e3);
        }
        if stamps.is_some() {
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.expect("map timestamps"));
            wait();
            let ticks: Vec<u64> = readback
                .slice(..)
                .get_mapped_range()
                .expect("mapped")
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            readback.unmap();
            for f in ticks.chunks_exact(per_frame as usize).take(n as usize) {
                let spans: Vec<f64> = f
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| p[1].wrapping_sub(p[0]) as f64 * period / 1e6)
                    .collect();
                gpu_ms.push(spans.iter().sum());
                passes.push(spans);
            }
        } else {
            wait();
        }
    }
    Times {
        passes: scene::pass_medians(&viewport.pass_labels(), &passes),
        gpu: timestamps.then(|| (quantile(gpu_ms.clone(), 0.5), quantile(gpu_ms, 0.95))),
        prepare: quantile(prepare, 0.5),
        encode: quantile(encode, 0.5),
        submit: quantile(submit, 0.5),
        wall: timed.elapsed().as_secs_f64() * 1e3 / f64::from(frames.max(1)),
    }
}

/// Renders one frame of `world` under `scene` and writes it to `path` as a PNG.
fn shot(
    gpu: &Gpu,
    viewport: &mut Viewport,
    world: &World,
    scene: &render_engine::scene::Scene,
    path: &std::path::Path,
) {
    let (renderer, device) = (&gpu.renderer, &gpu.device);
    renderer.prepare(viewport, world, scene, &[]);
    let (width, height) = viewport.size();
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("shot"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shot readback"),
        size: u64::from(row * height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let view = target.create_view(&Default::default());
    renderer.encode(&mut encoder, viewport, world, &view, None);
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        target.size(),
    );
    gpu.queue.submit([encoder.finish()]);
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.expect("map shot"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let bytes = readback
        .slice(..)
        .get_mapped_range()
        .expect("mapped")
        .to_vec();
    let rgba: Vec<u8> = (0..height)
        .flat_map(|y| bytes[(y * row) as usize..(y * row + width * 4) as usize].to_vec())
        .collect();
    image::save_buffer(path, &rgba, width, height, image::ExtendedColorType::Rgba8).expect("PNG");
}

fn main() {
    let kit = arg("--kit").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/kits/procedural-materials"),
        PathBuf::from,
    );
    let read = |path: &str| {
        std::fs::read(kit.join(path)).unwrap_or_else(|e| {
            panic!(
                "{}: {e} (run `bash scripts/fetch-kits.sh procedural-materials` first)",
                kit.join(path).display()
            )
        })
    };
    let frames: u32 = arg("--frames").map_or(scene::FRAMES, |f| f.parse().expect("--frames N"));
    let variants: Vec<&str> = match arg("--variant") {
        Some(v) => vec![
            *scene::VARIANTS
                .iter()
                .find(|x| **x == v)
                .expect("a kit variant"),
        ],
        None => scene::VARIANTS.to_vec(),
    };
    let only_workload = arg("--workload");

    let shots = arg("--shots").map(PathBuf::from);

    let gpu = gpu();
    let features = gpu.device.features();
    let encodings: Vec<Encoding> = match arg("--encoding") {
        Some(e) => vec![Encoding::from_name(&e).expect("--encoding rgba8 or bc7")],
        None => Encoding::ALL.to_vec(),
    };
    let start = Instant::now();
    let now = || start.elapsed().as_secs_f64() * 1e3;

    let (mut transcodes, mut results, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for variant in &variants {
        let swatches = scene::swatches(&read, variant);
        for &encoding in &encodings {
            if !encoding.supported(features) {
                skipped.push(json!({
                    "variant": variant,
                    "encoding": encoding.name(),
                    "reason": "the device lacks TEXTURE_COMPRESSION_BC",
                }));
                continue;
            }
            let (maps, transcode_ms) = scene::transcode_all(&read, &swatches, encoding, &now);
            let mut world = World::new(&gpu.renderer);
            let t0 = now();
            let added = scene::add(&mut world, &swatches, &maps);
            let upload_ms = now() - t0;
            transcodes.push(json!({
                "variant": variant,
                "encoding": encoding.name(),
                "transcode_ms": round3(transcode_ms),
                "upload_ms": round3(upload_ms),
                "maps": swatches.iter().zip(&maps).flat_map(|(s, maps)| maps.iter().map(|m| json!({
                    "material": s.key,
                    "role": m.role,
                    "path": m.path,
                    "width": m.data.width,
                    "height": m.data.height,
                    "levels": m.data.levels.len(),
                    "format": format!("{:?}", m.data.format),
                    "ktx2_bytes": m.ktx2_bytes,
                    "gpu_bytes": m.gpu_bytes,
                }))).collect::<Vec<_>>(),
            }));
            for workload in Workload::all() {
                if only_workload.as_deref().is_some_and(|w| w != workload.id()) {
                    continue;
                }
                let layout = scene::layout(&swatches, workload);
                let used: Vec<usize> = match workload {
                    Workload::Swatch(m) => vec![m],
                    _ => (0..scene::MATERIALS.len()).collect(),
                };
                let placed = scene::place_all(&mut world, &added, &layout.placements);
                let mut viewport = Viewport::new(&gpu.renderer, scene::WIDTH, scene::HEIGHT);
                if let Some(dir) = &shots {
                    std::fs::create_dir_all(dir).expect("--shots directory");
                    let name = format!(
                        "{variant}.{}.{}{}.png",
                        encoding.name(),
                        workload.id(),
                        workload
                            .material()
                            .map_or(String::new(), |m| format!(".{m}"))
                    );
                    shot(&gpu, &mut viewport, &world, &layout.scene, &dir.join(name));
                }
                let t = frame_times(&gpu, &mut viewport, &world, &layout.scene, frames);
                let w = viewport.work();
                eprintln!(
                    "{variant} {} {}{}: gpu {:?} ms",
                    encoding.name(),
                    workload.id(),
                    workload
                        .material()
                        .map_or(String::new(), |m| format!(" {m}")),
                    t.gpu.map(|g| g.0)
                );
                results.push(json!({
                    "variant": variant,
                    "encoding": encoding.name(),
                    "workload": workload.id(),
                    "material": workload.material(),
                    "instances": w.instances,
                    "draws": w.draws,
                    // All six materials stay uploaded; a swatch's residency is its own maps.
                    "texture_bytes": used.iter().flat_map(|&m| &maps[m]).map(|m| m.gpu_bytes).sum::<u64>(),
                    "frames": frames,
                    "gpu_ms": t.gpu.map_or(Json::Null, |g| round3(g.0)),
                    "gpu_p95_ms": t.gpu.map_or(Json::Null, |g| round3(g.1)),
                    "gpu_pass_ms": t.passes.iter().map(|(l, ms)| ((*l).to_owned(), round3(*ms))).collect::<serde_json::Map<_, _>>(),
                    "prepare_ms": round3(t.prepare),
                    "encode_ms": round3(t.encode),
                    "submit_ms": round3(t.submit),
                    "wall_ms": round3(t.wall),
                }));
                scene::remove_all(&mut world, placed);
            }
        }
    }
    let a = &gpu.adapter;
    println!(
        "{}",
        json!({
            "platform": "native",
            "adapter": a.name,
            "backend": format!("{:?}", a.backend),
            "device_type": format!("{:?}", a.device_type),
            "driver": format!("{} {}", a.driver, a.driver_info).trim(),
            "timestamps": features.contains(wgpu::Features::TIMESTAMP_QUERY),
            // What the adapter offers: block-compressed formats a transcoder could target.
            "adapter_compression": {
                "bc": gpu.adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
                "etc2": gpu.adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ETC2),
                "astc": gpu.adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            },
            "transcodes": transcodes,
            "results": results,
            "skipped": skipped,
        })
    );
}
