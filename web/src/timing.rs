//! Frame cost in the browser: the async counterpart of `Headless::gpu_frame_times` and the
//! WebGPU smoke's `time` (#75), so a page reports the same GPU, `prepare`, `encode` and submit
//! numbers as native render-engine on the same content (D10's evidence rows).

use crate::{Gpu, now};
use render_engine::{
    renderer::{EncodeWork, FrameTimestamps, StateCalls, Viewport},
    scene::{MAX_CASCADES, Scene},
    wgpu,
    world::{Instance, World},
};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// Untimed frames first, so the GPU is at its working clocks.
const WARMUP_MS: f64 = 500.0;
/// Frames submitted back to back between waits.
const BATCH_FRAMES: u32 = 64;

/// Medians over the timed frames, in milliseconds. `gpu_ms` is `None` without the
/// `timestamp-query` feature.
#[derive(Clone, Debug)]
pub struct FrameTimes {
    pub frames: u32,
    pub gpu_ms: Option<f64>,
    pub prepare_ms: f64,
    pub encode_ms: f64,
    pub submit_ms: f64,
    /// Wall time per frame over the timed batches, each batch's wait for the GPU included: what
    /// frames submitted back to back cost the whole pipeline (main thread, the browser's GPU
    /// process and the GPU).
    pub wall_ms: f64,
    /// Per timed frame, each of the viewport's passes' GPU time in the order of
    /// `Viewport::pass_labels` after that frame's `prepare` (empty without timestamps), as
    /// `Headless::gpu_frame_times` gives them natively. Staggered cascades vary the number of
    /// shadow passes from frame to frame.
    pub passes: Vec<Vec<f64>>,
    /// What the last timed frame's `encode` recorded: its draws and state calls.
    pub encoded: EncodeWork,
    /// With `particle_dt`, the particle simulation pass's GPU time (median), which `gpu_ms`
    /// includes; else `None`.
    pub particles_ms: Option<f64>,
    /// Per timed frame, its CPU milliseconds: `prepare`, `encode` with `finish`, and `submit`
    /// (what `calibration::FrameSample::cpu_ms` records).
    pub frame_cpu_ms: Vec<f64>,
}

/// What `encode` recorded, as JSON: draws, and the state calls made and left out by kind, as
/// `examples/scale_frame.rs` prints them natively (#221).
pub fn encode_calls(e: &EncodeWork) -> String {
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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// Maps `buffer` and copies it out, awaiting the browser.
pub async fn read_buffer(buffer: &wgpu::Buffer) -> Result<Vec<u8>, JsValue> {
    read_slice(buffer.slice(..)).await
}

async fn read_slice(slice: wgpu::BufferSlice<'_>) -> Result<Vec<u8>, JsValue> {
    let done = js_sys::Promise::new(&mut |resolve: js_sys::Function, reject: js_sys::Function| {
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = match r {
                Ok(()) => resolve.call0(&JsValue::NULL),
                Err(e) => reject.call1(&JsValue::NULL, &JsValue::from_str(&e.to_string())),
            };
        });
    });
    JsFuture::from(done).await?;
    let bytes = slice
        .get_mapped_range()
        .map_err(|e| JsValue::from_str(&e.to_string()))?
        .to_vec();
    slice.buffer().unmap();
    Ok(bytes)
}

/// Renders `frames` frames of `world` under `scene` into an offscreen target of the viewport's
/// size, one submission per frame in back-to-back batches after a warm-up, as natively. GPU time
/// is the sum of the frame's pass timestamp spans; CPU times are `performance.now()` around
/// `prepare`, `encode` plus `finish`, and `submit`. With `particle_dt`, every frame (warm-up
/// included) first steps the world's particles by that many seconds, as
/// `Headless::gpu_frame_times` does natively: the step counts towards `encode` and its pass
/// towards the GPU time. Zero frames skips warm-up and simulation and has no timing samples.
pub async fn frame_times(
    gpu: &Gpu,
    viewport: &mut Viewport,
    world: &mut World,
    scene: &Scene,
    instances: &[Instance],
    frames: u32,
    particle_dt: Option<f32>,
) -> Result<FrameTimes, JsValue> {
    let renderer = &gpu.renderer;
    let device = &gpu.device;
    let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let sim = if particle_dt.is_some() { 2 } else { 0 };
    if frames == 0 {
        return Ok(FrameTimes {
            frames,
            gpu_ms: timestamps.then_some(f64::NAN),
            prepare_ms: f64::NAN,
            encode_ms: f64::NAN,
            submit_ms: f64::NAN,
            wall_ms: 0.0,
            passes: Vec::new(),
            encoded: EncodeWork::default(),
            particles_ms: (timestamps && sim > 0).then_some(f64::NAN),
            frame_cpu_ms: Vec::new(),
        });
    }
    renderer.prepare(viewport, world, scene, instances);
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
        format: gpu.color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    // Room per frame for every pass: staggered sun cascades
    // (`SunShadows::cascade_update_intervals`) change how many shadow passes a frame draws, so
    // each frame's own count is kept.
    let per_frame = viewport.timestamp_queries() + sim + 2 * MAX_CASCADES as u32;
    let batch = (wgpu::QUERY_SET_MAX_QUERIES / per_frame).clamp(1, BATCH_FRAMES);
    let count = per_frame * frames.min(batch);
    let size = u64::from(count) * u64::from(wgpu::QUERY_SIZE);
    let stamps = timestamps.then(|| {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        (query_set, resolve)
    });
    // Also the fence between batches when there are no timestamps.
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("timestamp readback"),
        size: if timestamps { size } else { 8 },
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let period = f64::from(gpu.queue.get_timestamp_period());

    let warmup = now();
    while now() - warmup < WARMUP_MS {
        for f in 0..batch {
            let mut encoder = device.create_command_encoder(&Default::default());
            if let Some(dt) = particle_dt {
                world.step_particles(&mut encoder, dt, None);
            }
            renderer.encode(&mut encoder, viewport, world, &view, None);
            if f + 1 == batch {
                encoder.clear_buffer(&readback, 0, Some(8));
            }
            gpu.queue.submit([encoder.finish()]);
        }
        read_slice(readback.slice(..8)).await?;
    }

    let (mut gpu_ms, mut prepare, mut encode, mut submit) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut passes = Vec::new();
    let mut encoded = EncodeWork::default();
    let mut particles = Vec::new();
    let mut frame_cpu_ms = Vec::new();
    let timed = now();
    while (prepare.len() as u32) < frames {
        let n = batch.min(frames - prepare.len() as u32);
        let batch_bytes = if timestamps {
            u64::from(n * per_frame) * u64::from(wgpu::QUERY_SIZE)
        } else {
            8
        };
        let mut used = Vec::with_capacity(n as usize);
        for f in 0..n {
            let t0 = now();
            renderer.prepare(viewport, world, scene, instances);
            let t1 = now();
            used.push(viewport.timestamp_queries() + sim);
            if used[f as usize] > per_frame {
                return Err(JsValue::from_str(
                    "a frame has more passes than the timing has room for",
                ));
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            let frame_stamps = |offset| {
                stamps.as_ref().map(|(query_set, _)| FrameTimestamps {
                    query_set,
                    first: f * per_frame + offset,
                })
            };
            if let Some(dt) = particle_dt {
                world.step_particles(&mut encoder, dt, frame_stamps(0));
            }
            encoded = renderer.encode(&mut encoder, viewport, world, &view, frame_stamps(sim));
            if f + 1 == n {
                if let Some((query_set, resolve)) = &stamps {
                    encoder.resolve_query_set(query_set, 0..n * per_frame, resolve, 0);
                    encoder.copy_buffer_to_buffer(resolve, 0, &readback, 0, batch_bytes);
                } else {
                    encoder.clear_buffer(&readback, 0, Some(batch_bytes));
                }
            }
            let buffer = encoder.finish();
            let t2 = now();
            gpu.queue.submit([buffer]);
            let t3 = now();
            prepare.push(t1 - t0);
            encode.push(t2 - t1);
            submit.push(t3 - t2);
            frame_cpu_ms.push(t3 - t0);
        }
        let bytes = read_slice(readback.slice(..batch_bytes)).await?;
        if stamps.is_some() {
            let ticks: Vec<u64> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| u64::from_le_bytes(*b))
                .collect();
            for (f, used) in ticks.chunks_exact(per_frame as usize).zip(used) {
                let spans: Vec<f64> = f[..used as usize]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| p[1].wrapping_sub(p[0]) as f64 * period / 1e6)
                    .collect();
                gpu_ms.push(spans.iter().sum());
                if sim > 0 {
                    particles.push(spans[0]);
                }
                passes.push(spans[sim as usize / 2..].to_vec());
            }
        }
    }
    Ok(FrameTimes {
        passes,
        encoded,
        particles_ms: (timestamps && sim > 0).then(|| median(particles)),
        frame_cpu_ms,
        frames,
        gpu_ms: timestamps.then(|| median(gpu_ms)),
        prepare_ms: median(prepare),
        encode_ms: median(encode),
        submit_ms: median(submit),
        wall_ms: (now() - timed) / f64::from(frames.max(1)),
    })
}
