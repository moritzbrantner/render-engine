//! What the LOD benchmarks measure (#216, #165), shared by `terrain_lod` and `valley_route`:
//! holes, image error and pops against the source frame, stills and videos, and per-frame CPU
//! and GPU timing of a path along pinned camera poses.

use glam::Vec3;
use render_engine::{
    headless::{Frame, Headless},
    renderer::{FrameTimestamps, Viewport},
    scene::Scene,
    world::{Instance, World},
};
use std::{
    path::Path,
    process::{Child, Command, Stdio},
    time::Instant,
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
/// Frames submitted between timestamp readbacks.
pub const BATCH: usize = 16;
/// A pixel counts as off the source frame beyond this (of 255) …
pub const OFF: i16 = 8;
/// … and as popped when its difference from the source changed by more than this.
pub const POP: i16 = 16;

/// See-through pixels, as indices: background in the frame where the source frame has terrain,
/// in a region of background the frame's terrain encloses (4-connected, touching no edge of
/// the frame). A crack or seam opens such an island inside the surface; a silhouette the LOD
/// lowered or notched stays joined to the open sky and is not counted. A crack that runs out
/// to the silhouette joins the sky too and is missed: the count is a lower bound.
pub fn holes(frame: &Frame, source: &Frame, background: [u8; 4]) -> Vec<usize> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let px = frame.rgba.as_chunks::<4>().0;
    let src = source.rgba.as_chunks::<4>().0;
    // Background joined to an edge of the frame: open sky.
    let mut open = vec![false; w * h];
    let mut stack: Vec<usize> = (0..w)
        .flat_map(|x| [x, (h - 1) * w + x])
        .chain((0..h).flat_map(|y| [y * w, y * w + w - 1]))
        .filter(|&i| px[i] == background)
        .collect();
    while let Some(i) = stack.pop() {
        if open[i] {
            continue;
        }
        open[i] = true;
        let (x, y) = (i % w, i / w);
        let neighbours = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        stack.extend(
            neighbours
                .into_iter()
                .flatten()
                .filter(|&j| !open[j] && px[j] == background),
        );
    }
    (0..w * h)
        .filter(|&i| px[i] == background && !open[i] && src[i] != background)
        .collect()
}

/// The frame's signed difference from the source frame, per colour channel.
pub fn signed_difference(frame: &Frame, source: &Frame) -> Vec<i16> {
    frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(source.rgba.as_chunks::<4>().0)
        .flat_map(|(a, b)| (0..3).map(move |i| i16::from(a[i]) - i16::from(b[i])))
        .collect()
}

/// Share of pixels whose channels differ by more than `limit` somewhere.
pub fn share_over(d: &[i16], limit: i16) -> f64 {
    let px = d.as_chunks::<3>().0;
    px.iter()
        .filter(|p| p.iter().any(|c| c.abs() > limit))
        .count() as f64
        / px.len() as f64
}

pub fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

pub fn save_png(path: &Path, frame: &Frame) {
    image::save_buffer(
        path,
        &frame.rgba,
        frame.width,
        frame.height,
        image::ColorType::Rgba8,
    )
    .expect("png");
}

/// An ffmpeg process taking raw RGBA frames of `WIDTH × HEIGHT` at 60 fps into an MP4.
pub fn video(path: &Path) -> Option<Child> {
    Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
        ])
        .arg(format!("{WIDTH}x{HEIGHT}"))
        .args([
            "-r", "60", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .ok()
}

/// Four frames at half size in a 2 × 2 grid.
pub fn grid(frames: [&Frame; 4]) -> Vec<u8> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut out = vec![0u8; w * h * 4];
    for (q, frame) in frames.iter().enumerate() {
        let (ox, oy) = ((q % 2) * w / 2, (q / 2) * h / 2);
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                let src = ((2 * y) * w + 2 * x) * 4;
                let dst = ((oy + y) * w + ox + x) * 4;
                out[dst..dst + 4].copy_from_slice(&frame.rgba[src..src + 4]);
            }
        }
    }
    out
}

#[derive(Default)]
pub struct Quality {
    pub triangles: Vec<f64>,
    pub shadow_triangles: Vec<f64>,
    pub draws: Vec<f64>,
    pub shadow_draws: Vec<f64>,
    pub holes: Vec<u32>,
    pub off: Vec<f64>,
    pub pops: Vec<f64>,
    pub previous: Option<Vec<i16>>,
}

#[derive(Default)]
pub struct Timing {
    pub lod: Vec<f64>,
    pub prepare: Vec<f64>,
    pub encode: Vec<f64>,
    pub cpu: Vec<f64>,
    pub gpu: Vec<f64>,
    pub upload: Vec<f64>,
    pub resident: Vec<f64>,
    /// Per repeat: the median CPU and GPU frame.
    pub repeat_cpu_p50: Vec<f64>,
    pub repeat_gpu_p50: Vec<f64>,
}

/// Reads a mapped buffer back.
fn read(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<u8> {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    let bytes = slice.get_mapped_range().expect("buffer is mapped").to_vec();
    buffer.unmap();
    bytes
}

/// A path the timing pass drives: its LOD state, brought up to the camera each frame.
pub trait TimedPath {
    /// Back to a fresh state, as before its first frame.
    fn reset(&mut self, world: &mut World);
    /// Brings the path's meshes up to the camera at `eye`; the instances to draw.
    fn update(&mut self, world: &mut World, eye: Vec3) -> Vec<Instance>;
    fn viewport(&mut self) -> &mut Viewport;
    /// Mesh bytes the path keeps resident now.
    fn resident(&self) -> u64;
}

/// Times `path` along `poses` (eye, target) `repeats` times, each a fresh state warmed at the
/// first pose, writing a row per frame to `csv` after `label` (its leading columns).
#[allow(clippy::too_many_arguments)]
pub fn time_path(
    gpu: &Headless,
    world: &mut World,
    poses: &[(Vec3, Vec3)],
    scene: impl Fn(Vec3, Vec3) -> Scene,
    path: &mut impl TimedPath,
    label: &str,
    repeats: usize,
    csv: &mut impl std::io::Write,
) -> Timing {
    let renderer = gpu.renderer();
    let (device, queue) = (renderer.device(), renderer.queue());
    let timestamps = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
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
    let view = target.create_view(&Default::default());
    let queries = 64 * BATCH as u32;
    let query_set = timestamps.then(|| {
        device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("terrain lod timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: queries,
        })
    });
    let buffer = |label, usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(queries) * 8,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(
        "timestamp resolve",
        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(
        "timestamp readback",
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let period = f64::from(queue.get_timestamp_period());
    let mut timing = Timing::default();
    for repeat in 0..repeats {
        path.reset(world);
        // Warm up at the first pose: the first update's builds and the GPU's clocks.
        let (eye, look) = poses[0];
        let warm_scene = scene(eye, look);
        let warmup = Instant::now();
        while warmup.elapsed().as_secs_f64() < 0.5 {
            let list = path.update(world, eye);
            renderer.prepare(path.viewport(), world, &warm_scene, &list);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode(&mut encoder, path.viewport(), world, &view, None);
            queue.submit([encoder.finish()]);
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("device poll");
        }
        let (mut cpu, mut gpu_ms) = (Vec::new(), Vec::new());
        for (c, batch) in poses.chunks(BATCH).enumerate() {
            let mut spans = Vec::with_capacity(batch.len());
            let (mut rows, mut tail) = (Vec::new(), Vec::new());
            let mut next = 0u32;
            for (i, &(eye, look)) in batch.iter().enumerate() {
                let frame = c * BATCH + i;
                let scene = scene(eye, look);
                let uploaded = world.work().upload_bytes;
                let t0 = Instant::now();
                let list = path.update(world, eye);
                let lod = t0.elapsed().as_secs_f64() * 1e3;
                let upload = world.work().upload_bytes - uploaded;
                let t1 = Instant::now();
                renderer.prepare(path.viewport(), world, &scene, &list);
                let prepare = t1.elapsed().as_secs_f64() * 1e3;
                let n = path.viewport().timestamp_queries();
                let fits = next + n <= queries;
                let t2 = Instant::now();
                let mut encoder = device.create_command_encoder(&Default::default());
                let stamps = query_set
                    .as_ref()
                    .filter(|_| fits)
                    .map(|query_set| FrameTimestamps {
                        query_set,
                        first: next,
                    });
                renderer.encode(&mut encoder, path.viewport(), world, &view, stamps);
                if let (true, Some(query_set)) = (i + 1 == batch.len(), &query_set) {
                    let used = if fits { next + n } else { next };
                    encoder.resolve_query_set(query_set, 0..used.max(2), &resolve, 0);
                    encoder.copy_buffer_to_buffer(
                        &resolve,
                        0,
                        &readback,
                        0,
                        u64::from(queries) * 8,
                    );
                }
                let buffer = encoder.finish();
                let encode = t2.elapsed().as_secs_f64() * 1e3;
                queue.submit([buffer]);
                spans.push(fits.then_some((next, n)));
                if fits {
                    next += n;
                }
                let resident = path.resident();
                timing.lod.push(lod);
                timing.prepare.push(prepare);
                timing.encode.push(encode);
                timing.upload.push(upload as f64);
                timing.resident.push(resident as f64);
                cpu.push(lod + prepare + encode);
                rows.push(format!(
                    "{label},{repeat},{frame},{lod:.4},{prepare:.4},{encode:.4}"
                ));
                tail.push(format!("{upload},{resident}"));
            }
            let ticks: Vec<u64> = if query_set.is_some() {
                bytemuck::cast_slice(&read(device, &readback)).to_vec()
            } else {
                device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll");
                Vec::new()
            };
            for ((span, row), tail) in spans.into_iter().zip(rows).zip(tail) {
                let ms = span.and_then(|(first, n)| {
                    let f = ticks.get(first as usize..(first + n) as usize)?;
                    let sum: u64 = f
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[b, e]| e.wrapping_sub(*b))
                        .sum();
                    Some(sum as f64 * period / 1e6)
                });
                let gpu = ms.map_or(String::new(), |ms| format!("{ms:.4}"));
                writeln!(csv, "{row},{gpu},{tail}").expect("csv");
                if let Some(ms) = ms {
                    gpu_ms.push(ms);
                }
            }
        }
        timing.repeat_cpu_p50.push(percentile(&cpu, 0.5));
        timing.repeat_gpu_p50.push(percentile(&gpu_ms, 0.5));
        timing.cpu.extend(cpu);
        timing.gpu.extend(gpu_ms);
    }
    timing
}
