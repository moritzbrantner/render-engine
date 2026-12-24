//! Offscreen rendering for the oracle, tests and tools: render a scene to RGBA8 pixels and time
//! frames with GPU timestamps.
//!
//! Adapter selection honours the same environment variables as Bevy, so both oracle sides land on
//! the same device: `WGPU_FORCE_FALLBACK_ADAPTER=1` picks a software adapter (lavapipe on Linux)
//! and `WGPU_ADAPTER_NAME` picks an adapter whose name contains the value.

use crate::{
    renderer::{FrameTimestamps, Renderer, Viewport},
    scene::Scene,
    world::{Instance, World},
};

/// The colour format of offscreen frames (tone mapped and sRGB-encoded, like a Bevy image target).
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Untimed frames [`Headless::gpu_frame_times`] renders first, so the GPU leaves its idle clocks.
pub const WARMUP: std::time::Duration = std::time::Duration::from_millis(500);
/// Frames submitted back to back between timestamp readbacks.
const BATCH_FRAMES: u32 = 64;

/// Trace configuration for native workload captures, shared with examples that request a device
/// directly. With `RENDER_SHADER_TRACE_DIR` set, reserve a directory per device under that path.
#[cfg(feature = "shader-trace")]
pub fn shader_trace() -> wgpu::Trace {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DEVICE: AtomicUsize = AtomicUsize::new(0);
    let Some(parent) = std::env::var_os("RENDER_SHADER_TRACE_DIR") else {
        return wgpu::Trace::Off;
    };
    let id = NEXT_DEVICE.fetch_add(1, Ordering::Relaxed);
    let path = std::path::PathBuf::from(parent).join(format!("device-{}-{id}", std::process::id()));
    std::fs::create_dir(&path).expect("create a fresh shader trace device directory");
    wgpu::Trace::Directory(path)
}

#[derive(Debug)]
pub enum Error {
    NoAdapter(String),
    Device(wgpu::RequestDeviceError),
    NoTimestamps,
    Readback(wgpu::BufferAsyncError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoAdapter(why) => write!(f, "no matching GPU adapter: {why}"),
            Error::Device(e) => write!(f, "cannot create device: {e}"),
            Error::NoTimestamps => write!(f, "adapter does not support timestamp queries"),
            Error::Readback(e) => write!(f, "GPU readback failed: {e}"),
        }
    }
}

impl std::error::Error for Error {}

/// A device plus the renderer, rendering into an offscreen texture.
pub struct Headless {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
    /// Everything the adapter offers, whether or not this device enabled it.
    pub adapter_features: wgpu::Features,
    /// How long [`Renderer::new`] took on this device: startup evidence (#245).
    pub renderer_creation: std::time::Duration,
    renderer: Renderer,
    timestamps: bool,
}

/// GPU milliseconds per frame from [`Headless::gpu_frame_times`].
#[derive(Default)]
pub struct FrameTimes {
    /// Every pass, the particle simulation included.
    pub total: Vec<f64>,
    /// The particle simulation pass alone (zero without `particle_dt`).
    pub particles: Vec<f64>,
    /// Per frame, each of the viewport's passes in the order of [`Viewport::pass_labels`].
    pub passes: Vec<Vec<f64>>,
}

/// The GPU storage for one batch. Only queries written by its frames are copied and mapped.
struct TimestampBatch {
    set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    per_frame: u32,
}

impl TimestampBatch {
    fn new(device: &wgpu::Device, per_frame: u32, frames: u32) -> Self {
        let count = per_frame * frames;
        let buffer = |label, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: u64::from(count) * u64::from(wgpu::QUERY_SIZE),
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            set: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("frame timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count,
            }),
            resolve: buffer(
                "timestamp resolve",
                wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            ),
            readback: buffer(
                "timestamp readback",
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            ),
            per_frame,
        }
    }

    fn bytes(&self, frames: u32) -> u64 {
        u64::from(frames * self.per_frame) * u64::from(wgpu::QUERY_SIZE)
    }

    fn resolve(&self, encoder: &mut wgpu::CommandEncoder, frames: u32) {
        encoder.resolve_query_set(&self.set, 0..frames * self.per_frame, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, self.bytes(frames));
    }

    fn read(&self, gpu: &Headless, frames: u32) -> Result<Vec<u8>, Error> {
        gpu.read(self.readback.slice(..self.bytes(frames)))
    }
}

/// One RGBA8 frame, rows top to bottom, sRGB-encoded.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// The one wgpu instance every [`Headless`] in the process shares (#122).
///
/// The Vulkan loader (1.4.341) unloads the drivers without a physical device inside an
/// instance's first `vkEnumeratePhysicalDevices`, without the lock under which
/// `vkSetDebugUtilsObjectNameEXT` (wgpu's object labels in debug builds) walks every instance's
/// driver list. With one instance per context, creating a context while another context
/// names an object crashed in the loader. One instance, enumerated before it is handed out,
/// does that unload once, before any device exists.
///
/// It leaves out the GL backend unless `WGPU_BACKEND` names it (#238). The renderer needs
/// Vulkan, Metal or DX12 natively, and enumerating GL makes the instance's EGL context current
/// on whichever thread selects an adapter. On NVIDIA's driver (595.99) a thread that had it
/// current tears its EGL state down when it exits, under a driver lock that `vkDestroyDevice`
/// on another thread also takes while it joins a driver thread spinning in its own exit:
/// parallel tests, each on its own device, deadlocked there with one thread spinning and the
/// GPU idle.
///
/// The lock serializes adapter selection and device creation on it: with `WGPU_BACKEND=gl`,
/// making the one EGL context current fails with `BadAccess` when two threads do it at once.
///
/// Native only: wgpu's handles are not `Send` on wasm32, so the static does not compile there.
#[cfg(not(target_arch = "wasm32"))]
fn instance() -> std::sync::MutexGuard<'static, wgpu::Instance> {
    static INSTANCE: std::sync::OnceLock<std::sync::Mutex<wgpu::Instance>> =
        std::sync::OnceLock::new();
    INSTANCE
        .get_or_init(|| {
            let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
            descriptor.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
            let instance = wgpu::Instance::new(descriptor);
            pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
            std::sync::Mutex::new(instance)
        })
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

impl Headless {
    /// Native only: in the browser the device comes asynchronously (`render-engine-web`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, Error> {
        Self::without(wgpu::Features::empty())
    }

    /// [`Headless::new`] on a device without `features`, as an adapter that lacks them gives:
    /// for the fallbacks of the opt-in paths.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn without(features: wgpu::Features) -> Result<Self, Error> {
        Self::create(features, None)
    }

    /// [`Headless::new`] with a persistent pipeline cache (#391): the renderer passes it to
    /// every pipeline it creates ([`Renderer::with_pipeline_cache`]), filled from `data` (bytes
    /// an earlier run stored from the cache's `get_data`, keyed by
    /// [`wgpu::util::pipeline_cache_key`] of [`Headless::adapter`]) or empty. Without
    /// `Features::PIPELINE_CACHE` (every backend but Vulkan) there is none, as with
    /// [`Headless::new`].
    ///
    /// # Safety
    ///
    /// As [`create_pipeline_cache`](crate::renderer::create_pipeline_cache).
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(unsafe_code)]
    pub unsafe fn with_pipeline_cache(data: Option<&[u8]>) -> Result<Self, Error> {
        Self::create(wgpu::Features::empty(), Some(data))
    }

    /// A device without `features`, its renderer with a pipeline cache from `cache`'s bytes
    /// when it is `Some`.
    #[cfg(not(target_arch = "wasm32"))]
    fn create(features: wgpu::Features, cache: Option<Option<&[u8]>>) -> Result<Self, Error> {
        let instance = instance();
        let force_fallback_adapter = std::env::var("WGPU_FORCE_FALLBACK_ADAPTER")
            .is_ok_and(|v| !(v.is_empty() || v == "0" || v == "false"));
        let adapter = match std::env::var("WGPU_ADAPTER_NAME") {
            Ok(name) => {
                let name = name.to_lowercase();
                pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
                    .into_iter()
                    .find(|a| a.get_info().name.to_lowercase().contains(&name))
                    .ok_or_else(|| Error::NoAdapter(format!("no adapter named like {name}")))?
            }
            Err(_) => pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter,
                compatible_surface: None,
                apply_limit_buckets: false,
            }))
            .map_err(|e| Error::NoAdapter(e.to_string()))?,
        };
        let offered = adapter.features() - features;
        let timestamps = offered.contains(wgpu::Features::TIMESTAMP_QUERY);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            #[cfg(feature = "shader-trace")]
            trace: shader_trace(),
            label: Some("render-engine headless"),
            // Unclipped shadow-map depth, the sky's dual-source blend and filterable float
            // LUTs (see `Renderer::new`) where the adapter has them, as Bevy enables them, and
            // what the opt-in `Culling::GpuIndirect` and `CutSelection::Gpu` paths need, and
            // Bevy's Rg11b10Ufloat bloom chain (`renderer::bloom_format`), and the adapter's own
            // format features for the ambient occlusion's R16Float storage textures, as Bevy
            // (#232), and a pipeline cache where the backend has one (#391).
            required_features: offered
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::DEPTH_CLIP_CONTROL
                    | wgpu::Features::DUAL_SOURCE_BLENDING
                    | wgpu::Features::FLOAT32_FILTERABLE
                    | wgpu::Features::INDIRECT_FIRST_INSTANCE
                    | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
                    | wgpu::Features::PIPELINE_STATISTICS_QUERY
                    | wgpu::Features::SHADER_EARLY_DEPTH_TEST
                    | wgpu::Features::RG11B10UFLOAT_RENDERABLE
                    | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                    | wgpu::Features::TEXTURE_COMPRESSION_BC
                    | wgpu::Features::PIPELINE_CACHE),
            required_limits: crate::renderer::renderer_limits(&adapter.limits()),
            memory_hints: crate::renderer::memory_hints(),
            ..Default::default()
        }))
        .map_err(Error::Device)?;
        drop(instance);
        let started = std::time::Instant::now();
        // SAFETY: `with_pipeline_cache`'s caller's contract on the bytes.
        #[allow(unsafe_code)]
        let cache =
            cache.and_then(|data| unsafe { crate::renderer::create_pipeline_cache(&device, data) });
        let renderer = Renderer::with_pipeline_cache(&device, &queue, COLOR_FORMAT, cache);
        let renderer_creation = started.elapsed();
        Ok(Self {
            renderer_creation,
            device,
            queue,
            adapter: adapter.get_info(),
            adapter_features: adapter.features(),
            renderer,
            timestamps,
        })
    }

    /// The renderer on this device, for creating a [`World`] and [`Viewport`]s.
    pub fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    pub(crate) fn target(&self, width: u32, height: u32) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Renders one frame of `instances` under `scene` and reads it back, through the same
    /// [`Renderer::prepare`] and [`Renderer::encode`] a windowed consumer calls.
    pub fn render(
        &self,
        viewport: &mut Viewport,
        world: &World,
        scene: &Scene,
        instances: &[Instance],
    ) -> Result<Frame, Error> {
        self.renderer.prepare(viewport, world, scene, instances);
        let (width, height) = viewport.size();
        let target = self.target(width, height);
        let view = target.create_view(&Default::default());
        let row = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: u64::from(row * height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer
            .encode(&mut encoder, viewport, world, &view, None);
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
        self.queue.submit([encoder.finish()]);
        let bytes = self.read(readback.slice(..))?;
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            let start = (y * row) as usize;
            rgba.extend_from_slice(&bytes[start..start + (width * 4) as usize]);
        }
        Ok(Frame {
            width,
            height,
            rgba,
        })
    }

    /// Renders `frames` frames and returns each frame's GPU time in milliseconds: the sum of its
    /// passes' timestamp spans, as Bevy's render diagnostics sum theirs.
    ///
    /// Frames are submitted back to back in batches (one submission per frame, as a game does)
    /// after [`WARMUP`] of untimed frames, so the GPU is at its working clocks. Submitting one
    /// frame and waiting for it lets an idle GPU drop to a lower power state part-way through a
    /// run, which made the same scene time 4× slower from one run to the next. A request for
    /// zero frames skips preparation, simulation and warm-up.
    ///
    /// With `particle_dt`, every frame (timed or not) first steps the world's particles by that
    /// many seconds ([`World::step_particles`]), and the frame's time includes the simulation
    /// pass.
    pub fn gpu_frame_times(
        &self,
        viewport: &mut Viewport,
        world: &mut World,
        scene: &Scene,
        instances: &[Instance],
        frames: usize,
        particle_dt: Option<f32>,
    ) -> Result<FrameTimes, Error> {
        if !self.timestamps {
            return Err(Error::NoTimestamps);
        }
        if frames == 0 {
            return Ok(FrameTimes::default());
        }
        self.renderer.prepare(viewport, world, scene, instances);
        let (width, height) = viewport.size();
        let target = self.target(width, height);
        let view = target.create_view(&Default::default());
        let sim = if particle_dt.is_some() { 2 } else { 0 };
        let per_frame = viewport.timestamp_queries() + sim;
        let batch = (wgpu::QUERY_SET_MAX_QUERIES / per_frame).clamp(1, BATCH_FRAMES);
        let queries =
            TimestampBatch::new(&self.device, per_frame, frames.min(batch as usize) as u32);
        let frame = |world: &mut World, first: Option<u32>| {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let stamps = |offset| {
                first.map(|first| FrameTimestamps {
                    query_set: &queries.set,
                    first: first + offset,
                })
            };
            if let Some(dt) = particle_dt {
                world.step_particles(&mut encoder, dt, stamps(0));
            }
            self.renderer
                .encode(&mut encoder, viewport, world, &view, stamps(sim));
            encoder
        };

        let warmup = std::time::Instant::now();
        while warmup.elapsed() < WARMUP {
            for _ in 0..batch {
                self.queue.submit([frame(world, None).finish()]);
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }

        let period = f64::from(self.queue.get_timestamp_period());
        let mut times = FrameTimes {
            total: Vec::with_capacity(frames),
            particles: Vec::with_capacity(frames),
            passes: Vec::with_capacity(frames),
        };
        while times.total.len() < frames {
            let n = (frames - times.total.len()).min(batch as usize) as u32;
            for f in 0..n {
                let mut encoder = frame(world, Some(f * per_frame));
                if f + 1 == n {
                    queries.resolve(&mut encoder, n);
                }
                self.queue.submit([encoder.finish()]);
            }
            let bytes = queries.read(self, n)?;
            let ticks: &[u64] = bytemuck::cast_slice(&bytes);
            for f in ticks.chunks_exact(per_frame as usize) {
                let spans: u64 = f
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[b, e]| e.wrapping_sub(*b))
                    .sum();
                let particles = if sim > 0 { f[1].wrapping_sub(f[0]) } else { 0 };
                times.total.push(spans as f64 * period / 1e6);
                times.particles.push(particles as f64 * period / 1e6);
                times.passes.push(
                    f[sim as usize..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[b, e]| e.wrapping_sub(*b) as f64 * period / 1e6)
                        .collect(),
                );
            }
        }
        Ok(times)
    }

    /// Measures `frames` frames for calibration ([`crate::calibration`], #211): each frame
    /// prepares `instances` under `scene` and is encoded and submitted, timed on the CPU
    /// (`prepare`, `encode` with `finish`, `submit`) and, where the device has timestamps, by
    /// its passes' GPU time, both for the same frame. Frames go back to back in batches after
    /// [`WARMUP`], as [`Self::gpu_frame_times`] does; without timestamps each sample's
    /// `gpu_ms` is `None`. Zero frames skips preparation and warm-up.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn calibration_frames(
        &self,
        viewport: &mut Viewport,
        world: &World,
        scene: &Scene,
        instances: &[Instance],
        frames: usize,
    ) -> Result<Vec<crate::calibration::FrameSample>, Error> {
        use std::time::Instant;
        if frames == 0 {
            return Ok(Vec::new());
        }
        self.renderer.prepare(viewport, world, scene, instances);
        let (width, height) = viewport.size();
        let target = self.target(width, height);
        let view = target.create_view(&Default::default());
        let per_frame = viewport.timestamp_queries();
        let batch = (wgpu::QUERY_SET_MAX_QUERIES / per_frame.max(1)).clamp(1, BATCH_FRAMES);
        // A prepared frame can gain or lose passes (staggered shadows, water reflections or
        // sky filtering). Frames with the same query count share a set, in submission order.
        struct Group {
            timestamps: TimestampBatch,
            samples: Vec<usize>,
        }
        let submit =
            |viewport: &Viewport, stamps: Option<FrameTimestamps<'_>>, resolve: &[Group]| {
                let mut encoder = self.device.create_command_encoder(&Default::default());
                self.renderer
                    .encode(&mut encoder, viewport, world, &view, stamps);
                for group in resolve.iter().filter(|g| !g.samples.is_empty()) {
                    group
                        .timestamps
                        .resolve(&mut encoder, group.samples.len() as u32);
                }
                self.queue.submit([encoder.finish()]);
            };

        let warmup = Instant::now();
        while warmup.elapsed() < WARMUP {
            for _ in 0..batch {
                self.renderer.prepare(viewport, world, scene, instances);
                submit(viewport, None, &[]);
            }
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        }

        let period = f64::from(self.queue.get_timestamp_period());
        let mut samples = Vec::with_capacity(frames);
        let mut groups: Vec<Group> = Vec::new();
        while samples.len() < frames {
            let n = (frames - samples.len()).min(batch as usize) as u32;
            for f in 0..n {
                let start = Instant::now();
                self.renderer.prepare(viewport, world, scene, instances);
                let prepare = start.elapsed();
                let slot = self.timestamps.then(|| {
                    let needed = viewport.timestamp_queries();
                    let at = groups
                        .iter()
                        .position(|g| {
                            g.timestamps.per_frame == needed
                                && (g.samples.len() as u32) < g.timestamps.set.count() / needed
                        })
                        .unwrap_or_else(|| {
                            let capacity = n.min(wgpu::QUERY_SET_MAX_QUERIES / needed);
                            groups.push(Group {
                                timestamps: TimestampBatch::new(&self.device, needed, capacity),
                                samples: Vec::new(),
                            });
                            groups.len() - 1
                        });
                    let first = groups[at].samples.len() as u32 * needed;
                    groups[at].samples.push(samples.len());
                    (at, first)
                });
                let stamps = slot.map(|(at, first)| FrameTimestamps {
                    query_set: &groups[at].timestamps.set,
                    first,
                });
                let start = Instant::now();
                submit(viewport, stamps, if f + 1 == n { &groups } else { &[] });
                samples.push(crate::calibration::FrameSample {
                    cpu_ms: (prepare + start.elapsed()).as_secs_f32() * 1e3,
                    gpu_ms: None,
                });
            }
            if groups.is_empty() {
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            }
            for group in groups.iter_mut().filter(|g| !g.samples.is_empty()) {
                let bytes = group.timestamps.read(self, group.samples.len() as u32)?;
                let ticks: &[u64] = bytemuck::cast_slice(&bytes);
                for (i, frame) in group
                    .samples
                    .drain(..)
                    .zip(ticks.chunks_exact(group.timestamps.per_frame as usize))
                {
                    let spans: u64 = frame
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[b, e]| e.wrapping_sub(*b))
                        .sum();
                    samples[i].gpu_ms = Some((spans as f64 * period / 1e6) as f32);
                }
            }
        }
        Ok(samples)
    }

    pub(crate) fn read(&self, slice: wgpu::BufferSlice<'_>) -> Result<Vec<u8>, Error> {
        let result = std::sync::Arc::new(std::sync::Mutex::new(None));
        let sent = result.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            *sent.lock().expect("readback result") = Some(r);
        });
        crate::readback::poll_until(&self.device, || {
            result.lock().expect("readback result").is_some()
        });
        let mapped = result.lock().expect("readback result").take();
        mapped
            .expect("polled until mapped")
            .map_err(Error::Readback)?;
        let bytes = slice.get_mapped_range().expect("buffer is mapped").to_vec();
        slice.buffer().unmap();
        Ok(bytes)
    }
}
