//! Dynamic render resolution (#203): a controller that picks a
//! [`Viewport::set_render_scale`](crate::renderer::Viewport::set_render_scale) from measured frame
//! times, holding a target with explicit bounds, a dead band (hysteresis) and a cooldown between
//! changes. It is plain arithmetic over the times it is given, so a trace of times always gives
//! the same scales; the renderer never measures or changes the scale by itself.
//!
//! Feed it the GPU time of each frame (`Headless::gpu_frame_times`, or the browser's timestamp
//! queries) or, where that is not available, the frame interval. A frame bound by the CPU does not
//! get cheaper at a lower scale, so a CPU-bound game should feed its GPU time or not use it.
//!
//! ```
//! use render_engine::render_scale::{RenderScaleConfig, RenderScaleController};
//!
//! let mut control = RenderScaleController::new(RenderScaleConfig {
//!     target_ms: 12.0,
//!     ..RenderScaleConfig::default()
//! });
//! // Each frame, with the last frame's GPU time:
//! let scale = control.update(15.5);
//! // viewport.set_render_scale(&renderer, scale);
//! # assert_eq!(scale, 1.0); // still warming up
//! ```

/// Bounds and pacing of a [`RenderScaleController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderScaleConfig {
    /// The lowest scale it picks, at least
    /// [`MIN_RENDER_SCALE`](crate::renderer::MIN_RENDER_SCALE).
    pub min: f32,
    /// The highest scale it picks, at most 1; also where it starts.
    pub max: f32,
    /// Frame time to hold, in milliseconds.
    pub target_ms: f32,
    /// Share of `target_ms` on either side within which the scale stays: it drops above
    /// `target_ms · (1 + hysteresis)` and rises below `target_ms · (1 − hysteresis)`.
    pub hysteresis: f32,
    /// Frames after a change before the next one may happen.
    pub cooldown_frames: u32,
    /// Frames the average of frame times spans (an exponential average of that length), and
    /// how many it waits for after a start or a change before acting.
    pub smoothing_frames: u32,
    /// Quantization step for candidate scales. Bounds may fall between steps.
    pub step: f32,
    /// The largest rise per change: it drops as far as the frame time asks but climbs back in
    /// steps of at most this.
    pub max_rise: f32,
}

impl Default for RenderScaleConfig {
    /// Between half and full resolution, holding 15 ms (60 Hz with a 10 % margin), within ±10 %,
    /// averaging 15 frames and waiting 30 after each change, in steps of 0.05, rising at most 0.1
    /// at a time.
    fn default() -> Self {
        Self {
            min: 0.5,
            max: 1.0,
            target_ms: 15.0,
            hysteresis: 0.1,
            cooldown_frames: 30,
            smoothing_frames: 15,
            step: 0.05,
            max_rise: 0.1,
        }
    }
}

/// Picks a render scale per frame from frame times ([`RenderScaleConfig`]).
#[derive(Clone, Debug)]
pub struct RenderScaleController {
    config: RenderScaleConfig,
    scale: f32,
    fixed: Option<f32>,
    /// The average frame time at the current scale, and how many frames it holds.
    average: f32,
    samples: u32,
    /// Exponential averaging weight for the configured smoothing window.
    weight: f32,
    cooldown: u32,
}

#[cfg(test)]
std::thread_local! {
    static QUANTIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl RenderScaleController {
    /// Starts at `config.max`.
    pub fn new(config: RenderScaleConfig) -> Self {
        let min = config.min.clamp(crate::renderer::MIN_RENDER_SCALE, 1.0);
        let config = RenderScaleConfig {
            min,
            max: config.max.clamp(min, 1.0),
            step: config.step.max(0.001),
            ..config
        };
        Self {
            scale: config.max,
            config,
            fixed: None,
            average: 0.0,
            samples: 0,
            weight: 2.0 / (config.smoothing_frames.max(1) as f32 + 1.0),
            cooldown: 0,
        }
    }

    pub fn config(&self) -> RenderScaleConfig {
        self.config
    }

    /// The scale to render the next frame at.
    pub fn scale(&self) -> f32 {
        self.fixed.unwrap_or(self.scale)
    }

    /// Holds the scale at `scale` (clamped to the configured bounds) whatever the frame times,
    /// or with `None` lets the controller pick again, from where it was.
    pub fn set_fixed(&mut self, scale: Option<f32>) {
        self.fixed = scale.map(|s| s.clamp(self.config.min, self.config.max));
    }

    /// Forgets the frame times measured so far: after a resize, a device pixel ratio change or
    /// anything else that changes what a frame costs. The scale stays.
    pub fn reset(&mut self) {
        self.average = 0.0;
        self.samples = 0;
        self.cooldown = 0;
    }

    /// Takes the last frame's time in milliseconds and returns the scale for the next frame.
    /// Times that are not finite and positive are ignored.
    pub fn update(&mut self, frame_ms: f32) -> f32 {
        if self.fixed.is_some() || !(frame_ms.is_finite() && frame_ms > 0.0) {
            return self.scale();
        }
        let c = self.config;
        self.average = if self.samples == 0 {
            frame_ms
        } else {
            self.average + self.weight * (frame_ms - self.average)
        };
        self.samples = self.samples.saturating_add(1);
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return self.scale;
        }
        if self.samples < c.smoothing_frames {
            return self.scale;
        }
        let over_budget = self.average > c.target_ms * (1.0 + c.hysteresis);
        let can_change = if over_budget {
            self.scale > c.min
        } else {
            self.scale < c.max && self.average < c.target_ms * (1.0 - c.hysteresis)
        };
        if !can_change {
            return self.scale;
        }
        // A frame's cost follows its pixels: the square of the scale.
        let wanted = self.scale * (c.target_ms / self.average).sqrt();
        let next = if over_budget {
            self.quantize(wanted).min(self.scale - c.step)
        } else {
            let rise = wanted.min(self.scale + c.max_rise);
            if rise >= c.max {
                c.max
            } else {
                // A drop from an unaligned maximum can leave the current scale between steps.
                self.quantize(rise).max(self.scale)
            }
        }
        .clamp(c.min, c.max);
        if (next - self.scale).abs() >= c.step * 0.5 {
            self.scale = next;
            self.cooldown = c.cooldown_frames;
            self.samples = 0;
        }
        self.scale
    }

    /// `scale` down to a multiple of the step (with a little slack for rounding).
    fn quantize(&self, scale: f32) -> f32 {
        #[cfg(test)]
        QUANTIZATIONS.set(QUANTIZATIONS.get() + 1);
        let step = self.config.step;
        (scale / step + 1e-4).floor() * step
    }
}

/// Timestamp queries a frame may use: more passes than this (many shadowed lights) go untimed.
const TIMER_QUERIES: u32 = 64;
/// Frames in flight at once: a measurement arrives a few frames after its frame.
const TIMER_SLOTS: usize = 4;

const FREE: u8 = 0;
const ENCODED: u8 = 1;
const MAPPING: u8 = 2;
const READY: u8 = 3;
const FAILED: u8 = 4;

/// Live GPU time of rendered frames, for a [`RenderScaleController`], natively and in the
/// browser: each frame's passes write timestamps ([`Renderer::encode`]'s
/// [`FrameTimestamps`](crate::renderer::FrameTimestamps)), read back without waiting, so a
/// measurement arrives a few frames late and a frame is skipped while every slot is in flight.
/// Needs `TIMESTAMP_QUERY`.
///
/// ```no_run
/// # use render_engine::{render_scale::*, renderer::{Renderer, Viewport}, scene::Scene, world::World, wgpu};
/// # fn frame(renderer: &Renderer, viewport: &mut Viewport, world: &World, scene: &Scene,
/// #     target: &wgpu::TextureView, timer: &mut GpuFrameTimer, control: &mut RenderScaleController) {
/// renderer.prepare(viewport, world, scene, &[]);
/// let mut encoder = renderer.device().create_command_encoder(&Default::default());
/// renderer.encode(&mut encoder, viewport, world, target, timer.begin(viewport));
/// timer.end(&mut encoder);
/// renderer.queue().submit([encoder.finish()]);
/// timer.submitted();
/// if let Some(gpu_ms) = timer.poll(renderer.device()) {
///     viewport.set_render_scale(renderer, control.update(gpu_ms));
/// }
/// # }
/// ```
///
/// [`Renderer::encode`]: crate::renderer::Renderer::encode
pub struct GpuFrameTimer {
    slots: Vec<TimerSlot>,
    /// Nanoseconds per timestamp tick.
    period: f32,
    /// The slot the frame being encoded writes, if any.
    current: Option<usize>,
    frames: u64,
}

struct TimerSlot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: std::sync::Arc<std::sync::atomic::AtomicU8>,
    queries: u32,
    frame: u64,
}

impl GpuFrameTimer {
    /// `None` without `TIMESTAMP_QUERY` on the renderer's device.
    pub fn new(renderer: &crate::renderer::Renderer) -> Option<Self> {
        let device = renderer.device();
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let bytes = u64::from(TIMER_QUERIES) * 8;
        let slots = (0..TIMER_SLOTS)
            .map(|_| TimerSlot {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("frame timer"),
                    ty: wgpu::QueryType::Timestamp,
                    count: TIMER_QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame timer resolve"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("frame timer readback"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Default::default(),
                queries: 0,
                frame: 0,
            })
            .collect();
        Some(Self {
            slots,
            period: renderer.queue().get_timestamp_period(),
            current: None,
            frames: 0,
        })
    }

    /// The timestamps for the frame about to be encoded into `viewport`, or `None` when every
    /// slot is still in flight or the frame has more passes than the timer holds.
    pub fn begin(
        &mut self,
        viewport: &crate::renderer::Viewport,
    ) -> Option<crate::renderer::FrameTimestamps<'_>> {
        use std::sync::atomic::Ordering;
        self.frames += 1;
        self.current = None;
        let queries = viewport.timestamp_queries();
        if queries > TIMER_QUERIES {
            return None;
        }
        let i = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == FREE)?;
        let slot = &mut self.slots[i];
        slot.queries = queries;
        slot.frame = self.frames;
        self.current = Some(i);
        Some(crate::renderer::FrameTimestamps {
            query_set: &self.slots[i].query_set,
            first: 0,
        })
    }

    /// Records the copy of this frame's timestamps, after [`Renderer::encode`] into `encoder`.
    ///
    /// [`Renderer::encode`]: crate::renderer::Renderer::encode
    pub fn end(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(i) = self.current else { return };
        let slot = &self.slots[i];
        let bytes = u64::from(slot.queries) * 8;
        encoder.resolve_query_set(&slot.query_set, 0..slot.queries, &slot.resolve, 0);
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, bytes);
        slot.state
            .store(ENCODED, std::sync::atomic::Ordering::Release);
    }

    /// Starts reading this frame's timestamps back, after the encoder is submitted.
    pub fn submitted(&mut self) {
        use std::sync::atomic::Ordering;
        let Some(i) = self.current.take() else { return };
        let slot = &self.slots[i];
        if slot.state.load(Ordering::Acquire) != ENCODED {
            return;
        }
        slot.state.store(MAPPING, Ordering::Release);
        let state = slot.state.clone();
        slot.readback
            .slice(..u64::from(slot.queries) * 8)
            .map_async(wgpu::MapMode::Read, move |r| {
                state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
            });
    }

    /// The GPU time of the newest frame measured since the last call, in milliseconds: the sum
    /// of its passes' spans. Polls `device` without waiting (natively the read-back callbacks
    /// run then; in the browser they run on their own).
    pub fn poll(&mut self, device: &wgpu::Device) -> Option<f32> {
        use std::sync::atomic::Ordering;
        let _ = device.poll(wgpu::PollType::Poll);
        let mut ready = arrayvec::ArrayVec::<_, TIMER_SLOTS>::new();
        for slot in &self.slots {
            match slot.state.load(Ordering::Acquire) {
                READY => ready.push(slot),
                FAILED => slot.state.store(FREE, Ordering::Release),
                _ => {}
            }
        }
        // Recycle every completed mapping, but read older timestamps only if a newer
        // mapping could not be read. Completions need not follow the physical slot order.
        ready.sort_unstable_by_key(|slot| std::cmp::Reverse(slot.frame));
        let mut newest = None;
        for slot in ready {
            if newest.is_none() {
                let range = ..u64::from(slot.queries) * 8;
                if let Ok(bytes) = slot.readback.slice(range).get_mapped_range() {
                    let ticks: &[u64] = bytemuck::cast_slice(&bytes);
                    let total: f32 = ticks
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[begin, end]| {
                            #[cfg(test)]
                            timer_work::SPANS.set(timer_work::SPANS.get() + 1);
                            end.saturating_sub(*begin) as f32
                        })
                        .sum();
                    newest = Some(total * self.period / 1e6);
                }
            }
            slot.readback.unmap();
            slot.state.store(FREE, Ordering::Release);
        }
        newest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scene whose GPU time is `fixed_ms` plus `pixel_ms` at full resolution, scaled by the
    /// pixels, with a deterministic ±`noise` wobble.
    fn run(
        control: &mut RenderScaleController,
        frames: usize,
        fixed_ms: f32,
        pixel_ms: impl Fn(usize) -> f32,
        noise: f32,
    ) -> Vec<f32> {
        (0..frames)
            .map(|f| {
                let s = control.scale();
                let wobble = noise * ((f * 7919 % 13) as f32 / 6.0 - 1.0);
                control.update(fixed_ms + pixel_ms(f) * s * s + wobble)
            })
            .collect()
    }

    fn changes(scales: &[f32]) -> Vec<usize> {
        scales
            .windows(2)
            .enumerate()
            .filter(|(_, w)| w[0] != w[1])
            .map(|(i, _)| i + 1)
            .collect()
    }

    #[test]
    fn quantization_work_follows_available_scale_changes() {
        use serde_json::json;
        let config = RenderScaleConfig {
            step: 0.125,
            max_rise: 0.5,
            smoothing_frames: 1,
            cooldown_frames: 0,
            ..Default::default()
        };
        for frames in [16, 256, 4096] {
            let count = |prime: f32, trace: [f32; 2]| {
                let mut control = RenderScaleController::new(config);
                control.update(prime);
                QUANTIZATIONS.set(0);
                let mut changes = 0;
                for sample in trace.into_iter().cycle().take(frames) {
                    let before = control.scale();
                    changes += usize::from(control.update(sample) != before);
                }
                (QUANTIZATIONS.get(), changes)
            };
            let upper = count(5.0, [5.0; 2]);
            let lower = count(60.0, [60.0; 2]);
            let band = count(25.0, [14.5, 15.5]);
            let moving = count(15.0, [60.0, 6.0]);
            crate::work_evidence::record(
                "render-scale-decisions",
                json!({"frames":frames}),
                json!({
                    "upper_quantizations":upper.0, "lower_quantizations":lower.0,
                    "in_band_quantizations":band.0, "moving_quantizations":moving.0,
                }),
            );
            assert_eq!(upper, (0, 0));
            assert_eq!(lower, (0, 0));
            assert_eq!(band, (0, 0));
            assert_eq!(moving, (frames, frames));
        }
    }

    #[test]
    fn a_heavy_scene_drops_to_the_target_and_settles() {
        let mut control = RenderScaleController::new(RenderScaleConfig::default());
        // 25 ms at full resolution: about 0.75 holds 15 ms.
        let scales = run(&mut control, 600, 1.0, |_| 24.0, 0.5);
        let last = *scales.last().unwrap();
        assert!((0.7..=0.8).contains(&last), "{last}");
        let frame = 1.0 + 24.0 * last * last;
        assert!(frame <= 15.0 * 1.1, "{frame} ms");
        // Settled: nothing changes over the last 300 frames, though the times wobble.
        assert!(changes(&scales[300..]).is_empty(), "{:?}", changes(&scales));
    }

    #[test]
    fn changes_wait_for_the_cooldown_and_stay_within_the_bounds() {
        let config = RenderScaleConfig {
            min: 0.6,
            ..RenderScaleConfig::default()
        };
        let mut control = RenderScaleController::new(config);
        // Far too heavy for any scale: it bottoms out at the minimum.
        let scales = run(&mut control, 400, 1.0, |_| 200.0, 0.0);
        assert_eq!(*scales.last().unwrap(), 0.6);
        assert!(scales.iter().all(|s| (0.6..=1.0).contains(s)));
        let at = changes(&scales);
        for pair in at.windows(2) {
            assert!(
                pair[1] - pair[0] > config.cooldown_frames as usize,
                "{at:?}"
            );
        }
        // Nothing before a full average: the first change answers the 15th frame (index 14).
        assert!(at[0] + 1 >= config.smoothing_frames as usize, "{at:?}");
    }

    #[test]
    fn a_lighter_scene_climbs_back_in_small_steps() {
        let mut control = RenderScaleController::new(RenderScaleConfig::default());
        // Heavy for 300 frames, then light.
        let scales = run(
            &mut control,
            900,
            1.0,
            |f| if f < 300 { 40.0 } else { 6.0 },
            0.0,
        );
        let low = scales[299];
        assert!(low < 0.7, "{low}");
        assert_eq!(*scales.last().unwrap(), 1.0);
        for w in scales[300..].windows(2) {
            assert!(w[1] - w[0] <= 0.1 + 1e-6, "rose by {}", w[1] - w[0]);
        }
    }

    #[test]
    fn a_frame_within_the_band_changes_nothing() {
        let mut control = RenderScaleController::new(RenderScaleConfig::default());
        // 14–16 ms at full resolution, within ±10 % of 15.
        let scales = run(&mut control, 500, 0.0, |_| 15.0, 1.0);
        assert!(scales.iter().all(|&s| s == 1.0));
    }

    #[test]
    fn config_reports_the_bounds_and_step_used_for_decisions() {
        let control = RenderScaleController::new(RenderScaleConfig {
            min: 0.0,
            max: 2.0,
            step: 0.0,
            ..Default::default()
        });
        let config = control.config();
        assert_eq!(config.min, crate::renderer::MIN_RENDER_SCALE);
        assert_eq!(config.max, control.scale());
        assert_eq!(config.max, 1.0);
        assert_eq!(config.step, 0.001);
    }

    #[test]
    fn invalid_and_fixed_samples_do_not_advance_the_adaptive_trace() {
        let config = RenderScaleConfig {
            smoothing_frames: 2,
            cooldown_frames: 3,
            step: 0.125,
            max_rise: 0.25,
            ..Default::default()
        };
        let mut controller = RenderScaleController::new(config);
        for (ms, scale) in [
            (60.0, 1.0),
            (f32::NAN, 1.0),
            (60.0, 0.5),
            (5.0, 0.5),
            (5.0, 0.5),
            (5.0, 0.5),
            (5.0, 0.75),
        ] {
            assert_eq!(controller.update(ms), scale);
        }
        controller.set_fixed(Some(0.0));
        controller.reset();
        assert_eq!(controller.update(60.0), config.min);
        controller.set_fixed(None);
        assert_eq!(controller.scale(), 0.75);
        assert_eq!(controller.update(5.0), 0.75);
        assert_eq!(controller.update(5.0), 1.0);
    }

    #[test]
    fn fast_frames_never_round_an_unaligned_scale_down() {
        let config = RenderScaleConfig {
            min: 0.25,
            max: 0.94,
            step: 0.25,
            max_rise: 0.25,
            cooldown_frames: 0,
            smoothing_frames: 1,
            ..Default::default()
        };
        let mut controller = RenderScaleController::new(config);
        assert_eq!(controller.config(), config);
        assert_eq!(controller.update(13.4), config.max);
        let reduced = controller.update(17.0);
        assert_eq!(reduced, config.max - config.step);
        assert_eq!(controller.update(13.4), reduced);
        assert_eq!(controller.update(6.0), config.max);
    }

    #[test]
    fn a_long_steady_trace_stays_warm() {
        let mut controller = RenderScaleController::new(RenderScaleConfig {
            smoothing_frames: 4,
            ..Default::default()
        });
        controller.update(15.0);
        controller.samples = u32::MAX;
        assert_eq!(controller.update(15.0), 1.0);
        assert!(controller.update(60.0) < 1.0);
    }

    #[test]
    fn a_fixed_scale_holds_and_releases_where_it_was() {
        let mut control = RenderScaleController::new(RenderScaleConfig::default());
        control.set_fixed(Some(0.3));
        assert_eq!(control.scale(), 0.5, "clamped to the configured minimum");
        let scales = run(&mut control, 200, 1.0, |_| 100.0, 0.0);
        assert!(scales.iter().all(|&s| s == 0.5));
        control.set_fixed(None);
        assert_eq!(control.scale(), 1.0);
    }

    #[test]
    fn the_same_trace_gives_the_same_scales_and_bad_times_are_ignored() {
        let trace = |control: &mut RenderScaleController| {
            run(control, 300, 2.0, |f| 10.0 + (f % 50) as f32 * 0.4, 0.7)
        };
        let a = trace(&mut RenderScaleController::new(RenderScaleConfig::default()));
        let b = trace(&mut RenderScaleController::new(RenderScaleConfig::default()));
        assert_eq!(a, b);
        let mut control = RenderScaleController::new(RenderScaleConfig::default());
        for t in [f32::NAN, f32::INFINITY, 0.0, -3.0] {
            assert_eq!(control.update(t), 1.0);
        }
        control.reset();
        assert_eq!(control.scale(), 1.0);
    }
}

#[cfg(test)]
mod timer_work;
