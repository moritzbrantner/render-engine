//! Water reflections of water the camera hardly sees (#301, #357, `WaterReflections::skip_hidden`):
//! the main pass's water part wraps each water draw in an occlusion query, so it counts the
//! samples of that water which pass the opaque scene's depth test, read back a few frames later
//! without waiting. Each query knows the planes its draw's surfaces lie on; a plane's samples
//! over the frame's are the share of the frame its water covers. A plane whose share is zero
//! (hidden water) or under `min_coverage` (a sliver past a roof or fence) draws no reflection
//! pass, unless it covered `min_coverage` within the last [`HOLD`] frames.
//!
//! The counts are mapped two `prepare`s after the frame that wrote them, by which time the
//! consumer has submitted it, and carry that frame's number, so a frame encoded but never
//! submitted reads as no count rather than as hidden water. A plane with no count yet (new, or
//! older than [`MAX_AGE`] frames) draws. A share counted a few frames ago is scaled by how much
//! the plane's projected bounds grew or shrank since, so water turning into view draws at once.
//!
//! Only Vulkan counts samples: wgpu asks Metal, D3D12 and GL for a boolean (any sample passed),
//! so there a plane is skipped only when hidden, and a count of exactly 1 (what a non-precise
//! Vulkan driver may return for any number) is taken as seen.
//!
//! Not on a browser's WebGPU (#317, [`Occlusion::supported`]): wgpu drops the pass's query
//! set there, so every plane draws.

use super::viewport::Draw;
use crate::cull::Obb;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

/// Water draws counted per frame; a plane with water in the draws after them is not skipped.
pub(super) const QUERIES: u32 = 64;
/// Planes counted per frame (bits of a query's planes); the rest draw.
const PLANES: usize = 64;
/// Frames whose counts are in flight at once.
const SLOTS: usize = 4;
/// How old (frames) the newest counts may be and still skip a plane.
pub(super) const MAX_AGE: u64 = 8;
/// Prepares between a frame's encoding and mapping its counts.
const MAP_DELAY: u64 = 2;
/// Frames a plane whose water covered `min_coverage` keeps drawing while its share is smaller
/// (but not zero): the reflection does not pop off as a lake slides out of view or a figure
/// walks past, nor flicker about the threshold.
pub(super) const HOLD: u64 = 30;

const FREE: u8 = 0;
const RESERVED: u8 = 1;
const ENCODED: u8 = 2;
const MAPPING: u8 = 3;
const READY: u8 = 4;
const FAILED: u8 = 5;

/// One frame's counts: the queries, where they resolve and are read back (the frame's number
/// after the counts), the planes counted and which of them each query's draw holds.
struct Slot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    tally: Tally,
}

/// What a frame's queries count: the planes, which of them each query's draw holds, and the
/// frame's samples.
#[derive(Default)]
struct Tally {
    /// Per plane: its height and the share of the frame its surfaces' bounds cover.
    planes: Vec<(f32, f32)>,
    /// Per query: the planes (bits of `planes`) its draw's instances lie on.
    queries: Vec<u64>,
    /// Planes with water in a draw past [`QUERIES`]: seen, by how much unknown.
    uncounted: u64,
    /// The frame's samples: render pixels times MSAA samples.
    samples: u64,
}

/// A plane's count: its height, its bounds' share of the frame when counted, and the share of
/// the frame's samples its water covered (`None`: seen, by how much unknown).
#[derive(Clone, Copy, Debug)]
struct Counted {
    height: f32,
    bounds: f32,
    share: Option<f32>,
}

/// A viewport's occlusion counts of its reflection planes' water.
pub(super) struct Occlusion {
    slots: Vec<Slot>,
    /// Prepares so far.
    frame: u64,
    /// Whether the queries count samples (Vulkan) rather than say whether any passed.
    counting: bool,
    /// The slot this frame's queries write, and the planes' tolerance.
    current: Option<usize>,
    tolerance: f32,
    /// This frame's counted water draws: their place in the viewport's draws and their query,
    /// by place.
    draws: Vec<(usize, u32)>,
    /// The newest counts read back: their frame and planes.
    latest: Option<(u64, Vec<Counted>)>,
    /// Per plane height: the last frame its water covered `min_coverage` (for [`HOLD`]).
    enough: Vec<(f32, u64)>,
}

/// The bytes of a slot's results: a count per query, then the frame's number.
const RESULT_BYTES: u64 = (QUERIES as u64 + 1) * 8;

impl Occlusion {
    /// Whether `device` can count: not on a browser's WebGPU (#317), where wgpu (30, and its
    /// trunk in December 2026) never passes a render pass's `occlusion_query_set` on to the
    /// browser, so every occlusion query would fail validation and void the frame's commands.
    /// There every plane draws, as with `skip_hidden` off.
    pub(super) fn supported(device: &wgpu::Device) -> bool {
        device.adapter_info().backend != wgpu::Backend::BrowserWebGpu
    }

    pub(super) fn new(device: &wgpu::Device) -> Self {
        let slots = (0..SLOTS)
            .map(|_| Slot {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("water occlusion"),
                    ty: wgpu::QueryType::Occlusion,
                    count: QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water occlusion"),
                    size: RESULT_BYTES,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                readback: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("water occlusion readback"),
                    size: RESULT_BYTES,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(FREE)),
                frame: 0,
                tally: Tally::default(),
            })
            .collect();
        Self {
            slots,
            frame: 0,
            counting: device.adapter_info().backend == wgpu::Backend::Vulkan,
            current: None,
            tolerance: 0.0,
            draws: Vec::new(),
            latest: None,
            enough: Vec::new(),
        }
    }

    /// At the start of a frame's `prepare`: takes in the counts read back, maps those encoded
    /// [`MAP_DELAY`] prepares ago and frees a slot the last frame reserved but did not encode.
    /// Polls `device` without waiting (natively the read-back callbacks run then).
    pub(super) fn read(&mut self, device: &wgpu::Device) {
        self.frame += 1;
        self.current = None;
        self.draws.clear();
        let _ = device.poll(wgpu::PollType::Poll);
        let counting = self.counting;
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                READY => {
                    let counts =
                        slot.readback
                            .slice(..)
                            .get_mapped_range()
                            .ok()
                            .and_then(|bytes| {
                                let words: &[u64] = bytemuck::cast_slice(&bytes);
                                // Only what the frame's submitted commands copied.
                                (words[QUERIES as usize] == slot.frame).then(|| {
                                    slot.tally
                                        .counted(&words[..slot.tally.queries.len()], counting)
                                })
                            });
                    slot.readback.unmap();
                    slot.state.store(FREE, Ordering::Release);
                    if let Some(counts) = counts
                        && self.latest.as_ref().is_none_or(|(f, _)| slot.frame > *f)
                    {
                        self.latest = Some((slot.frame, counts));
                    }
                }
                FAILED | RESERVED => slot.state.store(FREE, Ordering::Release),
                ENCODED if slot.frame + MAP_DELAY <= self.frame => {
                    slot.state.store(MAPPING, Ordering::Release);
                    let state = slot.state.clone();
                    slot.readback
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |r| {
                            state.store(if r.is_ok() { READY } else { FAILED }, Ordering::Release);
                        });
                }
                _ => {}
            }
        }
        let frame = self.frame;
        self.enough.retain(|&(_, f)| f + HOLD >= frame);
    }

    /// Whether the plane at `height` (within `tolerance`), whose surfaces' bounds now cover
    /// `bounds` of the frame, draws its reflection: not when the newest counts (within
    /// [`MAX_AGE`] frames) saw none of its water, or saw it cover less than `min_share` of the
    /// frame's samples (scaled by how its bounds changed since) and it has not covered
    /// `min_share` within [`HOLD`] frames. A plane without a count draws.
    pub(super) fn draws(
        &mut self,
        height: f32,
        tolerance: f32,
        bounds: f32,
        min_share: f32,
    ) -> bool {
        let Some((frame, counts)) = &self.latest else {
            return true;
        };
        if self.frame > frame + MAX_AGE {
            return true;
        }
        let mut share: Option<f32> = None;
        for c in counts
            .iter()
            .filter(|c| (c.height - height).abs() <= tolerance)
        {
            let Some(s) = c.share else { return true };
            // The water's share of its bounds is taken to hold while the bounds change.
            let grown = if c.bounds > 0.0 {
                bounds / c.bounds
            } else {
                1.0
            };
            share = Some(share.unwrap_or(0.0).max(s * grown));
        }
        let Some(share) = share else {
            return true;
        };
        if share <= 0.0 {
            return false;
        }
        let enough = self
            .enough
            .iter_mut()
            .find(|(h, _)| (h - height).abs() <= tolerance);
        if share >= min_share {
            match enough {
                Some(e) => *e = (height, self.frame),
                None => self.enough.push((height, self.frame)),
            }
            return true;
        }
        enough.is_some_and(|&mut (_, f)| f + HOLD >= self.frame)
    }

    /// This frame's planes to count: per plane (at most [`PLANES`]) its height and its
    /// surfaces' bounds' share of the frame, planes within `tolerance` of a height sharing it,
    /// over a frame of `samples` samples. Reserves a free slot (none: nothing is counted this
    /// frame) and writes the frame's number.
    pub(super) fn write(
        &mut self,
        queue: &wgpu::Queue,
        planes: &[(f32, f32)],
        tolerance: f32,
        samples: u64,
    ) {
        if planes.is_empty() {
            return;
        }
        let Some(i) = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == FREE)
        else {
            return;
        };
        let slot = &mut self.slots[i];
        slot.frame = self.frame;
        slot.tally = Tally {
            planes: planes.iter().take(PLANES).copied().collect(),
            queries: Vec::new(),
            uncounted: 0,
            samples: samples.max(1),
        };
        queue.write_buffer(
            &slot.resolve,
            u64::from(QUERIES) * 8,
            &self.frame.to_le_bytes(),
        );
        slot.state.store(RESERVED, Ordering::Release);
        self.current = Some(i);
        self.tolerance = tolerance;
    }

    /// After culling: the camera's water draws (`main`, from `first` in the viewport's draws)
    /// whose instances (rows of `visible` from `base`, boxes from `obb`) lie on a counted plane
    /// take a query each, in order.
    pub(super) fn count_draws(
        &mut self,
        main: &[Draw],
        first: usize,
        visible: &[u32],
        base: u32,
        obb: impl Fn(u32) -> Obb,
    ) {
        let Some(i) = self.current else { return };
        let tally = &mut self.slots[i].tally;
        let tolerance = self.tolerance;
        self.draws.clear();
        tally.queries.clear();
        tally.uncounted = 0;
        for (k, d) in main.iter().enumerate() {
            if d.phase != super::viewport::Phase::Water || d.gpu.is_some() {
                continue;
            }
            let rows =
                &visible[(d.instances.start - base) as usize..(d.instances.end - base) as usize];
            let mut planes = 0u64;
            for &row in rows {
                let (lo, hi) = obb(row).bounds();
                let height = 0.5 * (lo.y + hi.y);
                for (bit, &(h, _)) in tally.planes.iter().enumerate() {
                    if (h - height).abs() <= tolerance {
                        planes |= 1 << bit;
                    }
                }
            }
            if planes == 0 {
                continue;
            }
            if tally.queries.len() < QUERIES as usize {
                self.draws.push((first + k, tally.queries.len() as u32));
                tally.queries.push(planes);
            } else {
                tally.uncounted |= planes;
            }
        }
    }

    /// The query set the main pass's water part counts into this frame, if any.
    pub(super) fn query_set(&self) -> Option<&wgpu::QuerySet> {
        self.current
            .filter(|_| !self.draws.is_empty())
            .map(|i| &self.slots[i].query_set)
    }

    /// The query of the water draw at `index` in the viewport's draws, if it is counted.
    pub(super) fn query(&self, index: usize) -> Option<u32> {
        self.draws
            .binary_search_by_key(&index, |&(i, _)| i)
            .ok()
            .map(|k| self.draws[k].1)
    }

    /// After the main pass's water part: resolves this frame's counts and copies them, with
    /// the frame's number, for reading back.
    pub(super) fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(i) = self.current else { return };
        let slot = &self.slots[i];
        let state = slot.state.load(Ordering::Acquire);
        if state != RESERVED && state != ENCODED {
            return;
        }
        if !slot.tally.queries.is_empty() {
            encoder.resolve_query_set(
                &slot.query_set,
                0..slot.tally.queries.len() as u32,
                &slot.resolve,
                0,
            );
        }
        encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, RESULT_BYTES);
        slot.state.store(ENCODED, Ordering::Release);
    }
}

impl Tally {
    /// Each plane's count from its queries' `results`; `counting` when they count samples.
    fn counted(&self, results: &[u64], counting: bool) -> Vec<Counted> {
        self.planes
            .iter()
            .enumerate()
            .map(|(bit, &(height, bounds))| {
                let mut samples = 0u64;
                let mut unknown = self.uncounted & (1 << bit) != 0;
                for (&planes, &result) in self.queries.iter().zip(results) {
                    if planes & (1 << bit) != 0 {
                        // A boolean result, or a non-precise driver's any number, says seen.
                        unknown |= result > 0 && (!counting || result == 1);
                        samples += result;
                    }
                }
                Counted {
                    height,
                    bounds,
                    share: (!unknown).then_some(samples as f32 / self.samples as f32),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two planes over a frame of 1000 samples; three water draws: the first two on plane 0,
    /// the third on both.
    fn tally(uncounted: u64) -> Tally {
        Tally {
            planes: vec![(0.0, 0.5), (2.0, 0.1)],
            queries: vec![0b01, 0b01, 0b11],
            uncounted,
            samples: 1000,
        }
    }

    #[test]
    fn counted_samples_are_the_planes_share_of_the_frame() {
        let c = tally(0).counted(&[100, 0, 20], true);
        assert_eq!(c[0].share, Some(0.12));
        assert_eq!(c[1].share, Some(0.02));
        assert_eq!((c[0].height, c[0].bounds), (0.0, 0.5));
        let hidden = tally(0).counted(&[0, 0, 0], true);
        assert!(hidden.iter().all(|c| c.share == Some(0.0)));
    }

    /// A boolean result (Metal, D3D12, GL) or a count of 1 (what a non-precise Vulkan driver
    /// may return for any number) says seen, not how much; so does water in an uncounted draw.
    #[test]
    fn a_boolean_or_uncounted_result_says_only_seen() {
        let c = tally(0).counted(&[1, 0, 0], false);
        assert_eq!(c[0].share, None);
        assert_eq!(c[1].share, Some(0.0), "none of its water passed");
        assert_eq!(tally(0).counted(&[0, 1, 0], true)[0].share, None);
        assert_eq!(tally(0).counted(&[0, 0, 0], false)[0].share, Some(0.0));
        assert_eq!(tally(0b10).counted(&[0, 0, 0], true)[1].share, None);
    }
}
