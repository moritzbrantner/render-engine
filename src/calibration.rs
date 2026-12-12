//! One-time hardware calibration (#211): measure the existing CPU and GPU paths of a choice once
//! per adapter and driver, keep the result as a versioned [`Profile`], and select a path from it
//! on later launches. Dynamic resolution ([`crate::render_scale`]) stays separate: it adjusts
//! visual cost each frame, while calibration picks execution paths once.
//!
//! Two choices are calibrated, both between paths the renderer already has:
//!
//! - [`Choice::Culling`]: [`Culling::Cpu`] (the reference) or [`Culling::GpuIndirect`] (#71);
//! - [`Choice::Cut`]: [`CutSelection::Cpu`] (the reference) or [`CutSelection::Gpu`] (#195).
//!
//! Both GPU paths are opt-in experiments (D10): a profile never selects one the consumer has not
//! [allowed](Allow), the device does not [support](Capabilities), or the measurements do not
//! clearly favour. Without a profile, with a stale or unreadable one, or before calibration has
//! run, [`select`] keeps the defaults; explicit [`Overrides`] win over everything the device
//! supports.
//!
//! This module is plain arithmetic: it never reads a clock, a file or the GPU, so the same
//! measurements always give the same profile and the same profile and workload always give the
//! same selection. The consumer owns when calibration runs, how frames are measured
//! ([`Headless::calibration_frames`](crate::headless::Headless::calibration_frames) natively),
//! where the profile is stored ([`Profile::to_text`], [`Profile::from_text`]) and any
//! loading UI; see `docs/calibration.md` and `examples/calibrate.rs`.
//!
//! ```
//! use render_engine::calibration::*;
//! use render_engine::renderer::Culling;
//!
//! let workloads = [1_000, 10_000, 40_000].map(|size| Workload { choice: Choice::Culling, size, views: 5 });
//! let plan = Plan { workloads: workloads.to_vec(), rounds: 3, frames: 40 };
//! let supported = Support { gpu_culling: true, gpu_cut: false, timestamps: true };
//! let mut calibrator = Calibrator::new(plan, supported);
//! while let Some(step) = calibrator.next_step() {
//!     // Render `step.workload` on `step.path` for `plan.frames` frames and time each one:
//!     let gpu_faster = step.workload.size >= 10_000 && step.path == Path::Gpu;
//!     let frame = FrameSample { cpu_ms: if gpu_faster { 1.0 } else { 3.0 }, gpu_ms: Some(2.0) };
//!     calibrator.record(step, &[frame; 40], 0);
//! }
//! let identity = Identity { backend: "Vulkan".into(), name: "Example GPU".into(), ..Identity::default() };
//! let profile = calibrator.finish(identity.clone(), &Rules::default(), 1_234);
//! assert_eq!(profile.culling, Policy::GpuFrom { work: 50_000 });
//!
//! // Stored and read back by the consumer, then on each launch:
//! let profile = Profile::from_text(&profile.to_text()).unwrap();
//! let support = Support { gpu_culling: true, gpu_cut: false, timestamps: true };
//! let allow = Allow { gpu_culling: true, gpu_cut: false };
//! let work = Work { culling: 22_000 * 5, cut: 0 };
//! let selection = select(Some(&profile), &identity, support, allow, Overrides::default(), work);
//! assert_eq!(selection.culling, Culling::GpuIndirect);
//! ```

use std::collections::BTreeMap;
use std::fmt;

use crate::quality::Capabilities;
use crate::renderer::Culling;
use crate::virtual_geometry::CutSelection;

/// The profile text's format version.
pub const SCHEMA_VERSION: u32 = 1;
/// The measuring protocol's version: bump it when the workloads, the measurement or the paths
/// measured change, so profiles measured the old way go stale.
pub const BENCHMARK_VERSION: u32 = 1;
/// The engine version a profile records; a profile from another version is stale.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// A choice between a CPU reference path and an opt-in GPU path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Choice {
    /// Frustum culling: [`Culling::Cpu`] or [`Culling::GpuIndirect`].
    Culling,
    /// Virtual geometry cut selection: [`CutSelection::Cpu`] or [`CutSelection::Gpu`].
    Cut,
}

impl Choice {
    pub const ALL: [Self; 2] = [Self::Culling, Self::Cut];

    pub fn name(self) -> &'static str {
        match self {
            Self::Culling => "culling",
            Self::Cut => "cut",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }
}

/// One side of a [`Choice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Path {
    /// The reference path, on the CPU in `prepare`.
    Cpu,
    /// The opt-in compute-pass path.
    Gpu,
}

impl Path {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Cpu, Self::Gpu]
            .into_iter()
            .find(|p| p.name() == name)
    }
}

/// A measured scene: `size` instances ([`Choice::Culling`]) or the clusters of its cluster
/// meshes, every level ([`Choice::Cut`]), culled in `views` views (the camera plus the shadow
/// views).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Workload {
    pub choice: Choice,
    pub size: u32,
    pub views: u32,
}

impl Workload {
    /// What thresholds are set on: the culling work both paths share, size times views.
    pub fn work(&self) -> u64 {
        u64::from(self.size) * u64::from(self.views)
    }
}

/// One measured frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSample {
    /// CPU milliseconds the frame cost the render thread: `prepare`, `encode` with `finish`,
    /// and `submit`.
    pub cpu_ms: f32,
    /// GPU milliseconds of the frame's passes; `None` where the device has no timestamps.
    pub gpu_ms: Option<f32>,
}

impl FrameSample {
    /// The frame's cost when the CPU prepares the next frame while the GPU draws this one: the
    /// slower of the two.
    pub fn pipelined_ms(&self) -> Option<f32> {
        Some(self.cpu_ms.max(self.gpu_ms?))
    }
}

/// What the device offers for calibration: the GPU paths and timestamps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Support {
    pub gpu_culling: bool,
    pub gpu_cut: bool,
    pub timestamps: bool,
}

impl Support {
    pub fn of(capabilities: &Capabilities) -> Self {
        Self {
            gpu_culling: capabilities.gpu_culling,
            gpu_cut: capabilities.gpu_cut,
            timestamps: capabilities.timestamps,
        }
    }

    /// Whether the device can run `choice`'s GPU path.
    pub fn gpu(&self, choice: Choice) -> bool {
        match choice {
            Choice::Culling => self.gpu_culling,
            Choice::Cut => self.gpu_cut,
        }
    }
}

/// What to measure: each workload on each supported path, `frames` frames at a time, in
/// `rounds` interleaved rounds (each round measures every workload on both paths, alternating
/// which path goes first), so a drift in clocks or temperature falls on both paths alike.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub workloads: Vec<Workload>,
    pub rounds: u32,
    /// Timed frames per step, after the consumer's own warmup.
    pub frames: u32,
}

/// One step of a [`Plan`]: measure `workload` on `path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub workload: Workload,
    pub path: Path,
    pub round: u32,
}

/// Runs a [`Plan`] step by step: the consumer asks for the [next step](Self::next_step), renders
/// and times it, and [records](Self::record) the frames, until no step is left or it
/// [cancels](Self::cancel). The run is bounded by the plan; the consumer bounds it in time.
#[derive(Clone, Debug)]
pub struct Calibrator {
    plan: Plan,
    support: Support,
    // Each entry gives its path on even and odd rounds.
    round_steps: Vec<(Workload, [Path; 2])>,
    total_steps: usize,
    next: usize,
    samples: BTreeMap<(Workload, Path), Vec<FrameSample>>,
    memory: BTreeMap<(Workload, Path), u64>,
    cancelled: bool,
}

impl Calibrator {
    /// Prepares one round of the measurement schedule. The total step count reported by
    /// [`Self::progress`] must fit in a `usize`.
    pub fn new(plan: Plan, support: Support) -> Self {
        let mut workloads = if plan.rounds == 0 {
            Vec::new()
        } else {
            plan.workloads.clone()
        };
        workloads.sort_unstable();
        workloads.dedup();
        let mut round_steps = Vec::with_capacity(workloads.len());
        for workload in workloads {
            if support.timestamps && support.gpu(workload.choice) {
                round_steps.push((workload, [Path::Cpu, Path::Gpu]));
                round_steps.push((workload, [Path::Gpu, Path::Cpu]));
            } else {
                round_steps.push((workload, [Path::Cpu; 2]));
            }
        }
        let total_steps = round_steps
            .len()
            .checked_mul(plan.rounds as usize)
            .expect("calibration step count exceeds usize");
        Self {
            plan,
            support,
            round_steps,
            total_steps,
            next: 0,
            samples: BTreeMap::new(),
            memory: BTreeMap::new(),
            cancelled: false,
        }
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The step to measure next; `None` once every step is recorded or the run is cancelled.
    pub fn next_step(&self) -> Option<Step> {
        if self.cancelled || self.complete() {
            return None;
        }
        let round = self.next / self.round_steps.len();
        let (workload, paths) = self.round_steps[self.next % self.round_steps.len()];
        Some(Step {
            workload,
            path: paths[round % 2],
            round: round as u32,
        })
    }

    /// Records the frames measured for `step` (which must be [`Self::next_step`]) and the GPU
    /// memory the path held for it (`Viewport::memory`'s bytes for that path).
    pub fn record(&mut self, step: Step, frames: &[FrameSample], memory_bytes: u64) {
        assert_eq!(
            self.next_step(),
            Some(step),
            "record the step next_step returned"
        );
        let key = (step.workload, step.path);
        self.samples
            .entry(key)
            .or_default()
            .extend_from_slice(frames);
        let memory = self.memory.entry(key).or_default();
        *memory = (*memory).max(memory_bytes);
        self.next += 1;
    }

    /// Stops the run: [`Self::finish`] then keeps the defaults for every choice not measured
    /// completely.
    pub fn cancel(&mut self) {
        self.cancelled = true;
    }

    /// Steps recorded and planned.
    pub fn progress(&self) -> (usize, usize) {
        (self.next, self.total_steps)
    }

    pub fn complete(&self) -> bool {
        self.next == self.total_steps
    }

    /// The profile of what was measured, for `identity`, by `rules`. `duration_ms` is the run's
    /// wall time, kept for the report.
    pub fn finish(self, identity: Identity, rules: &Rules, duration_ms: u64) -> Profile {
        let complete = self.complete();
        let trials: Vec<Trial> = self
            .samples
            .iter()
            .map(|(&(workload, path), frames)| {
                Trial::of(
                    workload,
                    path,
                    frames,
                    self.memory[&(workload, path)],
                    rules,
                )
            })
            .collect();
        let policy = |choice: Choice| {
            let planned = self.plan.workloads.iter().any(|w| w.choice == choice);
            if !self.support.gpu(choice) {
                Policy::Cpu(Reason::Unsupported)
            } else if !planned {
                Policy::Cpu(Reason::NotMeasured)
            } else if !self.support.timestamps {
                Policy::Cpu(Reason::NoTiming)
            } else if !complete {
                Policy::Cpu(Reason::Incomplete)
            } else {
                decide(choice, &trials, rules)
            }
        };
        Profile {
            engine: ENGINE_VERSION.to_owned(),
            benchmark: BENCHMARK_VERSION,
            identity,
            support: self.support,
            culling: policy(Choice::Culling),
            cut: policy(Choice::Cut),
            trials,
            duration_ms,
        }
    }
}

/// How measurements turn into a [`Policy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rules {
    /// Fewest frames a path needs at a workload; fewer is a rejected (incomplete) measurement.
    pub min_frames: u32,
    /// Largest p95 over p50 of a path's pipelined frame time; above it the measurement is
    /// too noisy to decide on.
    pub max_tail_ratio: f32,
    /// How much faster (a share of the CPU path's p50) the GPU path's p50 must be to win. Its
    /// p95 must also be no worse than the CPU path's.
    pub margin: f32,
}

impl Default for Rules {
    /// 30 frames, p95 within 2× of p50, the GPU path 10 % faster.
    fn default() -> Self {
        Self {
            min_frames: 30,
            max_tail_ratio: 2.0,
            margin: 0.1,
        }
    }
}

/// Percentiles of a path at a workload, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Percentiles {
    pub p50: f32,
    pub p95: f32,
}

impl Percentiles {
    /// Nearest-rank percentiles; `None` for no values.
    pub fn of(values: &[f32]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let mut v = values.to_vec();
        v.sort_by(f32::total_cmp);
        let rank = |p: f32| {
            let r = (p * v.len() as f32).ceil() as usize;
            v[r.clamp(1, v.len()) - 1]
        };
        Some(Self {
            p50: rank(0.5),
            p95: rank(0.95),
        })
    }
}

/// Why a measurement was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejection {
    /// Fewer frames than [`Rules::min_frames`] (counting only frames with finite times).
    TooFew,
    /// A frame's time was not finite or negative.
    Invalid,
    /// No GPU time: the pipelined cost is unknown.
    NoGpuTime,
    /// p95 above [`Rules::max_tail_ratio`] times p50.
    Noisy,
}

impl Rejection {
    fn name(self) -> &'static str {
        match self {
            Self::TooFew => "too-few",
            Self::Invalid => "invalid",
            Self::NoGpuTime => "no-gpu-time",
            Self::Noisy => "noisy",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        [Self::TooFew, Self::Invalid, Self::NoGpuTime, Self::Noisy]
            .into_iter()
            .find(|r| r.name() == name)
    }
}

/// What one path measured at one workload, kept in the profile for the report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Trial {
    pub workload: Workload,
    pub path: Path,
    /// Frames measured.
    pub frames: u32,
    /// CPU time of the render thread (`prepare`, `encode`, `submit`).
    pub cpu: Percentiles,
    /// GPU time of the passes; zero without timestamps.
    pub gpu: Percentiles,
    /// The pipelined frame time ([`FrameSample::pipelined_ms`]) the decision compares.
    pub frame: Percentiles,
    /// GPU memory only this path holds for the workload.
    pub memory_bytes: u64,
    /// Why the measurement does not count, if it does not.
    pub rejected: Option<Rejection>,
}

impl Trial {
    fn of(
        workload: Workload,
        path: Path,
        frames: &[FrameSample],
        memory_bytes: u64,
        rules: &Rules,
    ) -> Self {
        let finite = |v: f32| v.is_finite() && v >= 0.0;
        let invalid = frames
            .iter()
            .any(|f| !finite(f.cpu_ms) || f.gpu_ms.is_some_and(|g| !finite(g)));
        let cpu: Vec<f32> = frames.iter().map(|f| f.cpu_ms).collect();
        let gpu: Vec<f32> = frames.iter().filter_map(|f| f.gpu_ms).collect();
        let pipelined: Vec<f32> = frames
            .iter()
            .filter_map(FrameSample::pipelined_ms)
            .collect();
        let (cpu_p, gpu_p, frame_p) = if invalid {
            Default::default()
        } else {
            (
                Percentiles::of(&cpu).unwrap_or_default(),
                Percentiles::of(&gpu).unwrap_or_default(),
                Percentiles::of(&pipelined).unwrap_or_default(),
            )
        };
        let rejected = if invalid {
            Some(Rejection::Invalid)
        } else if gpu.len() < frames.len() {
            Some(Rejection::NoGpuTime)
        } else if (frames.len() as u64) < u64::from(rules.min_frames) {
            Some(Rejection::TooFew)
        } else if frame_p.p95 > frame_p.p50 * rules.max_tail_ratio {
            Some(Rejection::Noisy)
        } else {
            None
        };
        Self {
            workload,
            path,
            frames: frames.len() as u32,
            cpu: cpu_p,
            gpu: gpu_p,
            frame: frame_p,
            memory_bytes,
            rejected,
        }
    }
}

/// The outcome at one workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Cpu,
    Gpu,
    Inconclusive,
}

fn verdict(cpu: Option<&Trial>, gpu: Option<&Trial>, rules: &Rules) -> Verdict {
    let (Some(cpu), Some(gpu)) = (cpu, gpu) else {
        return Verdict::Inconclusive;
    };
    if cpu.rejected.is_some() || gpu.rejected.is_some() {
        return Verdict::Inconclusive;
    }
    if gpu.frame.p50 <= cpu.frame.p50 * (1.0 - rules.margin) && gpu.frame.p95 <= cpu.frame.p95 {
        Verdict::Gpu
    } else {
        Verdict::Cpu
    }
}

/// The policy for `choice` from complete measurements: the GPU path from the least work at and
/// above which every measured workload clearly favours it, the CPU path otherwise. A workload
/// that is inconclusive or favours the CPU raises the threshold above it; below the smallest
/// workload measured, and where nothing favours the GPU, the CPU reference stays.
fn decide(choice: Choice, trials: &[Trial], rules: &Rules) -> Policy {
    let mut works: BTreeMap<u64, Vec<Verdict>> = BTreeMap::new();
    let mut workloads: Vec<Workload> = trials
        .iter()
        .map(|t| t.workload)
        .filter(|w| w.choice == choice)
        .collect();
    workloads.sort();
    workloads.dedup();
    for workload in workloads {
        let find = |path| {
            trials
                .iter()
                .find(|t| t.workload == workload && t.path == path)
        };
        let v = verdict(find(Path::Cpu), find(Path::Gpu), rules);
        works.entry(workload.work()).or_default().push(v);
    }
    if works
        .values()
        .flatten()
        .all(|&v| v == Verdict::Inconclusive)
    {
        return Policy::Cpu(Reason::Inconclusive);
    }
    let mut from = None;
    for (&work, verdicts) in works.iter().rev() {
        if verdicts.iter().all(|&v| v == Verdict::Gpu) {
            from = Some(work);
        } else {
            break;
        }
    }
    match from {
        Some(work) => Policy::GpuFrom { work },
        None => Policy::Cpu(Reason::Measured),
    }
}

/// Why a [`Policy`] keeps the CPU reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// Measured: the GPU path is not clearly faster at the largest workload.
    Measured,
    /// Every workload's measurement was rejected.
    Inconclusive,
    /// The device lacks the GPU path.
    Unsupported,
    /// The device has no GPU timestamps, so the pipelined cost is unknown.
    NoTiming,
    /// The run was cancelled before every step was measured.
    Incomplete,
    /// The plan measured no workload of this choice.
    NotMeasured,
}

impl Reason {
    const ALL: [Self; 6] = [
        Self::Measured,
        Self::Inconclusive,
        Self::Unsupported,
        Self::NoTiming,
        Self::Incomplete,
        Self::NotMeasured,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Inconclusive => "inconclusive",
            Self::Unsupported => "unsupported",
            Self::NoTiming => "no-timing",
            Self::Incomplete => "incomplete",
            Self::NotMeasured => "not-measured",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.name() == name)
    }
}

/// What a profile selects for one [`Choice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// The CPU reference, for this reason.
    Cpu(Reason),
    /// The GPU path where a viewport's [`Work`] for this choice is at least `work` (size times
    /// views), the CPU reference below.
    GpuFrom { work: u64 },
}

impl Policy {
    /// The path for `work`.
    pub fn path(&self, work: u64) -> Path {
        match *self {
            Self::GpuFrom { work: from } if work >= from => Path::Gpu,
            _ => Path::Cpu,
        }
    }

    fn to_text(self) -> String {
        match self {
            Self::Cpu(reason) => format!("cpu {}", reason.name()),
            Self::GpuFrom { work } => format!("gpu-from {work}"),
        }
    }

    fn from_text(text: &str) -> Option<Self> {
        match text.split_once(' ')? {
            ("cpu", reason) => Some(Self::Cpu(Reason::from_name(reason)?)),
            ("gpu-from", work) => Some(Self::GpuFrom {
                work: work.parse().ok()?,
            }),
            _ => None,
        }
    }
}

/// The adapter and driver a profile was measured on, from what wgpu reports
/// ([`Identity::of`]). It is matched, never sent anywhere.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    /// wgpu's backend: `Vulkan`, `Metal`, `Dx12`, `Gl` or `BrowserWebGpu`.
    pub backend: String,
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    /// `DiscreteGpu`, `IntegratedGpu`, `Cpu`, ….
    pub device_type: String,
    pub driver: String,
    pub driver_info: String,
}

impl Identity {
    pub fn of(adapter: &wgpu::AdapterInfo) -> Self {
        Self {
            backend: format!("{:?}", adapter.backend),
            name: adapter.name.clone(),
            vendor: adapter.vendor,
            device: adapter.device,
            device_type: format!("{:?}", adapter.device_type),
            driver: adapter.driver.clone(),
            driver_info: adapter.driver_info.clone(),
        }
    }
}

/// A calibration result for one adapter, driver and engine: what was measured and what it
/// selects. Stored by the consumer ([`Self::to_text`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    pub engine: String,
    pub benchmark: u32,
    pub identity: Identity,
    /// What the device offered when measured.
    pub support: Support,
    pub culling: Policy,
    pub cut: Policy,
    /// Every path measured at every workload.
    pub trials: Vec<Trial>,
    /// How long the calibration ran.
    pub duration_ms: u64,
}

/// Why a stored profile no longer applies; [`select`] then keeps the defaults until the
/// consumer recalibrates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stale {
    /// Measured by another engine version.
    Engine { measured: String },
    /// Measured by another benchmark version.
    Benchmark { measured: u32 },
    /// Measured on another adapter or backend.
    Adapter,
    /// Measured with another driver or driver version.
    Driver,
    /// The device now offers other GPU paths or timestamps.
    Support,
    /// The run was cancelled before it measured every step: measure again.
    Incomplete,
}

impl fmt::Display for Stale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine { measured } => write!(
                f,
                "measured by render-engine {measured}, this is {ENGINE_VERSION}"
            ),
            Self::Benchmark { measured } => write!(
                f,
                "measured by benchmark {measured}, this is {BENCHMARK_VERSION}"
            ),
            Self::Adapter => write!(f, "measured on another adapter or backend"),
            Self::Driver => write!(f, "measured with another driver"),
            Self::Support => write!(f, "the device now offers other GPU paths"),
            Self::Incomplete => write!(f, "the calibration run was cancelled"),
        }
    }
}

impl Profile {
    /// Whether this profile applies to `identity` with `support`.
    pub fn check(&self, identity: &Identity, support: Support) -> Result<(), Stale> {
        if self.engine != ENGINE_VERSION {
            return Err(Stale::Engine {
                measured: self.engine.clone(),
            });
        }
        if self.benchmark != BENCHMARK_VERSION {
            return Err(Stale::Benchmark {
                measured: self.benchmark,
            });
        }
        let i = &self.identity;
        if (&i.backend, &i.name, i.vendor, i.device, &i.device_type)
            != (
                &identity.backend,
                &identity.name,
                identity.vendor,
                identity.device,
                &identity.device_type,
            )
        {
            return Err(Stale::Adapter);
        }
        if (&i.driver, &i.driver_info) != (&identity.driver, &identity.driver_info) {
            return Err(Stale::Driver);
        }
        if self.support != support {
            return Err(Stale::Support);
        }
        if [self.culling, self.cut].contains(&Policy::Cpu(Reason::Incomplete)) {
            return Err(Stale::Incomplete);
        }
        Ok(())
    }

    /// The policy of `choice`.
    pub fn policy(&self, choice: Choice) -> Policy {
        match choice {
            Choice::Culling => self.culling,
            Choice::Cut => self.cut,
        }
    }

    /// The profile as text: a header line with [`SCHEMA_VERSION`], then one `key value` line
    /// per field and one `trial` line per measurement. Stable for the same profile.
    pub fn to_text(&self) -> String {
        let i = &self.identity;
        let s = self.support;
        let mut out = format!("render-engine-calibration {SCHEMA_VERSION}\n");
        let mut line = |key: &str, value: &dyn fmt::Display| {
            out.push_str(&format!("{key} {value}\n"));
        };
        line("engine", &self.engine);
        line("benchmark", &self.benchmark);
        line("backend", &i.backend);
        line("name", &i.name);
        line("vendor", &i.vendor);
        line("device", &i.device);
        line("device-type", &i.device_type);
        line("driver", &i.driver);
        line("driver-info", &i.driver_info);
        line("gpu-culling", &s.gpu_culling);
        line("gpu-cut", &s.gpu_cut);
        line("timestamps", &s.timestamps);
        line("duration-ms", &self.duration_ms);
        line("culling", &self.culling.to_text());
        line("cut", &self.cut.to_text());
        for t in &self.trials {
            line(
                "trial",
                &format!(
                    "{} {} {} {} {} {} {} {} {} {} {} {} {}",
                    t.workload.choice.name(),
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
                    t.rejected.map_or("ok", Rejection::name),
                ),
            );
        }
        out
    }

    /// Reads [`Self::to_text`]'s format; any other schema, a missing or unknown field or a
    /// malformed value is an error, and the consumer keeps the defaults.
    pub fn from_text(text: &str) -> Result<Self, ProfileError> {
        let mut lines = text.lines();
        let header = lines.next().ok_or(ProfileError::Empty)?;
        match header.split_once(' ') {
            Some(("render-engine-calibration", v)) if v == SCHEMA_VERSION.to_string() => {}
            Some(("render-engine-calibration", v)) => {
                return Err(ProfileError::Schema(v.to_owned()));
            }
            _ => return Err(ProfileError::Header),
        }
        let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
        let mut trials = Vec::new();
        for (n, line) in lines.enumerate() {
            let bad = || ProfileError::Line(n + 2);
            let (key, value) = line.split_once(' ').unwrap_or((line, ""));
            if key == "trial" {
                trials.push(parse_trial(value).ok_or_else(bad)?);
            } else if KEYS.contains(&key) {
                if fields.insert(key, value).is_some() {
                    return Err(bad());
                }
            } else {
                return Err(bad());
            }
        }
        let get = |key: &'static str| fields.get(key).copied().ok_or(ProfileError::Missing(key));
        let num = |key: &'static str| -> Result<u64, ProfileError> {
            get(key)?.parse().map_err(|_| ProfileError::Value(key))
        };
        let flag = |key: &'static str| -> Result<bool, ProfileError> {
            get(key)?.parse().map_err(|_| ProfileError::Value(key))
        };
        let policy =
            |key: &'static str| Policy::from_text(get(key)?).ok_or(ProfileError::Value(key));
        let small = |key: &'static str| -> Result<u32, ProfileError> {
            u32::try_from(num(key)?).map_err(|_| ProfileError::Value(key))
        };
        Ok(Self {
            engine: get("engine")?.to_owned(),
            benchmark: small("benchmark")?,
            identity: Identity {
                backend: get("backend")?.to_owned(),
                name: get("name")?.to_owned(),
                vendor: small("vendor")?,
                device: small("device")?,
                device_type: get("device-type")?.to_owned(),
                driver: get("driver")?.to_owned(),
                driver_info: get("driver-info")?.to_owned(),
            },
            support: Support {
                gpu_culling: flag("gpu-culling")?,
                gpu_cut: flag("gpu-cut")?,
                timestamps: flag("timestamps")?,
            },
            culling: policy("culling")?,
            cut: policy("cut")?,
            trials,
            duration_ms: num("duration-ms")?,
        })
    }
}

const KEYS: [&str; 15] = [
    "engine",
    "benchmark",
    "backend",
    "name",
    "vendor",
    "device",
    "device-type",
    "driver",
    "driver-info",
    "gpu-culling",
    "gpu-cut",
    "timestamps",
    "duration-ms",
    "culling",
    "cut",
];

fn parse_trial(value: &str) -> Option<Trial> {
    let v: Vec<&str> = value.split(' ').collect();
    let [
        choice,
        size,
        views,
        path,
        frames,
        c50,
        c95,
        g50,
        g95,
        f50,
        f95,
        memory,
        rejected,
    ] = v.as_slice()
    else {
        return None;
    };
    let ms = |s: &str| s.parse::<f32>().ok().filter(|v| v.is_finite());
    Some(Trial {
        workload: Workload {
            choice: Choice::from_name(choice)?,
            size: size.parse().ok()?,
            views: views.parse().ok()?,
        },
        path: Path::from_name(path)?,
        frames: frames.parse().ok()?,
        cpu: Percentiles {
            p50: ms(c50)?,
            p95: ms(c95)?,
        },
        gpu: Percentiles {
            p50: ms(g50)?,
            p95: ms(g95)?,
        },
        frame: Percentiles {
            p50: ms(f50)?,
            p95: ms(f95)?,
        },
        memory_bytes: memory.parse().ok()?,
        rejected: match *rejected {
            "ok" => None,
            name => Some(Rejection::from_name(name)?),
        },
    })
}

/// Why [`Profile::from_text`] failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileError {
    Empty,
    Header,
    /// Another schema version.
    Schema(String),
    /// A line that is not a known field or a valid trial (1-based).
    Line(usize),
    Missing(&'static str),
    Value(&'static str),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(f, "empty profile"),
            Self::Header => write!(f, "not a render-engine calibration profile"),
            Self::Schema(v) => write!(f, "profile schema {v}, this reads {SCHEMA_VERSION}"),
            Self::Line(n) => write!(f, "profile line {n} is malformed"),
            Self::Missing(key) => write!(f, "profile lacks {key}"),
            Self::Value(key) => write!(f, "profile's {key} is malformed"),
        }
    }
}

impl std::error::Error for ProfileError {}

/// The GPU paths the consumer opts into: calibration selects a GPU path only where it is
/// allowed here. Both experiments are off by default (D10).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Allow {
    pub gpu_culling: bool,
    pub gpu_cut: bool,
}

impl Allow {
    fn gpu(&self, choice: Choice) -> bool {
        match choice {
            Choice::Culling => self.gpu_culling,
            Choice::Cut => self.gpu_cut,
        }
    }
}

/// Paths the consumer sets explicitly (a settings menu, a command-line flag): they win over the
/// profile wherever the device supports them, allowed or not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Overrides {
    pub culling: Option<Culling>,
    pub cut: Option<CutSelection>,
}

/// A viewport's work for each choice: instances times views for culling, the clusters of the
/// cluster mesh instances (every level) times views for the cut ([`Workload::work`]). The consumer knows its
/// scene's size once it is loaded; select once then, not every frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub culling: u64,
    pub cut: u64,
}

/// Where a selected path came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The default (CPU): no profile, or the GPU path not allowed.
    Default,
    /// The profile's policy for the viewport's work.
    Profile,
    /// The profile no longer applies; the default until the consumer recalibrates.
    Stale(Stale),
    /// An explicit override.
    Override,
    /// An override or the profile asked for a GPU path the device lacks: the CPU reference.
    Unsupported,
}

/// The paths [`select`] chose, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Selection {
    pub culling: Culling,
    pub cut: CutSelection,
    pub culling_source: Source,
    pub cut_source: Source,
}

impl Selection {
    /// Sets the viewport's paths. Fails only if the device lost a path [`select`] was told it
    /// has (the viewport then stays on the CPU path).
    pub fn apply(
        &self,
        viewport: &mut crate::renderer::Viewport,
        renderer: &crate::renderer::Renderer,
    ) -> Result<(), Box<dyn std::error::Error>> {
        viewport.set_culling(renderer, self.culling)?;
        viewport.set_cut_selection(renderer, self.cut)?;
        Ok(())
    }
}

/// The paths for a viewport with `work` on a device with `support` (the adapter `identity`):
/// an override where the device supports it; else the profile's policy where the profile
/// applies, the GPU path is allowed and supported; else the CPU reference. Deterministic.
pub fn select(
    profile: Option<&Profile>,
    identity: &Identity,
    support: Support,
    allow: Allow,
    overrides: Overrides,
    work: Work,
) -> Selection {
    let checked = profile.map(|p| p.check(identity, support).map(|()| p));
    let pick = |choice: Choice, forced: Option<Path>, work: u64| -> (Path, Source) {
        if let Some(path) = forced {
            return if path == Path::Gpu && !support.gpu(choice) {
                (Path::Cpu, Source::Unsupported)
            } else {
                (path, Source::Override)
            };
        }
        if !allow.gpu(choice) {
            return (Path::Cpu, Source::Default);
        }
        match &checked {
            None => (Path::Cpu, Source::Default),
            Some(Err(stale)) => (Path::Cpu, Source::Stale(stale.clone())),
            Some(Ok(p)) => match p.policy(choice).path(work) {
                Path::Gpu if !support.gpu(choice) => (Path::Cpu, Source::Unsupported),
                path => (path, Source::Profile),
            },
        }
    };
    let (culling, culling_source) = pick(
        Choice::Culling,
        overrides.culling.map(|c| match c {
            Culling::Cpu => Path::Cpu,
            Culling::GpuIndirect => Path::Gpu,
        }),
        work.culling,
    );
    let (cut, cut_source) = pick(
        Choice::Cut,
        overrides.cut.map(|c| match c {
            CutSelection::Cpu => Path::Cpu,
            CutSelection::Gpu => Path::Gpu,
        }),
        work.cut,
    );
    Selection {
        culling: match culling {
            Path::Cpu => Culling::Cpu,
            Path::Gpu => Culling::GpuIndirect,
        },
        cut: match cut {
            Path::Cpu => CutSelection::Cpu,
            Path::Gpu => CutSelection::Gpu,
        },
        culling_source,
        cut_source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: Support = Support {
        gpu_culling: true,
        gpu_cut: true,
        timestamps: true,
    };

    fn identity() -> Identity {
        Identity {
            backend: "Vulkan".into(),
            name: "Test GPU (with spaces)".into(),
            vendor: 0x10de,
            device: 0x2489,
            device_type: "DiscreteGpu".into(),
            driver: "NVIDIA".into(),
            driver_info: "560.35".into(),
        }
    }

    fn culling(size: u32) -> Workload {
        Workload {
            choice: Choice::Culling,
            size,
            views: 5,
        }
    }

    fn frames(cpu: f32, gpu: f32) -> Vec<FrameSample> {
        // A little spread, so percentiles are not all one value.
        (0..40)
            .map(|i| FrameSample {
                cpu_ms: cpu * (1.0 + (i % 5) as f32 * 0.01),
                gpu_ms: Some(gpu * (1.0 + (i % 3) as f32 * 0.01)),
            })
            .collect()
    }

    /// Runs `plan` with frames from `cost(workload, path)`.
    fn run(
        plan: Plan,
        support: Support,
        cost: impl Fn(Workload, Path) -> Vec<FrameSample>,
    ) -> Profile {
        let mut c = Calibrator::new(plan, support);
        while let Some(step) = c.next_step() {
            c.record(step, &cost(step.workload, step.path), 1024);
        }
        c.finish(identity(), &Rules::default(), 500)
    }

    fn sweep() -> Plan {
        Plan {
            workloads: [500, 2_000, 8_000, 32_000].map(culling).to_vec(),
            rounds: 2,
            frames: 20,
        }
    }

    /// The GPU path costs more CPU-side setup at small sizes and wins from 8 000 instances on.
    fn crossover(w: Workload, path: Path) -> Vec<FrameSample> {
        let n = w.size as f32 / 1000.0;
        match path {
            Path::Cpu => frames(0.5 + n * 0.2, 1.0 + n * 0.05),
            Path::Gpu => frames(0.8 + n * 0.01, 1.2 + n * 0.06),
        }
    }

    #[test]
    fn steps_interleave_paths_and_alternate_which_goes_first() {
        let mut c = Calibrator::new(
            Plan {
                workloads: vec![culling(10), culling(20)],
                rounds: 2,
                frames: 1,
            },
            ALL,
        );
        let mut order = Vec::new();
        while let Some(step) = c.next_step() {
            order.push((step.round, step.workload.size, step.path));
            c.record(step, &[], 0);
        }
        assert_eq!(
            order,
            [
                (0, 10, Path::Cpu),
                (0, 10, Path::Gpu),
                (0, 20, Path::Cpu),
                (0, 20, Path::Gpu),
                (1, 10, Path::Gpu),
                (1, 10, Path::Cpu),
                (1, 20, Path::Gpu),
                (1, 20, Path::Cpu),
            ]
        );
    }

    #[test]
    fn a_crossover_becomes_a_threshold_on_the_work() {
        let p = run(sweep(), ALL, crossover);
        assert_eq!(p.culling, Policy::GpuFrom { work: 8_000 * 5 });
        assert_eq!(p.cut, Policy::Cpu(Reason::NotMeasured));
        assert_eq!(p.trials.len(), 8);
        // Two rounds of 40 frames each.
        assert!(
            p.trials
                .iter()
                .all(|t| t.rejected.is_none() && t.frames == 80)
        );
        assert_eq!(p.culling.path(8_000 * 5 - 1), Path::Cpu);
        assert_eq!(p.culling.path(8_000 * 5), Path::Gpu);
        assert_eq!(p.culling.path(u64::MAX), Path::Gpu);
    }

    #[test]
    fn the_same_measurements_give_the_same_profile() {
        assert_eq!(run(sweep(), ALL, crossover), run(sweep(), ALL, crossover));
    }

    #[test]
    fn the_pipelined_bottleneck_decides_not_the_sum() {
        // The GPU path moves work to the GPU, which still has headroom: its frame (the slower
        // side) is faster although CPU plus GPU is not.
        let p = run(
            Plan {
                workloads: vec![culling(1000)],
                rounds: 1,
                frames: 40,
            },
            ALL,
            |_, path| match path {
                Path::Cpu => frames(4.0, 1.0),
                Path::Gpu => frames(1.5, 3.0),
            },
        );
        assert_eq!(p.culling, Policy::GpuFrom { work: 5000 });
    }

    #[test]
    fn a_win_below_a_loss_does_not_count_and_close_calls_keep_the_cpu() {
        // GPU wins at 500 and 32 000, loses at 2 000 and is within the margin at 8 000.
        let p = run(sweep(), ALL, |w, path| match (w.size, path) {
            (500 | 32_000, Path::Gpu) => frames(1.0, 1.0),
            (8_000, Path::Gpu) => frames(1.9, 1.0),
            _ => frames(2.0, 1.0),
        });
        assert_eq!(p.culling, Policy::GpuFrom { work: 32_000 * 5 });
        // Nothing clearly faster: the CPU reference.
        let p = run(sweep(), ALL, |_, path| match path {
            Path::Gpu => frames(1.95, 1.0),
            Path::Cpu => frames(2.0, 1.0),
        });
        assert_eq!(p.culling, Policy::Cpu(Reason::Measured));
    }

    #[test]
    fn a_worse_tail_keeps_the_cpu() {
        let p = run(sweep(), ALL, |_, path| match path {
            Path::Cpu => frames(1.2, 1.0),
            // Faster at the median, a worse 95th percentile (still within the noise bound).
            Path::Gpu => (0..40)
                .map(|i| FrameSample {
                    cpu_ms: if i % 10 == 0 { 1.9 } else { 1.0 },
                    gpu_ms: Some(1.0),
                })
                .collect(),
        });
        assert_eq!(p.culling, Policy::Cpu(Reason::Measured));
    }

    #[test]
    fn noisy_incomplete_and_invalid_samples_are_rejected() {
        let rules = Rules::default();
        let w = culling(100);
        let noisy: Vec<_> = (0..40)
            .map(|i| FrameSample {
                cpu_ms: if i % 4 == 0 { 9.0 } else { 1.0 },
                gpu_ms: Some(1.0),
            })
            .collect();
        assert_eq!(
            Trial::of(w, Path::Cpu, &noisy, 0, &rules).rejected,
            Some(Rejection::Noisy)
        );
        assert_eq!(
            Trial::of(w, Path::Cpu, &frames(1.0, 1.0)[..10], 0, &rules).rejected,
            Some(Rejection::TooFew)
        );
        let mut nan = frames(1.0, 1.0);
        nan[3].gpu_ms = Some(f32::NAN);
        assert_eq!(
            Trial::of(w, Path::Cpu, &nan, 0, &rules).rejected,
            Some(Rejection::Invalid)
        );
        let mut missing = frames(1.0, 1.0);
        missing[3].gpu_ms = None;
        assert_eq!(
            Trial::of(w, Path::Cpu, &missing, 0, &rules).rejected,
            Some(Rejection::NoGpuTime)
        );
        // Every workload rejected: inconclusive, the CPU reference.
        let p = run(sweep(), ALL, |_, _| noisy.clone());
        assert_eq!(p.culling, Policy::Cpu(Reason::Inconclusive));
        // A rejected workload above the crossover moves the threshold past it.
        let p = run(sweep(), ALL, |w, path| {
            if w.size == 8_000 && path == Path::Gpu {
                noisy.clone()
            } else {
                crossover(w, path)
            }
        });
        assert_eq!(p.culling, Policy::GpuFrom { work: 32_000 * 5 });
    }

    #[test]
    fn unsupported_untimed_and_cancelled_runs_keep_the_cpu() {
        let p = run(
            sweep(),
            Support {
                gpu_culling: false,
                ..ALL
            },
            crossover,
        );
        assert_eq!(p.culling, Policy::Cpu(Reason::Unsupported));
        assert!(p.trials.iter().all(|t| t.path == Path::Cpu));

        let untimed = Support {
            timestamps: false,
            ..ALL
        };
        let p = run(sweep(), untimed, |w, path| {
            crossover(w, path)
                .into_iter()
                .map(|f| FrameSample { gpu_ms: None, ..f })
                .collect()
        });
        assert_eq!(p.culling, Policy::Cpu(Reason::NoTiming));
        assert!(p.trials.iter().all(|t| t.path == Path::Cpu));

        let mut c = Calibrator::new(sweep(), ALL);
        for _ in 0..3 {
            let step = c.next_step().unwrap();
            c.record(step, &crossover(step.workload, step.path), 0);
        }
        c.cancel();
        assert_eq!(c.next_step(), None);
        assert_eq!(c.progress(), (3, 16));
        let p = c.finish(identity(), &Rules::default(), 10);
        assert_eq!(p.culling, Policy::Cpu(Reason::Incomplete));
        // A cancelled run is measured again on the next launch.
        assert_eq!(p.check(&identity(), ALL), Err(Stale::Incomplete));
    }

    #[test]
    #[should_panic(expected = "record the step next_step returned")]
    fn recording_another_step_is_a_bug() {
        let mut c = Calibrator::new(sweep(), ALL);
        let step = c.next_step().unwrap();
        c.record(Step { round: 1, ..step }, &[], 0);
    }

    #[test]
    fn a_profile_survives_its_text() {
        let mut p = run(sweep(), ALL, crossover);
        p.trials[1].rejected = Some(Rejection::Noisy);
        let text = p.to_text();
        assert_eq!(Profile::from_text(&text), Ok(p.clone()));
        assert_eq!(Profile::from_text(&text).unwrap().to_text(), text);
        assert!(text.starts_with("render-engine-calibration 1\n"));
    }

    #[test]
    fn malformed_and_foreign_profiles_are_errors() {
        let good = run(sweep(), ALL, crossover).to_text();
        assert_eq!(Profile::from_text(""), Err(ProfileError::Empty));
        assert_eq!(Profile::from_text("hello\n"), Err(ProfileError::Header));
        assert_eq!(
            Profile::from_text(&good.replacen(" 1\n", " 2\n", 1)),
            Err(ProfileError::Schema("2".into()))
        );
        assert_eq!(
            Profile::from_text(&good.replace("cut cpu not-measured", "cut fast")),
            Err(ProfileError::Value("cut"))
        );
        assert_eq!(
            Profile::from_text(&format!("{good}colour blue\n")),
            Err(ProfileError::Line(good.lines().count() + 1))
        );
        let without_driver: String = good
            .lines()
            .filter(|l| !l.starts_with("driver "))
            .map(|l| format!("{l}\n"))
            .collect();
        assert_eq!(
            Profile::from_text(&without_driver),
            Err(ProfileError::Missing("driver"))
        );
        assert!(matches!(
            Profile::from_text(&good.replacen("trial culling 500", "trial culling x", 1)),
            Err(ProfileError::Line(_))
        ));
    }

    #[test]
    fn a_profile_goes_stale_with_its_adapter_driver_engine_or_paths() {
        let p = run(sweep(), ALL, crossover);
        assert_eq!(p.check(&identity(), ALL), Ok(()));
        let other = |f: fn(&mut Identity)| {
            let mut i = identity();
            f(&mut i);
            p.check(&i, ALL)
        };
        assert_eq!(other(|i| i.name = "Other GPU".into()), Err(Stale::Adapter));
        assert_eq!(other(|i| i.backend = "Dx12".into()), Err(Stale::Adapter));
        assert_eq!(other(|i| i.device += 1), Err(Stale::Adapter));
        assert_eq!(
            other(|i| i.driver_info = "565.0".into()),
            Err(Stale::Driver)
        );
        assert_eq!(
            p.check(
                &identity(),
                Support {
                    gpu_cut: false,
                    ..ALL
                }
            ),
            Err(Stale::Support)
        );
        let old = Profile {
            engine: "0.0.1".into(),
            ..p.clone()
        };
        assert!(matches!(
            old.check(&identity(), ALL),
            Err(Stale::Engine { .. })
        ));
        let old = Profile {
            benchmark: BENCHMARK_VERSION + 1,
            ..p
        };
        assert!(matches!(
            old.check(&identity(), ALL),
            Err(Stale::Benchmark { .. })
        ));
    }

    const BOTH: Allow = Allow {
        gpu_culling: true,
        gpu_cut: true,
    };
    const BIG: Work = Work {
        culling: 1_000_000,
        cut: 1_000_000,
    };

    #[test]
    fn without_a_profile_or_opt_in_the_defaults_stay() {
        let p = run(sweep(), ALL, crossover);
        let none = select(None, &identity(), ALL, BOTH, Overrides::default(), BIG);
        assert_eq!(
            (none.culling, none.cut, none.culling_source),
            (Culling::Cpu, CutSelection::Cpu, Source::Default)
        );
        // A profile that favours the GPU does not enable an experiment the consumer did not
        // opt into.
        let not_allowed = select(
            Some(&p),
            &identity(),
            ALL,
            Allow::default(),
            Overrides::default(),
            BIG,
        );
        assert_eq!(not_allowed.culling, Culling::Cpu);
        assert_eq!(not_allowed.culling_source, Source::Default);
    }

    #[test]
    fn a_profile_selects_by_work_and_a_stale_one_keeps_the_defaults() {
        let p = run(sweep(), ALL, crossover);
        let at = |work: u64| {
            select(
                Some(&p),
                &identity(),
                ALL,
                BOTH,
                Overrides::default(),
                Work {
                    culling: work,
                    cut: work,
                },
            )
        };
        let small = at(1_000);
        assert_eq!(
            (small.culling, small.culling_source.clone()),
            (Culling::Cpu, Source::Profile)
        );
        let big = at(40_000);
        assert_eq!(
            (big.culling, big.culling_source),
            (Culling::GpuIndirect, Source::Profile)
        );
        // The cut was never measured: the CPU, from the profile.
        assert_eq!(
            (big.cut, big.cut_source),
            (CutSelection::Cpu, Source::Profile)
        );
        // Selection is a pure function of its inputs.
        assert_eq!(at(40_000), at(40_000));

        let mut moved = identity();
        moved.driver_info = "new".into();
        let stale = select(Some(&p), &moved, ALL, BOTH, Overrides::default(), BIG);
        assert_eq!(stale.culling, Culling::Cpu);
        assert_eq!(stale.culling_source, Source::Stale(Stale::Driver));
    }

    #[test]
    fn overrides_win_where_supported() {
        let p = run(sweep(), ALL, crossover);
        let forced = Overrides {
            culling: Some(Culling::Cpu),
            cut: Some(CutSelection::Gpu),
        };
        let s = select(Some(&p), &identity(), ALL, Allow::default(), forced, BIG);
        assert_eq!(
            (s.culling, s.culling_source, s.cut, s.cut_source),
            (
                Culling::Cpu,
                Source::Override,
                CutSelection::Gpu,
                Source::Override
            )
        );
        // WebGPU has no counted multi-draw: a forced GPU cut falls back, and says so.
        let web = Support {
            gpu_cut: false,
            ..ALL
        };
        let s = select(None, &identity(), web, BOTH, forced, BIG);
        assert_eq!(
            (s.cut, s.cut_source),
            (CutSelection::Cpu, Source::Unsupported)
        );
    }
}
