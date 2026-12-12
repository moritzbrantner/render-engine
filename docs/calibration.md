# One-time hardware calibration (#211)

render-engine has two choices between a CPU reference path and an opt-in GPU path:

| Choice | CPU reference (default) | Opt-in GPU path | Needs |
|---|---|---|---|
| Culling | `Culling::Cpu` | `Culling::GpuIndirect` (#71) | `INDIRECT_FIRST_INSTANCE`, 5 storage buffers per stage |
| Virtual geometry cut | `CutSelection::Cpu` | `CutSelection::Gpu` (#195) | also `MULTI_DRAW_INDIRECT_COUNT`, 7 storage buffers: never in browsers' WebGPU |

Which side is faster depends on the device and on the scene's size. `render_engine::calibration`
measures both sides **once per adapter, driver and engine version** and keeps the result as a
small versioned profile. Later launches reuse it.

Calibration is not dynamic resolution (#203):

- **Calibration** picks execution paths, once.
- **Dynamic resolution** (`render_scale`) adjusts visual cost every frame.

There is no continuous retuning and no path that flips back and forth during play.

## What the engine provides, and what the consumer owns

The `calibration` module is plain arithmetic. It reads no clock, file or GPU, and it compiles for
wasm32. The same measurements give the same profile, and the same profile and work give the same
selection.

| Engine (`render_engine::calibration`) | Consumer |
|---|---|
| `Plan`, `Calibrator`: the interleaved steps; `record`, `cancel`, `progress`, `finish` | When calibration runs (first launch, a settings button), its time budget and the loading UI |
| `Headless::calibration_frames` (native): per-frame CPU (`prepare` + `encode` + `submit`) and GPU timestamps of the same frames; in the browser `render_engine_web::timing::frame_times` (`frame_cpu_ms`, `passes`) | The scenes measured: representative of the game (the example uses `scale_scene` and the virtual-geometry terrain) |
| `Rules`, `Policy`, `Trial`: noise rejection, percentiles, thresholds | Storing the profile (`Profile::to_text` / `from_text`), where and when |
| `Profile::check`: whether a stored profile still applies (`Stale`) | Recalibrating when it is stale or on the player's request |
| `select`, `Selection::apply`: the paths for a viewport | The opt-in (`Allow`), explicit overrides (`Overrides`), the scene's size (`Work`) |

## Measuring

`Calibrator::new(plan, support)` lays out the run:

- Each workload is measured on each path the device supports.
- **Rounds are interleaved.** Each round measures every workload on both paths and alternates
  which path goes first, so drift in clocks or temperature falls on both paths alike.
- **Size and views.** A workload is `size` instances (culling) or clusters (cut), culled in
  `views` views. Its *work* is `size · views`, the culling work both paths share. Thresholds are
  set on that work.
- **GPU paths are skipped where they can't be compared.** A GPU path the device lacks is not
  measured. Without timestamps no GPU path is measured either, because the pipelined cost would
  be unknown.

The consumer then drives the run:

1. Ask for `next_step()`.
2. Render that workload on that path for `plan.frames` frames, after its own warmup.
3. Hand the frames to `record(step, frames, memory)`.

The run is bounded by the plan, and the consumer bounds it in time: `cancel()` stops it.

### Per-frame measurement

`Headless::calibration_frames` measures each frame the way the game runs it:

- `prepare` every frame, so CPU culling and the cut walk are in it.
- `encode` with `finish`, then `submit`.
- The passes' GPU time from timestamps, for the same frames.
- Frames go back to back in batches after the same 500 ms warmup as `gpu_frame_times`.

`memory` is the GPU memory only that path holds (`ViewportMemory::gpu_culling_bytes` /
`gpu_cut_bytes`).

### Scheduling cost

The calibrator stores the eligible paths for one sorted, deduplicated round. It derives
the round number and alternating path order from the recorded step count.
`Calibrator::plan` returns the consumer's original plan, including workload order and
duplicates. Cancelling leaves the recorded and planned counts available through
`progress`.

The `calibration-schedule` work check measures bytes allocated during construction with
4, 32 and 256 workloads and 1, 8 and 64 rounds. The workloads alternate between a
GPU-capable choice and a CPU-only choice. Setup allocated 240, 1,920 and 15,360 bytes
respectively on x86-64 at every round count. The previous implementation allocated
1,395,632 bytes at 256 workloads and 64 rounds. Recorded frame samples have their own
storage, outside this setup measurement.

Run `cargo test --release --locked --test calibration_schedule time_calibration_schedule -- --ignored --nocapture`
to time setup and recording one supplied frame sample per step. On a Ryzen 7 5700X,
three paired runs gave the following ranges of median CPU time. The benchmark includes
cloning the input plan and dropping the run. Rendering and GPU timing are outside it.

| Workloads × rounds | Cancel after first step, before → after | Record every step, before → after |
| --- | --- | --- |
| 7 × 3 | 1.01–1.04 → 0.23–0.25 µs | 2.47–2.48 → 1.77–1.80 µs |
| 32 × 8 | 9.15–9.25 → 0.65–0.66 µs | 27.2–27.6 → 19.3–19.8 µs |
| 256 × 64 | 537–545 → 5.30–5.36 µs | 1.99–2.01 → 1.49–1.55 ms |

## Deciding

**The pipelined bottleneck.** Each frame's cost is `max(cpu_ms, gpu_ms)`: while the GPU draws one
frame, the CPU prepares the next. This is not the sum of two isolated timings. A GPU path that
moves work off a busy CPU onto a GPU with headroom wins, even if CPU plus GPU adds up to more.

A measurement (one path at one workload) is **rejected** when:

- it has a frame with a non-finite or negative time (`Invalid`);
- a frame has no GPU time (`NoGpuTime`);
- it has fewer than `min_frames` frames (`TooFew`, default 30);
- its p95 is more than `max_tail_ratio` × its p50 (`Noisy`, default 2).

At each workload, **the GPU path wins** only if both are true:

- its p50 is at least `margin` (default 10 %) below the CPU path's p50;
- its p95 is no worse than the CPU path's.

Otherwise the CPU path wins. Where either measurement was rejected, that workload is inconclusive.

The policy for a choice is **`GpuFrom { work }`**: the least work at and above which every
measured workload favours the GPU path. A loss or an inconclusive workload raises the threshold
above it. Below the smallest workload measured, and where nothing favours the GPU path, the CPU
reference stays. Above the largest workload measured, the GPU path keeps winning: its advantage
grows with the work.

The policy is **`Cpu(reason)`** when the device lacks the path (`unsupported`), has no
timestamps (`no-timing`), the run was cancelled (`incomplete`), every workload was rejected
(`inconclusive`), the choice wasn't measured (`not-measured`), or the GPU path never clearly won
(`measured`).

## The profile

`Profile::to_text` writes a header (`render-engine-calibration 1`), then one `key value` line per
field and one `trial` line per measurement (its CPU, GPU and frame p50/p95, its memory, any
rejection). The 10-trial quick run below is 1.2 KB. `Profile::from_text` rejects another schema,
a missing, unknown or duplicate field and a malformed value. The consumer then keeps the
defaults.

What a profile records about the device is what wgpu reports (`Identity::of(&AdapterInfo)`):

- backend;
- adapter name;
- vendor and device ids;
- device type;
- driver and driver info.

It is matched locally, never sent anywhere, and nothing else about the machine is read.

`Profile::check(identity, support)` reports a stored profile **stale** (`Stale`) when it was
measured:

- by another engine version or benchmark version (`BENCHMARK_VERSION`, bumped when the workloads
  or the measurement change);
- on another adapter or backend;
- with another driver or driver version;
- while the device offered other GPU paths or timestamps;
- by a cancelled run.

A stale profile selects nothing: the defaults stay until the consumer recalibrates.

## Selecting

```rust
use render_engine::calibration::{select, Allow, Identity, Overrides, Profile, Support, Work};

let identity = Identity::of(&adapter.get_info());
let support = Support::of(&renderer.capabilities());
let profile = std::fs::read_to_string(&path).ok().and_then(|t| Profile::from_text(&t).ok());
// Once the scene is loaded: its instances (or clusters) times its views.
let work = Work { culling: instances * views, cut: clusters * views };
let allow = Allow { gpu_culling: true, gpu_cut: false }; // the experiments the game opts into
let selection = select(profile.as_ref(), &identity, support, allow, Overrides::default(), work);
selection.apply(&mut viewport, &renderer)?;
```

`select` decides each choice in this order:

1. **An override** (`Overrides`, from a settings menu or a flag) wins wherever the device supports
   it, opted into or not. A GPU override the device lacks falls back to the CPU path
   (`Source::Unsupported`). WebGPU's missing counted multi-draw is the case that needs this.
2. **Not allowed:** without the consumer's opt-in (`Allow`), the CPU reference
   (`Source::Default`). **Calibration never enables an experiment the game did not ask for.**
3. **No profile:** the CPU reference (`Source::Default`).
4. **A stale profile:** the CPU reference (`Source::Stale(why)`).
5. **Otherwise** the profile's policy for the viewport's work (`Source::Profile`).

Select once per loaded scene, not per frame.

Without opting in, and without overrides, nothing changes: `Culling::Cpu` and `CutSelection::Cpu`
remain the defaults. Explicit `set_culling` / `set_cut_selection` calls behave as before.

## The example

`examples/calibrate.rs` is a consumer:

- **What it measures.** Culling on the Greyhaven-scale scene (`scale_scene`) at 2 000, 8 000,
  22 000 and 44 000 instances in 5 views. The cut on the virtual-geometry terrain at 5, 6 and 7
  levels (up to 2.1 M source triangles). 60 frames per step, in 3 rounds.
- **Budget and storage.** It has a 300 s budget (checked between steps) and stores
  `target/calibration/profile.txt`.
- **Later launches** reuse the profile while `check` passes, and measure again when it is stale
  or with `--recalibrate`.
- **Output.** One JSON line:
  - the adapter and driver, and whether the profile was measured or reused, or why it was stale;
  - the run's duration and the profile's size;
  - every trial's CPU/GPU/frame p50 and p95 and memory;
  - the policies and the selected paths, with their sources;
  - per workload, the selected path's frame p50 against the fixed CPU and GPU baselines;
  - each GPU path's frame against its CPU reference: pixels that differ and the largest channel
    difference.

```sh
cargo run --release --example calibrate -- --allow-gpu-culling --allow-gpu-cut
cargo run --release --example calibrate -- --recalibrate --budget-s 120
cargo run --release --example calibrate -- --culling gpu --cut cpu     # overrides
WGPU_FORCE_FALLBACK_ADAPTER=1 cargo run --release --example calibrate -- --quick   # lavapipe
```

Exact visibility and triangle parity between each GPU path and its CPU reference stays with
`tests/gpu_culling.rs` and `tests/virtual_geometry.rs`.

## Evidence

**Timings are evidence, not CI gates.** The unit tests in `src/calibration.rs` cover:

- profile resolution and thresholds;
- capability rejection;
- invalidation;
- missing, noisy and invalid samples;
- overrides and reproducibility.

All of them use fixed inputs and no GPU.

### lavapipe (software, 2026-12-01)

`--quick` on llvmpipe (Mesa 26.0.8, LLVM 21.1.8, Vulkan) under WSL2 measured culling at 266,
1 016 and 4 016 instances and the cut at 85 and 341 clusters, 2 rounds of 30 frames:

- **Duration:** 335 s.
- **Profile size:** 1.2 KB.
- **Rejected as noisy:** the 1 016-instance GPU run, both 4 016-instance runs and the 341-cluster
  GPU run (p95 over 2× p50).
- **Measured, not faster:**
  - culling at 266 instances: GPU 87.1 ms against CPU 80.3 ms frame p50;
  - cut at 85 clusters: GPU 127.7 ms against CPU 111.7 ms.
- **Result:** both choices stay on the CPU path (`measured`).
- **Second launch:** reused the profile.
- **Parity:** both GPU paths drew frames identical to their CPU references (0 differing pixels).

A software adapter runs "GPU" work on the same CPU, so this shows only that the protocol works
end to end. It says nothing about crossovers.

### RTX 3060 Ti, native (2026-12-03)

`cargo run --release --example calibrate -- --recalibrate --allow-gpu-culling --allow-gpu-cut`
on an NVIDIA GeForce RTX 3060 Ti (Vulkan, driver 595.99.02, Linux), at 1280 × 720. The full
sweep: 7 workloads, 3 rounds of 60 frames, 42 steps. The desktop's Chrome shared the GPU
(56 % utilisation when checked right after the first run).

- **Duration:** 29.3 s (a second `--recalibrate` run: 32.8 s), within the 300 s budget.
- **Profile size:** 1 546 bytes (second run: 1 542).
- **Result:** both choices stay on the CPU path, in both runs. Culling: `measured` (the GPU path
  never won). Cut: `inconclusive` (every workload where the GPU path might win had a noisy
  measurement on one side).
- **Selected** for the 22 016-instance scene and the 21 845-cluster terrain: `Culling::Cpu` and
  `CutSelection::Cpu`, both from the profile (`Source::Profile`).
- **Second launch** (no `--recalibrate`): reused the profile.
- **Parity:** at those sizes each GPU path drew a frame identical to its CPU reference: 0
  differing pixels, for culling and for the cut.
- **Memory** only the GPU path holds: GPU culling 164 880 bytes at every size (its tables are
  per group and view, not per instance); GPU cut 134 704, 534 064 and 2 131 504 bytes at 1 365,
  5 461 and 21 845 clusters.

Per path, first run, in milliseconds (frame = `max(cpu, gpu)` per frame; 180 frames each):

| Workload | Path | CPU p50 / p95 | GPU p50 / p95 | Frame p50 / p95 | Rejected |
|---|---|---|---|---|---|
| culling 2 016 × 5 | CPU | 0.721 / 1.257 | 0.596 / 0.725 | **0.741** / 1.257 | |
| | GPU | 1.677 / 2.391 | 0.643 / 0.766 | 1.677 / 2.391 | |
| culling 8 016 × 5 | CPU | 1.086 / 1.481 | 0.758 / 0.882 | **1.086** / 1.481 | |
| | GPU | 2.017 / 2.833 | 0.816 / 0.938 | 2.017 / 2.833 | |
| culling 22 016 × 5 | CPU | 1.171 / 1.504 | 1.024 / 1.407 | **1.180** / 1.582 | |
| | GPU | 2.487 / 7.241 | 1.094 / 1.857 | 2.547 / 7.241 | noisy |
| culling 44 016 × 5 | CPU | 1.651 / 4.691 | 1.448 / 1.785 | 1.663 / 4.691 | noisy |
| | GPU | 3.373 / 4.814 | 1.653 / 4.469 | 3.580 / 4.969 | |
| cut 1 365 × 5 | CPU | 0.414 / 0.533 | 0.896 / 2.283 | 0.896 / 2.329 | noisy |
| | GPU | 0.290 / 0.435 | 0.953 / 2.357 | 0.953 / 2.357 | noisy |
| cut 5 461 × 5 | CPU | 0.635 / 0.927 | 1.069 / 2.325 | 1.069 / 2.328 | noisy |
| | GPU | 0.281 / 0.411 | 1.145 / 1.156 | 1.145 / 1.167 | |
| cut 21 845 × 5 | CPU | 0.883 / 1.282 | 1.315 / 3.135 | 1.315 / 3.135 | noisy |
| | GPU | 0.281 / 0.510 | 1.375 / 2.707 | 1.375 / 2.707 | |

**The selected policy against fixed baselines** (frame p50, ms): wherever both were measured
cleanly, the selected CPU path is the faster one. Fixed GPU culling costs 0.93–1.37 ms more per
frame than the selected policy at 2 016–22 016 instances (1.68, 2.02, 2.55 against 0.74, 1.09,
1.18), and 1.9 ms more at 44 016 against the CPU path's (noisy) 1.66. For the cut, no workload
has both paths clean in the first run; their frame p50s are within 0.06–0.08 ms of each other
(CPU 0.90, 1.07, 1.32 against GPU 0.95, 1.15, 1.38), so fixed GPU cut selection would gain
nothing here.

What the numbers say:

- **GPU culling costs this scene CPU time.** Its CPU side is about twice the CPU path's at every
  size, and its GPU time is no lower. This matches #71's finding for scenes with many runs
  (`docs/gpu-driven-experiment.md`), where the GPU path encodes more indirect draws than the
  CPU path draws and the sort and instance upload stay in `prepare`; the per-phase split was not
  measured here.
- **GPU cut selection takes the cut walk off the CPU** (CPU p50 0.28–0.34 ms against
  0.41–0.99 ms across both runs), but this terrain is GPU-bound on both paths, so the pipelined frame is not faster. In the second run
  the GPU path was faster at 21 845 clusters (1.40 against 2.60 ms frame p50) but its p95 was
  over 2× its p50 and was rejected: on a shared, noisy GPU the CPU reference stays, as the rules
  intend.

**No integrated GPU is available on this machine**, so the issue's integrated-GPU row (#121) is
not measured. Run the same command on one and record it here.

### Browser: WebGPU in Chromium and Firefox (2026-12-03)

The browser run is `scale_bench`'s `calibrate` export (`web/examples/scale_bench/main.rs`), the
page `web/scale/calibrate.html`, run by:

```sh
bash scripts/web-scale.sh chromium                 # builds web/scale/pkg (then times the scene)
node web/scale/run.mjs chromium calibrate          # measures, then reloads and reuses
xvfb-run -a node web/scale/run.mjs firefox calibrate
```

- **The page is the consumer.** It keeps the profile text in `localStorage`, hands it back on
  the next load and decides when to measure (`?recalibrate=1`, `?budget-s=`). The engine stores
  nothing (D7).
- **What it measures.** Culling on the same scale scene at the same four sizes, 3 rounds of 60
  frames, through `render_engine_web::timing::frame_times` (per-frame `performance.now()` CPU
  times and timestamp-query GPU times).
- **Only supported paths.** WebGPU has no `MULTI_DRAW_INDIRECT_COUNT`, so `Support::gpu_cut` is
  false and the cut is not measured. The profile records the cut policy as `unsupported`. A GPU
  cut override resolves to `CutSelection::Cpu` with `Source::Unsupported` (reported as
  `gpuCutOverride`).
- **Parity** of GPU culling in the browser stays with `scripts/browser-gate.sh`, which runs the
  GPU culling scenario against the oracle's images.

Results on the same RTX 3060 Ti (frame p50 / p95 in ms; CPU path, then GPU path):

| | Chromium 159 (Vulkan, unquantised timestamps) | Firefox 159 (Xvfb) |
|---|---|---|
| Adapter identity | "NVIDIA GeForce RTX 3060 Ti" | empty: Firefox reports no adapter name or driver |
| Duration, profile size | 59.9 s, 946 bytes | 47.6 s, 895 bytes |
| Reload | reused the profile (page 0.7 s) | reused the profile (page 1.8 s) |
| culling 2 016 × 5 | 1.41 / 2.50; GPU 0.83 / 2.83, noisy | 1.38 / 2.51; GPU 1.06 / 2.53, noisy |
| culling 8 016 × 5 | 2.01 / 2.90; GPU 2.11 / 3.22 | 2.07 / 2.79; GPU 1.70 / 2.89 |
| culling 22 016 × 5 | 2.27 / 3.12; GPU 2.68 / 25.95, noisy | 2.39 / 3.23; GPU 2.66 / 3.37 |
| culling 44 016 × 5 | 3.22 / 5.06; GPU 3.64 / 54.27, noisy | 3.09 / 5.03; GPU 3.33 / 5.37 |
| GPU culling memory | 164 880 bytes | 164 880 bytes |
| Policies | culling `measured`, cut `unsupported` | culling `measured`, cut `unsupported` |
| Selected (22 016 instances) | `Culling::Cpu`, `CutSelection::Cpu` (`Profile`) | same |

In both browsers the scene is GPU-bound (GPU 0.7–3.4 ms against CPU 0.35–1.5 ms), so the
pipelined frame barely depends on the culling path. Firefox's GPU culling at 8 016 instances was
18 % faster at p50 but worse at p95, so the CPU reference stays. In Chromium the GPU path's CPU
p95 rose to 26 and 54 ms at 22 016 and 44 016 instances; Firefox shows no such tail on the same
workloads, and natively the largest was 7.2 ms (GPU path, 22 016 instances). The cause is not
established; Chromium's command transfer to its GPU process blocking under back-to-back
submission is the likely one. The rules reject those measurements as noisy.

Firefox gives no adapter name or driver, so its profile is matched on the backend, vendor and
device ids and device type that it does report: a change of GPU within those does not invalidate
it.

WebGL 2 keeps its existing three-lighting path and capability fallback: there are no GPU paths to
choose between there.

## Scope

This first slice covers visibility (culling) and virtual geometry (cut selection) only.

- Skinning, particles and other workloads come later, and only once equivalent existing
  alternatives and a measurable benefit exist.
- Calibration chooses between paths the renderer already has: no new algorithm, no new
  renderer.
- Gameplay, physics and terrain generation stay out of render-engine (D7).
