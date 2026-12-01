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
| `Headless::calibration_frames` (native): per-frame CPU (`prepare` + `encode` + `submit`) and GPU timestamps of the same frames | The scenes measured: representative of the game (the example uses `scale_scene` and the virtual-geometry terrain) |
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

### Hardware: not measured yet

The issue's report needs a hardware GPU: calibration duration, profile size, per-path CPU/GPU
p50/p95, memory and the resulting selections on the RTX 3060 Ti and an integrated GPU (#121).
It is **not measured yet**: this machine has only lavapipe. To produce it on a hardware machine,
run:

```sh
cargo run --release --example calibrate -- --recalibrate --allow-gpu-culling --allow-gpu-cut
```

Then record the JSON line here. Pick the GPU with `WGPU_ADAPTER_NAME=<part of its name>` if it
has more than one.

### Browser: not built yet

The `calibration` module compiles for wasm32, and `select` already resolves WebGPU's lack of
`CutSelection::Gpu` (`Source::Unsupported`, tested). A browser calibration run needs a
`render-engine-web` measuring loop with the browser's timestamp queries (`GpuFrameTimer`) and the
page's own storage; it isn't built yet.

WebGL 2 keeps its existing three-lighting path and capability fallback: there are no GPU paths to
choose between there.

## Scope

This first slice covers visibility (culling) and virtual geometry (cut selection) only.

- Skinning, particles and other workloads come later, and only once equivalent existing
  alternatives and a measurable benefit exist.
- Calibration chooses between paths the renderer already has: no new algorithm, no new
  renderer.
- Gameplay, physics and terrain generation stay out of render-engine (D7).
