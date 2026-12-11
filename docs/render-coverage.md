# Render coverage

Run `cargo test --workspace --locked` for the native renderer and kit reader, and
`bun install --frozen-lockfile` followed by `bun test packages` for three-lighting.
The Bevy oracle compares final images and measures GPU time. The table lists the
workload that exercises each stage through the public renderer or kit reader.

| Render stage | Correctness evidence | Benchmark and scaling evidence |
| --- | --- | --- |
| Mesh, texture, material and skin uploads, pool growth and binding lifetime | `tests/texture_ownership.rs`, `compact_vertices.rs`, `anisotropy.rs`, `work.rs`, mesh and pool unit tests | `examples/mesh_upload.rs`, material benchmark, `edit-resources` and `stream-resources` |
| Listed and retained preparation, grid maintenance, bounds, cascade fitting, draw grouping and encoding | `tests/work.rs`, `retained_instances.rs`, `shadow_controls.rs`, `renderer::projection`, `renderer::encode` | `examples/retained_instances.rs`, `scale_frame.rs`, `listed-sparse`, `listed-dense`, `retained-edit`, `retained-idle`, `encode-plain` and `encode-skinned` |
| CPU and GPU culling, cluster hierarchies, LOD cuts and compact geometry | `tests/gpu_culling.rs`, `virtual_geometry.rs`, `compact_vertices.rs`, GPU/CPU cut and image comparisons | `scripts/bench-gpu-driven.sh`, `examples/virtual_geometry.rs`, `terrain_lod.rs`, `indirect-cull` with independently varied instances and views |
| Local lights, shadow maps, sky LUTs, environment and PBR | `tests/clustered_lighting.rs`, `shadow_controls.rs`, `shooter_frame.rs`, sky unit tests and Bevy scenarios | `scripts/bench-forward-plus.sh`, oracle GPU timestamps, `examples/shooter_frame`, `cluster-lights` for CPU cluster assignment and per-fragment light visits |
| Material features, texture mapping, foliage, layered surfaces and reflections | Material-specific image and CPU reference tests under `tests/` and `packages/three-lighting/`, with named variants in [AGENTS.md](../AGENTS.md) | `scripts/material-bench.sh`, feature examples (including parallax, sampling, vegetation and water), and the [material benchmark](material-bench.md) |
| Grass, scatter, impostors and wind | `tests/grass.rs`, `grass_scatter.rs`, `impostor.rs`, `wind.rs`, shared placement fixtures and WebGL counterparts | `examples/grass_field.rs --time`, `vegetation --time`, WebGL grass runner, `grass-placement`, `scatter-draws` and `grass_field --scatter-prepare` |
| Emitter allocation, simulation, quads and particle lighting | `tests/particle_emitters.rs`, `headless.rs`, `underwater.rs`, three-lighting particle tests and the Hanabi oracle captures | `examples/emitter_cost.rs`, including `--saturated` and `--allocate`, particle oracle timings and the `particle-bursts` and `particle-allocation` work bounds |
| Fog, shafts, water, planar reflections and underwater passes | `tests/height_fog.rs`, `light_shafts.rs`, `water.rs`, `underwater.rs` and `reflections.rs` | `examples/foliage.rs --shafts`, `water --time`, `water --time-hidden` and `viewport-targets` for reflection texture bytes |
| Bloom, SSAO, TAA, grading, tone mapping, MSAA, resizing and overlay | `tests/bloom.rs`, `ssao.rs`, `temporal_aa.rs`, `color_grading.rs`, `render_scale.rs` and overlay oracle frames | Shooter bloom/SSAO runs, `examples/temporal_aa.rs`, `scale_frame --render-scale`, `viewport-targets` |
| Pipeline construction, warm-up, quality selection, hardware calibration, GPU timing and readback | `tests/warm_up.rs`, `pipeline_cache.rs`, `render_scale.rs`, quality/calibration unit tests, headless readbacks | `examples/first_draws.rs`, `calibrate.rs`, `budget_frame.rs` and `scripts/web-first-draws.sh` |
| Kit decoding and LOD selection | `kits/tests/`, three-lighting kit tests and shared fixture | `kit-textures`, `examples/kit_review.rs`, `kit_showcase.rs` and the vegetation workload |
| WebGL traversal, shadow caster lists, skeletons and material programs | `packages/three-lighting/frame-work.test.js`, `culling.test.js`, `shadow-casters.test.js`, `prepare.test.js` and WebGL oracle frames | `webgl-frame-walk` counts actual scene and pass traversal and skeleton updates, plus [browser hardware workloads](../scripts/browser-hardware.sh) |
| Production WebGPU adapter, canvas, frame loop, resize and device recovery | `scripts/web-lifecycle.sh` checks resize, stop during timing, restart and device recovery on the production crate in Firefox CI. `scripts/web-showcase.sh` also compares native and browser images. | `web/examples/scale_bench`, `budget_bench`, `first_draws` and the shooter showcase timing task |

The shared checker consumes the observed counters in the [work contract](../.performance/contract.json).
For example, the indirect-cull fixture varies the number of views independently of scene
size. The grass fixture holds the visible tiles fixed while resident tiles grow. Its counters
measure dispatched jobs and candidates. CPU preparation still checks each resident tile.
The scatter fixture counts draw lists examined and bytes uploaded to reset indirect draws.
Moving the camera or rewriting the same mesh topology reuses the draw descriptions.
Changing face culling refreshes the draw pipelines. Moving indices in the mesh pool rewrites
the span between the first and last changed argument. The placement still resets its GPU
counts on every encoded frame. The viewport fixture measures allocated target bytes at a
fixed aspect ratio. Shader cost is measured by rendering the relevant material/pass on the GPU.

For local native function coverage, run
`cargo llvm-cov --workspace --locked --lib --tests --example kit_review --json --output-path target/native-function-coverage.json`.
Native coverage excludes wasm-only adapter code. For timings, build release binaries before
taking the shared [GPU timing lease](../scripts/gpu-timing.sh). Use the same binary arguments,
adapter and driver for each side of an A/B comparison.

The runtime checker reports the bounds and measured scale points for each operation.
For example, `cluster-lights` counts both the fragments shaded and their light-loop
iterations using the GPU diagnostic buffer. With 1, 4 and 16 translucent layers,
`fragment-overdraw` checks that blended fragment invocations grow with coverage while
the opaque shading and masked depth counters stay fixed. `kit-textures` counts reads at the kit file
provider and uploads in the renderer while the number of references increases.
A deliberate replay with the largest sparse edit examining all 22,400 slots fails both
the constant-growth check and the one-slot budget.

The native tests and timing workloads exercise shaders through their render passes.
WebGPU adapter creation, canvas resizing and device recovery require a browser.
Use `bash scripts/web-showcase.sh chromium` to exercise those paths and time the
production WASM frame loop. Function entry counts alone cannot establish branch
coverage or a time bound for a shader helper.

## Release measurements

Compared with `213fd97` on an RTX 3060 Ti using Vulkan driver 595.112.07. The
shared engineering conventions resolved at `d3f519264c4de4f086d19a1c704de47fba37c5a4`. Each
binary used the same benchmark harness. The table gives the fastest and slowest of
three per-run medians from alternating release binaries under the GPU timing lease.
Other desktop processes, including Blender, shared the GPU.

| Workload | Original | With these changes |
| --- | ---: | ---: |
| Prepare 26,000 retained static instances and edit 16 retained units | 0.477–0.498 ms | 0.422–0.424 ms |
| Same scene, list the moving units and retain only static instances | 0.418–0.422 ms | 0.421–0.424 ms |
| Same scene, list all instances | 6.590–6.679 ms | 6.593–6.725 ms |
| Particle step, 1 burst requesting all 20 slots | 6.62–6.93 µs | 7.02–7.06 µs |
| Same emitter, 16 bursts | 8.69–8.80 µs | 6.91–7.06 µs |
| Same emitter, 256 bursts | 42.85–47.39 µs | 6.94–7.18 µs |

A separate run during a concurrent build and test sweep had much wider retained-edit
medians (0.488–0.588 ms before, 0.490–0.903 ms after). The reproducible regression
signals are slots examined and simulation rows uploaded. One retained edit examines one
slot at all three scene sizes. Streaming a new mesh and material examines zero.
A burst that fills the emitter leaves one burst row and one update row at every tested
queue length. Submitting the requests and counting the requested particles still take
work proportional to the queue length.

Run `cargo run --release --example retained_instances` and
`cargo run --release --example emitter_cost -- --saturated` to repeat the workloads. The corresponding Bevy/Hanabi oracle workloads
are `many_instances`, `particles_fountain` and `particles_100k`.

### Particle slot allocation

`emitter_cost --allocate` measures the CPU's first simulation step and removal of each
new batch after the GPU buffers have reached the batch size. Each cell gives the range
of three per-run medians from alternating release binaries. The original implementation
is `c1a83b3`, with the same benchmark added. The RTX 3060 Ti was shared with Blender and
the desktop during these measurements.

| New emitters | First step before | First step after | Removal before | Removal after |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.022 ms | 0.021–0.023 ms | 0.002 ms | 0.003 ms |
| 512 | 0.314–0.317 ms | 0.210–0.215 ms | 0.087–0.088 ms | 0.031 ms |
| 4,096 | 12.353–13.006 ms | 6.672–7.210 ms | 4.031–4.149 ms | 0.356–0.434 ms |

The particle pool now searches free ranges. Each new emitter in a contiguous batch
inspects one range, and subsequent steps inspect none. Fragmentation still matters.
After freeing alternate four-slot ranges, the work fixture places another four-slot
emitter in one probe. A five-slot emitter must examine every remaining gap to reach the
tail. The fixture checks both cases and reads back the surviving emitters’ particle counts.

### Grass scatter draw preparation

Run `cargo run --release --example grass_field -- --scatter-prepare`. The benchmark varies
draw lists from 1 to 512 and measures the CPU time inside `Renderer::prepare` on a moving
camera. The second case rewrites the same mesh before each timed call. With 512 lists the
three alternating release medians were 34.99–51.14 µs at `790b119` and 27.59–28.86 µs
with draw reuse. With the mesh rewritten they were 30.99–33.07 µs and 24.85–26.45 µs.
At one list the moving-camera timings overlapped (26.70–37.37 µs and 24.75–50.62 µs).
The RTX 3060 Ti shared the desktop and Blender. Each viewport keeps 20 CPU bytes per
draw list for the reset arguments. The GPU buffer sizes stay the same.

### WebGL instanced shadow matrices

`webgl-instanced-shadow` varies the source reservation (128, 4,096 and 65,536 slots)
and the partial view (2, 8 and 32 of 128 active instances). It counts the sphere-array
allocation during preparation and the actual WebGL matrix-buffer transfers during drawing.
It compares the pixels with the source mesh after visible and offscreen edits, queued
edits, a change of renderer and an in-place change to the geometry’s bounding sphere.

At 65,536 reserved slots the active spheres use 2 KiB. An initial eight-row view uploads
512 bytes. Moving an offscreen instance uploads zero bytes. Editing one visible row
uploads 64 bytes. If several rows change before the next draw, the upload spans the first
through last changed rows. A different renderer receives the visible prefix so its
buffer catches up. The CPU still recomputes active spheres after source matrix changes.

Run `bun run build` then `node scripts/bench-instanced-shadows.mjs` to time four partial
views. On Node 24.16.0 and a Ryzen 7 5700X, the ranges below are from three alternating
runs against `41a57ea`, each reporting the median of 25 warmed trials. Each source reserves
65,536 slots. Mesh creation, consumer edits and GPU transfers are outside the timer.

| Four shadow views | Before (µs) | After (µs) |
| --- | ---: | ---: |
| First preparation, 128 active and 8 visible per view | 3,453–4,039 | 44–49 |
| Moving views, 4,096 active and 2,048 visible per view | 467–525 | 141–169 |
| Moving views, 4,096 active and 8 visible per view | 79–80 | 73–87 |
