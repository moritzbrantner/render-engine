# Render coverage

Performance work goes [from the whole down](time-tree.md): this table is its lower levels.

Run `cargo test --workspace --locked` for the native renderer and kit reader, and
`bun install --frozen-lockfile` followed by `bun test packages` for three-lighting.
The Bevy oracle compares final images and measures GPU time. The table lists the
workload that exercises each stage through the public renderer or kit reader.

| Render stage | Correctness evidence | Benchmark and scaling evidence |
| --- | --- | --- |
| Mesh, texture, material and skin uploads, pool growth and binding lifetime | `tests/texture_ownership.rs`, `compact_vertices.rs`, `anisotropy.rs`, `work.rs`, mesh and pool unit tests | `examples/mesh_upload.rs`, material benchmark, `mesh-upload-preparation`, `edit-resources`, `stream-resources`, `texture-upload` and `texture-region` |
| Listed and retained preparation, grid maintenance, bounds, cascade fitting, draw grouping and encoding | `tests/work.rs`, `retained_instances.rs`, `shadow_controls.rs`, `renderer::projection`, `renderer::encode` | `examples/retained_instances.rs`, `scale_frame.rs`, `listed-sparse`, `listed-dense`, `retained-edit`, `retained-idle`, `encode-plain` and `encode-skinned` |
| CPU and GPU culling, cluster hierarchies, LOD cuts and compact geometry | `tests/gpu_culling.rs`, `virtual_geometry.rs`, `compact_vertices.rs`, GPU/CPU cut and image comparisons | `scripts/bench-gpu-driven.sh`, `examples/virtual_geometry.rs`, `terrain_lod.rs`, `indirect-cull` with independently varied instances and views, and `grid-root-storage` for streamed terrain |
| Local lights, shadow maps, sky LUTs, environment and PBR | `tests/clustered_lighting.rs`, `shadow_controls.rs`, `shooter_frame.rs`, sky unit tests and Bevy scenarios | `scripts/bench-forward-plus.sh`, oracle GPU timestamps, `examples/shooter_frame`, `cluster-lights` for CPU cluster assignment and per-fragment light visits |
| Material features, texture mapping, foliage, layered surfaces and reflections | Material-specific image and CPU reference tests under `tests/` and `packages/three-lighting/`, with named variants in the [engine map](engine-map.md) | `scripts/material-bench.sh`, `parallax-wgsl` and `parallax-glsl` for march reads, feature examples (including parallax, sampling, vegetation and water), and the [material benchmark](material-bench.md) |
| Grass, scatter, impostors and wind | `tests/grass.rs`, `grass_scatter.rs`, `impostor.rs`, `wind.rs`, shared placement fixtures and WebGL counterparts | `examples/grass_field.rs --time`, `vegetation --time`, WebGL grass runner, `grass-placement`, `scatter-draws` and `grass_field --scatter-prepare` |
| Emitter allocation, simulation, quads and particle lighting | `tests/particle_emitters.rs`, `headless.rs`, `underwater.rs`, three-lighting particle tests and the Hanabi oracle captures | `examples/emitter_cost.rs`, including `--saturated`, `--allocate` and `--feed`, particle oracle timings, `scripts/bench-particle-feed.mjs`, and the `particle-bursts`, `particle-allocation`, `native-particle-feed` and `webgl-particle-feed` work bounds |
| Fog, shafts, water, planar reflections and underwater passes | `tests/height_fog.rs`, `light_shafts.rs`, `water.rs`, `underwater.rs` and `reflections.rs` | `foliage --fog-rays` for CPU density and transmittance, `foliage --height-fog` and `--shafts` for GPU timing, `mist-box-wgsl` and `mist-box-rays-js` for box integration work, `water --time`, `water --time-hidden` and `viewport-targets` for reflection texture bytes |
| Bloom, SSAO, TAA, grading, tone mapping, MSAA, resizing and overlay | `tests/bloom.rs`, `ssao.rs`, `temporal_aa.rs`, `color_grading.rs`, `render_scale.rs` and the two HUD oracle frames | [Bloom setting changes and shooter captures](bloom.md#viewport-updates), [SSAO look changes and shooter replays](ssao.md#changing-an-active-look), `examples/temporal_aa.rs`, `scale_frame --render-scale`, `viewport-targets`, [HUD upload and draw batching](#hud-overlay-quads) |
| Pipeline construction, warm-up, quality selection, hardware calibration, GPU timing and readback | `tests/warm_up.rs`, `pipeline_cache.rs`, `render_scale.rs`, quality/calibration unit tests, `tests/calibration_schedule.rs`, headless readbacks | `examples/first_draws.rs`, `calibrate.rs`, [calibration schedule setup and traversal](calibration.md#scheduling-cost), `budget_frame.rs` and `scripts/web-first-draws.sh` |
| Clip sampling, blending and joint palettes | `animation/tests/`, `kits/tests/skinned.rs` | `cargo bench -p render-engine-animation`, `examples/figure_animation.rs` |
| Kit decoding and LOD selection | `kits/tests/`, three-lighting kit tests and shared fixture | `kit-textures`, `examples/kit_review.rs`, `kit_showcase.rs` and the vegetation workload |
| WebGL traversal, shadow caster lists, skeletons and material programs | `packages/three-lighting/frame-work.test.js`, `culling.test.js`, `shadow-casters.test.js`, `prepare.test.js` and WebGL oracle frames | `webgl-frame-walk` counts actual scene and pass traversal and skeleton updates, `webgl-batch-shadow` measures each partial view’s draw-list storage and uploads, plus [browser hardware workloads](../scripts/browser-hardware.sh) |
| Production WebGPU adapter, canvas, frame loop, resize and device recovery | `scripts/web-lifecycle.sh` checks resize, stop during timing, restart and device recovery on the production crate in Firefox CI. `scripts/web-showcase.sh` also compares native and browser images. | `web/examples/scale_bench`, `budget_bench`, `first_draws` and the shooter showcase timing task |

The foliage wind probes execute the native and WebGL displacement shaders on 1, 8 and
64 vertices. They check tip motion against the CPU references and count lattice hashes
in calm, steady and gusting wind. Run `bun scripts/bench-foliage-wind.ts` after
`bun run build` to time the JavaScript reference. The release `foliage` example takes
`--steady-wind` and `--wind` to time the corresponding native draws.

For foliage crowns, `foliage-crown-queries` counts radius reads in four public
geometry queries at 1, 16 and 256 points. Each query reads the three axes once.
Run `bun run build` and `node scripts/bench-foliage-crown.mjs` to time the
queries and the kit's leaf-material setup separately. Against `51d971d`, three
paired runs gave 1.118–1.168 µs per four-query set before reusing the clamped
radii and 0.976–0.994 µs afterwards, with identical checksums. The kit workload
alternates a declared crown and one fitted from bounds, constructs a lit material
through the foliage preset, reads its uniform and disposes it. Its times overlapped
(17.44–17.88 µs before, 17.40–17.89 µs after). These CPU measurements exclude
drawing. The native and WebGL foliage-volume tests check rendered crowns.
Run `cargo test --release --locked --test foliage_volume time_crown_queries -- --ignored --nocapture`
for the native geometry benchmark, which also evaluates the interior light term.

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
provider and uploads in the renderer while the number of references increases. After
the first colour and data uploads, the kit loader borrows the image path for cache
lookups. The fixture measures zero heap allocations across the remaining references.
Run `cargo test --release --locked -p render-engine-kits --test load time_cached_kit_textures -- --ignored --nocapture`
to time warm lookups across 1, 64 and 1,024 images with both colour spaces resident.
A deliberate replay with the largest sparse edit examining all 22,400 slots fails both
the constant-growth check and the one-slot budget.

The native tests and timing workloads exercise shaders through their render passes.
WebGPU adapter creation, canvas resizing and device recovery require a browser.
Use `bash scripts/web-showcase.sh chromium` to exercise those paths and time the
production WASM frame loop. Function entry counts alone cannot establish branch
coverage or a time bound for a shader helper.

## Consumer frame measurements

A function benchmark measures the work in its timer. To assess a change in a
game, first check where the game calls the function, at what frequency and with
which inputs. Compare the same consumer scene and inputs on both builds. A
cache can move work into loading, invalidation or teardown and increase retained
memory. Those changes need measurements in the affected phases. The day-cycle
comparison below covers steady frames in the MMORPG's Ranger loader.

## Sun and moon day cycle

The game owns its clock. Native and three-lighting now reduce a clock outside
one day before converting it to radians, and reduce the moon lag before
subtracting it. Shared signed-hour cases check both directions against an orbit
starting at midnight, including fractional and very large lags. The native
implementation previously missed the direction tolerance after 1,024 days and
three-lighting lost the lag on a clock of 2⁶⁰ hours. Both ports also check the
afternoon inverse and its limits.

`day-cycle-native` measures heap allocations for the two directions and an
inverse query. `day-cycle-js` observes calls to sine, cosine and arcsine, and
counts arguments larger than 3π. At 64 frames and 1,048,576 elapsed days the
native path allocated nothing. JavaScript made 704 trig calls on both versions.
Calls with large arguments fell from 256 to zero.

Run `cargo test --release --locked --test day_cycle -- --ignored --nocapture`
and, after `bun run build`, `node scripts/bench-day-cycle.ts`. Each timed query
set evaluates the sun, moon and one changing elevation. The table gives ranges
of three alternating run medians in ns per set against `1e6142d` on a Ryzen 7
5700X and Node 24.16.0. Each median covers eleven batches of 65,536 query sets
after seven warm-up batches.

| Elapsed days | Native before | Native after | Node before | Node after |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 41.36–41.90 | 35.91–36.00 | 115.65–115.85 | 86.12–87.01 |
| 1,024 | 44.83–45.02 | 46.17–46.23 | 148.69–152.06 | 151.87–152.02 |
| 1,048,576 | 44.83–44.94 | 46.41–46.70 | 513.60–516.33 | 113.83–114.17 |

### MMORPG lighting and rendered frames

The MMORPG presentation clock already emits hours within a day. On consumer
revision `760291c95`, the Outpost lighting workload `largestSceneLightReply`
passes sun elevation to the game's real WASM lighting binding. In isolated
web checkouts using each engine build, a 256-frame lap made 256 sun queries
and the largest reply was 504 bytes on both. Across three alternating runs the
median time per frame in this workload was 1.858–1.964 µs on the baseline
(`cc058ca`) and 1.845–1.912 µs with the day-cycle change. This measurement
includes the game’s lighting calculation and excludes drawing.

To repeat the rendered comparison, build the MMORPG's `ranger-loader.html` in
two separate checkouts with the same game sources, WASM and character bundles.
These runs used the wardrobe adapter from [MMORPG #1903](https://github.com/moenarch-games/mmorpg/pull/1903)
on both sides. The older adapter fails to compile a streamed garment on the baseline renderer.
Resolve the three-lighting dependency to the baseline and candidate builds
respectively and serve the two production builds locally. Run:

```sh
bash scripts/gpu-timing.sh ab --rounds 3 \
  --a 'node scripts/bench-mmorpg-ranger.mjs http://localhost:8001/ranger-loader.html' \
  --b 'node scripts/bench-mmorpg-ranger.mjs http://localhost:8002/ranger-loader.html'
```

The Ranger loader sets its lighting once at hour 15. It exercises shader
compatibility and the resulting image. The Outpost workload above exercises
changing the lighting every frame. The Ranger driver waits for an indexed
draw with the garment normal-array program, then runs the game's frame callback
at a fixed animation pose. After 20 warm-ups, it measures 60 frames from CPU
submission through a one-pixel synchronous readback. A separate frame supplies
draw counts and a pixel digest. Timings exclude loading and display presentation.

All six runs drew 34 calls, including six garment draws, on an RTX 3060 Ti
in Chromium (ANGLE Vulkan). The 320 × 216 RGBA readbacks were byte-identical
(SHA-256 `540cfaa62ee1337cd4154ac05ab523f76017c963b44821c61cbe07e297dabd7a`).
The table gives the range across three alternating rounds. The GPU lease
reported GNOME Control Center sharing the device. Run-to-run variation was
large, and the measurements establish no game frame-time improvement.

| Ranger frame (ms) | Before | After |
| --- | ---: | ---: |
| CPU submission p50 | 0.78–0.89 | 0.81–0.88 |
| CPU submission p95 | 0.87–1.24 | 0.97–1.03 |
| Through readback p50 | 1.53–2.33 | 1.58–3.58 |
| Through readback p95 | 1.63–2.43 | 1.71–3.80 |

## Native WGSL function coverage

Capture a test and a benchmark separately from the repository root. Each command prints
the directory containing its device traces and workload log. The material benchmark's own
device also supports capture. Use `record --parent <directory>` to store large traces
on another volume.

```bash
cargo build --locked --features shader-trace --example shader_commands --example first_draws
driver=scripts/trace-shader-functions.py
test_run=$(python3 "$driver" record test bloom-threshold -- cargo test --locked \
  --features shader-trace --test bloom a_threshold_leaves_a_scene_without_bright_light_alone -- --exact)
bench_run=$(python3 "$driver" record bench first-draws -- bash scripts/gpu-timing.sh run -- \
  target/debug/examples/first_draws --mode warm-up --frames 45 --aa taa)
python3 "$driver" report --reader target/debug/examples/shader_commands \
  --out target/shader-coverage "$test_run" "$bench_run"
```

`functions.csv` lists functions in tracked WGSL files and the four SSAO shader headers
embedded in Rust. Each row gives the source file, line, and test and benchmark workloads
that could call the function. `commands.jsonl` records submitted draws and
dispatches by module, entry point and command kind. It includes the count of commands
and the source candidates for each reachable helper. `workloads.json` records the
commands and revisions. The report rejects failed captures and changes to shader source
hashes. Choose a fresh output directory for each report.

The reader follows the active pipeline at submission and the Naga call graph for that
stage of the assembled shader. A direct draw or dispatch with zero work contributes
nothing. Indirect commands have a separate label because their GPU counts can be zero.
A conditional call can appear when its branch never runs. Inspect the workload's output
assertions, GPU work counters and timed interval to establish correctness, growth and
cost. Use ordinary release builds for performance measurements.

Some pipelines rewrite shader function bodies and entry-point names. To identify these
variants, `prepare` copies tracked sources to a fresh directory and marks each WGSL
definition there. Run the relevant workload in that copy, then pass its trace directory
as additional source information when reporting the original workloads. Give that build
its own Cargo target directory to keep its annotated binaries separate.

```bash
copy=$(mktemp -d)/source
python3 "$driver" prepare "$copy"
mkdir "$copy/origins"
(cd "$copy" && CARGO_TARGET_DIR="$copy/target" RENDER_SHADER_TRACE_DIR="$copy/origins" cargo test --locked \
  --features shader-trace --test bloom a_threshold_leaves_a_scene_without_bright_light_alone -- --exact)
python3 "$driver" report --reader target/debug/examples/shader_commands --origins "$copy/origins" \
  --out target/shader-coverage-origins "$test_run" "$bench_run"
```

The report accepts the markers only when removing them reproduces the observed module
byte for byte. It also matches unchanged function text, using surrounding source for
duplicate definitions. Ambiguous and unidentified calls remain in the command details
and contribute no hit to the inventory.

A sample with seven correctness workloads and three benchmark workloads covered bloom,
mist, temporal passes, polar impostors, particle bursts, grass scatter, GPU cut selection,
first draws, shooter bloom and procedural stone generation. The shader sources match
`4802abd`. Of 478 definitions, 359 were reachable from both kinds of workload, 72 from
tests alone, and 23 from benchmarks alone. The 24 outside this sample included pixel
depth offset, emulated shadows and the two-draw underwater fallback. All helpers
reachable in its 239 stage and command records resolved to one source definition,
including 21 rewritten function names or bodies. The stone benchmark exercised all
21 functions in its shader and exposed a mismatch with the version 2 kit's canonical
texels (issue #475).

### Atmospheric transmittance in the sky pass

On devices without dual-source blending, the sky pass multiplies the background by the
mean of the red, green and blue transmittances. The native test renders the same daylight
over black and white backgrounds and subtracts the two linear HDR frames. It checks the
gain at three elevations, including stronger attenuation near the horizon. On adapters
supporting both paths, the measured scalar is within 0.002 of the dual-source mean.
Separate correctness and benchmark command traces reached the fragment entry point in
both `render_sky_alpha.wgsl` and `render_sky_dual.wgsl`.

`sky-alpha-blend` queries the production single-sampled sky draw after the viewport has
prepared its atmospheric lookup textures. At 64², 128² and 256² on lavapipe it counted
4,096, 16,384 and 65,536 fragment invocations and one draw each. A replay with a second
draw failed the contract at all three sizes. The time for the lookup-texture compute
passes is outside the sky blend timestamps.

```sh
cargo test --release --locked -p render-engine --lib --no-run
bash scripts/gpu-timing.sh run -- cargo test --release --locked -p render-engine --lib time_sky_blend -- --ignored --nocapture
```

On an RTX 3060 Ti, the median of 101 passes was 3.1, 3.1 and 5.1 µs with single-source
blending and 3.1, 4.1 and 5.1 µs with dual-source blending. The timing lease detected
another GPU client. These small differences do not establish a performance advantage.

### Layered material texture reads

The native WGSL and WebGL GLSL probes run the production layer blend on eight shared
material fixtures. Each checks colour, normal Z, and the number of colour and normal
reads per sample. The native compute probe supplies fixed gradients and counts logical
texture calls. WebGL wraps the gradient reads of actual swatch textures. The work
contract scales both the retained projection axes (1, 2, 3) and samples per fixture
(1, 8, 64).

With four distinct layers, all normal-mapped, three axes cost 12 colour and 12 normal
reads per sample. Reusing the second layer as the fourth reduces each count to nine.
The fixtures also cover absent normal maps, shares at and above the 0.002 cutoff, and two
small shares that survive the cutoff when combined. Across the eight fixtures with
three axes and 64 samples each, both backends measured 3,456 colour and 2,112 normal reads.
Setting the cutoff to zero in a temporary build increased these to 3,648 and 2,304.

The frame benchmarks draw a 768 × 768 lit plane with resident textures. They compare
the distinct and shared frames within two levels per output channel. Build the browser
package with `bun run build` first. Run the benchmarks on a hardware adapter with

```sh
cargo test --release --locked --test layered_surface --no-run
bash scripts/gpu-timing.sh run -- cargo test --release --locked --test layered_surface time_layered_shader_frames -- --ignored --nocapture
LAYERED_FRAME_BENCH=1 bash scripts/gpu-timing.sh run -- bun test packages/three-lighting/layered.test.js -t 'time layered shader frames'
```

With three axes on an RTX 3060 Ti, the range of median GPU frame times across three
runs was 0.216–0.217 ms for four distinct mapped layers and 0.195–0.196 ms for the
shared layer in the native renderer (100 frames per median). WebGL measured
0.165–0.166 ms and 0.143–0.144 ms respectively (31 frames per median). A candidate
that skipped tangent-frame construction for unused projections increased the shared
case to 0.200–0.201 ms native and 0.148–0.150 ms WebGL in alternating runs. The
renderer keeps its existing tangent calculation. A desktop process shared the GPU
during the comparison.

Since #549 the native frame test also draws four layers over a mesh with a second mask stream
and eight layers over both masks; its numbers beside `main`'s are in
[layered rock and ground](layered-materials.md#evidence) (eight layers 0.356 ms, four 0.234 ms
with three axes).

## Function coverage in three-lighting

With Node 24, Bun, Chromium for Playwright and the repository's Rust toolchain installed,
run `bun install --frozen-lockfile`. Generate the WebGL grass benchmark's scene with
`cargo run --release --locked --example grass_field`. Run
`python3 scripts/trace-three-functions.py` for the package's test files, the listed
CPU benchmarks, the grass placement benchmark on the main thread and its workers,
and the opt-in WebGL particle-shader, temporal-reset and layered frame benchmarks.
To run a subset, repeat `--test` or `--bench`, e.g.
`python3 scripts/trace-three-functions.py --test grass --bench grass-web`.

Use `--bench particle-shader`, `--bench taa-reset` or `--bench layered-frames` to
trace an individual frame benchmark. The collector enables its timing flag for that
workload only and requires a function entry from the Chromium page. The temporal
and layered timings require WebGL 2 GPU timer queries.

The script copies tracked working-tree files to a temporary checkout. It parses the
compiled ES modules with Acorn and instruments each function, method and arrow callback
at entry. The CSV keeps every definition with its module, line and UTF-16 offsets,
and lists the successful workloads in which it ran, distinguishing the host, page,
Bun workers and browser workers. An empty field means that none of the selected
workloads recorded that entry. Module hashes, uninstrumented module text, the Git
revision and workload logs are beside the CSV under `target/three-functions.*`.

The full run at `40cfe2d` (renderer baseline `f77ee9f`) found 727 definitions in
28 modules. Across 35 test files and eight benchmark workloads, 394 functions ran
in both, 296 in tests alone, four in benchmarks alone and 33 in neither. The
placement worker's `run` executed during the grass tests in both Bun and Chromium
and during the WebGL grass benchmark in Chromium. That run missed both the temporal pass's history reset and its opaque snapshot copy.

With the package at `11dec55` and the collector at `6e453d5`, the 35 test files
and 12 benchmark workloads reached 437 of 724 definitions in both groups, 253
in tests alone and three in benchmarks alone. Both groups missed 31, including
the sun and moon direction helpers and several fog constructors. Among the
test-only definitions, 41 were in `kits.js` and 36 in `particles.js`.

The three frame workloads supplied the only benchmark entry for 40 definitions
in this run, including 17 in `taa.js` and 12 in `layered.js`. Chromium entered
`TemporalPass.resetHistory` in the frame-work test and the reset benchmark.
The opaque snapshot copy ran only in the test. The benchmark resets history
before each frame, so its blended scene can skip the copy. The corresponding
work bounds are `webgl-taa-snapshot`, `webgl-particle-shading` and
`layered-reads-glsl` in the performance contract.

At `64edf16`, 36 test files and 14 benchmark workloads traced 721 definitions
in 29 modules. Of these, 451 ran in both groups, 246 only in tests, three only
in benchmarks and 21 in neither. Rejoining all 50 workload logs reproduced the
CSV. The public single-cascade constructor and camera fit query were among the
21 missing entries. The focused cascade capture below exercises both. The
full-run counts describe the baseline before that addition.

A function may run during setup. Inspect the test's assertions and the benchmark's
timed interval before attributing correctness or performance coverage to a row.
Use the normal release benchmarks for timings and the runtime-complexity contract
for growth bounds. Shader strings in these modules execute on the GPU and require
separate evidence.

## Color grading over a day transition

`webgl-grading-matrix` counts distinct source matrices copied into the tone mapper
by `Lighting.render`. Holding each of four grades for 16 frames used 64 matrices
at `53493c0` and uses four after caching by temperature and tint. The test edits
the same input in place, replaces it with an equivalent grade, changes exposure
and tint, and returns to neutral. The public white-balance helper still returns
an independent matrix. Both ports test interpolation of every grading field, and
the Bevy oracle covers the native and WebGL grading passes.

After `bun run build`, run `node scripts/bench-color-grading.mjs` to time
interpolation, white balance and flag preparation together.
`GRADING_FRAME_BENCH=1 bun test packages/three-lighting/frame-work.test.js -t 'time WebGL grading transitions'`
times warmed 128 × 128 WebGL frames including GPU completion. On native, run
`cargo test --release --locked --test color_grading time_color_grading_transitions -- --ignored --nocapture`.
Use the timing lease for comparisons.

Three paired CPU runs gave 3.91–4.01 µs per JavaScript transition before and
1.81–1.82 µs after with identical checksums. The WebGL fixture's completed
frames with a changing grade measured 0.044–0.047 ms on both revisions.

A separate consumer run used the MMORPG Ranger loader at `760291c95` with
the garment compatibility patch. The probe enabled the game's 18:30 outdoor
grade on the sky-off preview so the character and backdrop stayed fixed.
All six 320 × 216 readbacks matched byte for byte, with six garment draws
in an 18-draw frame. On an RTX 3060 Ti the ranges of median submit-to-readback
times overlapped (1.17–1.21 ms before, 1.12–1.25 ms after). The native and
WebGL grading oracle scenarios both passed. The timing lease reported no
other compute apps.

## WebGL distance fog

The frame writes the active falloff directly into its existing fog uniforms.
`distance-fog.test.js` checks mode changes, sun glow defaults, disabling fog and
the visibility constructors' transmission at the visibility distance. The
Chromium plane in `height-fog.test.js` compares the rendered pixel for each of
the four falloffs with an analytically shaded reference. The targeted function
trace reached all 11 definitions in `distance-fog.js` in tests and benchmarks.

The `distance-fog-js` work check repeats four mode updates and one colored
visibility conversion 1, 8 and 64 times. At 64 repetitions, inactive falloff
field reads went from 192 to zero and alpha reads from 384 to 128. Each color's
alpha power is now computed once and used for all three channels.

Run `bun run build` then `node scripts/bench-distance-fog.ts` for the CPU timing.
The table gives the fastest and slowest of three alternating run medians in
nanoseconds per update on Node 24.16.0 and a Ryzen 7 5700X. The baseline uses
the packing code from `f395a3b` extracted into the same callable function.
Each run measures 11 batches of 100,000 updates after seven warm-up batches.
The timing lease reported GNOME Control Center sharing the GPU.

| CPU workload | Before (ns) | After (ns) |
| --- | ---: | ---: |
| Pack prebuilt fog settings, cycling all constructors and fog off | 172.76–179.13 | 19.85–20.98 |
| Construct and pack, cycling all seven constructors | 286.96–299.52 | 85.89–87.02 |
| Construct atmospheric coefficients from visibility and colors | 331.17–337.84 | 267.76–270.73 |

## WebGL batched shadow views

`webgl-batch-shadow` draws a partial batch in Chromium, compares its pixels with the
original mesh, then repeats the comparison after another viewport draws a visibility
edit. The first draw of four instances uses 48 bytes for draw IDs, starts and counts
and uploads 16 bytes, at reservations of 16, 1,024 and 65,536. A repeated view performs
zero frustum tests and uploads zero bytes. Lists grow when the view needs more space,
and keep that allocation when it sees fewer instances.

Run `bun run build` then `node scripts/bench-batch-shadows.mjs` to time four narrow
shadow views. The table gives ranges of per-run median CPU times from three alternating
runs against `a72af94` on Node 24.16.0 and a Ryzen 7 5700X. The fixture reserves 65,536
slots. Source mesh creation and the intervening main draw are outside the timer.

| Four shadow views | Before (µs) | After (µs) |
| --- | ---: | ---: |
| First preparation, 16 active instances | 967.54–1009.43 | 60.81–65.08 |
| First preparation, 4,096 instances sharing one geometry | 873.09–901.87 | 346.49–351.84 |
| Repeat, same inputs, 4,096 instances sharing one geometry | 1.73–1.89 | 1.66–1.68 |
| After a sorted main draw, 4,096 instances sharing one geometry | 2.80–3.03 | 18.48–20.28 |
| After moving one of 4,096 instances across 256 geometries | 460.23–476.49 | 322.63–346.12 |

A main draw can clear three.js’s visibility flag before a different viewport sees the
edit. When the main list’s texture version advances, validation reads the instance
IDs and checks each distinct geometry’s range and sphere once. This accounts for the
extra cost after a sorted main draw. All four shadow views share that validation.

## Native kit LOD chain preparation and selection

`Kit::lod_chain` indexes the piece's listed bake variants once per call. The
first row naming a level still determines its explicit bake. If that entry
lacks a shipped variant, the reader tries the conventional `<variant>.baked`
name. Building the index takes temporary storage proportional to the listed
bake rows. `LodChain::switches` walks the eligible levels once, sharing the
projected radius and assigning the distance cap to the final eligible level.

The `kit-lod-chain` work check uses 4, 32 and 256 levels with their bake entries
in reverse order. At 256 levels, preparing a chain visits 256 bake rows, down
from 32,896. With every other level eligible, collecting all switch distances
uses one projection, down from 127. Direct selection visits one tier entry for
a near object and up to 256 for a distant one. The fixture and a separately
profiled benchmark entered all 18 authored functions in `kits/src/lod.rs`.
The benchmark times chain preparation, switch-list construction, selection and
individual start/end queries. It also exercises tier accessors during setup.

Run `cargo test --release --locked -p render-engine-kits --test lod_queries -- --ignored --nocapture`.
Three alternating runs against `98da494` on a Ryzen 7 5700X gave the following
ranges of per-run median CPU times. Reading the manifest and the descriptor JSON
is outside the timer. A desktop process shared the GPU during these CPU runs.

| Levels | Prepare before (µs) | Prepare after (µs) | All switches before (ns) | All switches after (ns) |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1.076–1.086 | 1.096–1.109 | 37.1–37.3 | 37.5–37.9 |
| 32 | 14.21–14.53 | 9.95–10.74 | 368.5–368.6 | 163.5–167.4 |
| 256 | 366.4–375.3 | 89.6–94.5 | 2,453–2,455 | 679–688 |

## Browser kit LOD preparation and selection

The `kit-lod-bakes-js` work check varies mesh levels and baked declarations
independently at 1, 8 and 64. Resolving a chain reads each baked row at most
once and stops when the requested levels are known. With both dimensions at
64 the observed reads fell from 2,080 to 64. Constructing the tier's switch
table uses one projection for all nonterminal levels, down from 63 in that
case. The kit tests cover duplicate declarations, missing manifest variants,
descriptor edits between loads, and switch distances against the Rust fixture.

After `bun run build`, run `node scripts/bench-kit-lod-bakes.mjs`. Optionally
append an unpacked kit directory and model key. The timer starts with a resident
descriptor, builds the chain and the switch table for each tier, checks the
first switch against the single-level query, then selects the scene paths at
1, 25 and 100 metres. It excludes network access, glTF decoding and drawing.

| CPU time per model (µs), five paired runs against `51d971d` | Before, range of medians | After, range of medians |
| --- | ---: | ---: |
| Shared rock fixture | 4.62–4.69 | 4.47–4.73 |
| Shared tree fixture | 2.58–2.66 | 2.31–2.51 |
| Extended chain, 64 levels and 32 bakes | 30.52–31.73 | 18.60–18.92 |
| MMORPG limestone block, three levels | 2.32–2.51 | 2.18–2.31 |

The last row used `limestone-rocks.kit.block-1` from the game's limestone kit
(manifest SHA-256 `f61c7101e0a150c31b1b61056e8238e8005b4a8fa9f60f2ea52d903de0c36477`).
It has no explicit baked declarations and exercises the fallback path. The
timing lease flagged GNOME Control Center on the GPU during these CPU runs.
A separate comparison on the MMORPG's limestone, river stone and old-growth
kits matched the full chains, tier boundaries, selected indices and resource
paths across 1,046 distance queries on 32 models.

## Linking kit mesh levels

Water reflections follow the mesh links from `LodModel::link_levels`. Each fine part
uses the first part with the same material name in the next mesh level. A missing
name drops the part, and the final mesh level keeps itself when an impostor follows.
The `kit-lod-links` work check counts names read across two transitions with reversed
names, misses and a duplicate. At 32, 128 and 512 parts it reads 131, 515 and 2,051
names and emits 65, 257 and 1,025 links. The reflection image test also exercises
the public linking method at several LOD biases.

Run `cargo test --release --locked -p render-engine-kits --test load time_lod_links -- --ignored --nocapture`
for warm CPU time per call. Three paired release runs against `e2da0a3` used the same
two-level model with a quarter of its fine parts missing from the coarser level.
Loading and GPU uploads finish before timing.

| Parts per level | Before (µs) | After (µs) |
| ---: | ---: | ---: |
| 2 | 0.0206–0.0214 | 0.0221–0.0236 |
| 8 | 0.168–0.180 | 0.174–0.177 |
| 16 | 0.609–0.659 | 0.619–0.642 |
| 32 | 2.38–2.65 | 1.70–1.72 |
| 128 | 37.9–39.4 | 6.84–7.06 |
| 512 | 618–645 | 29.6–30.9 |

## Native kit model assembly

`Loader::add_scene` gathers each part's bounds and the whole model's bounds while
visiting its positions once. It preserves vertex order for both reductions. Empty
models have zero bounds, including models made entirely of empty parts. An empty
part retains the bounds sentinels used by the loader.

`kit-model-assembly` counts position visits for the loader's bounds and instance
creation for complete and partially consumed placements. It varies the number
of four-vertex parts (1, 8, 32) independently of placements (1, 4, 16).
Loading the 32-part fixture takes 128 bounds visits, down from 384. Constructing
an iterator emits nothing. Taking one instance per placement emits one regardless
of the part count. Consuming the full iterator emits one per part and placement.
The integration test checks the part order, handles, transform and draw defaults.

The release benchmark times `Loader::add_scene` on a real world, then emission
into a preallocated vector for 128 placements. It drains the queue and removes
the resources outside both timers. Each range gives the lowest and highest of
three alternating run medians in microseconds (21 samples per median after
six warm-ups), against `f395a3b`. The timing lease reported that GNOME Control
Center shared the GPU.

| Parts × vertices per part | Load before (µs) | Load after (µs) | Emit before (µs) | Emit after (µs) |
| --- | ---: | ---: | ---: | ---: |
| 1 × 64 | 17.46–18.28 | 17.57–18.01 | 1.34–1.36 | 1.43–1.45 |
| 8 × 1,024 | 209.92–212.23 | 205.22–213.34 | 10.06–10.13 | 10.19–10.27 |
| 32 × 4,096 | 2,097.57–2,123.67 | 2,023.52–2,032.64 | 40.29–40.48 | 40.41–40.53 |

Loading the largest scene was faster in each round. The smaller load ranges
overlap. The correctness and timing LLVM profiles both entered
`Loader::add_scene` and `Model::instances`. Reproduce the timing with
`bash scripts/gpu-timing.sh run -- cargo test --release --locked -p render-engine-kits --test model_assembly -- --ignored --nocapture`.

## Resident kit scene buffers

`kit-scene-buffers` reads one triangle from a resident glTF external buffer and from
a GLB binary chunk. Its accessors stay fixed while the binary payload grows from
16 KiB through 128 KiB to 1 MiB. The scene reader allocated 15,513 bytes for the
external format and 15,422 bytes for GLB at each size on this machine. The test
also checks the mesh, bounds and material for both borrowed and owned file providers.

Run `cargo test --release --locked -p render-engine-kits --test scene_buffers -- --ignored --nocapture --test-threads=1`.
The table gives median CPU times across five alternating pairs of release runs against
`05cc0e8`, pinned to one logical CPU. Each scene has a resident 1 MiB binary buffer.
The timer covers parsing and building the selected mesh.

| Selected geometry | Format | Before | After |
| --- | --- | ---: | ---: |
| 1 triangle (36 bytes) | glTF + external buffer | 43.4 µs | 12.3 µs |
| 1 triangle (36 bytes) | GLB | 3.24 ms | 11.5 µs |
| 29,127 triangles (nearly the whole buffer) | glTF + external buffer | 5.90 ms | 5.06 ms |
| 29,127 triangles (nearly the whole buffer) | GLB | 8.67 ms | 3.57 ms |

Other work shared the machine. For the dense mesh, the external-buffer ranges
were 4.67–7.75 ms before and 3.44–5.99 ms after. GLB ranged from 8.51–16.83 ms
before and 3.53–11.17 ms after.

The material-only check reads a swatch with 16 KiB to 1 MiB of JSON, padded with
whitespace so its material stays fixed. It allocated 9,505 bytes for JSON and
9,494 bytes for GLB throughout. On the fixture tree's two actual materials, three
paired runs took 35.4–54.9 µs before and 32.6–35.4 µs after. Padded-document timings
varied between runs as the parser scanned the whitespace.

## Layered kit preparation

A kit retains its typed surface descriptor the first time a loader prepares a layered
surface. The retained block uses memory proportional to the layers and weathering presets
until the kit is dropped. The loader uploads the library once, as two texture arrays (#549),
and keeps them; a failed library read uploads nothing, so a later call can succeed.

`kit-layered-weathering` prepares 1, 8 and 64 surfaces with the library's two resident arrays and
3, 24 or 192 weathering presets. The allocating thread measured 47 bytes per preparation
(41,847 before #549, which read the library on every call) at all nine scale points on
x86-64. The contract checks constant allocation as presets increase and linear allocation as
calls increase. Replaying observations from
the original implementation failed the preset bound at six comparisons. The test also
checks cavity strength, shared overlay and texture handles across weathering changes.

Run the two release CPU measurements with
`cargo test --release --locked -p render-engine-kits --test layered -- --ignored --nocapture --test-threads=1`.
One measures construction and lookup of an owned surface block. The other prepares
and applies the surface to a fixture model after warming its textures. Independent LLVM
profiles reached all six functions in `kits/src/layered.rs` under tests and benchmarks.

| Presets | Prepare and apply before (µs) | Prepare and apply after (µs) | Owned block after (µs) |
| ---: | ---: | ---: | ---: |
| 3 | 27.2–27.6 | 25.4–25.9 | 0.84–0.90 |
| 24 | 29.1–29.7 | 25.5–25.9 | 2.44–2.55 |
| 192 | 45.7–47.5 | 25.5–25.8 | 17.0–17.3 |

These are ranges of three paired release runs on a Ryzen 7 5700X, each reporting the
median of eleven 96-call batches. The kit files were in memory and wgpu used the fallback
adapter. GPU frame time and the first texture uploads are outside the measurements.

## Looking up the individuals of one kit species

`Kit::individuals` looks up the base key and seeks the range of its digit-prefixed
suffixes in the manifest's ordered map. It parses each candidate and sorts the
valid matches by numeric suffix and then key. A suffix such as `-2-extra` is a
candidate that fails parsing. Three-lighting reads its mutable manifest map
once and sorts the matches with the same tie order. The shared fixture covers
the base key, leading zeros, malformed suffixes and the native `u32` limit.

`kit-individuals-native` counts keys the map yields for suffix inspection after
the seek. It excludes comparisons inside the tree. `kit-individuals-js` counts
keys the iterator yields and keys passed to sort. With 4,096 unrelated keys and
32 matches the native loop examined 32 keys, down from 4,128. JavaScript still
visited 4,128 keys and passed 32 to sort, down from 4,160 across two sorts.

The benchmarks query an opened kit for eight individuals. The table gives the
lowest and highest of three alternating run medians against `64852d3` on a
Ryzen 7 5700X (release Rust and Node 24.16.0). Each run warmed up for seven
batches and measured eleven batches of 256 queries. The lease reported GNOME
Control Center sharing the GPU during these CPU measurements.

| Unrelated models | Rust before (µs) | Rust after (µs) | Node before (µs) | Node after (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.282–0.284 | 0.294–0.299 | 2.682–2.763 | 1.325–1.379 |
| 256 | 1.981–2.168 | 0.287–0.293 | 18.445–18.819 | 2.595–2.615 |
| 4,096 | 36.543–40.394 | 0.305–0.310 | 248.451–253.595 | 31.484–32.436 |

At 16 unrelated keys the native range lookup cost slightly more than the scan.
Run the native workload with
`cargo test --release --locked -p render-engine-kits --test individuals -- --ignored --nocapture`
and the JavaScript workload with `node scripts/bench-kit-individuals.ts` after
`bun run build`.

## Kit species discovery

Both kit readers group the manifest’s models by the species in their descriptor. The
`kit-species-native` and `kit-species-js` operations count descriptor entries visited as
the manifest grows from 16 to 256 models and the descriptor grows from 32 to 512 entries.
With 256 models and 512 entries, both readers visit 512 entries, down from 98,432 at
`41a57ea`. The counters cover lookup. Ordering the models within each species still
requires sorting.

Build with `bun run build` and `cargo build --locked --release -p render-engine-kits --example kit_species`,
then run `node scripts/bench-kit-species.mjs`. An optional kit directory measures the
same operation on its manifest and descriptor. The generated kit places its models in
reverse order in a nested descriptor list. File I/O and parsing finish before timing.

| Models | Native before (ms) | Native after (ms) | Node before (ms) | Node after (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1.74–1.80 | 0.070–0.072 | 0.327–0.333 | 0.093–0.178 |
| 2,048 | 37.10–37.65 | 0.355–0.379 | 8.26–9.04 | 0.509–0.517 |

These are the ranges of three alternating runs on a Ryzen 7 5700X with Node 24.16.0.
Each run reports the median of 25 calls after warm-up. At eight models the ranges overlap
on both ports.

## Native environment lighting uploads

A viewport keeps its two current environment cube maps. Replacing the diffuse map
uploads only its mip levels. Swapping the maps or assigning a resident map to
both slots reuses their views. Clearing the environment releases both entries.
Each mip upload takes the six packed faces directly from the decoded map.

The `environment-cube-edits` work check changes a 1×1 diffuse map alongside
8, 32 and 128 px specular maps with full mip chains. At `8416c74` the edit
uploaded 2,064, 32,784 and 524,304 bytes. It now allocates one texture and
uploads 24 bytes at each size. Holding the pair, changing intensity, swapping
maps and aliasing a resident map each upload zero bytes. The headless sphere
test compares transitions to fresh viewports. GPU readback checks each row of
all six faces at each mip, including odd widths.

Run `cargo test --release --test headless time_environment_cube_updates -- --ignored --nocapture`
for KTX2 decoding and synchronous 320×180 sphere frames using the shipped
Tiergarten diffuse and specular maps. Five alternating release runs on an RTX
3060 Ti gave these ranges across runs (48 frames per case, including readback).

| Maps per frame | Baseline ms/frame | Revised ms/frame |
| --- | ---: | ---: |
| Held | 0.216–0.247 | 0.219–0.285 |
| Diffuse replaced | 0.741–0.812 | 0.240–0.277 |
| Both replaced | 0.754–0.966 | 0.514–0.658 |

The GPU lease reported a desktop process. The held ranges overlap. The decode
runs on the revision took 0.195–0.207 ms per diffuse map and 19.321–20.540 ms
per specular map. These measurements cover the native environment-lit sphere.

## Kit PNG mip generation

`kit-texture-mips` counts filtered texels and sRGB transfer-table entries initialized
after the first colour mip chain. Each of 1, 8 and 32 pairs of colour and data maps
generates 1, 21 or 341 texels per map across its mip levels. The filter visits each
output texel once. Warm batches build zero table entries. Before the change the
first pair rebuilt 512 entries. The KTX2 reader keeps the mip chain supplied by the
file. The encoding tests cover RGBA8 and BC7, device feature checks, colour and data
formats, and PNG's RGBA8 output with either encoding selected.

Run `cargo test --release --locked -p render-engine-kits --test texture_mips -- --ignored --nocapture`.
On the fixture's 2×2 PNG with BC7 selected, three paired runs measured 6.05–6.22 µs
per decode before and 2.69–2.73 µs after. Generating the 2×2 colour mip chain alone
took 3.59–3.60 µs before and 0.239–0.242 µs after. The isolated filter timing includes
copying its owned RGBA input. For a 257×129 colour texture, filtering dominated and
the ranges overlapped. All measurements used the same release harness against `05cc0e8`.

## WebGL temporal history resets

`webgl-taa-snapshot` counts full-screen opaque colour and depth copies issued by
`Lighting.render` at 32², 64² and 128² pixels. A blended frame needs the reactive
mask only while its resolve reads history. The first frame, an explicit history
reset and the frame after resizing can skip that copy. The test compares reset
pixels against a fresh viewport and checks the independent snapshot draws for
water, soft particles and the sky. A steady blended frame with a sky needs two
copies, one before and one after drawing the sky.

Time frames with `bash scripts/gpu-timing.sh run -- env TAA_RESET_BENCH=1 bun test ./packages/three-lighting/frame-work.test.js -t 'time WebGL frames'`.
The benchmark takes the median of 31 WebGL GPU timer queries after 12 warm-up
frames at each size, resetting history before every render. On an RTX 3060 Ti
through ANGLE Vulkan, three alternating rounds against `f77ee9f` gave these
fastest medians and ranges. The lease reported another GPU process during the run.

| Square target | Before, ms (range) | After, ms (range) |
| --- | --- | --- |
| 256 px | 0.028 (0.028–0.029) | 0.023 (0.023–0.580) |
| 512 px | 0.048 (0.048–0.051) | 0.039 (0.039–0.040) |
| 1024 px | 0.127 (0.127–0.135) | 0.101 (0.101–0.102) |

### Temporal matrix history

WebGL TAA keeps two matrix buffers per moving instance batch or skeleton. When the
palette changes, the previous snapshot becomes the motion texture's data and the
older buffer takes the current matrices. A draw after a visibility gap initializes
both buffers from the current pose. Both buffers now include the padding required
by the texture dimensions.

`webgl-taa-matrix-history` measures host-side float-array writes at 3, 257 and
4,097 matrices. Each changed frame copies 64 bytes per matrix, halving the prior
128 bytes. A repeated draw and an unchanged instance palette copy zero bytes.
Chromium also checks motion vectors for moving and stationary instances, batched
draws and skinned bones.

Run `bun run build` then `node scripts/bench-taa-history.ts` to time the CPU work
of updating one moving instance in a versioned palette, preparing motion and
ending its frame. Three alternating Node 24 runs against `11dec55` gave these
ranges of per-run median times in microseconds per frame. A desktop process
shared the GPU during these host-only measurements.

| Matrices | Before (µs) | After (µs) |
| ---: | ---: | ---: |
| 3 | 0.127–0.132 | 0.108–0.115 |
| 257 | 0.679–0.711 | 0.468–0.501 |
| 4,097 | 12.10–12.58 | 6.24–6.45 |
| 65,537 | 205.61–207.24 | 105.52–106.09 |

## WebGPU pipeline warm-up

Run `bash scripts/web-pipeline-work.sh firefox` or replace `firefox` with `chromium`.
The browser intercepts the real device's synchronous and asynchronous pipeline creation
methods as one, two and four renderers each warm seven variants. Tests cover a synchronous
draw or warm-up with compiles in flight, adoption after the promises settle, a single
rejected promise, and disposal while another renderer still has queued work.
The `webgpu-pipeline-tickets` contract counts browser calls and outstanding tickets.
The number of initially submitted compiles stays bounded by the device concurrency limit.
`requests_before_waiting_draws` counts the warm-up's spare compiles that go before one a frame
left a draw out for: 0.
A startup warm-up (sky, water, grass, temporal anti-aliasing, one material) is recorded too:
`unused_startup_creations` counts modules and pipelines for particles, scatter and 4× MSAA the
fixture lacks, and `creations_before_first_compile` the sky's, grass's, reflections' and resolve's
that come before the material's first background compile. Both are 0; before, a renderer made 7
unused ones. `blocking_startup_compiles` counts the pipelines it compiles synchronously, on the
browser's GPU process: 0; before, a renderer compiled its sky and its
grass placement so, 15. `modules_before_their_pipeline` counts the shader modules created before a
pipeline that uses them, which that process then parses in a row: 0.

| Four renderers, 28 variants in Chromium | Before | After |
| --- | ---: | ---: |
| Outstanding tickets after synchronous warm-up | 28 | 0 |
| Queued requests submitted after synchronous warm-up | 24 | 0 |
| Synchronous compiles after all promises succeeded | 28 | 0 |
| Synchronous compiles after one promise rejected | 28 | 1 |

A separate queue-length probe after disposal found 3, 10 and 24 descriptors waiting
for a browser promise to settle. Removing each queued descriptor by ticket at disposal
released all of them immediately. Already submitted requests can still settle.

For release timings run `MODES=tickets AA=msaa BROWSERS=chromium bash scripts/web-first-draws.sh`.
Three alternating release runs against the original queue from `54243a5` measured
the following wall times for four renderers. Each run used a fresh Chromium profile.
A second process shared the GPU. The pending warm-up spent more time in the synchronous
call, and the total time through promise settlement overlapped. CI gates the request
counts above.

| Four-renderer interval | Before, ms (min–max) | After, ms (min–max) |
| --- | ---: | ---: |
| Synchronous warm-up call while requests were pending | 0.57–0.76 | 0.91–1.43 |
| Queue, warm synchronously and drain pending requests | 21.19–27.09 | 17.15–28.16 |
| Queue, await successful compiles and warm synchronously | 17.94–56.27 | 10.80–11.42 |

## Procedural stone generation

`tests/procedural_stone.rs` generates both version 2 materials, reads all three textures
back from the GPU and checks RGBA at selected interior and tile-edge texels against the CPU
reference. `stone-worley` instruments the WGSL hash used by the production cellular noise
function. A single three-lane hash supplies the displacement and cell value for each of
nine neighbours. At 1, 16 and 256 input texels the GPU counted 9, 144 and 2,304 hashes.
The same invocations took 2, 32 and 512 square roots, one for each of the two nearest
cells per texel. Replaying the evidence with a tenth hash or nine roots per texel failed
the respective budget at all three sizes. The 2048 px cobble fixture also checks the height
and normals at a cell boundary where rounding previously changed the selected cell. Full-image equivalence and release timings are in the [material benchmark](material-bench.md).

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

### Unloading retained scenery

`retained-grid-rebuild` removes 1,536 small props before preparing the next frame.
The work test varies the surviving grid members (8, 128, 512) independently of
oversized structures outside the grid (1, 128, 1,024). Those structures keep
their sorted draw keys through a grid rebuild. At 512 survivors and 1,024 structures,
the regrouped count fell from 1,536 to 512. The rebuild still checks slot membership
and reconstructs the blending, skinning and water lists in slot order when present.
Frame preparation still culls the oversized structures.

The mixed-scene test in `tests/retained_instances.rs` compares pixels and draw
counts against the listed reference after unloading and reusing a slot. It exercises
opaque, masked, blended, skinned and water draws, including GPU culling where
supported and a separate comparison with planar reflections on CPU culling.

Run `cargo test --release --locked --test work time_retained_grid_rebuild -- --ignored --nocapture`
under the timing lease. The fixture keeps 128 grid members and streams a region in
and out through the public world and renderer. Successive trials alternate CPU preparation
samples with unloads rendered through encode, submit and 64 × 64
readback. Five paired runs against `53493c0` on an RTX 3060 Ti gave these ranges
of medians. GNOME Control Center shared the GPU during the runs.

| Oversized structures | Remove and prepare before → after (µs) | Unload through readback before → after (ms) |
| ---: | --- | --- |
| 0 | 86.3–89.1 → 87.0–87.8 | 0.35–0.36 → 0.35–0.36 |
| 128 | 102.3–105.0 → 94.9–95.5 | 0.38–0.40 → 0.38 |
| 4,096 | 1,912.6–1,921.8 → 378.4–385.8 | 2.23–2.25 → 0.70–0.71 |

At 4,096 structures, region creation and preparation measured 663–667 µs before
and 661–668 µs after. Eight further unchanged preparations averaged 301–306 µs
before and 302–304 µs after. These are renderer fixture timings. Game simulation,
asset streaming I/O and window presentation are outside the measurement.

### HUD overlay quads

`hud-overlay` draws a grid of 16, 64 or 256 rounded rectangles, with 1, 4 or 16
consecutive image runs at each size. It subtracts a warmed empty frame's upload bytes
and encoded draws, then checks the image colour at the centre of every rectangle.
Each packed quad takes 60 bytes. The renderer draws once per image run.
At 256 quads a fresh buffer receives 15,360 bytes. Switching between the three
batch arrangements changes only the images, so the subsequent uploads are zero.
Clearing the overlay restores the empty frame's counts.

The edit test checks a repeated frame, a buffer replacement, a texture change,
a single 60-byte colour edit and a four-quad span between a radius change and a UV
change. It also checks shrinking and clearing the list and compares a resized frame
to a fresh viewport. The timing table below covers the earlier change from
86,016 to 15,360 bytes for 256 quads, before reuse across frames.

The release benchmark draws 4 × 4 pixel atlas quads into a 256 × 256 viewport.
It measures CPU preparation, encoding and submission, and the sum of GPU pass times.
Run it on a timestamp-capable adapter with

```sh
cargo test --locked --release --test work --no-run
bash scripts/gpu-timing.sh run -- cargo test --locked --release --test work overlay::time_overlay_frames -- --ignored --nocapture
```

| Quads | Image runs | CPU before → after (µs) | GPU before → after (µs) |
| ---: | ---: | --- | --- |
| 16 | 4 | 80–81 → 79–81 | 11.3 → 11.3 |
| 256 | 1 | 90–100 → 80–82 | 11.3 → 11.3–12.3 |
| 4,096 | 1 | 269–275 → 120–129 | 18.4 → 15.4 |
| 4,096 | 256 | 333–336 → 177–182 | 23.6–24.6 → 22.5 |

Ranges cover three paired runs, each reporting the median of 101 frames on a
Ryzen 7 5700X and RTX 3060 Ti. A desktop process shared the GPU.
The native before and after frames matched byte for byte in both `hud_overlay`
and `hud_overlay_shapes`, including the rounded corners, atlas UVs and overlapping
translucent rectangles. Both browser captures in Chromium and Firefox matched the native
frames at every pixel and passed the comparison against Bevy.

### Multisampled temporal parallax depth

With four samples and temporal anti-aliasing, a half-covered red material over a green quad
contributes both colours. Moving the quad from 5% below the displaced surface to 5% above it
makes it fully visible. Disabling the depth offset restores partial coverage. Submitted draws in
both the test and the timing workload used `lit_coverage_depth_offset_fs` from the motion shader.

For a fixed field of view, the `temporal-covered-depth` work check counted 4,152, 16,226
and 64,106 shaded fragment invocations at 64², 128² and 256² on lavapipe. The displaced
material skipped the masked depth prepass at every size. The same geometry with depth offset
disabled produced nonzero prepass invocations. The separate `parallax-wgsl` operation checks
texture reads inside the march as layers and refinement steps vary.

```sh
cargo test --release --locked --test parallax_depth_offset --no-run
bash scripts/gpu-timing.sh run -- cargo test --release --locked --test parallax_depth_offset time_multisampled_motion_depth_offset -- --ignored --nocapture
```

The median of 101 opaque passes on an RTX 3060 Ti was 0.0676/0.0553 ms at 64²,
0.0123/0.0102 ms at 128² and 0.0276/0.0256 ms at 256² (offset off/on). The timing
lease detected another GPU client. These measurements include the masked depth prepass
where the renderer uses it.

### Native layered material preparation and blending

`native-layer-blend` exercises base-only materials, a single overlay in the third slot,
and all three overlays at 8, 64 and 512 samples. Each active cover in the work test
uses a threshold, slope and aspect. Each sample evaluates zero, one or three covers
and zero, three or nine smoothsteps, respectively. Uniform packing and reference
blending allocate nothing. Preparing and updating the materials now borrows the
layer descriptors. The previous implementation requested 57, 393 and 3,081 owned
layer lists across those three workloads. A separate test checks the public layer
list and packed texture aliases across 64 combinations of holes, repeated layers
and layers that share a colour texture but have different normals.

Three alternating release runs against `5777708` on a Ryzen 7 5700X measured the
following ranges of median CPU time. Each run used 15 batches after two warm-ups.
The public update alternates base roughness on resident materials, checks that
each call rewrites the uniform without rebuilding the material, and drains the
queue outside the timer. The RTX 3060 Ti shared the desktop settings application.

| Layout | Pack uniform before (ns) | After (ns) | Update material before (ns) | After (ns) |
| --- | ---: | ---: | ---: | ---: |
| Base only | 39.88–41.75 | 31.32–31.44 | 1,685.29–1,729.29 | 1,673.41–1,678.61 |
| Third overlay only | 55.28–55.71 | 36.79–37.11 | 1,691.06–1,724.07 | 1,684.38–1,696.36 |
| Three overlays | 85.18–85.45 | 57.65–57.90 | 1,749.18–1,802.34 | 1,698.77–1,710.57 |

Run `cargo test --release --locked -p render-engine --lib time_layer_preparation -- --ignored --nocapture`
for construction and uniform packing. Run `cargo test --release --locked --test layered_surface time_layer_ -- --ignored --test-threads=1 --nocapture`
for layer enumeration, public material updates and per-sample blend timing. The blend
uses the limestone test masks and all configurations produced identical colour
checksums before and after the preparation change.

### Material texture uploads and region updates

`texture-region` writes 1, 16 and 64 RGBA8 texels on already bound atlases from
64×64 to 1,024×1,024. The writes transfer 4, 64 and 256 bytes respectively and
reuse the texture and material. A separate GPU test samples a two-row BC1 patch,
its untouched neighbor and four lower mips, including the 1×1 mip.

`texture-upload` measures caller-thread Rust heap allocation above a direct wgpu
upload of the same pixels. The extra allocation has a 16 KiB budget at every tested
size for both one and four mips. To time creation and atlas edits,
run `cargo test --release --test work textures::time_texture_uploads -- --ignored --nocapture`
under the GPU timing lease. The benchmark excludes input generation, submission and
the GPU wait. At 2,048×2,048 with twelve mips, initial uploads took 2.85–2.94 ms on
`a685ee5` and 1.39–1.47 ms with direct per-mip writes. Median Rust allocations per
upload totaled 22,379,664 and 10,044 bytes respectively. Each time range covers
three alternating release runs on an RTX 3060 Ti shared with GNOME Control Center.

### Dynamic resolution decisions

`render-scale-decisions` feeds the controller 16, 256 and 4,096 frame times. It observes
calls to scale quantization at the upper and lower bounds, in the dead band and during
alternating scale changes. For CPU timings, run
`cargo test --release --locked --test render_scale time_render_scale_controller -- --exact --ignored --nocapture`.
The benchmark uses the default smoothing and cooldown with steady and changing load.
The live timer test in the same suite drives the controller with GPU readbacks.

`gpu-frame-timer-readback` measures pass spans summed by `GpuFrameTimer::poll` with
1, 2 and 4 completed buffers of 1, 8 and 32 passes. With four 32-pass frames
ready, the timer summed 128 spans on `151fdc6` and now sums 32. The test puts the
newest sample in every possible slot, checks its duration, and checks that every
completed slot can be reused. Independent LLVM profiles of the live controller
test and the release benchmark both exercised `new`, `begin`, `end`, `submitted` and `poll`.

The release benchmark draws 240 frames at 320×180 for each polling cadence. Run
`cargo test --release --test render_scale time_live_frame_timer -- --exact --ignored --nocapture`
under the GPU timing lease. Across five alternating runs on an RTX 3060 Ti,
polling four completed frames took 2.04–2.26 µs on the baseline and 1.51–1.61 µs
afterwards. With a nonblocking poll every frame, elapsed render and submission
time including the final GPU wait was 0.148–0.152 and 0.147–0.161 ms/frame,
respectively. These overlapping ranges leave the ordinary frame-time effect unresolved.

For a consumer run, build the WebGPU showcase and run
`SMOKE_DEV=1 node oracle/webgpu-smoke/run.mjs target/showcase showcase tick1422 task=live-timer view=eye`.
The harness enables automatic resolution and observes successful GPU buffer reads
and unmaps in the shooter's animation loop. Three alternating Chromium runs per
build reached 120 rendered frames at 1280×720, full scale, without GPU errors.
The revised runs each read 117 completed buffers and unmapped 119. Both native
and browser timing leases reported a shared GPU (Nautilus).

### Replacing a resident particle emitter description

The MMORPG's native ambient-life loop replaces an emitter description when its
kind enters or leaves its active hours. `World::set_emitter` now copies the
init modifiers and size and colour gradient keys into the resident lists when
their lengths match. Shortening or removing a list releases its old allocation.
The GPU test replaces modifiers, gradients and colour blend, removes and restores
gradients, spawns particles, and compares each rendered frame with a fresh emitter.
The capacity-change test checks that other emitters keep their particles.

The `particle-description-updates` contract counts allocations inside the public
setter. Updating 1, 16 and 128 emitters allocated 3, 48 and 384 times on
`151fdc6` and zero times on the revised renderer. Constructing a borrowed input
description still costs the caller allocations.

Run `cargo test --release --test particle_emitters updates::time_resident_description_updates -- --exact --ignored --nocapture`
under the GPU timing lease. The benchmark times the setter separately and then
constructs each description in a loop that steps the simulation, draws a 320×180
frame and waits for GPU completion. For 128 emitters, over five alternating
release runs, median setter time fell from 7.67–7.75 to 2.68–2.73 µs per batch.
Construction plus replacement took 18.56–18.92 and 12.80–13.12 µs, respectively.
The whole-frame ranges overlapped at 414–448 and 404–444 µs.

A separate native replay compiled the MMORPG's `Life::sync`, `life_emitter`
and sprite functions from `cded04eaf` with its presentation crate and the
authored Greyhaven sites. At the origin, seven sites crossed the day/night
boundary between hours 14 and 22. In three alternating pairs, median CPU time
per transition was 1.28–1.31 µs before and 0.97–1.01 µs after. One transition
allocated 6,468 bytes in 56 allocations before and 3,616 bytes in 35 afterwards.
A 480-step replay produced nine live particles at the day capture and 32 at the
night capture. Both 320×180 images matched byte for byte. This replay covers
the native ambient-life subsystem. Both timing leases reported Nautilus sharing
the RTX 3060 Ti.

### Native particle replacement

`native-particle-feed` measures staging writes from `World::set_particles` at capacities
16, 1,024 and 65,536. Clearing writes the 32-byte emitter counters. Each live particle
adds 132 bytes for its simulation state, quad and alive-list index. Expired inputs are
filtered before upload. The pool still reserves GPU storage for the emitter's capacity.
The integration test also compares rendered particles after slot recycling, snapshot
replacement and reuse of the range by a new emitter.

`cargo run --release --example emitter_cost -- --feed` times CPU encoding on a warmed
emitter, excluding submission and the GPU wait. At capacity 65,536, one live particle
took 42.15–45.88 µs on `a685ee5` and 8.85–12.00 µs with implicit untouched slots. At
capacity 16 the medians overlapped (9.74–10.83 µs and 9.56–11.96 µs). Each range covers
three alternating runs of 120 measured feeds after 20 warm-ups, on an RTX 3060 Ti shared
with GNOME Control Center.

### WebGL particle replacement

On an already drawn emitter, `webgl-particle-feed` counts free-stack writes and bytes
passed to WebGL's `bufferSubData` when clearing and refilling the emitter. It also reads
back the centre pixel before clearing, after clearing and after refilling with a new colour.
For 16, 1,024 and 65,536 reserved slots, clearing uploads zero bytes. Refilling
with 1, 4 and 16 live rows uploads 52, 208 and 832 bytes respectively. Neither operation
writes to the free stack. The first draw still allocates the full attribute buffers.

Run `bun run build` then `node scripts/bench-particle-feed.mjs` to time the CPU work.
On a Ryzen 7 5700X with Node 24.16.0, feeding one live row at capacity 65,536 took
25.93–28.18 µs on `a6a3fa9` and 0.51–0.55 µs with recycled slots kept in a stack.
At capacity 16 the medians overlapped (0.53–0.58 µs and 0.52–0.54 µs). These are
the ranges of three alternating runs, each reporting the median of 11 warmed batches
of 2,048 replacements. The timed calls exclude drawing and buffer allocation.

### WebGL particle simulation

`ParticleEmitter.step` advances the effect seed even when an emitter is inactive.
The WebGL seed calculation now fills the ChaCha12 working block directly. It
formerly allocated a 64-byte u32 block and copied it into a JavaScript array
every step. Two interleaved streams replay the native Rust result after 256
frames. The ranged cone test checks the speed and angle of the particles the
step produces.

`webgl-particle-step` observes indexed simulation-state reads and temporary u32
buffers during a warmed step. At 1, 8 and 64 live particles, it recorded 26,
208 and 1,664 reads respectively at all three capacities (64, 1,024 and
65,536). Temporary u32 storage fell from 64 bytes to zero per step. The counter
covers this buffer type only. Run `bun run build` then
`node scripts/bench-particle-step.mjs` to time idle and spawning emitters. At
capacity 64, median CPU time fell from 2.99–3.00 to 1.96–1.98 µs idle and
from 6.52–6.54 to 5.49–5.52 µs with 29 live particles. The function trace
included the spawner, random streams, initialization, gradients and quad writes.

In the MMORPG at `760291c95`, the ambient-life update chose 12 emitters at
the origin at hour 14. It advanced them once per update using the game's WASM
site selection, settings and sprite data. In three alternating pairs of
production Chromium builds, median CPU time per update was 44.04–44.41 µs on
the baseline and 34.22–34.57 µs with this change. All six runs produced the
same seeds and live position, velocity, size, colour and sprite bytes at every
sampled batch boundary. This times simulation and site management, excluding
drawing and presentation. The lease reported GNOME Control Center on the GPU.

For a headless CPU replay of the same workload, run
`bun scripts/bench-mmorpg-ambient.mjs /path/to/mmorpg` with the game's
generated WASM and installed three-lighting. Compare the reported engine paths
and digests across checkouts. On Bun, the same three alternating pairs measured
45.43–45.67 and 40.09–40.82 µs. Both consumer timings exclude the initial
asset setup and use 11 batches of 256 frames after seven warm-up batches.

### WebGL particle shader updates

An unlit, unfogged particle shader has no lighting uniform block. A soft emitter
still reads scene depth. The pixel test changes one emitter through plain, soft,
lit, soft again, fogged and plain modes against an opaque surface. It checks the
WebGL error state, the bound blocks and the loss and recovery of particle opacity.

`webgl-particle-shading` changes the local light count around one shaded emitter
and 2, 16 or 64 unlit emitters, half of them soft. Only the shaded material
increments its three.js shader version. On `f77ee9f`, each unlit material also
incremented its version and held a frame block.

To time CPU submission, run
`bash scripts/gpu-timing.sh run -- env PARTICLE_SHADER_BENCH=1 bun test ./packages/three-lighting/frame-work.test.js -t 'only shaded particle'`.
The timer spans eight frames alternating between zero and one point light.
Readback drains work outside each batch. Three alternating runs in Chromium on
SwiftShader gave the following fastest medians and ranges in milliseconds per
frame (11 batches after warm-up). The baseline includes the invalid WebGL binds
this change removes. The lease reported another GPU process.

| Unlit emitters | Before, ms (range) | After, ms (range) |
| --- | --- | --- |
| 2 | 0.375 (0.375–0.525) | 0.313 (0.313–0.363) |
| 16 | 0.425 (0.425–0.438) | 0.275 (0.275–0.338) |
| 64 | 0.963 (0.963–1.013) | 0.400 (0.400–0.588) |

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

### Skinned mesh upload preparation

`mesh-upload-preparation` counts vertex stream packing during `add_mesh` and both
paths through `set_mesh`. Each packs once. It also measures all Rust heap bytes
allocated while computing the joint boxes, including the returned boxes. Across
256, 4,096 and 65,536 vertices this took 416 bytes for four active joints and
4,928 bytes for 64, including when joint indices reach 65,535. The reference test
builds each box from its influenced positions. The offscreen test moves the bind
positions outside the frustum, then checks the pixels after the skin brings them back.

Run `cargo test --release -p render-engine --lib mesh_upload_tests::time_ -- --ignored --nocapture --test-threads=1`
under the GPU timing lease. At 65,536 vertices with 64 joints, joint bounds took
3.31–3.38 ms on `70319a1` and 1.70–1.71 ms when accumulating extrema directly.
Replacing the mesh under the same handle with a different index count took
6.76–6.99 ms and 2.47 ms respectively. These are ranges of per-run medians from
three alternating release runs. The replacement timer covers the CPU call and
excludes submission and the GPU wait. GNOME Control Center shared the RTX 3060 Ti.

### Compact vertex and cluster uploads

A compact upload takes the unrounded position bounds once. Rounding the minimum on
each axis gives the grid origin because the quantum is positive. Both ordinary and
cluster meshes reuse those bounds for culling. `compact-quantization` counts one
grid conversion per vertex plus one for the origin, down from two per vertex.

`compact-index-writes` measures odd index lists at 65,536 vertices and again at
65,537. For 3, 9 and 99 indices, the narrow writes take 8, 20 and 200 bytes after
padding. The wide writes take 12, 36 and 396 bytes. The counter now records the
byte length at the index write. Previously it overreported each odd wide write by
four bytes.

Run `cargo test --release --locked --test compact_vertices --no-run` and then
`bash scripts/gpu-timing.sh run -- cargo test --release --locked --test compact_vertices time_compact_uploads -- --ignored --nocapture`.
The benchmark measures the public upload call on coloured terrain. Mesh removal,
queue submission and waiting for the GPU take place outside the timer. The ranges
below are median CPU microseconds per upload across three alternating runs against
`98da494` on a Ryzen 7 5700X and RTX 3060 Ti. The timing lease detected a desktop
process on the GPU. The smallest mesh's ranges overlap.

| Vertices | Plain before (µs) | Plain after (µs) | Clustered before (µs) | Clustered after (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 289 | 21.55–22.04 | 19.67–23.28 | 26.31–30.72 | 24.66–28.99 |
| 4,225 | 240–244 | 210–217 | 253–255 | 224–229 |
| 66,049 | 3,400–3,422 | 2,903–2,933 | 3,537–3,600 | 3,034–3,081 |

### Streamed terrain hierarchy builds

Run `cargo run --release --example virtual_geometry -- --grid-build`. The timer covers
`ClusterMeshData::from_grid` on a synthetic heightfield. Source generation, cloning and
hierarchy validation are outside the timer. These are ranges of ten-build medians from
three alternating release runs against `17d3c3f`, pinned to one Ryzen 7 5700X core.
The grid has 256 cells per side and each source cluster has eight cells per side.

| Levels retained | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Full hierarchy | 9.612–9.717 | 9.816–9.851 |
| Drop one level | 11.181–11.590 | 9.214–9.296 |
| Root only | 9.572–9.720 | 8.061–8.114 |

The full build was slightly slower in these runs. With levels dropped, the builder
skips writing their triangle indices and allocates cluster slots for the retained levels.
With four coarse cells per side, the runtime fixture’s 256-cell root keeps 12,864 index
bytes and one cluster slot. The original build kept 3,133,248 bytes and 5,461 slots.
These counts cover returned index and cluster storage. The builder still reads all input
vertices to measure the error and bounds of the hierarchy.

### Grass terrain colours

Native and WebGL tests check each RGB channel against fixed values as root occlusion
and dryness change. The meadow and valley examples calculate the three species'
ground colours once per ground mesh, then blend them by coverage per vertex.
`grass_field --time-ground` times construction of the 257 × 257 meadow mesh.
Three alternating release runs against `f77ee9f` produced the same vertex-colour
checksum (`10f07d7f35ba0dbf`); the median times overlapped at 6.473–6.649 ms
before and 6.386–6.482 ms after.

The WebGL helper reads five properties from a species. `webgl-grass-ground-color`
checks that count and zero property enumerations on entries with 19, 51 and 275
properties. Run `bun run build` then `node scripts/bench-grass-ground.mjs` to time
ordinary palette objects. Three alternating Node 24.16.0 runs, each taking the
median of 11 batches of 8,192 calls, produced identical RGB checksums.

| Extra palette properties | Before (ns/call) | After (ns/call) |
| ---: | ---: | ---: |
| 0 | 766–819 | 123–127 |
| 32 | 1,651–1,698 | 101–108 |
| 256 | 13,903–15,918 | 92–96 |

### Native grass and scatter placement

The public CPU references `grass::place` and `grass::scatter` locate each in-bounds
candidate once and share its cell between coverage, height and ground-normal sampling.
A surviving blade also reuses its height for its root. With no species, or with no
scatter channels for plant placement, the validated tile needs no height scan or
candidate traversal. An explicitly supplied zero-filled channel is a sampled field.

The `native-grass-placement` work check uses 8, 16 and 32 m squares at four candidates
per square metre. Each species visited 289, 1,089 and 4,225 lattice cells, including
the border candidates. On fully covered tiles each in-bounds candidate needed one
location and one height. At 32 m the previous implementation performed 18,316 extra
locations and 2,955 extra height interpolations across the two references. It visited
4,225 candidates on the tile without scatter channels. The corresponding counts are
now zero. The public sampler tests check triangle height, bilinear slope, grass and
scatter channel order, and clamping beyond the tile edge. The committed placement
fixtures and GPU comparisons exercise the resulting blades and plants.

Run `cargo test --release --locked --test grass_scatter placement::time_ -- --ignored --nocapture --test-threads=1`.
Three alternating CPU release runs against `16a867e` gave these ranges of batch medians
on the same machine. The 32 m meadow produced 462,074 blades and 1,552 plants in both
versions. The timing lease reported another process using the GPU.

| CPU operation | Before | After |
| --- | ---: | ---: |
| Place blades on a 32 m tile | 200.7–203.7 ms | 172.2–174.0 ms |
| Place two scatter species on the same tile | 1.379–1.394 ms | 1.164–1.166 ms |
| Request scatter on a tile without scatter channels | 62.9–63.5 µs | 0.006 µs |
| Query height, normal and both coverage maps through the public samplers | 89.2–90.4 ns/point | 79.9–80.4 ns/point |

### Grass tile culling after streaming

The `grass-placement` check leaves one visible tile in a world that held 1, 16 or 128.
It counts each CPU tile row visited by `Renderer::prepare`. The dense frames visit every
resident tile once. With the offscreen tiles removed, each frame visits one row, builds
the same five jobs and schedules the same 69,226 candidates. At `17d3c3f`, the sparse
frames still visited 1, 16 and 128 slots. Removing the last tile releases the viewport’s
grass buffers. Tiles keep their GPU header slots when CPU rows move, and equal-distance
jobs keep GPU slot order after removal and reuse.

Run `cargo run --release --example grass_field -- --tile-prepare` to time full CPU frame
preparation. All tiles are outside the view. Each case times 100 frames after 20 warm-up
frames, with the GPU queue drained outside each timed interval.

Three alternating release runs against `17d3c3f` on a Ryzen 7 5700X with an RTX
3060 Ti gave these ranges of median CPU time. The desktop settings application shared
the GPU. The dense timing ranges overlap at both 4,096 and 16,384 tiles.

| Peak tiles | Remaining tiles | Before (µs) | After (µs) |
| ---: | ---: | ---: | ---: |
| 4,096 | 4,096 | 30.69–31.92 | 31.36–31.65 |
| 4,096 | 4 | 21.58–24.43 | 16.73–17.17 |
| 16,384 | 16,384 | 72.97–79.72 | 75.14–75.57 |
| 16,384 | 4 | 38.12–42.50 | 16.99–17.72 |
| 16,384 | 0 | 28.96–30.95 | 17.04–18.30 |

### Releasing grass tile storage

When a streamed tile leaves, the world coalesces its data range with adjacent holes.
The `grass-tile-release` check starts with 8, 64 or 512 alternating holes. Bridging
the first two holes moves zero unrelated ranges and allocates nothing. Trimming
the tail and extending the first hole both take zero binary-search probes. An
interior release takes logarithmically many comparisons and can still move a
linear number of records. A separate first-fit reference checks 4,096 mixed-size
allocations and releases.

The `grass-storage-memory` check queries public GPU residency at 8, 64 and 512
tiles. It verifies the 48-byte header and the 8 bytes per sample (12 with scatter),
including capacity rounding. Queries allocate nothing. Refilling holes and
removing every tile preserve capacity for the next streaming cycle.

Run `cargo test --release --locked --test grass time_streaming_storage -- --ignored --nocapture`.
Starting with 4,096 tiles and removing every other tile first, three alternating
release comparisons against `16a867e` on a Ryzen 7 5700X gave the following
median CPU times. GPU submission and waiting occur outside the timer.

| Operation | Before (ns) | After (ns) |
| --- | ---: | ---: |
| Remove one remaining tile from the front | 538.80–543.98 | 40.98–42.18 |
| Remove one from the tail | 53.93–59.78 | 33.00–37.12 |
| Remove one in permuted order | 325.13–327.44 | 127.34–128.63 |
| Read GPU residency | 2.09 | 2.68 |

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

### Sun-shadow depth clamping

The shadow controls test places plain and skinned cards above the cascade's near plane.
Two cast opaque shadows and two use a half-transparent texture. It checks each footprint
on the receiver, including displacement by the skin, and compares the frame byte for byte
with hardware depth clamping enabled and withheld on a capable adapter.

With 4, 32 and 128 casters the renderer submitted 8, 64 and 256 triangles in four draws.
The `sun-shadow-depth-clamp` contract checks linear triangle growth and caps the draw count
at four. Replaying a draw per caster failed both its budget and constant-growth checks.
Separate command traces for the footprint test and the scaling benchmark both reached all
eight previously unobserved sun-shadow functions, including the skinned vertex and emulated
depth-writing paths.

Run the GPU timestamp benchmark with a release build:

```sh
cargo test --release --locked --test shadow_controls --no-run
bash scripts/gpu-timing.sh run -- cargo test --release --locked --test shadow_controls time_sun_shadow_depth_clamp -- --ignored --nocapture
```

On an RTX 3060 Ti, the median of 101 shadow passes was 0.0041, 0.0041 and 0.0051 ms
at the three caster counts for each clamp mode. The shared-machine lease reported another
GPU client during the run, so these measurements cannot resolve a cost difference between modes.

### Directional shadow cascade preparation

`sun-cascade-update` measures the CPU work that fits or retains the sun's shadow maps for
one through four cascades. It checks the returned matrices and clip distances against a
fresh fit for every row. The first update evaluates one far bound per cascade. Later
updates with the same settings reuse those distances, including frames that redraw every
map. The first fit, steady redraw and retained-slice checks each allocate zero times.

Run `cargo test --release --locked -p render-engine --lib time_cascade_update -- --ignored --nocapture`
to time the update with the unit tests' allocation and range counters linked.
`cargo test --release --locked --test shadow_controls time_cascade_projection -- --ignored --nocapture`
times the public fit and containment check with the normal allocator. Both CPU benchmarks
use 11 batches of 8,192 calls. The GPU image comparisons exercise the renderer through
`shadow_controls` and the Bevy oracle's `sun_shadows` and `sun_cascades` scenes.

The WebGL renderer also reuses its split distances while its shadow settings,
map size, intervals and scene remain the same. Each frame still checks the
camera, sun direction and staggered redraw schedule. Previews fit fresh ranges
and leave the retained maps alone. Tests cover a single shadow map, the public
`Lighting.cascades` camera query, in-place settings changes, previews and
reset. A focused function trace reached all 22 definitions in `cascades.js` in
both the tests and the benchmark.

`webgl-cascade-splits` counts powers evaluated to compute the split distances.
For four cascades the first fit used five powers, and changing the maximum
distance used five more. Across 64 steady frames this fell from 320 to zero.
Build three-lighting and run `node scripts/bench-cascades.mjs` to time the
moving camera with one, three and four maps. With three maps at intervals
`[1, 2, 2]`, median CPU time per steady update across three alternating runs
was 5.83–6.11 µs before and 4.64–5.70 µs after. When the maximum distance
changed every frame it was 6.39–6.47 and 5.55–5.82 µs, respectively.

The MMORPG Ranger loader at game revision `760291c95`, with the wardrobe fix
from [MMORPG #1903](https://github.com/moenarch-games/mmorpg/pull/1903) on
both sides, exercised three 2,048-pixel maps at intervals `[1, 2, 2]`. On an
RTX 3060 Ti, all six Chromium runs drew 34 calls, including six garment draws,
and produced identical RGBA bytes at the fixed pose. Frame medians through
synchronous readback ranged from 1.60–2.40 ms before and 1.57–3.15 ms after.
GNOME Control Center shared the GPU. These runs establish image equality at
this pose and leave the effect on whole-frame time unresolved.

## Native function inventory

Run `bash scripts/trace-native-functions.sh` from the repository root with Python 3.11+,
`cargo-llvm-cov`, the toolchain's `llvm-tools-preview`, a software wgpu adapter for the
test suite and a GPU for the examples. The script prints the path to `functions.csv`.
Its directory includes the source revision, a separate LLVM export and log per test
binary, and one per timing workload. Cargo runs each test suite from its package
directory. Each ignored `time_*` test then runs in isolation under the GPU timing lease,
as do the timing examples. The suite, benchmark and test-discovery counters stay
separate. Profiling builds use Rust coverage instrumentation.
Use the release benchmarks for timings.

Each row represents a native function or method with a body in the renderer or kit
reader's private-item rustdoc JSON. The collector skips compiler-derived methods.
It matches the first LLVM region by file, line and column so distinct methods with the
same name stay separate and generic instantiations contribute to the same definition.
Each column records `entered` when a matching counter ran, `zero` when all matching
counters were zero, and `unmapped` when the profiles had no matching counter. The
last columns identify the profiles that observed each function. The `const fn` column
flags definitions that can also execute at compile time. For example, the vertex layout
helper `with_uv1_alias` builds constants, so its work happens before runtime counters
start. Other const functions can also have runtime callers.

Use the CSV to find gaps. A benchmark can enter a function during setup, and a test can
call a function without asserting its result. Check the measured interval, assertions
and applicable runtime work bounds when reviewing a row. Local functions inside
function bodies, closures, GPU shaders and browser-only code have separate coverage
from the module functions and methods listed here.

The complete baseline used renderer and kit sources from `05cc0e8` with the collector
at `f2682fe`. Across 53 test binaries and 30 benchmark workloads (21 examples and
9 ignored timing tests), 797 of 1,130 definitions ran under both, 291 under tests
alone, one under benchmarks alone and 41 under neither. Rejoining the independent
LLVM exports reproduced all four counts. The benchmark-only definition was
`grass::ground_color`, subsequently tested in #474. The 41 include
`impostor::ray_hit`, kit texture encoding selection, error formatting and the
compile-time vertex layout helper. Use the revision in each new capture to compare
results as those paths change.

A second complete capture used the renderer and kit sources from `f77ee9f` (audit
checkout `0338ed9`). Its 53 test binaries and 32 timing workloads reached 820 of
1,133 definitions in both groups, 271 in tests alone and one in benchmarks alone.
The other 41 had zero counts in both. The tests and first 24 benchmark workloads ran
on lavapipe. The final eight workloads, from the grass field through retained
instances, ran on the hardware adapter.

The full default capture at `72acf34` ran 56 test binaries and 45 benchmark
workloads (24 ignored timing tests and 21 examples). Of 1,137 definitions, 888
ran in both groups, 212 in tests alone and 37 in neither. Every function reached
by a benchmark also ran in a test. All 37 missing definitions had mapped, zero
counters in both groups. The report-format test binary had no matching engine
or kit definitions. A second join of the independent LLVM exports reproduced the
CSV byte for byte.

Compared with the `f77ee9f` capture, the impostor ray intersection and the three
kit texture encoding helpers moved from zero in both groups to hits in both.
The native impostor example reached `ray_hit`, the kit mip timing reached
`Encoding::{name, from_name, supported}`, and the grass field example
reached the now-tested `ground_color`.

The remaining gaps include several functions with different runtime costs.

- The kit fixture exercised 18 test-only functions in `kits/src/lod.rs`,
  including `LodChain::{select, end, switches}`. These choose a visible level
  and compute its distance boundaries across a chain. None of the 45 benchmark
  profiles entered them.
- The compact-vertex tests reached `World::add_compact_cluster_mesh`. The
  geometry benchmark exercised other upload paths. The 32 test-only functions
  in `src/material.rs` include CPU references such as `parallax_hit`. The
  parallax example measures the GPU implementation.
- Both groups missed `Model::instances`, `DayCycle::to_moon` and the tree wind
  preset. The same 37 also include error formatters, viewport getters and the
  compile-time vertex layout helper. Their roles differ from per-frame work.

This capture predates the subsequent layered-shader, kit-preparation and
calibration-schedule workloads. Their individual results appear in their own
sections. These counts apply to native Rust function entries on the captured
revision.

To join additional LLVM exports from the same checkout and revision, pass them to
`scripts/native-function-coverage.py --rustdoc <rustdoc JSON files> --tests <test exports> --benchmarks <benchmark exports>`.
It writes the CSV to standard output and counts each pair of coverage states on
standard error.
