| `src/shaders/water.wgsl`, `src/shaders/water_volume.wgsl`, `src/renderer/reflection.rs`, `examples/water.rs`, `examples/water_web/`, `tests/water.rs`, `tests/underwater.rs`, `tests/reflections.rs`, `docs/water.md` | The water material (#200, `WaterMaterial`; v2 #229: waves, foam, caustics and local currents from the vertex colour, switched by `WaterEffects` per viewport and quality tier): its shading appended to the lit module, its own part of the main pass, ported to three-lighting (`WaterMaterial`, `waterFragment`). Underwater (#230): the consumer's `WaterVolume` (`Viewport::set_water_volume`), an `underwater` main-pass part, the surface from below and blended draws and particles attenuated per fragment; native and WebGPU only (`underwaterSupport`). Local reflections (#228): `Viewport::set_water_reflections`, clipped planar reflections per water plane (`water reflection` passes before the main pass), off by default; native and WebGPU only (`waterReflectionSupport`). No Bevy counterpart: analytical checks in `tests/water.rs`, `tests/underwater.rs`, `tests/reflections.rs` and `packages/three-lighting/water.test.js`; the stream and lake evidence scenes render natively (`--time` for its cost) and on WebGL 2 (`node examples/water_web/run.mjs`). Evidence, not a gate |
| `src/material.rs` (`Wear`, `WearKind`, `roof_wear`), `lit.wgsl`'s `apply_wear`, `packages/three-lighting/wear.js`, `tests/wear.rs`, `examples/outpost_wear.rs`, `docs/outpost-wear.md` | Outpost kit wear (#215): an opt-in `StandardMaterial::wear` (mask, kind, per-draw amount) ages a material from asset-tooling's Outpost wear masks as mmorpg's `web/src/world/outpost-wear.ts` does, roof units dropped by a nested lowbias32 hash of unit id, tile and placement; ported to three-lighting (`LitMaterial({ wear })`). No Bevy counterpart: the drop is checked against mmorpg's reference and on the GPU (native and WebGL 2); `outpost_wear` renders the kit's roofs at wear 0, 0.5 and 1 (`--time` for its cost). Evidence, not a gate |
# Agent guidance

## Authority

The current direction is in [technical decisions](docs/technical-decisions.md): Bevy is the
visual oracle and performance baseline (`bevy_pbr` for lighting, `bevy_hanabi` for particles),
render-engine provides the lighting and particle capabilities the owner's games use through its
own wgpu API, and lighting comes before particles. First consumer: the mmorpg native client
(wgpu 30, `three-d-*` crates from 3d-lab), starting with mmorpg#529. Long-term direction (D10):
a Rust-first wgpu/WebGPU rendering library for native and browser targets, adopted by consumers
on evidence, with no mandatory migration. Forward+ clustered light assignment is the default
(#94), with the per-fragment loop kept as the reference; the GPU-driven path is an opt-in
experiment, not the default.

render-engine owns GPU resources, pipelines, materials, lighting, visibility and drawing (D7).
Keep ECS, entities, scene composition, camera intent, world state, asset loading, game loops,
gameplay and the day clock in the consumers, physics in physics-engine, and asset source and
processing in asset-tooling. The engine never depends on Bevy outside `oracle/`.

## Rendering rules

- Scene values use Bevy's physical units: metres, lux, cd/m², EV100, linear RGB.
- Depth is reverse Z everywhere (clear 0, `GreaterEqual`), like Bevy.
- Shading terms follow Bevy's `bevy_pbr` WESL sources for the pinned Bevy version; when a term
  differs on purpose, say why in the scenario PR.
- Do not tune a scenario until the FLIP numbers pass; fix the renderer. Thresholds may only be
  loosened in the PR that adds the scenario, with measured numbers and the reason.

## Layout and commands

| Path | Role |
| --- | --- |
| `src/` | The `render-engine` crate: `world` (consumer meshes/textures/materials, retained instances and particle emitters behind handles), `mesh`, `material`, `scene` (camera, lights, sky and HUD overlay quads per frame: rounded, with images from world textures), `renderer` (wgpu passes, `Viewport`), `sky` (Bevy's atmosphere LUTs, sky pass and runtime environment filter), `particles` (emitters, their spawners and seed chains, replaying bevy_hanabi; triggered bursts and consumer-fed particle states), `particle_sim` (the GPU simulation: slot pool and compute passes), `particle_pass` (particle quads in the main pass, or in their own pass when a soft emitter reads the depth), `headless` (offscreen + GPU timing) |
| `src/shaders/` | WGSL shaders |
| `oracle/` | Bevy oracle (own manifest/lockfile): each scenario on Bevy and render-engine, FLIP + GPU-time gates; particle scenarios on Bevy + `bevy_hanabi` (lit and fogged ones on `StandardMaterial` quads) and render-engine (`particles.rs`, decision D9) |
| `assets/ibl/` | CC0 HDRI and its prefiltered environment cube maps (`oracle/src/bin/bake_ibl.rs`; provenance in its README) |
| `assets/props/` | CC0 glTF props for `textured_props` (provenance in its README) |
| `assets/figure/` | CC0 rigged character for `skinned_figure` (provenance in its README) |
| `examples/kit_showcase.rs`, `examples/kit_web/`, `scripts/fetch-kits.sh`, `docs/particle-kit-showcase.md` | Particles on the owner's asset-tooling kits (Greyhaven terrain and nature, crag kit, combat and zoo flipbooks; SHA-256-pinned rolling releases in `target/kits/`): screenshots, recordings and particle/emitter scaling. `examples/kit_web/` draws the combat and zoo bursts on WebGL 2 (`ParticleEmitter`) against `kit_showcase --plain`. Evidence, not a gate |
| `examples/material_bench.rs` (content in `material_bench/scene.rs`), `web/examples/material_bench/`, `web/materials/`, `scripts/material-bench.sh`, `docs/material-bench.{md,json,schema.json}`, `tests/material_bench_report.rs` | The procedural material benchmark (#213): asset-tooling's pinned `procedural-materials` kit in each variant, transcoded to RGBA8 and BC7, timed per swatch, grid and instanced field natively, on WebGPU (Chromium, Firefox) and on three-lighting's WebGL 2, by one protocol; `material-bench.sh` records `docs/material-bench.json`, which the report site serves as `materials/report.json` (schema `materials/schema.json`) for asset-tooling's Material Studio. Evidence, not a gate; the showcase and Bevy parity of these materials are the next row (#210). `--gpu-gen` with `material_bench/{gpu_gen.rs,stone.wgsl}`, `web/materials/{cpu-reference.ts,gpu-gen*}` and `scripts/material-gpu-gen.sh` is the #214 evaluation of GPU-side generation (a WGSL port of asset-tooling's stone family, also on WebGL 2 through naga) against prebuilt KTX2, recorded as the report's `gpu_generation`: decided to keep prebuilt KTX2. A prototype, not an engine capability |
| `examples/material_showcase.rs`, `scripts/material-showcase.sh`, `docs/material-showcase/`, `assets/materials/` | The procedural material showcase (#210): the same kit on a material board (a slab and a ball per material, at the kit's physical scale) under fixed lights, and close-ups per variant, at full resolution; `material-showcase.sh` keeps the shots as JPEG with `showcase.json`, which the report site's materials page shows (visual quality, not a gate). Its Bevy parity is the oracle's `procedural_materials` and `procedural_materials_low_sun`, on the board with 256 px maps from the kit's own mip chain committed in `assets/materials/` (`material_showcase --export-oracle`, provenance in its README) |
| `src/virtual_geometry.rs` (its grid hierarchy builder in `virtual_geometry/grid.rs`), `src/cut_tables.rs`, `src/renderer/gpu_cut.rs`, `src/shaders/gpu_cut.wgsl`, `examples/virtual_geometry.rs` (its terrain in `virtual_geometry/heightfield.rs`), `tests/virtual_geometry.rs`, `docs/virtual-geometry-mode.md` | The opt-in virtual geometry experiment (#165): cluster meshes (`World::add_cluster_mesh`, grids through `ClusterMeshData::from_grid`) drawn at a per-frame cut with `Viewport::set_virtual_geometry`, off by default; the cut selected and culled by walks in `prepare` (the reference) or, opt-in, by a compute pass that writes each view's indirect draws (`Viewport::set_cut_selection`, #195); its synthetic-terrain evidence and next slices. Evidence, not a gate; ADR 0001 stands for the games |
| `examples/valley_route.rs`, `docs/virtual-geometry-mode.md` | The cut on worldgen's geological valley (#165): worldgen's 64 detail chunks (`worldgen-core`, the same dev-dependency) along its viewer's route. It compares `source`, worldgen's conventional LOD (`lod`, `lod-fine`) and the cut (`cut-1px`, `cut-1px-gpu`, `cut-4px-gpu`, and `cut-1px-gpu-streamed`: residency per chunk or tile through `GridClusters::drop_levels`) through `ClusterMeshData::from_grid`, measured as `terrain_lod` measures (`terrain_lod/measure.rs`). Evidence, not a gate |
| `examples/terrain_lod.rs` (paths in `terrain_lod/{terrain,tiles,clipmap}.rs`, measures in `terrain_lod/measure.rs`), `tests/fixtures/terrain_lod/`, `docs/terrain-lod.md` | The heightfield LOD benchmark (#216): a geometry clipmap built on the consumer side against mmorpg's 128 m terrain tiles (ported) and the virtual geometry cut, on a committed Greyhaven crop (mmorpg#1393), the synthetic heightfield and worldgen's geological valley (`worldgen-core`, a dev-dependency followed by branch), along pinned trajectories: holes, image error and pops against the source, CPU and GPU percentiles, uploads, residency, draws and triangles. No engine change. Evidence, not a gate |
| `src/quality.rs`, `packages/three-lighting/quality.js` (values in `quality-profiles.json`), `oracle/src/quality_bench.rs`, `examples/budget_frame.rs` (scene in `budget_scene/scene.rs`), `web/examples/budget_bench/`, `web/budget/`, `scripts/budget-bench.sh`, `docs/quality-budgets.md` | Quality profiles (#202): low, medium and high over the existing shadow options, with budgets for shadowed point and spot lights (the nearest keep theirs) and for the particle emitters a consumer marks `cosmetic` (#204), resolved against the device's capabilities with explicit degradations, natively, on WebGPU and on WebGL 2 alike; high is the default (parity). `--quality-bench` captures each lighting scenario per profile (not a gate); `scale_frame -- --quality` times one; `budget-bench.sh` times the budgets on all three backends (evidence, not a gate) |
| `src/render_scale.rs`, `tests/render_scale.rs` | Dynamic render resolution (#203): `Viewport::set_render_scale` (scene targets smaller, tone mapping samples up, the HUD at full resolution), the deterministic `RenderScaleController` and the live `GpuFrameTimer`, native and WebGPU; the showcase's `?scale=auto|<s>` wires them up. Timing is evidence, never a gate |
| `src/renderer/bloom.rs`, `src/shaders/bloom.wgsl`, `tests/bloom.rs`, `docs/bloom.md` | Optional HDR bloom (#233): `Viewport::set_bloom` (off by default, the frame bit-identical without it), Bevy 0.20's bloom (13-tap downsample with Karis average and soft threshold, 3×3 tent upsample, constant blends) on a mip chain `max_mip_dimension` high, into the HDR frame before tone mapping so the HUD never blooms; `Bloom::EMISSIVE` (threshold 1, additive) for games, `Bloom::NATURAL` for Bevy parity (oracle `bloom_natural`, `bloom_emissive`). Native and WebGPU; three-lighting reports it unsupported on WebGL 2 (`bloomSupport`). `shooter_frame -- --bloom [--time]` renders and times it on the shooter's weapon effects |
| `src/renderer/ssao.rs`, `src/shaders/ssao*.wgsl`, `tests/ssao.rs`, `docs/ssao.md` | Optional screen-space ambient occlusion (#232): `Viewport::set_ambient_occlusion` (off by default, the frame bit-identical without it), Bevy 0.20's visibility bitmask AO (XeGTAO): a single-sampled depth and normal prepass of the camera's opaque and masked draws, a five-level depth chain, the occlusion and a 3×3 edge-preserving denoise, read by the lit pass for indirect light only (multibounce, specular occlusion). Needs 5 storage textures per stage (`renderer_limits`) and R16Float storage or filterable R32Float, else `AmbientOcclusionUnsupported`; three-lighting reports it unsupported on WebGL 2 (`ambientOcclusionSupport`). Oracle `ssao_courtyard`, `ssao_courtyard_low` (own FLIP limits: Bevy runs it without MSAA); `shooter_frame -- --ssao [--time] [--motion]` and `kit_showcase -- --ssao <scene> [--time] [--motion]` render and time it on the shooter's and Greyhaven's frames |
| `examples/emitter_cost.rs` | Microbenchmark: per-emitter CPU cost of particles (step, prepare, encode, submit) at 1 to 2000 small burst emitters (#85) |
| `examples/mesh_upload.rs` | Microbenchmark: per-frame pose uploads (`set_mesh`, `set_mesh_positions_normals`, `set_skin`) |
| `src/calibration.rs`, `examples/calibrate.rs`, `web/scale/calibrate.html`, `docs/calibration.md` | One-time hardware calibration (#211): measures `Culling` and `CutSelection` CPU against GPU paths once per adapter/driver/engine into a versioned text profile the consumer stores, and selects from it (opt-in, overrides, stale profiles keep the defaults). Pure arithmetic in the engine; `Headless::calibration_frames` measures natively, `scale_bench`'s `calibrate` (`node web/scale/run.mjs <browser> calibrate`) culling on WebGPU, the page keeping the profile. Timings are evidence, not a gate |
| `examples/retained_instances.rs` | Microbenchmark: `prepare` on a Greyhaven-sized scene, every instance listed against the scenery retained (`World::add_instance`) |
| `examples/shooter_frame/`, `tests/fixtures/shooter/`, `tests/shooter_frame.rs` | Frames of moenarch-games/shooter (`shooter-replay promote --target render` JSON, kept as the shooter writes it) built through the public API: greybox arena, fighters, weapon effects and their point lights. Renders to `target/shooter_frame/*.png`; `-- --time` times per-fragment against clustered light assignment (evidence, not a gate). `-- --startup [--warm-up]` times startup and pipelines' first use (#245, [warm-up](docs/consumer-integration.md#pipeline-compilation-and-warm-up-245)). The test renders each fixture on any adapter and checks the lights contribute. The engine itself reads no scene files (D7) |
| `docs/consumer-integration.md` | How a consumer (the mmorpg native client) drives the engine |
| `docs/consumer-evidence.md`, `docs/consumer-evidence/` | Consumer rendering evidence (#231): which renderer each of the owner's seven games uses, the Shooter's kit-arena frames measured through its own `--frames` run at its pin and on main (a local measurement shim, `shooter-render-stats.patch`), and the gaps with their owning repositories. MMORPG numbers stay with mmorpg#1469. Evidence, not a gate |
| `docs/gpu-driven-experiment.md`, `scripts/bench-gpu-driven.sh`, `oracle/src/gpu_driven_bench.rs`, `tests/gpu_culling.rs` | The #71 GPU culling experiment (`--gpu-driven-bench`, not a gate): the opt-in `Culling::GpuIndirect` path against the CPU reference, and its report |
| `docs/forward-plus-experiment.md`, `scripts/bench-forward-plus.sh`, `oracle/src/forward_plus_bench.rs` (its scenes in `forward_plus_scenes.rs`), `src/renderer/clustered.rs`, `src/shaders/clustered_lights.wgsl`, `tests/clustered_lighting.rs` | Forward+ clustered light assignment (#72, the default since #94; the `many_lights` scenario gates it on 64 local lights) and its bench (`--forward-plus-bench`, not a gate): `LightAssignment::Clustered` against the per-fragment reference (`LightAssignment::PerFragment`), and its report. The clustered shader is `lit.wgsl` with the block between its `local-light-loop` markers replaced |
| `site/` | Report page over the last oracle run (`scripts/build-pages.sh` → `pages-dist/`), and `materials.html` over the committed material benchmark |
| `packages/three-lighting/` | The web client's lighting on three.js (`@moritzbrantner/three-lighting`, root `package.json`): GLSL ports of `lit.wgsl`, `tonemap.wgsl` and the sky passes (`sky.js`, `sky-shaders.js`) and Bevy's cascade fitting (D8), the particles on WebGL 2 (`particles.js`: render-engine's emitters, CPU-simulated like its GPU simulation, #126), and the browser backend selection (`backend.js`: WebGPU, else this port on WebGL 2, else an error; [WebGL 2 fallback](docs/webgl2-fallback.md)). A shading change in `lit.wgsl`, `tonemap.wgsl` or `src/shaders/sky/` makes the same change here |
| `oracle/three/` | The oracle's three.js side: `render.mjs` renders exported scenarios in headless Chromium (Playwright, ANGLE on Vulkan), particle scenarios included (`particles.js`, judged like render-engine's under D9); `oracle/src/three_side.rs` exports them and lists known gaps and unported capabilities with their issues |
| `oracle/webgpu-smoke/` | The crate compiled to wasm32 in headless Chromium and Firefox WebGPU (`scripts/webgpu-smoke.sh`, [assessment](docs/webgpu-browser-assessment.md), #75): own manifest and lockfile, never built by default. Its page fetches the glTF files a scenario reads (`content::asset`; the engine reads no files); `src/particle_run.rs` replays the D9 particle runs in the browser and natively. `scripts/browser-gate.sh` runs every oracle scenario (GPU culling, particles and soft particles included) against the oracle's images, CI's `browser` job in Firefox on lavapipe (#129). Its `probe` mode runs the engine on wgpu's WebGL 2 backend (it does not work), its `select` mode the backend selection (`scripts/browser-backends.sh`, [WebGL 2 fallback](docs/webgl2-fallback.md)); `SMOKE_BROWSER=firefox` runs Firefox. `scripts/browser-hardware.sh` collects all browser evidence on a hardware GPU into one report |
| `web/`, `web/showcase/`, `scripts/build-web.sh`, `scripts/web-showcase.sh` | `render-engine-web` (#128, [Browser (WebGPU)](docs/consumer-integration.md#browser-webgpu)): the browser adapter (canvas surface, async device, resize and pixel ratio, frame loop, device-loss recovery), own manifest and lockfile, never a dependency of `render-engine` nor built by default or by CI (`cargo clippy --target wasm32-unknown-unknown --all-targets` in `web/`). Its `shooter_showcase` example is the showcase page's wasm: the shooter frames live under an orbiting camera behind `selectBackend`. `build-web.sh` builds it (release, wasm-opt), `web-showcase.sh` measures it against native in Chromium and Firefox (`run.mjs showcase`, `compare showcase`). `scripts/web-scale.sh` (#172, evidence, not a gate) times a scene of the scale of mmorpg's Greyhaven views (`examples/scale_scene/scene.rs`) natively (`examples/scale_frame.rs`) and in both browsers (`web/examples/scale_bench`, `web/scale/`) |

```sh
bun install --frozen-lockfile                         # three.js side: three + Playwright (needs node); --no-three skips it; latest stable Bun, no packageManager pin (owner decision 2026-11-23)
cargo fmt --all -- --check && (cd oracle && cargo fmt -- --check)
cargo clippy --all-targets --locked -- -D warnings
(cd oracle && cargo clippy --release --all-targets --locked -- -D warnings)
cargo test --locked                                   # includes a headless render (needs any wgpu adapter)
bun test packages                                     # three-lighting unit tests (no GPU)
(cd oracle && cargo test --release --locked)
cargo run --release --locked --manifest-path oracle/Cargo.toml                    # GPU: image + GPU-time gates
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --only sun_shadows --no-timing   # debugging; --list
WGPU_FORCE_FALLBACK_ADAPTER=1 cargo run --release --locked --manifest-path oracle/Cargo.toml -- --no-timing   # as CI: lavapipe
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --calibrate   # particle gates: Bevy vs itself (D9)
bash scripts/build-pages.sh
```

The oracle writes `target/oracle/<scenario>.{bevy,engine,flip}.png`, the three.js side's
`<scenario>.three.png` and `<scenario>.three.flip.png`, and `report.json`. Look at the FLIP heat
map before changing shading code. A lighting scenario counts as done on the web only when its
three.js side passes; one that does not yet is a known gap (`three_side::GAPS`) or not ported,
each with a follow-up issue.

CI (`.github/workflows/validate.yml`) runs all of this on plain Ubuntu with lavapipe
(`WGPU_FORCE_FALLBACK_ADAPTER=1`) in parallel jobs: `tests` (engine fmt/clippy/test, never
compiles Bevy; a crashing test leaves a core, its backtrace in the log and the `crash-stacks`
artifact, via `scripts/crash-stacks.sh`), `oracle-checks` (oracle clippy/test, three-lighting tests) and `oracle 1/4`…`4/4`
(the FLIP gate, `--shard K/4`); `oracle` joins the slices' reports into the Pages site and fails
when any of them failed; `browser` runs the engine compiled to wasm32 in Firefox's WebGPU on
lavapipe against the slices' images (`scripts/browser-gate.sh`, D8). Markdown-only PRs skip all of them;
`main` requires the `merge-ready` check. The FLIP gate is enforced on CI. The GPU-time gate is a
**local gate**: run the oracle on the GPU for any PR that changes passes or shaders and paste its
table into the PR.

## Execution scope

- **One task = one branch = one PR**, targeting `main`, closing its issue (`Closes #n`). A task is one eligible issue. Deliver its
  scope, its oracle scenario and the docs it changes on that branch.
- **Merge automation.** A non-draft PR is ready to merge after required checks pass; use draft for deliberate manual review. `.github/workflows/owner-auto-merge.yml` queues squash auto-merge for owner-authored same-repository PRs while checks are pending. Agents also run `gh pr merge --auto --squash` for eligible PRs; if `merge-ready` is already green, use `gh pr merge --squash` directly. Never bypass failed checks or override Renovate's separate policy. Keep `main` push workflows triggering normally.
- **Bevy oracle.** Every parity PR adds its scenario to `oracle/src/scenarios.rs` (particles:
  `oracle/src/particles.rs`, with thresholds from `--calibrate`) and its Bevy translation to
  `oracle/src/bevy_side.rs`. Do not add other ratchets, evidence packaging or
  attestation.
- **Experimental API.** Pick the cleanest API for the consumers; no deprecation windows, shims or
  back-compat layers.
- **Free assets only.** CC0 HDRIs/textures (Poly Haven, ambientCG); never paid sources.
- **Validate in tiers.** Focused tests while iterating; CI is the full gate. A red check blocks
  merge; fix it.
- **Short PR descriptions.** What changed, API changes, the oracle table, anything not verified.
