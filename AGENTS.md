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

## Browser lanes

WebGPU is the primary browser lane and WebGL 2 (three-lighting) an explicitly reduced tier (D8).

- A new rendering feature lands natively and on WebGPU. It is ported to three-lighting only when a
  consumer asks for it on WebGL 2; otherwise its PR lists it as a tier gap in `three_side::GAPS`
  (`oracle/src/three_side.rs`) with a line in the
  [tier list](docs/webgl2-fallback.md#the-webgl-2-tier).
- Shading that three-lighting already draws stays in step: a change to it in `lit.wgsl`,
  `tonemap.wgsl` or `src/shaders/sky/` makes the same change there, so WebGL 2 frames do not go
  wrong.

## Layout and commands

| Path | Role |
| --- | --- |
| `src/` | The `render-engine` crate |
| `src/shaders/` | WGSL shaders |
| `oracle/` | Bevy oracle (own manifest and lockfile): each scenario on Bevy and render-engine, with FLIP and GPU-time gates |
| `kits/` | `render-engine-kits`, the shared reader for asset-tooling's kits. It depends on the engine, never the other way round (D7) |
| `animation/` | `render-engine-animation`: clips sampled, blended and cross-faded into joint palettes, on `glam` alone |
| `packages/three-lighting/` | The WebGL 2 lighting on three.js, the reduced browser tier ([Browser lanes](#browser-lanes)) |
| `oracle/three/` | The oracle's three.js side, in headless Chromium |
| `oracle/webgpu-smoke/` | The crate compiled to wasm32 in Chromium and Firefox WebGPU (own manifest and lockfile) |
| `web/` | `render-engine-web`, the browser adapter and its showcase and benchmark pages (own manifest and lockfile) |
| `site/` | Report page over the last oracle run |
| `examples/`, `scripts/`, `assets/`, `docs/` | Demos and benchmarks, tooling, CC0 assets with provenance, and the documents behind them |
| `assets/kits/<release>.pin.json`, `scripts/fetch-kits.sh` | The kits the examples and benchmarks draw: one numbered build each, moved by Renovate, fetched into `target/kits/<release>`. The script is asset-tooling's `consumers/fetch-kits.sh`, copied; change it there. A measurement names the build it was made with |

[`docs/engine-map.md`](docs/engine-map.md) says, per capability, which modules, shaders, tests, examples and docs
implement it, what it is ported to and whether it is a gate or evidence. Read the rows for what you
touch, and update them in the PR that changes it. A change to what a `World` holds or to a material
field also changes the mirror and its fixture (`MIRROR_FIXTURE=write cargo test --test mirror`).

```sh
bun install --frozen-lockfile                         # three.js side: three + Playwright (needs node); --no-three skips it; latest stable Bun, no packageManager pin (owner decision 2026-11-23)
cargo fmt --all -- --check && (cd oracle && cargo fmt -- --check)
cargo clippy --all-targets --locked -- -D warnings
(cd oracle && cargo clippy --release --all-targets --locked -- -D warnings)
cargo test --locked                                   # engine and kit reader; includes a headless render (needs any wgpu adapter)
bun run build                                         # three-lighting: strict tsc type check, build into packages/three-lighting/dist
bun test packages                                     # three-lighting tests (builds first; the WebGL 2 ones in headless Chromium)
(cd oracle && cargo test --release --locked)
bash scripts/gpu-timing.sh run -- cargo run --release --locked --manifest-path oracle/Cargo.toml   # GPU: image + GPU-time gates (build first; the lease, #349)
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --only sun_shadows --no-timing   # debugging; --list
WGPU_FORCE_FALLBACK_ADAPTER=1 cargo run --release --locked --manifest-path oracle/Cargo.toml -- --no-timing   # as CI: lavapipe
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --calibrate   # particle gates: Bevy vs itself (D9)
bash scripts/build-pages.sh
```

The oracle writes `target/oracle/<scenario>.{bevy,engine,flip}.png`, the three.js side's
`<scenario>.three.png` and `<scenario>.three.flip.png`, and `report.json`. Look at the FLIP heat
map before changing shading code. The three.js side renders and gates every scenario except those
of a tier gap (`three_side::GAPS`).

CI (`.github/workflows/validate.yml`) runs all of this on plain Ubuntu with lavapipe
(`WGPU_FORCE_FALLBACK_ADAPTER=1`) in parallel jobs: `tests` (engine fmt/clippy/test, never
compiles Bevy; a crashing test leaves a core, its backtrace in the log and the `crash-stacks`
artifact, via `scripts/crash-stacks.sh`), `oracle-checks` (oracle clippy/test, three-lighting tests) and `oracle 1/4`…`4/4`
(the FLIP gate, `--shard K/4`); `oracle` joins the slices' reports into the Pages site and fails
when any of them failed; `browser` runs the engine compiled to wasm32 in Firefox's WebGPU on
lavapipe against the slices' images (`scripts/browser-gate.sh`, D8). Markdown-only PRs skip all of them,
and so does a push to `main` whose tree its pull request already validated
(`passed-before` from `reusable-workflows`; Pages then publishes that run's report);
`main` requires the `merge-ready` check. The FLIP gate is enforced on CI. The GPU-time gate is a
**local gate**: run the oracle on the GPU for any PR that changes passes or shaders and paste its
table into the PR.

**Timing on a shared machine (#349).** Several agents share this machine's GPU. Every GPU timing
(the oracle's GPU-time gate, the examples' `--time`, the web benchmarks, A/B comparisons) runs
under `scripts/gpu-timing.sh`: an exclusive `flock` lease on `$HOME/.cache/gpu-timing.lock`, the
one lock file agents in every repository use (worldgen, mmorpg and asset-tooling timings too), so
timings never overlap. Build first; renders, builds and tests take no lease.
`bash scripts/gpu-timing.sh run -- <command>` times one command;
`bash scripts/gpu-timing.sh ab --rounds 3 --a '<before>' --b '<after>'` alternates two, each line
prefixed `a<round>`/`b<round>`: quote the fastest of each side and the spread. It reports a run
`CONTAMINATED` when other compute apps (renders and browsers without a lease) shared the GPU;
say so beside the numbers.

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
- **Performance from the whole down.** Start from a time tree of a game's real page and take its
  largest item ([docs/time-tree.md](docs/time-tree.md)); do not optimise what no tree shows. Each
  fix leaves a count in the work contract that fails when it is undone, and a benchmark.
- **Validate in tiers.** Focused tests while iterating; CI is the full gate. A red check blocks
  merge; fix it.
- **Short PR descriptions.** What changed, API changes, the oracle table, anything not verified.
