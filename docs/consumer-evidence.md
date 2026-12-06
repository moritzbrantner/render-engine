# Consumer rendering evidence (#231)

This doc lists what the owner's seven games draw with and what their real frames cost. It
names the bottlenecks and capability gaps that showed, with the repository that owns each.
Evidence, not a gate: no engine change, no new harness and no adoption is asked of anyone.
Measured 2026-12-06 on the one GPU machine the project has.

**Summary.**

- **Direct consumers.** Two games draw through render-engine: the MMORPG and the Shooter.
  Battle Royale draws through the MMORPG's client. ARPG, Zoo, My Farm and Raid Defense draw
  with three.js and have no render-engine integration. None of them has measured a
  rendering bottleneck that would make one worthwhile today.
- **Shooter frame cost.** On the Shooter's kit-built arenas render-engine costs
  0.2–0.4 ms of CPU (`prepare` + `encode`) and 0.3–1.0 ms of GPU (p50–p99) per 1280×720
  frame, out of a 2.2–2.8 ms whole frame. The renderer is not the Shooter's bottleneck.
- **Current revision.** The same frames on render-engine main (042afa7) draw the same
  images and do the same work. `encode` is about 40 % cheaper and `submit` about 30 %
  cheaper than at the Shooter's pin (dba969f).
- **Cold start.** The one demonstrated engine gap: with a cold driver shader cache,
  startup takes 3–9 s against under 1 s warm. `Renderer::new` compiles pipeline sets
  that the default clustered path never uses: [#245](https://github.com/moritzbrantner/render-engine/issues/245).
- **MMORPG.** Its full-game rebenchmark belongs to mmorpg#1469 and is not repeated here:
  see [MMORPG](#mmorpg-and-battle-royale).

## Survey

| Game | Renderer and backend | Representative real scenes | Existing profiling | render-engine integration | Worth more integration now? |
| --- | --- | --- | --- | --- | --- |
| [MMORPG](https://github.com/moenarch-games/mmorpg) | Native: wgpu 30 client on render-engine main (by branch). Browser: three.js with `three-lighting` on WebGL 2 by default, and render-engine-web on WebGPU behind `?renderer=webgpu` (mmorpg#1382) | Greyhaven `starter`, `woods`, `hub`, `lake`, `vale` and the 16/64-player plaza crowd (`outpost_frame_time`); browser idle, move-rotate and `arcanist-pack` combat | `outpost_frame_time`, `scripts/profile-browser.py`, `scripts/smoke-graphics-backends.py`, `scripts/runtime_budget.py`, `.performance/` | Yes, the first consumer (D10) | Owned by [mmorpg#1469](https://github.com/moenarch-games/mmorpg/issues/1469): the WebGPU default waits on Atlas 6.3.i1382-3 |
| [Shooter](https://github.com/moenarch-games/shooter) | Native wgpu and browser WebGPU on render-engine pinned at `dba969f` (2026-11-25, 45 commits behind main). WebGL 2 uses the game's own lite renderer (`shooter_client::gfx::lite`): no shadows, normal maps or MSAA | Practice matches on the kit-built Assembly Works, Proving Cell and Drydock and the greybox yard; staged `cover` and `swing` scenes; the Robot Workshop | `scripts/profile.sh` (runtime-profiler; `shooter-client --frames 600`, the web `?frames=` journey), `scripts/capture-web.mjs`, `shooter-replay promote --target render` | Yes: the independent direct consumer | Yes, cheaply: update the pin ([shooter#187](https://github.com/moenarch-games/shooter/issues/187)); real-workload promotion is [shooter#180](https://github.com/moenarch-games/shooter/issues/180) |
| [ARPG](https://github.com/moenarch-games/arpg) | three.js 0.186 `WebGLRenderer` through 3d-lab's `three-d-renderer` (`8fa2b4f`) | Seeded crypt dungeon, the `?scenario=training` arena, Ranger humanoids (one, a co-op group, a crowd) | `scripts/collect_performance_evidence.py` and `.performance/contract.json` (simulation composition work), `web/scripts/measure-character-loading.ts` (loading). No frame or GPU profiler | None | No measured render bottleneck. [arpg#74](https://github.com/moenarch-games/arpg/issues/74) and [arpg#281](https://github.com/moenarch-games/arpg/issues/281) own the measurement |
| [Zoo](https://github.com/moenarch-games/zoo) | three.js `WebGLRenderer` through 3d-lab's `three-d-renderer` (`237de18`), plus 3d-lab's Rust camera and projection crates | An operating park; the 128×128 / 1 000-guest stress fixture is planned under #123 | `.performance/contract.json` (simulation work), the park view's `window.__zooRendererLifetime` (three.js geometry, texture and program counts). The opt-in `make perf` lane of #123 is not in the repository yet | None | No: [zoo#123](https://github.com/moenarch-games/zoo/issues/123) rules out an unmeasured Rust/wgpu rewrite, and [zoo#248](https://github.com/moenarch-games/zoo/issues/248) waits on owner-chosen devices |
| [My Farm](https://github.com/moenarch-games/my-farm) | React Three Fiber 9 with drei, three ^0.186 (WebGL 2) | Field plots, Residents, House Interior | Playwright end-to-end only; the baseline workloads of #152 are not captured yet | None | No: [my-farm#152](https://github.com/moenarch-games/my-farm/issues/152) measures the current renderer first and rules out an unmeasured wgpu migration |
| [Raid Defense](https://github.com/moenarch-games/raid-defense) | React Three Fiber 9 with drei, three ^0.186 (WebGL 2) | The 21×21 grid through a night raid | `scripts/performance-smoke.sh`, `benchmark-simulation.sh` and `performance-work.sh`, all simulation-only | None | No: nothing measured on the render side |
| [Battle Royale](https://github.com/moenarch-games/battle-royale) | None of its own: its Pages launcher opens the MMORPG client with `?activity=battle-royale` | The shared fortress practice | The MMORPG's | Through the MMORPG | Covered by the MMORPG |

The capability gaps that showed are listed under [Gaps](#gaps-and-owners). For the three.js
games nothing was rendered here, so their visual gaps stay with their own issues; this survey
claims none.

## Shooter: measured

### Method

moenarch-games/shooter@`569528b`, its asset-tooling kits pinned as `scripts/fetch-robot-kit.sh`
fetched them:

| Kit | Tar SHA-256 |
| --- | --- |
| `shooter-combat-robot` | `96ce3055…` |
| `shooter-weapons` | `edf919d6…` |
| `shooter-robot-locomotion` | `38921583…` |
| `shooter-arena` | `78cd72c8…` |

The run is the Shooter's own offscreen profile run: `shooter-client --frames 600 --map <id>`,
a deterministic 12-slot practice match. Slot 0 is played by the replays' scripted person 0,
one tick a frame, drawn at 1280×720 with the client's own settings: 4 sun cascades, clustered
lights, GPU particles, no sky and no environment map. Each run is followed by a wait for the
GPU.

The run was taken twice per arena on each of two engine revisions:

- the Shooter's pin, `dba969f`;
- render-engine main, `042afa7`, after a local port of four struct-literal fields
  ([shooter#187](https://github.com/moenarch-games/shooter/issues/187)).

The renderer split comes from a local measurement shim, not committed to the Shooter:
[`consumer-evidence/shooter-render-stats.patch`](consumer-evidence/shooter-render-stats.patch).
With `SHOOTER_RENDER_STATS=<csv>` it records each frame's CPU time of `prepare`, `encode` (with
the particle steps), `queue.submit` and the wait for the GPU. It adds the passes' GPU timestamps
and the frame's `PrepareWork` and `WorldWork`. The shim costs about 0.1 ms of whole frame
(compare the whole-frame table). The first 30 frames of each run are left out of the
percentiles, and the first frame is reported as cold.

The hardware was an RTX 3060 Ti (GA104, 8 GB), NVIDIA 595.99.02, Vulkan, on a Ryzen 7 5700X
with Ubuntu 26.04.1 and rustc 1.100.1, release builds. **GTX 1660-class and Radeon 680M-class
adapters were not available: not measured, and nothing here is extrapolated to them.**

The machine was shared with other agents' builds (load average 6–11 on 16 threads). On main,
another process kept the GPU 19–55 % busy during part of the runs. Percentiles at p95 and
above on main are therefore noisier than at the pin.

```sh
# in a shooter checkout with the patch applied (and, for main, shooter#187's port)
scripts/fetch-robot-kit.sh
cargo build --release --locked -p shooter-client --bin shooter-client
SHOOTER_RENDER_STATS=drydock.csv target/release/shooter-client --frames 600 --map drydock
target/release/shooter-client --frames 300 --map drydock --capture shots/drydock   # every 30th frame as PPM
```

### Renderer per frame

Warm frames are 2 × 570 per cell. Each cell gives the pin (`dba969f`) → main (`042afa7`),
as p50 / p95 / p99 in milliseconds.

| Arena | `prepare` CPU | `encode` CPU | `submit` CPU | GPU, all passes |
| --- | ---: | ---: | ---: | ---: |
| greybox yard (76 m) | 0.12 / 0.14 / 0.16 → 0.14 / 0.19 / 0.22 | 0.09 / 0.12 / 0.14 → 0.06 / 0.09 / 0.11 | 0.53 / 0.57 / 0.94 → 0.35 / 0.61 / 1.05 | 0.33 / 0.37 / 0.39 → 0.39 / 0.68 / 0.72 |
| Assembly Works (56 m) | 0.18 / 0.23 / 0.26 → 0.17 / 0.23 / 0.27 | 0.08 / 0.10 / 0.11 → 0.05 / 0.07 / 0.09 | 0.51 / 0.55 / 0.77 → 0.34 / 0.52 / 0.67 | 0.71 / 0.90 / 1.00 → 0.72 / 0.88 / 0.96 |
| Proving Cell (32 m) | 0.17 / 0.24 / 0.29 → 0.17 / 0.26 / 0.33 | 0.08 / 0.11 / 0.14 → 0.05 / 0.09 / 0.12 | 0.46 / 0.77 / 1.14 → 0.31 / 0.63 / 0.85 | 0.66 / 0.97 / 1.08 → 0.66 / 0.92 / 1.03 |
| Drydock (80 m) | 0.23 / 0.34 / 0.37 → 0.21 / 0.31 / 0.38 | 0.08 / 0.10 / 0.12 → 0.05 / 0.08 / 0.11 | 0.50 / 0.53 / 0.62 → 0.34 / 0.54 / 0.72 | 0.83 / 0.96 / 0.98 → 0.82 / 0.95 / 1.01 |

The GPU time splits as follows on main (p50, ms). The particle pass costs 0.03–0.04 ms, tone
mapping 0.02–0.03 and the blit 0.01.

| Arena | shadow | lit |
| --- | ---: | ---: |
| yard | 0.11 | 0.21 |
| Works | 0.25 | 0.39 |
| Cell | 0.15 | 0.45 |
| Drydock | 0.27 | 0.48 |

The work is identical on both revisions, frame for frame. The table gives p50 values, with
p95 in brackets where it differs.

| Arena | Instances (retained) | Main draws | Shadow draws | Main triangles | Shadow triangles | Views | Uploads per frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| yard | 229 | 95 (128) | 470 | 45 k (63 k) | 223 k | 5 | 145 KB (pin), 145 KB (main) |
| Works | 1 396 | 75 (114) | 426 | 120 k (156 k) | 645 k | 5 | 162 KB, 162 KB |
| Cell | 675 | 20 (91) | 395 | 17 k (85 k) | 436 k | 5 | 154 KB, 155 KB |
| Drydock | 2 498 | 93 (108) | 397 | 165 k (183 k) | 722 k | 5 | 175 KB, 175 KB |

The per-frame uploads are the instance rows of about 125 retained-instance edits a frame (the
robots' moving parts), the lights and the frame uniform. World uploads (meshes, materials)
stay at 0.3–1.2 KB a frame at the pin and 0.9–3.2 KB on main.

On main the world writes more bytes a frame, most likely because a material's uniform
gained `wear`. Buffer growth (`allocations`) happened in 4–8 warm frames per 1 140, one or two
buffers each, and the warm runs built no meshes.

**Whole frame (gameplay).** These runs are without the shim and include the simulation tick,
scene building, the UI and the wait for the GPU. They are not renderer microbenchmarks. Cells
give p50 / p95 / max in milliseconds over 600 frames, the max being the first frame.

| Arena | pin | main |
| --- | ---: | ---: |
| yard | 2.25 / 2.56 / 15.1 | 2.17 / 4.52 / 38.4 |
| Works | 2.74 / 3.41 / 15.9 | 2.61 / 3.77 / 33.7 |
| Cell | 2.73 / 3.28 / 16.0 | 2.76 / 4.58 / 33.1 |
| Drydock | 2.80 / 3.08 / 16.2 | 2.65 / 3.55 / 13.8 |

The main column ran while the GPU was shared: its p95 and max are noise, not a regression.
The renderer's own p95 and p99 above show none.

### Cold start, stalls and residency

**Loading.** The first frame uploads 57.1–57.8 MB into the world: 70–120 meshes, 20 textures
and 72–77 materials, the kits and arena. It costs 22–33 ms (`prepare` 1.1–6.9 ms, `encode`
8.9–17 ms, pipelines created on first use) against about 2.5 ms warm.

**Startup with a warm driver cache.** Device, renderer, kits and world take 0.52–0.61 s at the
pin and 0.64–0.83 s on main.

**Startup with a cold driver cache.** The cache was emptied for each run with
`__GL_SHADER_DISK_CACHE_PATH=<empty dir>`:

- at the pin: 3.2 and 6.9 s;
- on main: 5.0 and 5.7 s;
- the frames after it run at 10–12 ms for a while;
- `Renderer::new` alone took 8.6–8.7 s and `Viewport::new` 2.3–7.8 s in a later, busier run,
  against 0.17–0.60 s and 0.10–0.27 s warm.

`Renderer::new` compiles the per-fragment reference path's lit set (2 skinning × 4 face
variants × 3 phases), the water set, tone mapping and the shadow set eagerly. `Viewport::new`
then compiles the same lit and water sets again for the default clustered light assignment.
A game that never draws per-fragment or never draws water pays for both. A player sees this
on first launch and after every driver or engine shader change:
[#245](https://github.com/moritzbrantner/render-engine/issues/245).

**Residency.** The viewport's per-frame GPU buffers (`ViewportMemory::gpu_buffer_bytes`) take
139 KB in the yard, 250 KB in the Proving Cell, 397 KB in Assembly Works and 692 KB in the
Drydock. Process peak RSS is 361 MB at the pin and 370 MB on main. The world's GPU textures
and meshes are the 57 MB uploaded at load, and they stay resident: no streaming. Whole-card
GPU memory was not separated from the other processes on the card.

### Correctness

Frames 30, 60, … 300 of the same run were captured on both revisions. They differ in at most
0.30 % of pixels by more than 8/255 per channel (mean 0.01–0.09 % per arena), at the
particles. The update changes no image.

render-engine's `tests/shooter_frame.rs` renders the two promoted greybox fixtures, and
[bloom](bloom.md) and [SSAO](ssao.md) time them at 0.19–0.25 ms of GPU without the effect.
Those fixtures predate the kit arenas and the modular robots: a promoted frame carries the
collision boxes and capsule fighters, not the arena kit's art or the robots' parts. Real
frames of the current arenas as fixtures are
[shooter#180](https://github.com/moenarch-games/shooter/issues/180), not repeated here.

| Assembly Works | Proving Cell | Drydock |
| --- | --- | --- |
| ![Assembly Works, frame 300](consumer-evidence/shooter-assembly-works.jpg) | ![Proving Cell, frame 300](consumer-evidence/shooter-proving-cell.jpg) | ![Drydock, frame 300](consumer-evidence/shooter-drydock.jpg) |

*Frame 300 of each practice match on render-engine 042afa7, 1280×720, scaled to 960 px wide.*

### Not measured

- **Browser.** Not measured for the Shooter: WebGPU through render-engine-web, and the lite
  renderer on WebGL 2. Its `?frames=` journey reports only `workMs` and `intervalMs`, and
  matched native, WebGPU and lite runs are #180's.
- **Lite renderer.** Natively on OpenGL (`SHOOTER_RENDERER=lite WGPU_BACKEND=gl`) the lite
  renderer fails headless here: `no GPU device: Parent device is lost`, NVIDIA EGL without a
  display. On Vulkan it ran at a whole-frame p50 of 1.5 ms (yard) to 3.2 ms (Works) while the
  GPU was shared. Its quality is not comparable (no shadows, normal maps or MSAA), so these
  figures sit beside the engine's, not against them.
- **Other cases.** Robot Workshop entry, rapid camera turns and the staged scenes were not
  run.

## MMORPG and Battle Royale

mmorpg#1469 owns the full-game rebenchmark. Its December 3 results on render-engine `c2b5d475`,
on this machine at 1080p, are in mmorpg's `docs/reviews/hardware-tiers/README.md` ("December
rebenchmark"). They are cited here, not repeated.

**Native, offscreen.** Serial frames are 6.6–9.6 ms p50. GPU time is 3.0–6.3 ms p50, from 467
to 1 907 draws and 2.0–4.4 M triangles a frame, with 0.34–0.74 MB uploaded per frame. The
first hub frame takes 5.7 s and uploads 759 MB.

**Browser.** WebGPU through render-engine-web holds 60 fps in every view, at 2.8–4.3 ms p50 of
renderer build and issue time. WebGL 2 through three-lighting runs at 35–47 fps, bound by the
main thread issuing three.js calls (`PRESENTATION_WORKLOADS.md`).

**Remaining.** Those results leave open:

- WebGPU's slower immediate entry (4.7 s from click to world, a cache-warm reload still paying
  scene preparation and uploads);
- a matched windowed comparison;
- the GTX 1660 and Radeon 680M tiers.

Battle Royale draws through this client and adds nothing to measure.

## Gaps and owners

| Gap | Shown by | Owner |
| --- | --- | --- |
| A cold driver cache costs 3–9 s at startup, because unused pipeline sets are compiled eagerly | The Shooter's cold starts above | render-engine [#245](https://github.com/moritzbrantner/render-engine/issues/245) (new) |
| The Shooter is 45 commits behind: no bloom, SSAO, quality profiles or shadow caster culling, and `encode`/`submit` cost more CPU | The pin-to-main comparison above | shooter [#187](https://github.com/moenarch-games/shooter/issues/187) (new) |
| Promoted render frames lack the kit art and the robots, so the engine's Shooter fixtures are greybox | `promote --target render` writes collision pieces and fighter poses | shooter [#180](https://github.com/moenarch-games/shooter/issues/180) (existing) |
| The Shooter's profile run reports whole frames only, so renderer, simulation and presentation cannot be told apart without a shim | This doc's shim | shooter [#180](https://github.com/moenarch-games/shooter/issues/180) (existing; the shim is a starting point) |
| Shadows are 35–40 % of the Shooter's GPU time and carry 4–5× the main view's triangles | The renderer tables | Not a bottleneck at ≤ 0.3 ms. The opt-in caster culling and staggered cascades (#184) come with #187 |
| The Shooter's interiors are flat: sun and constant ambient, no sky, no environment map, no AO | The captures | shooter arena polish ([#151](https://github.com/moenarch-games/shooter/issues/151)–[#153](https://github.com/moenarch-games/shooter/issues/153)). The engine already offers environment maps and, on main, [SSAO](ssao.md) |
| WebGL 2 needs a second renderer in each consumer: the Shooter's lite renderer and the MMORPG's three-lighting | render-engine has no WebGL 2 backend ([WebGL 2 fallback](webgl2-fallback.md)) | Known and decided (D8, D10); nothing new |
| The MMORPG's WebGPU entry, windowed comparison and lower hardware tiers | mmorpg's December rebenchmark | mmorpg [#1469](https://github.com/moenarch-games/mmorpg/issues/1469) |
| The three.js games have no frame or GPU profiling | The survey | arpg [#74](https://github.com/moenarch-games/arpg/issues/74)/[#281](https://github.com/moenarch-games/arpg/issues/281), zoo [#123](https://github.com/moenarch-games/zoo/issues/123)/[#248](https://github.com/moenarch-games/zoo/issues/248), my-farm [#152](https://github.com/moenarch-games/my-farm/issues/152). Raid Defense has no rendering issue and nothing measured that would need one |
