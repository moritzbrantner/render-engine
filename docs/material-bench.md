# Procedural material benchmark

What asset-tooling's procedural PBR materials cost render-engine (#213): the pinned
`procedural-materials` kit (asset-tooling #866, six opaque metallic-roughness materials as
swatch quads in three texture variants) transcoded, uploaded and drawn natively, on WebGPU and on
the WebGL 2 fallback, with the results published on the report site as machine-readable JSON.
Evidence for picking a texture budget, not a gate: it changes no renderer default and no oracle
scenario. The visual showcase of these materials and their Bevy parity (#210) are
[below](#showcase-and-bevy-parity-210).

```sh
bun install --frozen-lockfile                        # Playwright for the browser pages
bash scripts/fetch-kits.sh procedural-materials      # the pinned kit into target/kits/
bash scripts/material-bench.sh                       # every backend → docs/material-bench.json
cargo run --release --example material_bench -- --variant 1024 --frames 1 --shots target/material-bench
```

Commit the recorded `docs/material-bench.json`; `tests/material_bench_report.rs` checks it
against [`material-bench.schema.json`](material-bench.schema.json), and `scripts/build-pages.sh`
publishes both.

## For asset-tooling: reading the report

The report site serves the latest committed run at stable URLs:

- <https://moritzbrantner.github.io/render-engine/materials/report.json>: the report.
- <https://moritzbrantner.github.io/render-engine/materials/schema.json>: its JSON Schema
  (draft 2020-12). `schema` in the report names its version
  (`render-engine-material-bench-v1`); fields are only ever added within a version.
- <https://moritzbrantner.github.io/render-engine/materials.html>: the same as tables.

The top-level `kit` names the build measured for the prebuilt-map benchmarks, as
`assets/kits/procedural-materials.pin.json` pins it: `build` is the numbered build
(`procedural-materials-v<N>`) of `repository`, and `tar_sha256`, `descriptor_sha256` and
per-material `preset_sha256` identify the archive, the descriptor inside it and the presets (the
reports up to 2026-12-14 hash the release's separate copy of the same descriptor). The GPU
generation measurements name their own build in `gpu_generation.kit`. Renovate moves the pin to
each new build, and `tests/material_bench_report.rs` fails until both are measured with it: that
pull request is where the benchmark is run again. Results use the kit's `variant` and, for the
per-material `swatch` workload, `material` (the entry key, `procedural.<preset id>`). Native runs
list every map as transcoded under `runs[].transcodes[].maps` (size, mip levels, format, KTX2 and
GPU bytes). render-engine owns the rendering and the measurement; asset-tooling links or reads
the JSON.

## What is measured

Each run takes every variant, transcodes its 18 KTX2 maps (base colour ETC1S sRGB, normal UASTC,
ORM ETC1S linear) with `basisu`, uploads all six materials once, and times each workload:

| Workload | What it draws |
| --- | --- |
| `swatch` | one material's swatch, scaled to 4 m, filling the 1280×720 view from 2.2 m: its per-pixel cost at full detail; once per material |
| `grid` | the six swatches side by side (3 × 2 cells of 4 m), six draws |
| `field` | 4096 swatches over 256 m seen from 2 m toward the horizon (materials and quarter turns hashed): the whole mip chain, six instanced draws |

Encodings: `rgba8` (4 bytes a texel, what the mmorpg clients upload today) and `bc7` (1 byte a
texel, where the adapter has `texture-compression-bc`). Lighting is in Bevy's units: a sun of
130 000 lx above Bevy's atmosphere with its sky and sky environment light, EV100 14,
TonyMcMapface, reverse Z, no shadows (the materials are measured, not the cascades).

The protocol is `render_engine_web::timing::frame_times` on both native and WebGPU: 500 ms of
untimed frames, then 300 frames submitted in batches of 64; the medians of `prepare`, `encode`
plus `finish`, `submit`, the wall time per frame, and the GPU time as the sum of the frame's pass
timestamp spans (as Bevy's render diagnostics sum theirs), with its 95th percentile and the
median per pass (`gpu_pass_ms`; `lit opaque` is where the materials cost). The WebGL 2 page
draws the same layouts with the same transcoder through `packages/three-lighting`
(`LitMaterial` on `InstancedMesh`), timed around `Lighting.render` with
`EXT_disjoint_timer_query_webgl2`. Each run records the machine's load average before it.

## Results (RTX 3060 Ti, 2026-12-01)

Recorded at 7ff4d5e on the RTX 3060 Ti (NVIDIA 595.99.02, Vulkan), Chromium 159 and Firefox 159,
while other work shared the machine (load 3–18; each run's own figure is in the report).

Residency and loading of all six materials (native transcode and upload times):

| Variant | Encoding | GPU texture memory | KTX2 download | Transcode | Upload |
| --- | --- | --- | --- | --- | --- |
| `default` | rgba8 | 288 MiB | 7.7 MiB | 402 ms | 131 ms |
| `default` | bc7 | 72 MiB | 7.7 MiB | 489 ms | 18 ms |
| `2048-normal` | rgba8 | 384 MiB | 19.2 MiB | 800 ms | 143 ms |
| `2048-normal` | bc7 | 96 MiB | 19.2 MiB | 930 ms | 13 ms |
| `1024` | rgba8 | 96 MiB | 5.8 MiB | 174 ms | 15 ms |
| `1024` | bc7 | 24 MiB | 5.8 MiB | 242 ms | 4 ms |

GPU time of the `field` workload (frame / lit opaque pass, median):

| Variant | Encoding | Native | WebGPU Chromium | WebGPU Firefox | WebGL 2 Chromium | Native lavapipe |
| --- | --- | --- | --- | --- | --- | --- |
| `default` | rgba8 | 0.538 / 0.080 ms | 0.564 / 0.083 ms | – | 0.364 ms | 57.9 / 32.8 ms |
| `default` | bc7 | 0.537 / 0.079 ms | 0.563 / 0.082 ms | – | – | – |
| `2048-normal` | rgba8 | 0.541 / 0.080 ms | 0.564 / 0.083 ms | – | 0.364 ms | 64.5 / 37.8 ms |
| `1024` | rgba8 | 0.540 / 0.080 ms | 0.564 / 0.083 ms | – | 0.365 ms | 62.0 / 35.5 ms |
| `1024` | bc7 | 0.540 / 0.080 ms | 0.563 / 0.082 ms | 0.540 / 0.080 ms | – | – |

- At 1280×720 on this GPU the materials are cheap: the lit opaque pass is 0.08–0.12 ms in every
  variant and encoding (a full-screen swatch 0.116–0.118 ms for each of the six materials), and
  the sky passes are most of the frame. Texture size shows in memory and loading, not frame time:
  `2048-normal` holds 1.33× `default`'s texels and downloads 2.5× its bytes; BC7 holds a quarter
  of RGBA8 and uploads 4–11× faster, for 16–39 % more transcoding.
- WebGPU in Chromium matches native within 5 % on the GPU; its wall time per frame (5 ms) is the
  browser's read-back latency, as in the Greyhaven-scale bench.
- The WebGL 2 fallback's GPU time is lower because three-lighting's frame has no separate sky
  compute passes; it is not the same frame, only the same content.

## Backends

| Run | Measured |
| --- | --- |
| Native, RTX 3060 Ti (Vulkan) | every variant, RGBA8 and BC7 |
| Native, wgpu's fallback adapter (lavapipe) | every variant, RGBA8 only, 30 frames |
| WebGPU, Chromium 159 | every variant, RGBA8 and BC7 |
| WebGPU, Firefox 159 (headless under Xvfb) | `1024` BC7 only: the next set ran out of GPU memory ("Out of Memory"), after which Firefox refused new devices ("Not enough memory left"), as in [the browser assessment](webgpu-browser-assessment.md); each refusal is in the run's `skipped` |
| WebGL 2, Chromium 159 (ANGLE on Vulkan) | every variant, RGBA8 only (three-lighting uploads RGBA8 levels) |

Not measured anywhere: ETC2 and ASTC transcodes (the desktop adapters here offer BC only),
render-engine on wgpu's WebGL 2 backend (it does not run there, [WebGL 2 fallback](webgl2-fallback.md)),
Safari and mobile GPUs. Bevy draws the same materials in the oracle's `procedural_materials`
scenarios ([below](#showcase-and-bevy-parity-210)), timed by its GPU-time gate.

## GPU generation against prebuilt KTX2 (#214)

Whether render-engine should generate these materials on the GPU instead of loading
asset-tooling's prebuilt KTX2 maps. **Decision: keep prebuilt KTX2**
([ADR 0002](adr/0002-procedural-materials-keep-prebuilt-ktx2.md)); the evaluation is recorded as
`gpu_generation` in the same report (`materials/report.json`, an addition within
`render-engine-material-bench-v1`).

```sh
bash scripts/material-gpu-gen.sh   # CPU reference, then every backend → gpu_generation in docs/material-bench.json
cargo run --release --example material_bench -- --gpu-gen --reference target/material-gpu-gen/cpu
```

The stone generation benchmark covers rock and cobble at 1024 and 2048 px. The first
fragment pass writes base colour, packed height, ORM and a separate floating-point height.
A second pass computes normals from wrapped central differences. Box filters build the mip
chains. WebGL 2 uses the same WGSL translated by naga. The native run also times KTX2
transcoding and upload, draws swatches with each set of maps, and times per-pixel evaluation
at 1280 × 720. [Stone shader](../examples/material_bench/stone.wgsl)

The CPU reference runs asset-tooling's generator and height-packing code at the commit in
`gpu_generation.port.generator_commit`. It checks all twelve level-zero RGBA8 hashes against
the pinned kit descriptor before starting a GPU run. The report records the kit archive and
descriptor hashes alongside these measurements. Per-map comparisons report RGB and alpha
errors separately so changes to packing height into base-colour alpha are visible.
[Reference generator](../web/materials/cpu-reference.ts)

### Generator version 2 (RTX 3060 Ti and lavapipe, 2026-12-12)

All twelve CPU map hashes matched the kit descriptor. Across all five backends and every
level-zero texel, the largest RGB difference was one 8-bit step. The largest difference in
packed height was two steps for rock and one for cobble. Comparing squared distances in
local cell coordinates fixed a cobble discontinuity on lavapipe. With absolute coordinates,
the 2048 px material had a 13-step height error and an 89-step normal error. The regression
test reads the affected texel at (403, 1239) and its four neighbours.

Median generation time in milliseconds, including the normal pass and mips, over 20 runs.

| Material and size | Native Vulkan | Chromium WebGPU | Firefox WebGPU | Chromium WebGL 2 | lavapipe |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rock 1024 | 0.648 | 0.578 | 0.651 | 0.524 | 30.262 |
| Rock 2048 | 2.141 | 2.058 | 20.865 | 1.752 | 108.498 |
| Cobble 1024 | 0.537 | 0.436 | 5.291 | 0.424 | 24.434 |
| Cobble 2048 | 1.920 | 1.528 | 19.357 | 1.398 | 103.582 |

In Firefox, delays between buffer mappings let GPU clocks drop between samples.
All five runs recorded a shared GPU.
Three additional alternating release runs compared only the first Vulkan pass of the
version 2 generator on the RTX 3060 Ti. Moving the shared cell origin and jitter scale
outside the neighbour loop and taking square roots only for the two nearest cells gave
the ranges below. A desktop process shared the GPU during these runs.

| Material and size | Original version 2, ms | Local distances and two roots, ms |
| --- | ---: | ---: |
| Rock 1024 | 0.494–0.543 | 0.488–0.493 |
| Rock 2048 | 1.947–1.952 | 1.926–1.931 |
| Cobble 1024 | 0.436–0.438 | 0.429–0.430 |
| Cobble 2048 | 1.725–1.731 | 1.696–1.701 |

### Generator version 1 (RTX 3060 Ti, 2026-12-02)

The following measurements used the version 1 stone algorithm and compared the RGB channels.

Load 4–11 while recording (each run's own figure is in the report); GPU times are medians of 20
generations.

| Material, size | CPU (Bun) | GPU native | WebGPU Chromium | WebGL 2 | lavapipe | KTX2 download / transcode RGBA8 / BC7 |
| --- | --- | --- | --- | --- | --- | --- |
| rock 1024 | 608 ms | 0.63 ms | 0.56 ms | 0.51 ms | 29 ms | 1.1 MB / 33 / 49 ms |
| rock 2048 | 2397 ms | 2.08 ms | 1.99 ms | 1.72 ms | 86 ms | 3.5 MB / 120 / 143 ms |
| cobble 1024 | 685 ms | 0.57 ms | 0.48 ms | 0.43 ms | 23 ms | 1.3 MB / 28 / 40 ms |
| cobble 2048 | 2660 ms | 2.04 ms | 1.70 ms | 1.43 ms | 82 ms | 4.2 MB / 122 / 155 ms |

Level 0 against asset-tooling's CPU texels (PSNR over the colour channels; higher is closer):

| Material, size | Generated natively (other backends within 1.5 dB): base / normal / ORM | KTX2 as shipped: base / normal / ORM |
| --- | --- | --- |
| rock 1024 | 93.7 / 87.1 dB / identical | 42.7 / 46.5 / 45.9 dB |
| rock 2048 | 94.0 / 84.5 dB / identical | 43.1 / 50.2 / 45.9 dB |
| cobble 1024 | 91.0 / 85.6 / 104.1 dB | 40.0 / 37.6 / 43.7 dB |
| cobble 2048 | 90.8 / 84.2 / 103.7 dB | 41.4 / 40.3 / 45.0 dB |

- **Equivalence.** The port is within one 8-bit step of the CPU everywhere, in at most 0.03 % of
  values (lavapipe a little closer); the shipped KTX2 maps are 10–60 steps off in places from
  their ETC1S/UASTC compression. Drawn in the swatch workload, the generated and KTX2 maps cost
  the same (lit opaque 0.115–0.117 ms either way, as any RGBA8 map of that size) and differ by
  42–44 dB, which is the KTX2 compression showing.
- **Determinism.** Never the CPU's bytes, so the descriptor's canonical SHA-256 cannot pin
  GPU output. Between backends on the same GPU: the rock maps are identical on native Vulkan,
  both browsers' WebGPU and WebGL 2; the cobble maps match only where the shader compiler is the
  same (native and Firefox, both wgpu's naga), while Chromium's Tint and ANGLE's GLSL path each
  round a few texels differently. lavapipe differs from the NVIDIA runs in every map but the
  rock's ORM. The integer hash is exact everywhere; the f32 arithmetic (and drivers' fused
  multiply-adds) is not.
- **Time.** Generation is cheap where it runs on a GPU: 0.4–0.6 ms for a 1024 px material and
  1.4–2.1 ms at 2048 px, mips included, against 0.6–2.7 s for the CPU generator and 28–155 ms to
  transcode the KTX2 maps. Cold costs are pipeline creation: 0.6 s uncached and 6 ms with the
  driver's shader cache natively, about 0.6 s for Chromium's first WebGPU generation, 17 ms to link
  the WebGL 2 programs. Firefox's timings are coarse (see the limitations); its texels match the native run.
- **Residency.** The GPU writes RGBA8 with mips: 16 MiB a material at 1024 px, 64 MiB at 2048 px,
  four times BC7's, plus a transient f32 height (4 or 16 MiB). Matching BC7 would need a GPU BC7
  encoder. The download saving is the KTX2 files (1–4 MB a material) against 80 bytes of
  parameters and the shader.
- **Per pixel.** Evaluating the function per pixel instead of sampling baked maps costs about
  1.1 ms a full 1280 × 720 layer natively and on WebGPU (0.9 ms on WebGL 2, 10 ms in Firefox,
  37 ms on lavapipe), against 0.12 ms for the whole lit opaque pass sampling textures, before any
  filtering against the aliasing it has without mips.
- **Maintenance.** A second implementation (close to 300 lines of WGSL for one of seven families,
  plus the naga translation for WebGL 2) must follow every kernel change of the TypeScript
  generator, whose contract is bit-identical output in Bun and the browser.

The decision, its reasons and when to revisit it are in the report (`gpu_generation.decision`)
and [ADR 0002](adr/0002-procedural-materials-keep-prebuilt-ktx2.md). Not measured: wood and cloth
(not ported), the default variant's mixed sizes, a mip filter matching ktx's, Safari and mobile
GPUs, and the engine adopting a GPU-made texture without a read-back (it has no API for that).

## Showcase and Bevy parity (#210)

How the kit's materials look under fixed light, kept apart from whether render-engine draws them
correctly. All six materials the issue asks for are in the pinned kit: stone (`stone.rock`,
`stone.cobble`), bark (`wood.bark.oak`), wood (`wood.planks.oak`) and cloth (`cloth.linen`,
`cloth.wool`). The kit has no alpha modes to show: every map is opaque (its descriptor: "sRGB
colour, opaque"), so masked and blended textured materials stay covered by `textured_props`.

```sh
bash scripts/material-showcase.sh    # the kit, the shots, JPEG + showcase.json → docs/material-showcase/
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --only procedural_materials --only procedural_materials_low_sun
```

The board: each material on a 1.4 × 1.0 m slab with a 0.32 m ball on it, stone, wood and cloth
from the left, its UVs in metres over the material's `metresPerTile` (the kit's physical scale),
MikkTSpace tangents.

**Visual quality** ([`examples/material_showcase.rs`](../examples/material_showcase.rs), evidence,
not a gate). The board at full kit resolution (`default` variant, RGBA8) under three lights:
`studio`, a raking 10 000 lx sun at 25° with the Tiergarten environment map; `noon`, the sun at
60° under Bevy's atmosphere; `low_sun`, the sun at 10°, where the normal maps' relief shows. And
`closeup.<variant>`: the wool, the finest weave of the kit, from 1 m under the studio light in
each variant. At 1280 × 720 the three close-ups are hard to tell apart: against `default`,
`2048-normal` is 40.9 dB PSNR (15.5 % of pixels differ by more than 2 of 255) and `1024` 41.9 dB
(32.5 %); a texel of the 1024 px wool (0.7 m a repeat) is already about one pixel there. The
report site shows the shots on the materials page (`materials/showcase/`).

![Studio light](material-showcase/studio.jpg)
![Low sun](material-showcase/low_sun.jpg)
![Wool close-up, default variant](material-showcase/closeup.default.jpg)

**Renderer correctness** (the oracle, gated). The same board with each map at 256 px, level 2 of
the `1024` variant's own mip chain transcoded to RGBA8 and committed with its provenance
([`assets/materials/`](../assets/materials/README.md)), since CI has neither the kit nor a KTX2
transcoder. The oracle loads it as it loads `textured_props` (`content.rs`, Bevy's glTF loader
mapping) for render-engine, Bevy and the three.js side. Two scenarios: `procedural_materials`
under the studio light and `procedural_materials_low_sun` under the low sun. On 2026-12-03:

| Scenario | Adapter | FLIP mean / p99 | three.js mean / p99 | GPU ms render-engine / Bevy |
| --- | --- | --- | --- | --- |
| `procedural_materials` | RTX 3060 Ti | 0.0000 / 0.0002 | 0.0000 / 0.0006 | 0.247 / 0.488 (0.51×) |
| `procedural_materials_low_sun` | RTX 3060 Ti | 0.0002 / 0.0047 | 0.0003 / 0.0052 | 0.643 / 1.693 (0.38×) |
| `procedural_materials` | lavapipe | 0.0000 / 0.0006 | 0.0000 / 0.0007 | – |
| `procedural_materials_low_sun` | lavapipe | 0.0002 / 0.0035 | 0.0002 / 0.0038 | – |

Gates: FLIP mean ≤ 0.005, p99 ≤ 0.05; GPU time ≤ 1.10× Bevy on the hardware adapter.

## Anisotropic filtering (#262)

`Sampler::anisotropy_clamp` (three-lighting: `anisotropyClamp`) sets a texture's anisotropy, and
`World::set_texture_anisotropy` (`ResolvedQuality::apply_textures`: 4 on low, 8 on medium, 16 on
high) sets it for every texture without its own; both stay at 1 until the consumer opts in, so
frames are unchanged ([quality budgets](quality-budgets.md)). `--anisotropy 1,4,8,16` times each
workload at each level (`?anisotropy=` on the WebGPU page).

```sh
cargo run --release --example material_bench -- --variant default --workload field --anisotropy 1,4,8,16
node web/materials/run.mjs chromium webgpu 300 'variant=default&workload=field&anisotropy=1,4,8,16'
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --only anisotropic_ground
```

The `field` workload (`default` variant), RTX 3060 Ti, 2026-12-07, median GPU ms per frame and
the `lit opaque` pass in it (the machine was loaded, load average 14 to 26; evidence, not a gate):

| Level | native rgba8 | native bc7 | WebGPU (Chromium 159) rgba8 | WebGPU bc7 |
| --- | --- | --- | --- | --- |
| 1 | 0.568 (lit 0.105) | 0.560 (0.100) | 0.576 (0.096) | 0.582 (0.096) |
| 4 | 0.608 (0.147) | 0.586 (0.125) | 0.607 (0.125) | 0.595 (0.112) |
| 8 | 0.630 (0.169) | 0.604 (0.143) | 0.626 (0.145) | 0.611 (0.129) |
| 16 | 0.663 (0.203) | 0.634 (0.173) | 0.659 (0.177) | 0.638 (0.157) |

At 16 the field's opaque pass costs about 1.7 to 1.9× its trilinear time, under the research
report's ×2.8 for a full-screen grazing plane (moritzbrantner/shader-lab#42): the field also
covers sky and near swatches that need no extra taps.

The oracle's `anisotropic_ground` gates it against Bevy (`ImageSamplerDescriptor::anisotropy_clamp`)
and three.js: the kit's cobbles every metre over a 400 m ground from a 1.7 m eye, at 16.

| Scenario | Adapter | FLIP mean / p99 | three.js mean / p99 | GPU ms render-engine / Bevy |
| --- | --- | --- | --- | --- |
| `anisotropic_ground` | RTX 3060 Ti | 0.0005 / 0.0066 | 0.0013 / 0.0092 | 0.158 / 1.258 (0.13×) |
