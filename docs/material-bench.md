# Procedural material benchmark

What asset-tooling's procedural PBR materials cost render-engine (#213): the pinned
`procedural-materials` kit (asset-tooling #866, six opaque metallic-roughness materials as
swatch quads in three texture variants) transcoded, uploaded and drawn natively, on WebGPU and on
the WebGL 2 fallback, with the results published on the report site as machine-readable JSON.
Evidence for picking a texture budget, not a gate: it changes no renderer default and no oracle
scenario. The visual showcase of these materials and their Bevy parity are #210's.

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

A consumer can match a report to its own release without rendering anything: `kit.tar_sha256` is
the pinned tar (as `scripts/fetch-kits.sh` pins it), `kit.descriptor_sha256` the release's
descriptor, and `kit.materials[].preset_sha256` each preset's hash from that descriptor. Results
are keyed by the kit's own names: `variant` (`default`, `2048-normal`, `1024`) and, for the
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
Safari, mobile GPUs, and a Bevy-side timing of these swatches (#210).
