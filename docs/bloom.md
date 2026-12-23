# HDR bloom (#233)

An optional glow around bright light, before tone mapping, for emissive materials and effects:
spells, torches, muzzle flashes, glowing parts. It is off by default, and a game adopts it only on
evidence (D10). How to turn it on: [consumer integration](consumer-integration.md#hdr-bloom-233).

## What it does

`Viewport::set_bloom(&renderer, Some(bloom))` runs Bevy 0.20's bloom (`bevy_post_process`,
`bloom.wesl`, ported in `src/shaders/bloom.wgsl`) on the resolved HDR frame:

1. **Downsample.** The frame goes into level 0 of a mip chain with Bevy's 13-tap filter. That
   first pass weights its groups by the Karis average against fireflies, floors the result at
   0.0001 and applies the soft threshold when `threshold > 0`. Each later level is a 13-tap
   downsample of the one above.
2. **Upsample.** A 3×3 tent goes from the coarsest level up. Each level is blended into the one
   above it with a constant (Bevy's `compute_blend_factor`: intensity, low-frequency boost and its
   curvature, high pass), and level 0 is blended into the HDR frame.
3. **Tone mapping** then reads the frame as before. The overlay (HUD) is drawn after tone mapping,
   at the output's size, so it never blooms.

| Setting | `Bloom::EMISSIVE` (for games) | `Bloom::NATURAL` (Bevy's default) |
| --- | --- | --- |
| `threshold` / `threshold_softness` | 1 / 0.5: only exposed light above about 0.5–1 glows | 0: everything glows a little |
| `composite` | `Additive`: the glow is added, lit surfaces neither haze nor dim | `EnergyConserving`: light is moved into the glow |
| `intensity`, `low_frequency_boost`, `…_curvature`, `high_pass_frequency` | 0.15, 0.7, 0.95, 1 | the same |
| `max_mip_dimension` | 512 | 512 |

Values act on the **exposed** frame (Bevy's units, EV100), so the threshold moves with the
camera's exposure: at a night exposure a torch crosses it and a lit wall does not; at a daylight
exposure, daylit ground stays below it.

## Resources and quality

- **Chain.** Level 0 is `max_mip_dimension` high (clamped to 4..=2048) with the scene's aspect,
  whatever the render size, as in Bevy. It has `ilog2(max_mip_dimension) − 1` levels: 8 at 512,
  at most 10. At 512 and 16:9 that is 910×512 down to 7×4.
- **Format.** `Rg11b10Ufloat`, as in Bevy, where the device has `RG11B10UFLOAT_RENDERABLE`;
  `Headless`, `render-engine-web` (`RENDERER_FEATURES`) and the browser smoke ask for it. Without
  it the chain is `Rgba16Float` (`renderer::bloom_format`), twice the memory and a slightly
  different, smoother faint glow (FLIP 0.018 against Bevy, see below).
- **Memory.** 2.37 MiB at 512 (`Rg11b10Ufloat`), 4.74 MiB as `Rgba16Float`
  (`ViewportMemory::bloom_texture_bytes`). `max_mip_dimension` is the quality control: 256 drops a
  level and quarters it.
- **Lifetime.** The chain lives in the viewport. A resize or a `set_render_scale` change rebuilds
  it with the scene's targets, and `set_bloom(None)` frees it. Look edits retain the texture
  and mip bindings at the same effective mip dimension. A threshold edit replaces the first
  downsample binding so a previously encoded frame keeps its threshold. The pipelines compile when a
  viewport first turns bloom on.
- **Timing.** `pass_labels()` adds `bloom downsample` and `bloom upsample`, each one timestamp span
  over its passes.

## Viewport updates

The native MMORPG applies bloom when its post-processing settings change. A look can change
intensity, boost, threshold, softness and composite mode at the same mip dimension. The game
already skips held settings. [MMORPG native frame](https://github.com/moenarch-games/mmorpg/blob/cded04eafa342b92311bcd44e4c94e02bd3c6137/crates/mmorpg-client/src/graphics/frame.rs#L2170-L2202)

`viewport-bloom-updates` compares live GPU handles across 4, 16 and 64 updates, with one
threshold edit per four updates. At 64, the previous renderer replaced 48 textures and 240 mip
bind groups. The revised path retains all of them and replaces the first downsample binding
16 times. Querying the chain's memory after every update now takes zero heap allocations.
The output tests compare edits to fresh viewports and exercise an edit between encoding and
submitting a frame.

Build `cargo test --release --test bloom --no-run`, then run the test executable with
`time_bloom_updates --exact --ignored --nocapture` under `scripts/gpu-timing.sh`.
Five alternating release runs on an RTX 3060 Ti (Vulkan), baseline `af8071a`, gave these
ranges. The GPU lease reported another desktop process. The frame measurement includes
synchronous readback at 256×144 and varied across runs.

| Operation | Baseline | Revised |
| --- | ---: | ---: |
| Apply held settings (µs) | 0.010–0.011 | 0.011–0.013 |
| Edit intensity (µs) | 29.583–30.874 | 0.087–0.090 |
| Switch emissive/natural preset (µs) | 29.985–32.221 | 3.837–4.037 |
| Switch preset, render and read back (ms) | 0.417–0.465 | 0.344–0.361 |
| Read mip sizes and viewport memory at 512 px (µs) | 0.068–0.070 | 0.053–0.054 |

On the shooter's two recorded 1280×720 frames, all six PNGs (off, emissive and natural)
matched the baseline byte for byte when changing settings on one viewport. In three alternating
runs of 600 steady-state frames per case, emissive GPU p50 on tick1422 was 0.369–0.371 ms
before and 0.369–0.370 ms after. On tick1782 it was 0.445–0.448 ms and 0.445–0.447 ms.
These captures exercise a game scene. The native MMORPG executable was not timed.

## Backends

| Backend | Bloom |
| --- | --- |
| Native (wgpu: Vulkan, Metal, DX12) | Yes |
| Browser WebGPU (the same crate on wasm32) | Yes (measured in Chromium); `Rg11b10Ufloat` where the browser offers `rg11b10ufloat-renderable`, else `Rgba16Float`. Firefox runs it in CI's browser gate on lavapipe; not run on hardware here |
| Browser WebGL 2 (three-lighting) | **Unsupported**: `bloomSupport('webgl2')` returns `{ supported: false, reason }` and the frame renders without the glow. The oracle reports both scenarios as [tier gaps](webgl2-fallback.md#not-drawn) on the three.js side. Porting waits for a game that wants it there |

## Tests

`tests/bloom.rs` and the crate's `renderer::bloom` tests:

- **Parity.** Off, and at intensity 0, the frame is bit-identical to a viewport without bloom.
  Turning it off again frees the chain and gives the plain frame.
- **Emissive glow.** An emissive cube in a dark room gets a halo that grows with intensity, and
  its brightest pixel dims under energy-conserving bloom.
- **Energy.** Read from the HDR target: `NATURAL` keeps the frame's total light within 3 % and
  moves about 3 % of a 45 px quad's light into the halo; `Additive` adds light, more at a higher
  intensity.
- **Threshold.** `EMISSIVE` leaves a scene without bright light bit-identical.
- **No HUD bloom.** The HUD bar's pixels equal the frame without bloom, and every other pixel
  equals the bloomed frame without the bar.
- **Resources.** The chain follows resizes and render scales, holds its bound and reports its
  memory; a device without `RG11B10UFLOAT_RENDERABLE` falls back to `Rgba16Float`.
- **Blend factors.** They match Bevy's formula.

The test file runs its tests one at a time (`serial()`). Run in parallel, each on its own device,
about every other run stalled on the RTX 3060 Ti with driver 595.99 while other jobs loaded the
machine: one test thread spun with the GPU idle and the others waited. Under the same load the
existing `headless.rs`, `render_scale.rs`, `shadow_controls.rs` and `work.rs` stalled once each too, and
passed on rerun (as did `main`'s, 3 of 3). One at a time this file never stalled, and neither did
the oracle or the examples. The cause is not known.

## Evidence

RTX 3060 Ti, Vulkan, driver 595.99. The CPU is held below 80 °C by a thermal guard and other
jobs shared the machine, so timings are noisy; GPU time is from timestamp queries.

**Against Bevy** (the oracle, `bloom_natural` and `bloom_emissive`: a dusk courtyard with a torch,
a spell orb and glowing runes, 1280×720):

| Scenario | FLIP mean | FLIP p99 | render-engine ms | Bevy ms | ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bloom_natural` | 0.0000 | 0.0000 | 0.304 | 0.402 | 0.76 |
| `bloom_emissive` | 0.0000 | 0.0000 | 0.305 | 0.402 | 0.76 |

**WebGPU.** In Chromium 159 on the same GPU (`bash scripts/webgpu-smoke.sh bloom_natural
bloom_emissive`, `rg11b10ufloat-renderable` granted), both scenarios match native render-engine
pixel for pixel (0 differing pixels) and Bevy at 0.0000 / 0.0000. Their whole frames take 0.316
and 0.340 ms GPU time (median of 300 frames, `run.mjs … time`), against 0.304 and 0.305 ms
natively. Per-pass times are not measured in the browser.

With an `Rgba16Float` chain the same scenarios scored 0.0183 / 0.0440 and 0.0117 / 0.0653, banding
in the faint glow. Hence Bevy's format where the device has it. The scenarios also found that the
oracle's Bevy side left emissive unexposed (Bevy's default `emissive_exposure_weight` 0, while
render-engine exposes emissive with the frame); it now sets weight 1, which changes no earlier
scenario (none has emissive).

**Shooter frames** (`cargo run --release --example shooter_frame -- --bloom --time`, the
shooter's recorded weapon effects as emissive geometry, 1280×720, 600 frames, GPU ms p50 / p95):

| Frame | Bloom | Frame | Downsample | Upsample | Chain MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| tick1422 | off | 0.190 / 0.192 | – | – | 0 |
| tick1422 | `EMISSIVE` | 0.319 / 0.322 | 0.050 / 0.051 | 0.080 / 0.080 | 2.37 |
| tick1422 | `NATURAL` | 0.319 / 0.485 | 0.050 / 0.051 | 0.079 / 0.080 | 2.37 |
| tick1782 | off | 0.249 / 0.253 | – | – | 0 |
| tick1782 | `EMISSIVE` | 0.379 / 0.385 | 0.050 / 0.051 | 0.079 / 0.079 | 2.37 |
| tick1782 | `NATURAL` | 0.378 / 0.388 | 0.050 / 0.051 | 0.078 / 0.079 | 2.37 |

Bloom costs about 0.13 ms at 720p here, independent of the scene, since the chain's size does not
follow the render size. The `NATURAL` p95 of 0.485 ms on tick1422 is one noisy run.

Off, `EMISSIVE` and `NATURAL` on the same frames, cropped:

![tick1782: a muzzle flash](bloom/shooter_tick1782.jpg)

![tick1422: a tracer and its impact](bloom/shooter_tick1422.jpg)

`EMISSIVE` puts a glow around the flash and the impact and leaves the daylit walls as they were.
In an 8× amplified difference only a few levels (≤ 3/255) change on the brightest walls, where
the threshold's knee starts. `NATURAL` lays a faint haze over the whole frame.

## Not covered

- **Temporal stability.** Not measured beyond the deterministic frames: Bevy's Karis average and
  13-tap filter are what keep it stable, and a moving one-pixel highlight can still shimmer
  slightly.
- **Particles.** Additive particles bloom like any HDR light, since bloom reads the frame after
  the particle pass; no particle scenario measures it.
- **Anamorphic bloom.** Bevy's non-uniform `scale` is not ported.
- **WebGL 2.** See Backends.
