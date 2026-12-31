# Screen-space ambient occlusion (#232)

Optional contact shading for indirect light: creases, corners, the foot of a rock or a crate,
foliage interiors. It is off by default, and a game adopts it only on evidence (D10). How to turn
it on: [consumer integration](consumer-integration.md#screen-space-ambient-occlusion-232).

**Verdict: worthwhile as an opt-in.** On the evaluated scenes it grounds objects where the sky or
the ambient light lights them (the Greyhaven glade's rocks, fire ring and foliage, the courtyard's
corners and crates), touches no direct light, matches Bevy, stays stable under camera motion and
costs about 0.3 ms at 720p on an RTX 3060 Ti (0.14 ms at `Low`). In the shooter's sunlit greybox
arena the gain is small for that cost. So it is a capability a game turns on where its lighting is
mostly indirect, not a default.

## What it does

`Viewport::set_ambient_occlusion(&renderer, Some(settings))` ports Bevy 0.20's
`ScreenSpaceAmbientOcclusion` (`bevy_pbr::ssao`: visibility bitmask ambient occlusion on Intel's
XeGTAO), in `src/renderer/ssao.rs` and `src/shaders/ssao*.wgsl`. Before the main pass:

1. **Prepass** (`ssao prepass`): the camera's opaque and alpha-masked draws, single-sampled, into
   their own depth and a world-normal target (`Rgb10a2Unorm`), as Bevy's depth and normal
   prepasses. The lit vertex stages draw it; normal maps and double-sided flips apply as in the
   lit pass.
2. **Depth chain** (`ssao depth`): five levels of that depth, each a weighted average of four
   texels of the one above.
3. **Occlusion** (`ssao`): per pixel, slices around the view vector sampled on both sides in the
   chain mark the sectors of a 32-bit mask that geometry of a constant thickness hides; the
   visibility is the share left open. The noise is a 64² Hilbert table, fixed per pixel (Bevy's
   temporal jitter needs TAA and is not ported).
4. **Denoise** (`ssao denoise`): a 3×3 edge-preserving filter into the AO texture.

The lit pass loads the AO texture at each fragment's pixel (`frame.light_counts.z` says it is
there) for opaque and alpha-masked materials, as Bevy's `pbr_fragment` does: the multi-bounce
approximation of the visibility over the base colour, the darker of that and the material's
occlusion texture on the diffuse environment and ambient light, and specular occlusion from it on
the specular environment light. Direct light (sun, moon, point and spot lights) is never touched.
Blended materials, water and particles ignore it: they are not in the prepass, so the texture
holds what is behind them.

| Setting | `AmbientOcclusion::DEFAULT` (Bevy's) |
| --- | --- |
| `quality` | `High`: 3 slices × 3 samples a side, 18 a pixel. `Low` 4, `Medium` 8, `Ultra` 54, or `Custom` |
| `radius` | 0.7285 m of view space |
| `thickness` | 0.25 m |

**MSAA.** Bevy runs it only without MSAA. Here the prepass and the AO are single-sampled under
the 4× MSAA main pass, so at a silhouette pixel a fragment may read the occlusion of the surface
in front of it or behind it: a one-pixel difference along edges, which is where the comparison
with Bevy differs (below).

## From the main pass's depth (#301)

`AmbientOcclusion { depth: AmbientOcclusionDepth::MainPass, .. }` draws no prepass. The prepass
draws the camera's opaque and masked geometry a second time, and with dense alpha-masked grass and
foliage that is the expensive part: 1.5–2.1 ms at 1080p in mmorpg's Wolfrun ruins (mmorpg#1719),
against about 0.3 ms for the compute passes. Instead:

- The main pass stores its MSAA depth (it is discarded otherwise), and the next frame's depth
  chain starts from sample 0 of it, with the camera that drew it.
- The occlusion pass rebuilds each pixel's normal from that depth: on each axis the difference to
  the neighbour whose depth is closer, so a silhouette pixel takes its own surface's slope.
- The denoised texture (`Rgba16Float`) keeps the depth beside the visibility.
- The lit pass reprojects each fragment with the previous frame's `clip_from_world` and takes the
  visibility at that pixel, unless the depth stored there lies more than 10 %
  (`MAIN_PASS_DEPTH_TOLERANCE`) from the fragment's: a surface the previous frame did not see
  (disoccluded by a moving camera or object, or beyond its edge). Such a fragment takes the
  visibility of the nearest pixel at its depth instead, out of eight on a spiral 1 to 128 pixels
  out: the wall behind a running figure goes on beside it. Without occlusion for that frame it
  shone out in the figure's shape, and temporal anti-aliasing kept the ghost. A fragment that stays
  hidden, shaded before what covers it, searches too and mostly in vain, so the search is short:
  on the shooter's Drydock (1280×720, RTX 3060 Ti) it adds 0.07 ms to the lit pass, where rings of
  eight pixels each added 0.40 ms. Where it finds none, and on the first frame after turning it on,
  a resize or a render-scale change, there is no occlusion.

What differs from the prepass: the normals are geometric (normal maps do not shape the
occlusion), alpha-to-coverage foliage occludes where sample 0 is covered rather than where the
prepass's 0.05 cut-out is, everything the main pass writes depth for occludes (water surfaces
too), and moving surfaces carry last frame's occlusion one frame late. Oracle scenarios keep the
prepass (Bevy's).

`kit_showcase -- --ssao campfire_day [--time]` renders and times both (Greyhaven glade,
1280×720, RTX 3060 Ti, GPU ms p50 / p95):

| SSAO | Frame | Prepass | Depth chain | Occlusion | Denoise | Textures MiB | Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2.651 / 2.779 | – | – | – | – | 0 | 155 |
| High, prepass | 3.112 / 3.234 | 0.108 / 0.109 | 0.014 / 0.015 | 0.250 / 0.251 | 0.031 / 0.032 | 16.40 | 172 |
| High, main pass | 3.114 / 3.244 | – | 0.020 / 0.021 | 0.272 / 0.272 | 0.044 / 0.045 | 14.65 | 155 |

The glade has no grass, so its prepass is cheap (0.11 ms) and the two cost the same: the main
pass's depth costs about 0.1 ms at 720p instead (sample 0 of the MSAA depth, rebuilt normals,
the wider AO texture, storing the main pass's depth and the reprojection), and saves the whole
prepass, so a frame gains what its prepass cost less that. The still frames differ by 0.34 levels
on average, 0.22 % of pixels by more than 8 (the rocks' normal-mapped creases, foliage edges).
`tests/ssao.rs` checks that the first frame is the plain one, that the second darkens the contact
as the prepass does (within 0.5 levels on average) and that a sidestep keeps it.

## Resources and quality

- **Textures** at the render size: prepass depth (4 bytes a pixel) and normals (4), the depth
  chain (2 with R16Float, five levels), the noisy and the denoised occlusion (2 each), the depth
  differences (4): 16.4 MiB at 1280×720 (`ViewportMemory::ambient_occlusion_texture_bytes`).
- **Format.** R16Float as in Bevy where it can be a storage texture (natively, with
  `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, probed once), else R32Float, which needs
  `FLOAT32_FILTERABLE` (the browser). The device needs 5 storage textures per shader stage;
  `renderer::renderer_limits` asks for them where the adapter has them.
- **Lifetime.** The textures live in the viewport, follow resizes and render scales, and
  `set_ambient_occlusion(None)` frees them. The pipelines compile when a viewport first turns it
  on; the occlusion pass's once per quality's sample counts, shared by every viewport and kept
  across the target rebuilds of resizes and render-scale changes (#285: before, each rebuild
  compiled it again, `examples/frame_stall --rescale` at 1080p on an RTX 3060 Ti spent 1.71 ms
  median and up to 29.6 ms on a rebuild with SSAO on, 91.7 ms with lit soft particles as well;
  now 0.77 ms, at most 3.1 ms).
- **Draws.** The prepass records the camera's opaque and masked draws again (155 → 172 draw calls
  on the Greyhaven glade below).
- **Timing.** `pass_labels()` adds `ssao prepass`, `ssao depth`, `ssao` and `ssao denoise`.

## Backends

| Backend | Ambient occlusion |
| --- | --- |
| Native (wgpu: Vulkan, Metal, DX12) | Yes, R16Float |
| Browser WebGPU (the same crate on wasm32) | Yes where the adapter allows 5 storage textures per stage, R32Float (`float32-filterable`): measured in Chromium on NVIDIA and in Firefox on lavapipe (below) |
| Browser WebGL 2 (three-lighting) | **Unsupported**: no compute or storage textures. `ambientOcclusionSupport('webgl2')` returns `{ supported: false, reason }` and the frame renders without it; the oracle reports both scenarios as [tier gaps](webgl2-fallback.md#not-drawn) on the three.js side |

## Tests

`tests/ssao.rs` (one test at a time, as `tests/bloom.rs`) and `renderer::ssao`'s:

- **Parity.** Off, and turned off again, the frame is bit-identical to a viewport without it.
- **Contact.** Under ambient light, the floor in front of a cube darkens by more than 5 %, more
  than 1.5× the open floor, which darkens by under 5 % (Bevy's open surfaces darken slightly too,
  below).
- **Direct light.** A frame lit only by the sun is bit-identical with it on.
- **Resources.** The textures follow render scales and resizes, report their memory and are freed
  when it is off; `pass_labels` lists its passes.
- **Fallbacks.** Without R16Float storage the chain is R32Float and still darkens the contact;
  without filterable R32Float too, `set_ambient_occlusion` reports `DepthFormat` and stays off.
- **Limits, quality levels, noise table.** `renderer_limits` asks for 5 storage textures only
  where the adapter has them; the quality levels are Bevy's; the Hilbert table is a permutation.

## Changing an active look

The native MMORPG applies a look's radius and thickness to its preset, then skips held
post-processing settings. When the depth source stays the same, the viewport keeps its textures,
bindings and previous depth camera. It selects the quality pipeline during configuration and
applies the last requested look during preparation. Changing the depth source or recreating
the viewport targets starts a fresh history. [MMORPG native frame](https://github.com/moenarch-games/mmorpg/blob/cded04eafa342b92311bcd44e4c94e02bd3c6137/crates/mmorpg-client/src/graphics/frame.rs#L2170-L2203)

`viewport-ssao-updates` compares live output views, texture bind groups and quality pipeline
handles after preparing 4, 16 and 64 updates per depth mode. At 64 the baseline replaced 96
output views and 288 texture bind groups across both modes. The revised path replaced zero of
either. The 32 actual quality changes still selected the corresponding pipelines. The
moving-camera test compares every edited frame to a reference warmed at its new settings,
including when a camera prepared in between never draws.

Five alternating release runs against `8416c74` on an RTX 3060 Ti gave the following ranges.
`time_ssao_updates` measures the public setter and getter in isolation. Each rendered benchmark
also includes preparation, submission and synchronous readback. The GPU lease reported another
desktop process.

| Workload | Baseline | Revised |
| --- | ---: | ---: |
| Held main-pass settings (µs/update) | 0.015–0.016 | 0.019 |
| Main-pass radius edit (µs/update) | 41.383–43.107 | 0.042–0.047 |
| Main-pass quality edit (µs/update) | 35.536–36.953 | 0.042–0.054 |
| Prepass radius edit (µs/update) | 162.945–176.595 | 0.043–0.054 |
| Shooter tick1422 (ms/frame) | 0.910–0.978 | 0.922–2.791 |
| Shooter tick1782 (ms/frame) | 0.997–1.015 | 0.997–1.617 |

`time_shooter_ssao_look_changes` replays the two recorded game frames at 960×540 with a look
switch every eight frames. Each baseline replay ran SSAO on 56 of 64 frames, losing the effect
at each switch. The revised renderer ran it on all 64. Frame-time ranges overlapped. These
measurements cover the recorded shooter scenes and the renderer API called by the MMORPG.
The native MMORPG executable was not timed.

## Evidence

RTX 3060 Ti, Vulkan, driver 595.99. The CPU is held below 80 °C by a thermal guard and other jobs
shared the machine, so CPU timings are noisy; GPU times are from timestamp queries.

**Against Bevy** (the oracle, `ssao_courtyard` and `ssao_courtyard_low`: a stone corner under the
Tiergarten environment map and a low sun, with steps, crates, a ball and a leaning slab,
1280×720):

| Scenario | FLIP mean | FLIP p99 | render-engine ms | Bevy ms | ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ssao_courtyard` (High) | 0.0056 | 0.0520 | 0.555 | 0.629 | 0.88 |
| `ssao_courtyard_low` (Low) | 0.0053 | 0.0521 | 0.383 | 0.473 | 0.81 |

Both scenarios have their own FLIP limits, 0.02 / 0.08, loosened when they were added
(`scenarios::flip_limits`, D3): Bevy runs ambient occlusion only without MSAA, so its silhouettes
are aliased against render-engine's MSAA ones. The same scene with ambient occlusion off on both
sides and Bevy still without MSAA scores 0.0017 / 0.0551, failing D3's p99 by itself; off the
silhouettes (2.7 % of the pixels) the frames differ by 0.11 levels on average, at most 6. Without
ambient occlusion render-engine scores 0.1201 / 0.3136 against Bevy's frame (Low 0.1405 /
0.3234), so the limits still catch a missing or broken effect. The rest of the margin is for
R32Float (below). Every other oracle scenario is unchanged (the full run passes, GPU-time gate
included).

| Path | `ssao_courtyard` | `ssao_courtyard_low` |
| --- | ---: | ---: |
| Native lavapipe (CI's oracle) against Bevy on lavapipe | 0.0059 / 0.0518 | 0.0057 / 0.0517 |
| Chromium WebGPU, NVIDIA, R32Float (`scripts/webgpu-smoke.sh`) against Bevy | 0.0138 / 0.0625 | 0.0163 / 0.0738 |
| Firefox WebGPU on lavapipe (CI's browser gate) against Bevy on lavapipe | 0.0106 / 0.0525 | 0.0131 / 0.0612 |

With R32Float the fixed noise falls ±1 level differently from Bevy's R16Float (the same 0.0138 /
0.0625 natively without R16Float storage). Rounding the stored and the filtered values to f16 did
not change a pixel, so it is not storage precision; filtering R16Float on the GPU is the likely
cause.

Without ambient occlusion and with it, render-engine's frames of `ssao_courtyard`, cropped:

![ssao_courtyard: off, then High](ssao/courtyard.jpg)

**Shooter frames** (`cargo run --release --example shooter_frame -- --ssao --time`, the shooter's
recorded greybox arena with its fighters and weapon effects, sunlit with 2 500 cd/m² of ambient
light, 1280×720, 600 frames, GPU ms p50 / p95):

| Frame | SSAO | Frame | Prepass | Depth chain | Occlusion | Denoise | Textures MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tick1422 | off | 0.194 / 0.195 | – | – | – | – | 0 |
| tick1422 | High | 0.500 / 0.502 | 0.011 / 0.012 | 0.014 / 0.014 | 0.248 / 0.248 | 0.033 / 0.033 | 16.40 |
| tick1422 | Low | 0.331 / 0.334 | 0.011 / 0.012 | 0.014 / 0.014 | 0.078 / 0.078 | 0.033 / 0.033 | 16.40 |
| tick1782 | off | 0.254 / 0.256 | – | – | – | – | 0 |
| tick1782 | High | 0.564 / 0.567 | 0.013 / 0.014 | 0.014 / 0.014 | 0.248 / 0.248 | 0.033 / 0.033 | 16.40 |
| tick1782 | Low | 0.396 / 0.398 | 0.013 / 0.014 | 0.014 / 0.014 | 0.078 / 0.078 | 0.033 / 0.033 | 16.40 |

![tick1782: off, then High](ssao/shooter_tick1782.jpg)

The fighters and crates get a contact line on the floor and the wall joins darken; the sun
dominates, so the frame changes by 0.9 levels on average and at most 16–19 at the contacts. The
fixtures are an outdoor arena: there is no shooter interior to measure.

**Greyhaven** (`cargo run --release --example kit_showcase -- --ssao campfire_day --time`: the
glade on asset-tooling's Greyhaven terrain and nature bundles under the crag kit, sky and sun,
1280×720; GPU ms p50 / p95, CPU ms of `prepare`, `encode` and submit):

| SSAO | Frame | Prepass | Depth chain | Occlusion | Denoise | Textures MiB | CPU | Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2.949 / 3.073 | – | – | – | – | 0 | 0.432 / 0.576 | 155 |
| High | 3.350 / 3.475 | 0.072 / 0.073 | 0.014 / 0.014 | 0.249 / 0.249 | 0.032 / 0.033 | 16.40 | 0.480 / 0.563 | 172 |

![The glade: off, then High](ssao/greyhaven_glade.jpg)

The rock's ledge and its foot, the fire ring's stones and the bushes gain depth, and the conifers'
tiers separate; the frame changes by 1.8 levels on average, 14.7 at the 99th percentile. The
alpha-masked needles and leaves show no fringe: the prepass cuts them out like the lit pass. The
evidence ran on the crag kit's current release: its pin in `scripts/fetch-kits.sh` no longer
matches (the rolling release was replaced), which this change leaves alone.

**Moving camera** (`shooter_frame -- --ssao --motion`: a 1.5 m sidestep with a 12° turn;
`kit_showcase -- --ssao campfire_day --motion`: a 16° orbit; 90 frames each). The occlusion term
(the frame without it minus the frame with it) changes between consecutive frames by 0.04–0.06
levels on average on the shooter frames and 0.57 on the glade, against 0.23–0.41 and 4.6 for the
plain frames' own motion: no crawling noise, the pattern moves with the surfaces.

**Artifacts looked for.**

- **Dark halos.** None seen beyond Bevy's (the frames match Bevy's off the silhouettes); the
  occlusion falls off within the 0.73 m radius around a contact.
- **Double darkening.** None of direct light (the sun-only test is bit-identical). With an
  occlusion texture the darker of the two applies, not their product.
- **Flat surfaces.** Open floors and walls darken a little (about 1 level on the shooter's
  floor, 4.7 at the median of the courtyard's frame, lit by the environment), in Bevy too: the
  visibility bitmask marks at least one sector wherever a horizon range is not empty.
- **Alpha edges.** None seen on masked foliage; blended surfaces take no occlusion.

## Not covered

- **Adoption.** No game turns it on yet. Greyhaven's shaded rocks, roots and foliage are the
  candidate; the shooter's sunlit arena gains little.
- **A smaller contact-shading approach.** Not built: `Low` already costs 0.14 ms at 720p for the
  same grounding, and analytic contact shadows would need per-object shapes from the game.
- **Temporal filtering.** Bevy's temporal jitter needs TAA, which the engine does not have; the
  noise is fixed per pixel.
- **Half resolution.** Not offered (Bevy has none either).
- **Greyhaven buildings.** No example renders Greyhaven's buildings; the glade has its terrain,
  rocks, trees and bushes and the crag kit's cliffs.
- **WebGL 2.** See Backends.
