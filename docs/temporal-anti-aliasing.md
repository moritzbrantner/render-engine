# Temporal anti-aliasing (#356)

Grass blades, alpha-to-coverage leaf cards, dithered cross-fades and thin bark shimmer as the
camera moves: one sample a pixel, or four, cannot hold detail thinner than a pixel still. Temporal
anti-aliasing (TAA) jitters the camera by a sub-pixel offset each frame and blends each frame into
a history reprojected along per-pixel motion vectors, so detail averages over many frames' samples.
render-engine follows Bevy 0.20's `TemporalAntiAliasing` (`bevy_anti_alias::taa`) and is gated
against it. How to turn it on: [consumer integration](consumer-integration.md#temporal-anti-aliasing-356).

**Verdict: use it instead of MSAA where things move.** On the vegetation benchmark it cuts the
shimmer of a slow pan by 55–70 % on every pose, and with MSAA off (Bevy's configuration) the frame
costs the same as with 4× MSAA or less (−0.36 to +0.08 ms at 1080p on an RTX 3060 Ti in all three
grass views): the resolve (0.2 ms) is paid for by the samples it replaces. Over MSAA it helps much
less and sometimes shimmers more, so TAA replaces MSAA. It stays opt-in (D10): a frame converges
over about a second at rest, softens a little in motion, and the WebGL 2 port does not have it yet
(#360).

## What it does

`Viewport::set_temporal_anti_aliasing(&renderer, Some(TemporalAntiAliasing::DEFAULT))`, with
`Viewport::set_msaa(&renderer, Msaa::Off)` as Bevy requires it. Off (the default), the frame is
unchanged.

1. **Jitter.** Bevy's Halton (2, 3) sequence of eight sub-pixel offsets, one per frame, moves the
   projection (`renderer::jitter_projection`, Bevy's `TemporalJitter::jitter_projection`); the
   sequence starts where Bevy's does (its `FrameCount` is 1 by the first frame it renders). Every
   pass that draws the camera's view sees the jittered projection: the main pass, the sky, the
   ambient occlusion and the light shafts. The overlay (HUD) is drawn after the resolve, unjittered.
2. **Motion vectors.** The main pass's opaque part writes each draw's motion vector into a second
   target (`Rg16Float`, multisampled like the main pass): Bevy's `(clip − previous clip) · (0.5,
   −0.5)` between this frame's world position and the frame before's, both through their
   unjittered views, per fragment. Where the frame before's position comes from:
   - **listed instances:** `Instance::previous_world_from_local` (`None`: it stood still);
   - **retained instances:** the matrix the viewport last drew them with (`World::set_instance`
     between two frames moves them);
   - **skinned meshes:** each skin's palette as the viewport last drew it, appended to the joint
     buffer;
   - **the wind (#273):** the same displacement at the frame before's `Scene::time`;
   - **grass blades (#298):** the placement keeps each blade's tilt at the frame before's time,
     and the blade is shaped again with it and the frame before's eye;
   - **the sky:** nothing is drawn there, so the resolve reprojects it by the camera's rotation
     from the depth (Bevy's prepass draws no sky either; its motion vectors stay 0 there).

   The main pass draws in parts under TAA (opaque, sky, water, transparent), so only the opaque
   part has the second target: blended draws, water and particles write no motion vectors. Their
   module is the lit module with the entry points wrapped (`taa::motion_source`,
   `shaders/motion.wgsl`): with TAA off no pipeline changes.
3. **Resolve** (`taa`, `shaders/taa.wgsl`): Bevy's `taa.wesl` line for line, in its reversible
   tone-mapped space: the closest depth's motion vector of five taps, the history read with a
   five-tap Catmull-Rom filter, clipped towards the 3×3 neighbourhood's mean ± standard deviation
   in YCoCg, blended at a rate from 10 % down to 1.5 % as the pixel's confidence grows while it
   stands still, history off screen rejected. Two additions Bevy does not have, in
   `TemporalAntiAliasing::DEFAULT` and off in `::BEVY`:
   - **disocclusion:** where the history pixel held something more than 10 % nearer than this
     pixel's surface would have been (the resolve keeps each frame's depth), the history is
     rejected: no ghost in what moving foliage and objects uncover;
   - **reactive mask:** where blended draws, water or particles changed the opaque scene (the main
     pass snapshots it before them, as the water reads it), the blend leans on the current frame
     by the change (AMD FSR 2's generated reactive mask), up to 90 %: they have no motion vectors.
4. **Sharpening** (`taa sharpening`, optional): `TemporalAntiAliasing::sharpening` runs AMD's RCAS
   (Bevy's `ContrastAdaptiveSharpening`) over the resolved frame in the same tone-mapped space; 0
   (the default) skips the pass.

Bloom, tone mapping and the overlay read the resolved frame. The light shafts composite before the
resolve, so it averages their per-pixel offsets too.

| Setting | `DEFAULT` | `BEVY` |
| --- | --- | --- |
| `sharpening` (RCAS strength, 0–1) | 0 | 0 |
| `mip_bias` (material textures, Bevy's `MipBias`) | −1 | −1 |
| `disocclusion` | on | off |
| `reactive` | on | off |

`Viewport::reset_temporal_history()` starts the history over at a camera cut (Bevy's
`TemporalAntiAliasing::reset`); turning TAA on, a resize, a render scale or MSAA change do it too.

## How it fits with the rest

- **MSAA.** `Viewport::set_msaa` (Bevy's `Msaa`) is per viewport: `Sample4` (the default) or
  `Off`. Every main-pass pipeline (lit, water, underwater, sky, particles, grass, the water
  reflections' occlusion boxes) and every pass that reads the main pass's depth (water, soft
  particles, light shafts, ambient occlusion from the main pass's depth) comes in a single-sampled
  variant, compiled on first use. TAA works over either; see [MSAA](#msaa-taa-replaces-it).
- **Alpha-to-coverage (#276).** Without MSAA there are no samples to cover: alpha-to-coverage
  materials cut out stochastically, keeping a fragment with the probability its coverage would
  have had against a noise that moves every frame, so the history averages their edges.
- **Dithered fades (#277).** Under TAA the fade's dither pattern moves every frame (by the plastic
  sequence's steps over a 64-pixel tile), so a cross-fade averages to a blend instead of a fixed
  screen-door pattern. Complementary fades still split each pixel exactly.
- **Ambient occlusion (#232).** Runs on the jittered view; from the main pass's depth (#301) too,
  single-sampled. Its fixed noise is not yet rotated per frame (Bevy's needs TAA as well).
- **Shadows.** Unchanged: shadow maps do not depend on the camera's jitter.
- **Render scale (#203).** The resolve runs at the render size; tone mapping samples its output up.
  TAA as an upscaler (rendering below the output and resolving up) is not done here.
- **Water (#200).** Under TAA the water reads the opaque scene from TAA's snapshot, which the
  reactive mask also reads. Its reflections (#228) are not jittered.
- **Particles.** Drawn in the transparent part (or their own pass for soft emitters), with no
  motion vectors: the reactive mask keeps them from smearing.
- **Memory.** `memory().temporal_anti_aliasing_bytes`: at 1920×1080 single-sampled about 87 MiB
  (the frame it resolves, motion vectors, two colour and two depth histories, the opaque snapshot)
  plus 64 bytes per instance row.
- **Backends.** Natively and on WebGPU it is the same code. three-lighting reports it unsupported
  on WebGL 2 (`temporalAntiAliasingSupport`); the port is #360.

## Checks

- `tests/temporal_aa.rs`: every pass the main pass can have (sky, water and its reflections, an
  underwater part, soft particles, grass, light shafts, ambient occlusion both ways, bloom, a
  render scale) renders single-sampled and under TAA with and without MSAA; off is byte-identical;
  a still camera converges towards 4× MSAA on edges (one sample 30.3 levels off, TAA 18.1 after 160
  frames) and holds still (0.07 levels frame to frame); a reset starts the history over.
- `renderer::taa`'s GPU test reads the motion vectors back: a listed instance from its previous
  matrix, a retained one after `World::set_instance`, a skinned one after `World::set_skin`, the
  camera's own motion and the wind between two times each match Bevy's formula, and each is 0 the
  frame it stands still.
- The grass's placement keeps the CPU reference's blades with the bend refactored for the previous
  tilt (`tests/grass.rs`).

## Bevy parity

The oracle's `taa_tufts` renders `foliage_cards_keep`'s tufts of thin blade cards over a camera
path (`scenarios::taa_path`: held still, a reset at frame 4, a slow dolly at about 1.5 pixels a
frame, eight frames held still) on both sides, Bevy's `TemporalAntiAliasing` with `Msaa::Off`
against `TemporalAntiAliasing::BEVY` with `Msaa::Off`, and compares the path's last frame: FLIP
mean 0.0011, p99 0.0114, within the default limits. With the jitter one frame out of phase with
Bevy's it was 0.0062 and 0.056: the sequence's start matters, the resolve matches.

The full oracle (every scenario, the GPU-time gate enforced) passes with `taa_tufts` at 0.280 ms
against Bevy's 0.365 ms (0.77×), RTX 3060 Ti, clean.

## Shimmer

`examples/vegetation --stability --aa <msaa|taa|taa-msaa>` (after mode): the mean 8-bit channel
difference between consecutive frames of a slow pan, the camera turning by a quarter pixel a frame
over eight frames, at each pose (TAA's history settled at the pose for 128 frames first). 1920×1080.

| Pose | 4× MSAA | TAA | TAA over 4× MSAA |
| --- | ---: | ---: | ---: |
| meadow | 2.58 | **1.01** | 1.77 |
| close | 2.59 | **1.14** | 1.78 |
| forest_edge | 3.78 | **1.21** | 2.62 |
| woodland | 1.82 | **0.67** | 2.14 |
| slope | 1.66 | **0.64** | 1.28 |
| elevated | 2.28 | **0.94** | 2.33 |
| far | 1.56 | **0.70** | 1.71 |
| game | 2.39 | **0.95** | 1.15 |
| canopy | 1.56 | **0.77** | 1.53 |
| backlit | 2.82 | **0.86** | 1.77 |

Against a supersampled reference (`bash scripts/temporal-aa.sh`, `examples/temporal_aa`): the
oracle's tufts at 640×360, the camera moving a quarter pixel a frame for 24 frames, each variant
against a 64×-supersampled reference (4 × 4 the size with 4× MSAA, box-filtered down). Mean 8-bit
error and the oracle's FLIP per frame, and the FLIP between consecutive frames (the reference's own
0.0246 is the motion itself):

| Variant | error vs reference | FLIP vs reference | FLIP frame to frame |
| --- | ---: | ---: | ---: |
| 4× MSAA | 0.41 | 0.0096 | 0.0260 |
| one sample | 0.76 | 0.0145 | 0.0281 |
| TAA (one sample) | 0.90 | 0.0154 | **0.0247** |
| TAA, RCAS 0.5 | 0.86 | 0.0152 | 0.0249 |
| TAA over 4× MSAA | 0.96 | 0.0157 | 0.0245 |
| reference | – | – | 0.0246 |

TAA changes from frame to frame as little as the reference: the shimmer is gone. Each frame is
further from the reference than MSAA's: in motion the history blends 10 % of each frame and is
resampled each frame (softer edges), and it averages in its tone-mapped space where the reference
averages light. Sharpening wins a little of that back.


## MSAA: TAA replaces it

Over 4× MSAA the resolve gains much less: the multisampled frame's neighbourhoods vary less, so the
history is clipped harder, while the jitter still moves every frame's samples. On woodland,
elevated and far it shimmers more than MSAA alone. Without MSAA (Bevy's configuration) it shimmers
least, costs least, and alpha-to-coverage becomes a stochastic cut-out the history averages.

## Cost

`examples/vegetation --time --mode after --quality <q> --aa msaa|taa`, both under the GPU timing
lease (`bash scripts/gpu-timing.sh ab --rounds 3`), the fastest of three alternated rounds each,
1920×1080, RTX 3060 Ti. GPU frame time in ms:

| Pose | high: MSAA → TAA | medium: MSAA → TAA | low: MSAA → TAA |
| --- | --- | --- | --- |
| meadow | 3.59 → 3.54 (-0.04) | 3.12 → 3.00 (-0.12) | 2.84 → 2.73 (-0.11) |
| close | 4.31 → 4.27 (-0.04) | 3.51 → 3.38 (-0.13) | 3.02 → 2.91 (-0.12) |
| forest_edge | 5.48 → 5.15 (-0.33) | 4.63 → 4.27 (-0.36) | 4.04 → 3.81 (-0.23) |
| woodland | 4.39 → 4.41 (+0.01) | 4.28 → 4.27 (-0.01) | 4.12 → 4.14 (+0.02) |
| slope | 2.39 → 2.38 (-0.01) | 2.13 → 2.13 (-0.00) | 1.98 → 1.98 (-0.00) |
| elevated | 3.06 → 2.91 (-0.15) | 2.83 → 2.68 (-0.15) | 2.73 → 2.59 (-0.14) |
| far | 2.58 → 2.41 (-0.17) | 2.54 → 2.36 (-0.18) | 2.50 → 2.33 (-0.17) |
| game | 3.49 → 3.41 (-0.08) | 2.88 → 2.80 (-0.08) | 2.56 → 2.53 (-0.04) |
| canopy | 2.25 → 2.32 (+0.08) | 2.27 → 2.34 (+0.07) | 2.24 → 2.32 (+0.08) |
| backlit | 4.19 → 4.14 (-0.05) | 3.56 → 3.43 (-0.12) | 3.18 → 3.09 (-0.09) |

All three profiles' runs were clean (no other compute apps on the GPU; a first low-profile run that
was contaminated was repeated). The resolve itself (`taa` in `pass_labels()`) takes 0.20–0.23 ms
at 1080p on every pose; the opaque part without MSAA saves that and more, except under the
canopy, where the main pass is light (+0.06 to +0.08 ms).


## Stills

4× MSAA left, TAA (MSAA off, `DEFAULT`) right, 1:1 crops of the vegetation benchmark's poses (after
mode), TAA settled for 128 frames:

| | |
| --- | --- |
| ![close](taa/close.jpg) | ![meadow](taa/meadow.jpg) |
| ![canopy](taa/canopy.jpg) | ![backlit](taa/backlit.jpg) |
| ![game](taa/game.jpg) | ![forest edge](taa/forest_edge.jpg) |

## In motion

`examples/vegetation --record meadow --aa msaa|taa`: the meadow in the wind, 30 frames a second,
4× MSAA left, TAA right (1:1 crops, two seconds):

![the meadow in the wind](taa/record-meadow.webp)


## Not done here

- **three-lighting** (WebGL 2): #360.
- **Upscaling** (TAAU): the resolve runs at the render size.
- **Ambient occlusion's noise** rotated per frame, which TAA would average.
- **Motion vectors of blended draws, water and particles**: the reactive mask stands in for them.
