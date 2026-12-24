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
over about a second at rest and softens a little in motion. three-lighting has it on WebGL 2 too
([below](#webgl-2-three-lighting-360), #360), gated against Bevy like the engine.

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
     rejected: no ghost in what moving foliage and objects uncover. The nearest surface of the
     3 × 3 pixels counts as this pixel's (#676): the jitter moves an edge or a thin blade in and
     out of a pixel, which uncovers nothing;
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

Temporal identity (#398): the frame before is the one last prepared *and encoded*. The history
also starts over when the viewport is given another world (its handles may collide with the
last one's) and after a frame prepared but not encoded. A frame that starts over draws no motion:
the camera, instances, skins and wind stand still in it. A retained instance moves only when its
own transform is edited; a new instance in a removed one's slot, or a new skin in a removed
skin's, has another generation (#397) and starts still, and an edit of a mesh or material alone
moves nothing. Listed rows of the frame before that retained rows grow over are cleared. The
work stays proportional to the rows that changed.

## How it fits with the rest

- **MSAA.** `Viewport::set_msaa` (Bevy's `Msaa`) is per viewport: `Sample4` (the default) or
  `Off`. Every main-pass pipeline (lit, water, underwater, sky, particles, grass, the water
  reflections' occlusion boxes) and every pass that reads the main pass's depth (water, soft
  particles, light shafts, ambient occlusion from the main pass's depth) comes in a single-sampled
  variant, compiled on first use. TAA works over either; see [MSAA](#msaa-taa-replaces-it).
- **Warm-up (#245, #371).** `Renderer::warm_up` compiles for the viewport's targets: set MSAA and
  TAA before it. The resolve, the sharpening (only where it sharpens) and the grass blades compile
  with the main pass's variants, on the pipeline workers or in the background; see
  [startup](#startup-371).
- **Alpha-to-coverage (#276).** Without MSAA there are no samples to cover: alpha-to-coverage
  materials cut out stochastically, keeping a fragment with the probability its coverage would
  have had against a noise that moves every frame, so the history averages their edges.
- **Dithered fades (#277).** Under TAA the fade's dither pattern moves every frame (by the plastic
  sequence's steps over a 64-pixel tile), so a cross-fade averages to a blend instead of a fixed
  screen-door pattern. Complementary fades still split each pixel exactly.
- **Ambient occlusion (#232).** Runs on the jittered view; from the main pass's depth (#301) too,
  single-sampled. Its fixed noise is not yet rotated per frame (Bevy's needs TAA as well).
- **Shadows.** Unchanged: shadow maps do not depend on the camera's jitter.
- **Render scale (#203).** The resolve runs at the render size and tone mapping samples its output
  up, or it upscales: see [Upscaling](#upscaling).
- **Water (#200).** Under TAA the water reads the opaque scene from TAA's snapshot, which the
  reactive mask also reads. Its reflections (#228) are not jittered.
- **Particles.** Drawn in the transparent part (or their own pass for soft emitters), with no
  motion vectors: the reactive mask keeps them from smearing.
- **Memory.** `memory().temporal_anti_aliasing_bytes`: at 1920×1080 single-sampled about 87 MiB
  (the frame it resolves, motion vectors, two colour and two depth histories, the opaque snapshot)
  plus 64 bytes per instance row.
- **Backends.** Natively and on WebGPU it is the same code. On WebGL 2 three-lighting ports it
  ([below](#webgl-2-three-lighting-360), #360).

## Checks

- `tests/temporal_aa.rs`: every pass the main pass can have (sky, water and its reflections, an
  underwater part, soft particles, grass, light shafts, ambient occlusion both ways, bloom, a
  render scale) renders single-sampled and under TAA with and without MSAA; off is byte-identical;
  a still camera converges towards 4× MSAA on edges (one sample 30.3 levels off, TAA 18.1 after 160
  frames) and holds still (0.07 levels frame to frame); a reset starts the history over.
- `renderer::taa`'s GPU test reads the motion vectors back: a listed instance from its previous
  matrix, a retained one after `World::set_instance`, a skinned one after `World::set_skin`, the
  camera's own motion and the wind between two times each match Bevy's formula, and each is 0 the
  frame it stands still. `renderer::taa::identity_tests` read them for a retained slot reused
  before the next frame, a skin slot reused with as many joints, another world with colliding
  handles, a camera cut, a frame not encoded and retained rows over rows the list wrote the frame
  before or earlier (a shorter list forgets its last rows): each starts still, and moves after it
  follow the instance frame after frame, each row with its own matrix where rows that move
  together upload in one run.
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

The three.js side (#360) renders the same path through three-lighting on WebGL 2 and passes the
same gate: FLIP mean 0.0011, p99 0.0115 against Bevy on the RTX 3060 Ti (ANGLE on Vulkan), 0.0009
and 0.0104 on lavapipe as CI runs it, within a ten-thousandth of the engine's on each.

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

## Startup (#371)

Turning TAA on lengthened the consumers' startup: worldgen's native warm-up took 8.1 s against
4.7 s with MSAA and its WebGPU flight started 3–11 s later, once after a 4.0 s frame
(worldgen#174); mmorpg's warm-up took 2.3–3.6 s more with an empty driver cache (mmorpg#1808).
Measured here, each run with an empty NVIDIA shader cache (RTX 3060 Ti, driver 595, under the GPU
lease, machine at load 5–34 from other agents):

**Shaders.** TAA's main pass has a module of its own (the lit, water and grass entry points with
motion vectors, 198 KB of WGSL against MSAA's 193 KB, parsed in 15–25 ms natively and 57–93 ms in
Chromium), and each of its shaders compiles in about the time MSAA's does. A plain wgpu or
WebGPU page compiling one entry point at a time, the fastest of two or three runs in ms (Firefox
one run):

| Entry point | native MSAA | native TAA | Chromium MSAA | Chromium TAA | Firefox MSAA | Firefox TAA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| opaque (`lit_fs`; `lit_motion_fs`) | 2 762 | 1 696 | 1 648 | 1 816 | 2 712 | 1 540 |
| masked (`lit_masked_fs`) | 1 350 | 1 386 | 1 685 | 2 069 | 4 681 | 1 350 |
| water (`water_fs`) | – | – | 1 419 | 1 643 | 3 669 | 888 |
| grass (`grass_near_vs`, `grass_fs`) | 574 | 570 | 863 | 1 209 | 1 561 | 737 |

Taking the mip bias or the motion vectors out of the opaque shader changed its compile time within
the noise. The driver keeps compiled shaders by their code: the same entry point for one
sample right after four compiled in 131–178 ms in Chromium and 5 ms in Firefox instead of
1.6–3.1 s, while TAA's version of it (mip bias, moving dither, motion) compiles anew.

**Where the time went.**
- TAA's resolve and sharpening compiled on the calling thread, and in the browser synchronously in
  the GPU process, the sharpening even at strength 0: they held up the first frame.
- The grass blades' draws (with motion vectors under TAA) compiled on the calling thread in
  `warm_up` and synchronously in the browser even with `set_async_pipelines`: seconds of frozen
  page, MSAA or TAA, the 4.0 s frame of worldgen's flight.
- A game that warms up before it switches to TAA (mmorpg) compiles the main pass twice: nothing of
  the 4× MSAA set is drawn under TAA.
- worldgen's native 4× did not reproduce with an empty cache per run: its runs shared a driver cache
  that held main's shaders, on a machine whose other rounds ran 3× slower.

**What changed.** The resolve, the sharpening (only for a viewport that sharpens) and the grass
blades' near and far draws are lazily compiled families like the main pass's variants: `warm_up`
hands them to the pipeline workers natively, and with `set_async_pipelines` they compile in the
background (in the browser with `createRenderPipelineAsync`). A frame whose resolve is not ready
shows the main pass's frame unresolved (`EncodeWork::compiling` counts it), and the history starts
at the first frame that resolves; without background compiles nothing changes. The grass's
placement (compute) still compiles on the calling thread. `warm_up` compiles for the viewport's
targets, so set MSAA and TAA first.

**`examples/first_draws`** (#335, now with a patch of grass coming into view with the kit;
`--aa taa`, `?aa=taa`), main's engine (before) against this one (after), each run a fresh process
or browser profile, alternated over three rounds, ranges in ms. Native, a frame is `prepare` to the
GPU finishing it:

| | MSAA before | MSAA after | TAA before | TAA after |
| --- | ---: | ---: | ---: | ---: |
| first frame, compiled on draw | 3 708–4 007 | 3 776–4 304 | 4 230–5 725 | 3 861–4 431 |
| the kit's frame, compiled on draw | 18 917–21 864 | 18 852–20 251 | 17 120–17 956 | 15 892–17 610 |
| `warm_up`, waiting (100–102 variants) | 9 443–10 711 | 9 264–12 781 | 8 373–12 983 | 9 966–14 707 |
| `warm_up`, background compiles | 3 853–5 134 | 778–1 014 | 4 242–8 714 | 1 242–2 946 |
| the kit drawn whole after, background | 3 625–7 521 | 8 754–15 744 | 4 882–7 082 | 8 633–11 753 |

One MSAA before run's background warm-up took 279 s and never drew the kit, and one TAA after run's
kit took 58 s, both at load peaks. In a second alternated set the background warm-up returned after
0.98–1.46 s (MSAA) and 0.90–1.39 s (TAA), almost all of it the grass placement compiling beside
the workers. The background warm-up now returns at once, so the kit, compiled by the workers
alone, completes later after its reveal and about as soon after the start.

In the browser (Chromium 159 and Firefox 159 in fresh profiles, `scripts/web-first-draws.sh`), a
frame is the time between animation frames; frame 2 holds what the first frame compiles
synchronously in the GPU process:

| Chromium | MSAA before | MSAA after | TAA before | TAA after |
| --- | ---: | ---: | ---: | ---: |
| frame 2, compiled on draw | 2 777–3 154 | 2 877–3 067 | 3 406–3 659 | 2 877–3 194 |
| the kit's longest frame, compiled on draw | 13 248–14 260 | 12 212–12 877 | 7 466–9 380 | 6 810–8 940 |
| frame 2, background warm-up | 2 460–2 895 | 864–1 118 | 2 751–4 052 | 941–1 009 |
| the kit drawn whole after, background warm-up | 3 178–3 702 | 3 994–5 836 | 1 894–3 615 | 3 814–4 477 |

| Firefox | MSAA before | MSAA after | TAA before | TAA after |
| --- | ---: | ---: | ---: | ---: |
| frame 2, compiled on draw | 1 464–2 918 | 1 420–2 164 | 1 632–6 249 | 1 580–1 782 |
| the kit's longest frame, compiled on draw | 6 642–15 960 | 6 711–14 580 | 5 717–19 741 | 5 869–7 241 |
| frame 2, background warm-up | 7 005–24 497 | 6 021–6 568 | 7 078–20 624 | 4 644–5 111 |

Compiled on draw, TAA's kit stalls twice in Chromium (3.1–4.1 s, then the rest) where MSAA's
stalls once. Firefox holds frames while it compiles in the background (frames of 0.5–2.4 s until
the kit's variants are done, MSAA and TAA alike), and one TAA run before did not finish within
400 s; its kit was compiled before it came into view. A first Chromium set (frame 2 of the
background warm-up 3 825–5 001 ms before, 1 274–1 679 ms after) shared the GPU with another
agent's render and is not quoted above.

`shooter_frame --startup [--warm-up] [--taa]` (natively, the shooter's first fixture, water coming
into view at frame 61, three alternated rounds at load 8–9; pipelines compiled in parentheses):

| | MSAA before | MSAA after | TAA before | TAA after |
| --- | ---: | ---: | ---: | ---: |
| `warm_up` | 1 266–1 502 (7) | 1 295–1 333 (7) | 1 312–2 208 (9) | 1 363–1 458 (8) |
| startup to the first frame, warmed up | 1 649–1 923 | 1 706–1 741 | 1 699–2 704 | 1 753–1 861 |
| startup to the first frame, compiled on draw | 2 647–3 996 | 2 840–4 693 | 2 880–4 791 | 2 893–3 128 |
| water's first frame, compiled on draw | 831–1 876 | 871–903 | 863–2 356 | 843–891 |

With TAA every row is now within about 10 % of MSAA's (the alternated rounds' means within
1–6 %), and in the browser the long first frame of a background warm-up is a third of what it was,
MSAA or TAA.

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


## WebGL 2 (three-lighting, #360)

`Lighting.temporalAntiAliasing = true` (`TAA_DEFAULT`; `TAA_BEVY`, or any of `{ sharpening,
mipBias, disocclusion, reactive }`) and `Lighting.resetTemporalHistory()` at a camera cut; how to
use it: [consumer integration](consumer-integration.md#temporal-anti-aliasing-web-360). The port
(`packages/three-lighting/src/taa.ts`) does what the engine does, on what WebGL 2 has:

- **Jitter.** The same Halton (2, 3) offsets from the same frame (`taaJitter`, `TAA_JITTER`,
  `jitterProjection`), added to the camera's projection for the main pass and the sky's composite;
  shadow views and tone mapping are not jittered.
- **Motion vectors.** The main pass's opaque part draws into a second, `RG16F` render target
  (WebGL 2's multiple render targets, `EXT_color_buffer_float`): `LitMaterial` (opaque, masked and
  alpha-to-coverage, under the `LIT_TAA` define) and `GrassField`'s blades (`GRASS_TAA`) write
  Bevy's `(clip − previous clip) · (0.5, −0.5)` per fragment. Multiple render targets rather than a
  separate velocity pass: a second pass would draw every opaque object again with a material that
  has to cut out, fade, skin and bend exactly as the lit one does, where the lit shader already
  has the position. Where the frame before's position comes from, without the consumer doing
  anything:
  - **objects:** each object's world matrix as the frame before drew it (`Lighting` keeps it);
  - **`InstancedMesh` and `BatchedMesh` instances:** their matrices before the last change of
    `instanceMatrix` (its version) or the batch's matrix texture, in a texture of their own laid out
    as three's;
  - **skins:** each skeleton's palette the frame before, in a copy of its bone texture;
  - **the wind (#273):** the same displacement at the frame before's `Lighting.time`;
  - **grass blades (#304):** the blade's tilt at the frame before's time, shaped again with the
    frame before's eye.

  The per-draw values go up through each LitMaterial's `onBeforeRender` (`uniformsNeedUpdate`)
  while the opaque part draws. Blended draws, water, particles and other three.js materials write
  no motion vectors: the clear's 0 or, for other opaque materials, whatever WebGL leaves there.
- **The main pass, single-sampled.** TAA replaces the 4× MSAA HDR pass (Bevy's configuration, and
  the engine's measured best): the main pass draws into the single-sampled targets. WebGL 2 cannot
  sample the depth and colour a pass draws into, so the sky's composite, water, soft particles and
  the reactive mask read a copy of the opaque scene's depth and colour (`taaCopyFragment`), taken
  after the opaque draws and again after the sky when water or the reactive mask need its colour.
- **Resolve** (`taaResolveFragment`): `taa.wgsl` line for line in GLSL, writing the resolved frame,
  the history and its depth as three render targets, read and written by turns. three's depth
  buffer is not reversed, so the depths the resolve compares are turned into the engine's
  reverse-Z ones (1 / view distance; the sky's is 0) before the closest-depth search and the
  disocclusion test.
- **Sharpening** (`taaSharpenFragment`): RCAS as the engine runs it, with `sharpening` above 0.
- **Mip bias, dither, coverage.** Material textures sample at `mipBias` (`texture(…, bias)`, the
  engine's `taa_sample`); the dither fades' noise moves by the engine's offset every frame;
  alpha-to-coverage cards, with no samples to cover, cut out against that noise by their coverage
  (`taa_keeps`).
- **Off.** With `temporalAntiAliasing` null (the default) the shaders compile without the defines
  and the frame is the 4× MSAA one as before: the three.js images of ten other oracle scenarios
  (shadows, fog, many lights, textured and procedural materials, skinning, the sky, foliage cards,
  alpha-to-coverage, soft particles) are byte-identical to `main`'s.

`temporalAntiAliasingSupport('webgl2', gl)` reports it unsupported where the context has no
`EXT_color_buffer_float`. `Lighting.motionVectors` is the last frame's motion vectors texture.
At 1920×1080 the targets take about 134 MiB (colour, motion vectors and depth; the opaque copy; two
resolve outputs, histories and history depths), in place of the 4× MSAA pass's 119 MiB.

Checks: `packages/three-lighting/taa.test.js` (the jitter table, the projection's jitter, the
presets; in headless Chromium the motion vectors of a camera, a mesh, an instance and a bone each
moved 0.1 m against Bevy's formula and 0 when still, a still edge converging towards the 4× MSAA
frame, and the frame with it turned off again byte-identical); the oracle's `taa_tufts` on the
three.js side (above); `GRASS_AA=taa node examples/grass_web/run.mjs` renders the grass meadow
under it.

## Upscaling

`TemporalAntiAliasing { upscale: true, .. }` (or `TemporalAntiAliasing::UPSCALE`, which also sharpens a
little) with a render scale below 1 (`Viewport::set_render_scale`) keeps the history at the output's
size, so the jittered smaller frames add up to its detail instead of being stretched:

```rust
viewport.set_msaa(&renderer, Msaa::Off);
viewport.set_temporal_anti_aliasing(&renderer, Some(TemporalAntiAliasing::UPSCALE));
viewport.set_render_scale(&renderer, 0.75);
```

It is temporal upsampling as Unreal Engine 4's (Karis 2014) and AMD FSR 2's accumulation do it, a
resolve of its own (`taa_upscale_fs`) beside Bevy's; off, or at scale 1, frames are unchanged.

- Each output pixel takes the frame's 3 × 3 nearest samples weighted by how near their jittered
  positions fell to its centre, and leans on them only as much as any did.
- The jitter runs over 8 / scale² phases, so each output pixel gets as many samples as before, and
  the mip bias falls by log₂ of the scale.
- The history is reprojected, clipped and rejected as in Bevy's resolve; what stands still is
  clipped less tightly, for its samples of fine detail come over several frames.
- Bloom, sharpening and tone mapping run at the output's size. While the resolve compiles in the
  background the frame is stretched.

`upscaling_restores_the_outputs_detail` measures it on thin bars before a finely checked wall: the
mean difference in 8-bit levels from 8 × 8 samples a pixel, after 96 frames.

| Render scale | Still: stretched | Still: upscaled | Panning: stretched | Panning: upscaled |
| --- | ---: | ---: | ---: | ---: |
| 0.75 | 2.97 | 2.01 | 3.06 | 2.60 |
| 0.67 | 3.54 | 2.59 | 3.33 | 2.76 |
| 0.5 | 4.50 | 3.95 | 4.35 | 3.32 |
| 1 (no upscaling) | 1.33 | | 2.11 | |

Its cost on `examples/vegetation --mode after --time --aa <taa|upscale> --render-scale <s>`, GPU ms of
the frame at 1920 × 1080 on an RTX 3060 Ti (2026-12-23, the fastest of two or three rounds, each run on
its own through `scripts/gpu-timing.sh`; they agree within 0.06 ms; asset-tooling's current kits, not
the pinned ones):

| Render scale | Meadow: stretched | Meadow: upscaled | Woodland: stretched | Woodland: upscaled |
| --- | ---: | ---: | ---: | ---: |
| 1 (no upscaling) | 4.35 | | 5.26 | |
| 0.75 | 3.62 | 3.89 | 4.37 | 4.69 |
| 0.67 | | 3.75 | | 4.53 |
| 0.5 | | 3.50 | | 4.18 |

The resolve takes 0.27 ms instead of 0.12, and bloom and sharpening run at the output's size.

## Not done here

- **Upscaling on WebGL 2**: three-lighting has no render scale.
- **Ambient occlusion's noise** rotated per frame, which TAA would average.
- **Motion vectors of blended draws, water and particles**: the reactive mask stands in for them.
- **Startup, MSAA or TAA (#371):** the workers start a family's variants that share a shader (the water's four faces) at once,
  each compiling it in full, where one after the other would take the driver's cache.
