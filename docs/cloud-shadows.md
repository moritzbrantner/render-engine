# Cloud shadows (#374)

Broad, slowly drifting shade from a cloud layer, for large outdoor views (Greyhaven's woodland
frontier and open meadows under varied sunlight): one cheap, tileable, low-frequency coverage
field dims the sun's direct light where a cloud stands between it and the surface. No volumetric
clouds, no extra shadow map, pass or draw.

**A shadow-only prototype, not a physically complete sky.** The sky draws no clouds: Bevy's
atmosphere stays clear, so the shade comes from clouds the viewer cannot see. The coverage takes
nothing from the sky's or the environment's light, and the height fog's sun glow, its light
shafts and the distance fog's sun inscattering stay as without clouds. A drawn cloud layer that
agrees with the coverage (the same field, rendered into the sky pass) is a follow-up, not part
of this.

## API

```rust
viewport.set_cloud_shadows(Some(CloudShadows {
    height: 1200.0,              // the layer (m, world y)
    scale: 600.0,                // about how far apart clouds are (m)
    coverage: 0.5,               // 0 clear .. 1 overcast
    softness: 0.2,               // edge width in the field's units
    shade: 0.7,                  // share of the sun the thickest cloud takes
    velocity: Vec2::new(7.0, 4.0), // drift (m/s, world x and z)
}));
```

`CloudShadows::default()` is the values above, fair-weather cumulus. The clock is
`Scene::time`; the consumer owns the weather and may set `velocity` from its wind. `None` (the
default), `coverage` 0 and `shade` 0 draw frames byte-identical to a build without them. The
quality profiles keep them off on low (`QualitySettings::cloud_shadows`,
`ResolvedQuality::apply_cloud_shadows(viewport, clouds)`).

three-lighting: `lighting.cloudShadows = { height, scale, coverage, softness, shade, velocity }`
(missing fields take `DEFAULT_CLOUD_SHADOWS`'), on `lighting.time`;
`applyCloudShadowQuality(lighting, resolved, clouds)` for the profiles.

## The field

`cloud_shadows::visibility(clouds, world, to_sun, time)` is the reference both ports compute
(`lit.wgsl`'s `cloud_shadow`, three-lighting's `cloudShadowVisibility` and its GLSL
`cloudShadow`):

- **Where:** the point where the line from the surface towards the sun crosses the layer. The
  sun is taken no lower than `MIN_SUN_HEIGHT` (sine 0.2, about 11.5°), so at sunrise and sunset
  the projection stays bounded and continuous instead of stretching to the horizon. Surfaces in
  the last `FADE_BELOW` (100 m) below the layer lose their shade gradually; at and above it they
  have none.
- **What:** three octaves of value noise (cubic fade, weights 0.55, 0.3, 0.15) over lattices of
  `scale`, `scale / 2` and `scale / 4` metres, each cell hashed with `lowbias32` (integers only,
  the same on every backend), the lattices repeating every `PERIOD` (32) coarsest cells, so the
  field tiles every `32 × scale` metres (19.2 km by default) and is the same at any distance from
  the origin. The sum is stretched around 0.5 and thresholded by `coverage` with a smoothstep
  `softness` wide: `coverage` tracks the share of shaded ground (the cover is over 0.5 on 3, 21,
  54, 85 and 98 % of it at coverage 0.1, 0.3, 0.5, 0.7 and 0.9).
- **Motion:** each octave drifts downwind at `velocity` (the finer ones 1.25× and 1.6× as fast,
  turned 0.35 and −0.5 rad across), so clouds change shape as they travel. The drift is computed
  per frame on the CPU in f64 and wrapped into the period, so it keeps its precision hours into a
  session.
- **How much:** `1 − shade × cover`: clear sky 1, the thickest cloud `1 − shade`.

## Where it applies

The sun's direct light only, once per surface: the lit pass (`lit_radiance`'s sun term and the
diffuse transmission's sun lobe of translucent foliage, #274, which share one lookup), the grass
blades (looked up once per vertex, for the lit blade and its sheen, #341; `MaterialSample::clouds`
hands it to `lit_radiance` as `sun_shadow` hands the blade's shadow), the grass scatter's kit
meshes and lit particles (through `lit_radiance`), water surfaces (`lit_radiance`), water
caustics on the bed (#229), the underwater in-scattering (#230) and the water reflections'
mirrored views (#228, which shade real world positions). Sky, ambient and environment light, the
moon and point and spot lights are untouched.

## Evidence

No Bevy counterpart (Bevy has no cloud shadows); evidence, not a gate.

- **CPU reference** (`src/cloud_shadows.rs` tests): deterministic and bounded; off without
  coverage or shade; an overcast shades everywhere alike; coverage tracks the share of shaded
  ground; continuous along a line longer than the period (every quarter metre within the field's
  steepest slope, terrain tiles and the period's seam included) and periodic; drifting with the
  velocity and continuous from frame to frame, also a million seconds in; projected towards the
  sun, ground and grass a few centimetres apart sharing their shade, a low sun bounded, nothing
  above the layer.
- **GPU** (`tests/cloud_shadows.rs`): 14 ground points across clouds and clear sky each draw as
  the clear frame under a sun dimmed by the reference's visibility there (within one 8-bit step);
  under an overcast a lit ground, a translucent leaf card, a shiny ball, a grass tile and a water
  plane, with ambient light, the moon and a point light, draw as under a sun `1 − shade` as
  bright (within one step: the clouds apply once, to the sun alone); without a sun, and with no
  coverage or shade, frames are byte-identical.
- **three-lighting** (`packages/three-lighting/cloud-shadows.test.js`): the reference values
  and the same two GPU checks in headless Chromium (SwiftShader), the overcast one with a
  `GrassField`.
- **Images**, `cargo run --release --example cloud_shadows` (1920×1080, Bevy's atmosphere,
  `CloudShadows::default()`; each pose's clock where the reference puts a cloud's edge over the
  point the camera looks at). Without and with:

  ![noon](cloud-shadows/noon.jpg)
  ![meadow](cloud-shadows/meadow.jpg)
  ![forest edge](cloud-shadows/forest_edge.jpg)
  ![evening, low sun](cloud-shadows/evening.jpg)

  The meadow from a fixed camera, a frame every 5 s as an edge drifts over it:

  ![sequence](cloud-shadows/sequence.jpg)

- **WebGL 2 against native:** `cargo run --release --example grass_field -- --clouds`, then
  `node examples/grass_web/run.mjs`, renders the grass field's meadow under smaller, lower
  clouds (110 m apart, 400 m up) on both and compares them
  (`<pose>.<view>.clouds.{native,web}.png`): WebGL 2 is within 0.00–1.48 mean 8-bit steps of
  native, 0.0–5.2 % of pixels more than 8 steps apart, as without clouds (0.00–1.41, 0.0–4.6 %,
  [vegetation](vegetation.md)). The elevated pose, clear native, clouds native and clouds on
  WebGL 2 (Chromium, ANGLE on Vulkan):

  ![elevated, native and WebGL 2](cloud-shadows/webgl2-elevated.jpg)

## Cost

`examples/cloud_shadows` at 1920×1080 on the RTX 3060 Ti (MSAA ×4, Bevy's atmosphere, four sun
cascades, the meadow's grass at `GrassView::HIGH`, 3 124 trees), median GPU ms of 30 frames.
`--time` alternates with and without in seven rounds in one process; `scripts/gpu-timing.sh ab
--rounds 3` alternates `--time-only off` (a) and `--time-only on` (b) processes, fastest of each
side quoted, spread across rounds at most 0.012 ms; both runs clean (no other compute apps):

| Pose | Without | With | Clouds (`--time`) | `ab`: a → b |
| --- | ---: | ---: | ---: | --- |
| noon (from 160 m up) | 1.552 | 1.663 | +0.112 | 1.561 → 1.677 (+0.116) |
| meadow (in the grass) | 3.657 | 3.815 | +0.156 | 3.669 → 3.834 (+0.165) |
| forest edge | 3.465 | 3.608 | +0.140 | 3.479 → 3.623 (+0.144) |
| evening (low sun) | 3.509 | 3.646 | +0.137 | 3.513 → 3.649 (+0.136) |

Within the proposed 0.2 ms at 1080p in every pose, at most 0.165 ms (4.5 % of the frame) in the
meadow, where every grass vertex and every lit fragment behind and between the blades looks the
field up. No pass, draw, texture or binding is added; the lookup is about 150 ALU (12 integer
hashes and three bilinear blends). Still off by default; consumers adopt it on their own
evidence.


## Limits and next steps

- No drawn clouds (above). A sky cloud layer must read the same field so the clouds seen and
  the shade agree.
- The sun's shadow maps do not know the clouds; the shade multiplies the shadowed sun.
- The height fog's sun glow and light shafts keep the clear sun: mist under a cloud still glows.
- One layer, one field, no precipitation or weather transitions beyond what the consumer does
  with `coverage`, `shade` and `velocity` over time.

## Cloud visibility work

Below the layer, partial coverage uses three noise octaves and twelve lattice hashes per
receiver. An overcast needs only the height fade. At and above the layer there is full
sun. The `cloud-shadow-wgsl` and `cloud-shadow-glsl` work contracts count the hashes in
the shaders for 1, 8 and 64 receivers and compare visibility with the CPU references.

Run `cargo test --release --locked --test cloud_shadows time_cloud_visibility -- --ignored --nocapture`
under the GPU timing lease for the Rust reference costs and the lit pass on a 960 × 540
plane. After `bun run build`, `bun scripts/bench-cloud-shadows.ts` measures three-lighting's
frame setup, cover and visibility on the same partial, overcast and above-layer cases.
