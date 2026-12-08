# Fog

render-engine's fog is Bevy's `DistanceFog` (D5, ported term by term in `lit.wgsl`'s
`apply_fog_over`) plus, since the owner lifted D5's out-of-scope ruling on 2026-12-07
([ADR 0003](adr/0003-height-and-volumetric-fog.md), #279), height fog with local mist. Testbed:
mmorpg's Wolfrun forest ruins (mmorpg#1693), where mist on the forest floor is part of the look.

## Height fog (#279)

`Viewport::set_height_fog(Some(HeightFog { color, density, base_height, falloff,
directional_light_color, directional_light_exponent, volumes }))`:

- **The layer:** extinction `density` (1/m) at and below `base_height`, falling off as
  `density × e^(-falloff · h)` at `h` metres above it (0 keeps it uniform).
- **Mist volumes** (at most `MAX_MIST_VOLUMES` = 8), each with its own `density` in the fog's
  colour: `MistShape::Box { min, max, falloff, edge }`, an axis-aligned box whose density falls
  off with height above its floor and ramps up over `edge` metres inside each face (valley mist),
  and `MistShape::Sphere { center, radius }`, thickest at its centre and thinning to nothing at
  its surface (`1 − r² / radius²`; a patch of forest-floor mist).
- **Colour and sun glow** follow `DistanceFog`'s conventions: `color` is blended into the exposed
  colour as it is, and `directional_light_color` (rgb × a) times the exposed sun light joins it
  where the view looks towards the sun, shaped by `max(dot(view, to_sun), 0)^exponent` and the
  sun's shadow at the fragment (one hardware tap, unless the distance fog glows too and takes
  Bevy's filtered lookup), so mist glows towards the sun.

Each lit fragment, water surface and fogged particle integrates the layer and the volumes along
its view ray analytically (the exponential integral, split where the ray crosses the base; a
quadratic for spheres; slab tests for boxes, two nested ones with a soft edge) and blends
`color` in by `1 − e^-depth`. The height fog applies before the distance fog, and the sky's
aerial perspective applies over both. As with the distance fog, the clear colour and the sky are
not fogged. With a water volume only the ray's way through air takes fog. `None` (the default),
and fog of zero density without volumes, draw frames byte-identical to a build without it.

three-lighting: `lighting.heightFog = { color, density, baseHeight, falloff,
directionalLightColor, directionalLightExponent, volumes: [{ shape: 'box', min, max, density,
falloff, edge } | { shape: 'sphere', center, radius, density }] }`.

**Evidence.** No Bevy counterpart: `height_fog::optical_depth` is the CPU reference, checked
against a fine march of the density field (the layer above, below and across its base, both
volume shapes, the soft box ramp). `tests/height_fog.rs` renders fogged unlit surfaces on the GPU
(a level view through the layer, a steep one across its base and through a sphere and a soft box)
and compares them with the same surfaces drawn unfogged in the colour the reference gives them,
within one 8-bit step; zero density draws exactly as without, and the glow brightens towards the
sun. three-lighting's `height-fog.test.js` checks `heightFogOpticalDepth` on the same rays as the
Rust reference and the same comparison in headless Chromium (exact there). The oracle's scenarios
are unchanged.

**Cost**, `cargo run --release --example foliage -- --height-fog` (30 000 grass tufts and 60
trees at 1920×1080 under the layer, a soft valley box and two spheres of mist, RTX 3060 Ti,
median GPU ms over 300 frames):

| Profile | Without | With height fog and mist | Lit pass without → with |
| --- | ---: | ---: | --- |
| low | 0.658 | 0.979 (+0.32) | 0.558 → 0.876 |
| medium | 0.947 | 1.254 (+0.31) | 0.664 → 0.971 |
| high | 1.110 | 1.419 (+0.31) | 0.675 → 0.985 |

The cost is per shaded fragment and the meadow's 30 000 tufts draw several layers of grass per
pixel, so this is close to a worst case. Of the 0.31 ms the layer takes about 0.09, the three mist
volumes about 0.15 (the soft box most: two slab tests) and the glow's single shadow tap the rest;
the glow skips the tap where its lobe is under 0.2 % of its peak.

![The foliage meadow on high without and with height fog and mist](fog/height-fog-high.jpg)

## Light shafts (#279)

`Viewport::set_light_shafts(LightShafts::Half | LightShafts::Full)` ray-marches the height fog's
sun glow through the sun's shadow cascades over the first `HeightFog::shaft_distance` metres
(60 by default) of each view ray, so leaves, trunks and walls cut the light into shafts. They
draw while the viewport has a height fog with a sun glow and the scene a sun; the quality
profiles set them (`QualitySettings::light_shafts`, `ResolvedQuality::apply_light_shafts`): off on
low, where the glow stays analytic, half resolution on medium, full resolution on high.

Two fullscreen passes after the main pass (and the soft particles), before bloom
(`light_shafts.wgsl`, `renderer/shafts.rs`):

- **`light shafts`** marches each ray (each 2×2 block's nearest surface at half resolution) in
  steps of `shaft_distance / 32` (`/ 24` at half resolution), so a ray ending on a near surface
  takes fewer, but at least 8, from a per-pixel offset (interleaved gradient noise, fixed in
  screen space so a still view stays still), sampling the fog's density (`height_fog::density`)
  and one hardware 2×2 tap of the cascade that holds the step. Its in-scattered light is the
  analytic glow's, `glow × lobe × Σ e^-depth (1 − e^-step depth) × visibility`, with the sun's
  visibility at each step in place of the fragment's shadow: unshadowed, the sum telescopes to the
  same `1 − e^-depth`. Rays whose lobe is under 0.2 % of its peak are not marched, and a ray stops
  once its optical depth passes 6. It writes the light and the distance it reached into an
  Rgba16Float target.
- **`light shafts composite`** adds it to the resolved HDR frame through a tent (4×4 at half
  resolution, 3×3 at full) weighted by how close each texel's distance is to the pixel's: the
  depth-aware upsample at half resolution and the blur that hides the step noise at both. No
  history is kept: without TAA the fixed offsets and the blur keep the shafts stable, and a moving
  camera sees no trail.

The lit pass leaves the glow over that stretch to the march (`apply_height_fog`'s `marched`), so
the shafts replace it rather than add to it, and the rest of the ray keeps the analytic glow;
water reflections keep the whole analytic glow. Pixels where nothing was drawn take the march
too: shafts show against the sky through the canopy, although the height fog does not fog the
sky. The main pass then stores its depth for the march. three-lighting draws none and reports
`{ kind: 'noLightShafts' }` when a profile asks for them (WebGL 2 has the analytic glow only).

**Evidence.** Bevy's `VolumetricFog` marches its own fog volumes (boxes with an ambient term and
a constant light attenuation per volume), not this fog, so it is not an oracle for these shafts.
`tests/light_shafts.rs` checks that unshadowed shafts, at full and half resolution, add up to the
analytic glow they replace (a wall 80 m away, half of each ray marched: within 2 of 255 per
channel); that a roof out of view, whose shadow covers the air below it, darkens the shafts there,
which the analytic glow cannot do; and that a still view draws the same frame twice.

**Cost**, `cargo run --release --example foliage -- --shafts [--grove]` (the meadow above in the
same fog, and with `--grove` 160 more trees between the camera and a low sun the camera looks
towards; 1920×1080, RTX 3060 Ti, median GPU ms over 300 frames, the whole frame in fog without →
with shafts, and the two shaft passes alone; low keeps the analytic glow):

| Profile | Meadow | Shafts | Grove | Shafts |
| --- | --- | ---: | --- | ---: |
| low | 1.01 → 1.01 | off | 1.28 → 1.28 | off |
| medium (half) | 1.29 → 1.78 | 0.45 | 1.65 → 2.13 | 0.45 |
| high (full) | 1.45 → 2.77 | 1.27 | 1.89 → 3.17 | 1.24 |

The lit pass also grows by about 0.03–0.05 ms, the second optical-depth segment the analytic glow
then needs. On high that is within the owner's ~1.5 ms for shafts of a 16.7 ms frame.

![The grove on high in height fog without and with light shafts](fog/shafts-high.jpg)
