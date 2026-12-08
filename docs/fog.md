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
