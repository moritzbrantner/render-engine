# Water surfaces (#200)

A renderer-owned water material for clear woodland streams and calm freshwater lakes, on the
native wgpu renderer, wasm/WebGPU (the same crate and shader) and the three.js port
(`packages/three-lighting`, WebGL 2). The consumer owns the geography: the bed, banks, stones and
the water surface mesh, and any game presets (mmorpg#1301, #1342, #1343). How to drive it:
[consumer integration](consumer-integration.md#water-surfaces).

## Shading contract

Per fragment of the water surface (`src/shaders/water.wgsl`, ported term for term as
`waterFragment` in `packages/three-lighting/shaders.js`):

- **Ripples.** Two scales of 2D gradient noise (quintic fade, analytic gradient; an integer
  hash with the same bits in WGSL and GLSL ES 3.0) in the flow plane: world x/z
  (`FlowSpace::World`) or the mesh's `TEXCOORD_0` authored in metres (`FlowSpace::Uv`, u
  downstream). The larger scale is `ripple_scale` long, the smaller 0.31 of it on a lattice
  turned by ~37°. Each is translated by the current (`flow`, the small one 1.15× faster) plus its
  own drift (`ripple_drift`) in a different direction, so the pattern advects smoothly forever:
  no flow-map phases, no periodic reset, and still water still shimmers. The height gradient is
  turned into a world-space surface gradient from screen derivatives (Mikkelsen's surface
  gradient), so ripples follow a stream's UVs around bends without tangents. A scale fades out
  where a pixel spans more than about a third of its wavelength, and the slope it loses raises
  the roughness instead (no sparkle at distance). Time is `Scene::time` (`Lighting.time`).
- **Surface.** The lit pass's own BRDF and lights (`lit_radiance`: sun and moon with shadows and
  the sky's transmittance, point and spot lights, environment map or the sky's environment,
  ambient) with water's dielectric F0 = ((1.333 − 1)/(1.333 + 1))² ≈ 0.02 on the rippled normal.
  Not metallic glass.
- **Transmission.** The opaque scene behind the surface is read from the depth target (native:
  the 4× MSAA depth, every sample; the nearest sample behind the surface is used and samples in
  front of it, such as an exposed stone's edge, are ignored; three.js: the resolved depth) and its
  colour, resolved after the opaque draws and the sky. The view ray crosses
  `thickness = distance · (z_bed / z_surface − 1)` of water; the light reaching the bed crosses its
  vertical depth again, so `path = thickness · (1 + N·V)` and Beer–Lambert gives
  `T = exp(−absorption · path)` per channel. The bed contributes `(1 − F) · T · bed` with Schlick's
  `F` at the rippled `N·V`. Where nothing is drawn behind (the sky) the water is
  `fallback_depth · vertex alpha` deep over a black bed.
- **Scattering.** The water body adds `scattering · (1 − T)` as a diffuse albedo lit by the same
  lights, so deep water tends to a dark, reflective tint and shallows stay clear.
- **Refraction.** Modest and screen-space: the bed lookup moves by the ripple normal's tilt in
  view space × `refraction` × min(thickness, 1 m) × frame height. A moved lookup that lands on
  something in front of the surface (or on the sky) keeps the straight one, so nearby objects do
  not bleed into the water. Both ports point-sample the resolved colour.
- **Fog.** The bed's colour is already fogged to its own distance; fog is added over the share
  of the pixel the water covers: `fog(surface) + through · (bed − fog(0))`.
- **Passes.** Water is its own phase (`Phase::Water`): sorted back to front like blended draws,
  never in a shadow view (water casts no shadow, whatever the instance's `ShadowCasting`), never
  retained in the grid or GPU-culled. The main pass gains a `water` part after the opaque part
  and the sky, with the depth attached read-only (as soft particles do); the part before it
  resolves its MSAA colour into a scene-colour texture as well as keeping it. The water writes
  its whole colour (no blending) and no depth. Blended draws and particles follow, so they draw
  over the water unattenuated. three.js: `main opaque` → sky → `main water` → `main blended`.

Not a Bevy term: Bevy has no water material, so there is no oracle scenario. The contract is
checked analytically instead (below).

## Checks

- `tests/water.rs` (any adapter, CI on lavapipe): a flat unlit bed 0.5 m under still,
  non-scattering water, seen at N·V = 0.8 with no light, matches a bed drawn with the
  analytical colour `bed · (1 − F) · exp(−absorption · path)` within 2 of 255 per channel; red,
  absorbed most, darkens most. With a sun: the water adds one draw and no shadow draw, its
  ripples move with `Scene::time`, under both light assignments (per fragment and clustered),
  and the frame lists the `water` part and its texture.
- `packages/three-lighting/water.test.js` (headless Chromium, SwiftShader): the same analytical
  check through `WaterMaterial` (exact match on SwiftShader), the `main water` pass, no water in
  any cascade, and motion with `Lighting.time`.
- Existing FLIP gates are untouched: frames without water draw exactly the passes and shaders
  they drew before (the water entry point is appended to the lit module but only its own
  pipelines use it).

## Evidence

`cargo run --release --locked --example water` renders two synthetic scenes through the public
API into `target/water/<shot>.native.png`, and `node examples/water_web/run.mjs` renders the same
exported meshes, texture, materials and shots with three-lighting into `<shot>.web.png`:

- **stream**: a channel 0.15–0.45 m deep over a procedural gravel texture, banks rising beside
  it, four exposed stones and one just under the surface; `FlowSpace::Uv` along a curving
  ribbon, 0.45 m/s.
- **lake**: an irregular shore, a shallow shelf, then 3 m deep; still water with 0.05 m/s wind
  drift; shore boulders.

Fixed cameras close to and grazing the water, mid-morning and dusk under Bevy's atmosphere, at
`time` 0 and 2 s.

| | Day | Dusk |
| --- | --- | --- |
| Stream, close and grazing | ![stream close, day](water/stream_close_day.jpg) | ![stream close, dusk](water/stream_close_dusk.jpg) |
| Stream from above | ![stream from above](water/stream_above_day.jpg) | |
| Lake from the shore | ![lake shore, day](water/lake_shore_day.jpg) | ![lake shore, dusk](water/lake_shore_dusk.jpg) |
| Lake from above | ![lake from above](water/lake_above_day.jpg) | |

The same shots on WebGL 2 (three-lighting, ANGLE on Vulkan):
[stream](water/stream_close_day_webgl2.jpg), [lake](water/lake_shore_day_webgl2.jpg).
Between `time` 0 and 2 s, 10.6 % of the close stream view's pixels change by more than 2 steps
(the current moving the ripples); the frames are otherwise identical.

Native against WebGL 2 (`run.mjs`, RTX 3060 Ti; ANGLE on Vulkan), every shot's mean
max-channel difference and the share of pixels more than 8 of 255 apart:

| Shot | Mean difference (steps) | Pixels > 8 steps |
| --- | --- | --- |
| stream_close_day (and t = 2 s) | 0.12 | 0.02 % |
| stream_close_dusk | 0.07 | 0.01 % |
| stream_above_day | 0.26 | 0.08 % |
| lake_shore_day (and t = 2 s) | 0.21 | 0.08 % |
| lake_shore_dusk | 0.14 | 0.06 % |
| lake_above_day | 0.54 | 0.01 % |

Cost (`--time`, 1920×1080, RTX 3060 Ti, Vulkan; median of 200 frames each, the same view with
and without its water instance; CPU = `prepare` + `encode`, averaged over 300 frames):

| View | GPU ms with water | without | Water | CPU µs with / without | Memory |
| --- | --- | --- | --- | --- | --- |
| stream_close_day (close, water fills much of the frame) | 1.697 | 1.001 | +0.70 ms | 139 / 121 | +15.8 MiB |
| lake_shore_day | 1.232 | 1.058 | +0.18 ms | 137 / 126 | +15.8 MiB |
| lake_above_day (lake-heavy) | 1.444 | 1.171 | +0.27 ms | 132 / 124 | +15.8 MiB |

The cost is the water's fragments (the full lit shading plus four depth loads and a colour load
each, one more for refraction) and one extra MSAA resolve; the memory is the resolved scene colour (8 bytes per pixel),
held only while water is in view. Synthetic scenes, so no adoption claim: the consumer's own
frames (mmorpg#1342) are the measure against its 60 FPS budget.

## Gaps

- No reflections of nearby objects (banks, trees, stones): environment and sky reflections only.
  Planar reflections or SSR would need a new pass; a separate, evidence-driven follow-up.
- No foam, caustics, waves or underwater view; the surface is the consumer's mesh, displaced by
  nothing.
- Blended draws and particles behind or under the water are not attenuated by it (they draw
  after it, over it).
- three.js reads the resolved (one sample per pixel) depth, render-engine every MSAA sample: at
  silhouettes of objects standing in the water the two can differ by a pixel.
- Ripple time is f32 seconds: smooth for many hours of `time`; a consumer that wraps its clock
  sees one jump.
- WebGL 2 contexts that render multisampled targets straight to textures
  (`WEBGL_multisampled_render_to_texture`, some mobile GPUs) would read the colour they draw into;
  three.js does not use that path on desktop browsers, and soft particles have the same
  dependency on the resolved depth.
