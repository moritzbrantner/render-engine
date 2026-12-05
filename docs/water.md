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

### Water v2 (#229)

Four effects on top of the above, in the same material and the same `water` part (no new pass,
texture or pipeline), each off when its parameter is zero (the default) and each switched per
viewport by `WaterEffects` (`Viewport::set_water_effects`; three.js `Lighting.waterEffects`),
the quality profiles' water tier: none on low (the shading above, the cheap fallback), all but
caustics on medium, all on high. Every input is deterministic: the consumer's mesh, vertex
colour, parameters and `Scene::time`; the renderer infers no geography.

- **Depth.** The water's vertical depth at a fragment is the view ray's thickness × N·V
  (the bed point's depth under the flat surface), or `fallback_depth` × vertex alpha where
  nothing is behind. Its screen derivatives over the surface position's give the depth's slope,
  and depth / slope how far the fragment is from where the water meets the bed (a shore, a
  stone), along the surface.
- **Local currents** (`vertex_inputs`, `WaterEffects::local_flow`). The vertex colour's `r` is
  the local current as a factor of `flow` (`g` the foam allowed, below). A current that varies
  over the surface would shear a translated pattern without bound, so with local currents the
  ripples move by a flow map: two phases half a cycle apart, each displaced by
  `v · phase · cycle` and crossfaded with a triangle weight that is zero as it jumps back, the
  cycle `0.4 · ripple_scale / |flow|` (0.25–8 s), staggered over the surface by a coarse noise so
  nothing pulses in step, each restart jumping to a fresh part of the lattice. Where the local
  current is zero both phases sample the same point: the water stands still but for the drift.
  Off, the uniform translation above.
- **Waves** (`waves`, `wave_length`, `wave_direction`). Four wavelets around the wave direction
  (else downstream), ±0.5 rad apart, 1, 0.71, 0.53 and 0.37 × `wave_length` long, weights 0.4,
  0.3, 0.2, 0.1 of the slope `waves`, each travelling at its capillary-gravity phase speed
  (ω² = g·k + σ/ρ·k³, σ/ρ = 7.28·10⁻⁵ m³/s²) and carried by the current, their phases broken by a
  coarse noise so crests do not form a regular pattern. Normals only, no displacement. Each
  fades out like a ripple scale (its slope going into roughness) and they die out in the last
  6 cm of depth, so no waves cross a shore or a stone.
- **Foam** (`foam`, `foam_depth`, `foam_width`, vertex `g`). Where the depth is under
  `foam_depth` and the distance under `foam_width` (both up to 1.6× where the local current runs
  at 0.8 m/s), a band whose coverage is `smoothstep(0.3, 0.75, shore · breakup)`: two scales of
  noise carried by the current (0.6 and 0.18 × `ripple_scale`) break it into patches with gaps
  even at the waterline, filtered to its mean where a patch is under a pixel. Foam is a diffuse
  layer (albedo 0.7, roughness 0.85) lit in the same `lit_radiance` call and covers the bed.
- **Caustics** (`caustics`, `caustic_scale`). The bed point behind the fragment (along the view
  ray), the sun refracted into the water at the flat surface (IOR 1.333) back up to where it
  entered, and that point in the flow plane through the surface gradients: there, the lines
  where two noise scales drifting apart cancel make a wandering network. The bed's colour is
  multiplied by `1 + caustics · sun · fade · (lines / mean − 1)`, with the network's mean
  measured over the plane (0.163), so caustics move the light around without adding any. `sun`
  is the sun's elevation over the surface (0 below 1°, full above 17°) times its shadow at the
  bed point; `fade` rises over the first 1–8 cm of water and falls from 4 to 12 ×
  `caustic_scale` deep, where the focus blurs. Filtered to the mean where a line is under a
  pixel.

Not a Bevy term: Bevy has no water material, so there is no oracle scenario. The contract is
checked analytically instead (below).

## Checks

- `tests/water.rs` (any adapter, CI on lavapipe): a flat unlit bed 0.5 m under still,
  non-scattering water, seen at N·V = 0.8 with no light, matches a bed drawn with the
  analytical colour `bed · (1 − F) · exp(−absorption · path)` within 2 of 255 per channel; red,
  absorbed most, darkens most. With a sun: the water adds one draw and no shadow draw, its
  ripples move with `Scene::time`, under both light assignments (per fragment and clustered),
  and the frame lists the `water` part and its texture.
- Water v2, `tests/water.rs`: with `WaterEffects::NONE` a material with every v2 parameter set
  renders exactly as the same material with them at zero, which renders the same under
  `WaterEffects::ALL` (the low tier is the v1 water); foam adds nothing over a bed deeper than
  `foam_depth` and whitens a bed 1 cm down; caustics over a sunlit shallow bed keep the frame's
  mean within 4 % while its spread grows, and change nothing without a sun; slack water
  (vertex `r` = 0) stands still between two times (within one step) while the full current and
  the uniform translation move; waves change the surface, move with time and switch off with
  their bit.
- `packages/three-lighting/water.test.js` (headless Chromium, SwiftShader): the same analytical
  check through `WaterMaterial` (exact match on SwiftShader), the `main water` pass, no water in
  any cascade, and motion with `Lighting.time`; the v2 off/on and slack-water checks;
  `quality.test.js` the profiles' water tiers.
- Existing FLIP gates are untouched: frames without water draw exactly the passes and shaders
  they drew before (the water entry point is appended to the lit module but only its own
  pipelines use it).

## Evidence

`cargo run --release --locked --example water` renders two synthetic scenes through the public
API into `target/water/<shot>.native.png`, and `node examples/water_web/run.mjs` renders the same
exported meshes, texture, materials and shots with three-lighting into `<shot>.web.png`:

- **stream**: a channel 0.15–0.45 m deep over a procedural gravel texture, banks rising beside
  it, four exposed stones and one just under the surface; `FlowSpace::Uv` along a curving
  ribbon, 0.45 m/s; v2: the ribbon's vertex colour carries the local current (1.3 × mid-channel,
  0.3 × at the margins), waves 0.035 at 0.25 m, foam 0.6 (5 cm deep, 0.35 m wide), caustics 0.2
  at 0.3 m.
- **lake**: an irregular shore, a shallow shelf, then 3 m deep; still water with 0.05 m/s wind
  drift; shore boulders; v2: waves 0.006 at 0.5 m (glassy), foam 0.35 (3 cm, 0.25 m), caustics
  0.15 at 0.45 m.

Fixed cameras close to and grazing the water, mid-morning and dusk under Bevy's atmosphere, at
`time` 0 and 2 s, each with every water effect (`<shot>.native.png`) and with none, the low
tier's water (`<shot>.low.png`); `--sequence` adds 48 frames of a camera moving down the stream
and around the lake's shore at 12 frames a second of scene time (`<scene>_moving_NNN.png`).

| | Day | Dusk |
| --- | --- | --- |
| Stream, close and grazing | ![stream close, day](water/stream_close_day.jpg) | ![stream close, dusk](water/stream_close_dusk.jpg) |
| Stream from above | ![stream from above](water/stream_above_day.jpg) | ![the same, low tier](water/stream_above_day_low.jpg) (low tier: no v2 effects) |
| Lake from the shore | ![lake shore, day](water/lake_shore_day.jpg) | ![lake shore, dusk](water/lake_shore_dusk.jpg) |
| Lake from above | ![lake from above](water/lake_above_day.jpg) | |

The same shots on WebGL 2 (three-lighting, ANGLE on Vulkan):
[stream](water/stream_close_day_webgl2.jpg), [lake](water/lake_shore_day_webgl2.jpg).
Between `time` 0 and 2 s, 16.3 % of the close stream view's pixels and 9.6 % of the lake shore
view's change by more than 2 steps (the current, waves, foam and caustics moving); the frames
are otherwise identical.

Native against WebGL 2 (`run.mjs`, RTX 3060 Ti; ANGLE on Vulkan), every shot's mean
max-channel difference and the share of pixels more than 8 of 255 apart, with every effect on.
The pixels apart are the caustics' thin lines and the foam patches' edges, shifted by a fraction
of a pixel: three.js derives depth from the resolved depth buffer (render-engine from the nearest
MSAA sample behind) and its own screen derivatives, and both features are sharp. Before #229 the
same shots were 0.07–0.54 steps and at most 0.08 % apart.

| Shot | Mean difference (steps) | Pixels > 8 steps |
| --- | --- | --- |
| stream_close_day (and t = 2 s) | 0.43 | 1.30 % |
| stream_close_dusk | 0.13 | 0.18 % |
| stream_above_day | 0.94 | 3.15 % |
| lake_shore_day (and t = 2 s) | 0.66 | 2.32 % |
| lake_shore_dusk | 0.27 | 0.38 % |
| lake_above_day | 1.47 | 4.18 % |

Cost (`--time`, 1920×1080, RTX 3060 Ti, Vulkan; median of 200 frames each, the same view with
and without its water instance; CPU = `prepare` + `encode`, averaged over 300 frames). Measured
before #229 (the low tier's water costs the same):

| View | GPU ms with water | without | Water | CPU µs with / without | Memory |
| --- | --- | --- | --- | --- | --- |
| stream_close_day (close, water fills much of the frame) | 1.697 | 1.001 | +0.70 ms | 139 / 121 | +15.8 MiB |
| lake_shore_day | 1.232 | 1.058 | +0.18 ms | 137 / 126 | +15.8 MiB |
| lake_above_day (lake-heavy) | 1.444 | 1.171 | +0.27 ms | 132 / 124 | +15.8 MiB |

The cost is the water's fragments (the full lit shading plus four depth loads and a colour load
each, one more for refraction) and one extra MSAA resolve; the memory is the resolved scene colour (8 bytes per pixel),
held only while water is in view. Synthetic scenes, so no adoption claim: the consumer's own
frames (mmorpg#1342) are the measure against its 60 FPS budget.

The v2 effects, each alone and the tiers (`--time`'s second table, the same machine, one run;
GPU p50 / p95 of 200 frames, against none of them). They add no pass, texture, buffer or CPU
work: only the water's fragments, about 2 % (lake) to 9 % (stream from above) of the frame for
all of them.

| View | None (low) | Local flow | Waves | Foam | Caustics | Medium | All (high) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stream_close_day | 1.189 / 1.305 | +0.021 | +0.015 | +0.014 | +0.033 | +0.056 | +0.089 (1.278 / 1.394) |
| stream_above_day | 1.341 / 1.473 | +0.028 | +0.021 | +0.019 | +0.052 | +0.077 | +0.128 (1.469 / 1.601) |
| lake_shore_day | 1.265 / 1.383 | 0.000 (no vertex inputs) | +0.018 | +0.017 | +0.049 | +0.037 | +0.094 (1.358 / 1.477) |

## Gaps

- No reflections of nearby objects (banks, trees, stones): environment and sky reflections only
  (#228). The v2 effects only change the normal, roughness and bed colour a reflection pass would
  read, so they need nothing from it.
- No underwater view or waterline; blended draws and particles behind or under the water are
  not attenuated by it (they draw after it, over it) (#230). The surface is the consumer's mesh,
  displaced by nothing: the waves are normals only.
- Caustics follow the sun only (not the moon or local lights) and assume a flat surface and the
  bed seen along the view ray; foam comes from depth alone, so it does not trail downstream of a
  stone (a consumer can paint more with the vertex `g`).
- Foam's reach from the shore uses screen derivatives of the depth: across a 2×2 pixel quad that
  straddles a stone's silhouette it reads as close to the shore (a thin rim of foam there).
- The flow map halves the ripples' contrast at worst where the two phases are equally weighted
  and differ (only where the local current is not zero), and a pattern restarts every cycle
  (staggered, so never in step).
- three.js reads the resolved (one sample per pixel) depth, render-engine every MSAA sample: at
  silhouettes of objects standing in the water the two can differ by a pixel.
- Ripple time is f32 seconds: smooth for many hours of `time`; a consumer that wraps its clock
  sees one jump.
- WebGL 2 contexts that render multisampled targets straight to textures
  (`WEBGL_multisampled_render_to_texture`, some mobile GPUs) would read the colour they draw into;
  three.js does not use that path on desktop browsers, and soft particles have the same
  dependency on the resolved depth.
