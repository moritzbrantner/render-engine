# Water surfaces (#200)

A renderer-owned water material for clear woodland streams and calm freshwater lakes, on the
native wgpu renderer, wasm/WebGPU (the same crate and shader) and the three.js port
(`packages/three-lighting`, WebGL 2). The consumer owns the geography: the bed, banks, stones and
the water surface mesh, and any game presets (mmorpg#1301, #1342, #1343). How to drive it:
[consumer integration](consumer-integration.md#water-surfaces).

## Shading contract

Per fragment of the water surface (`src/shaders/water.wgsl`, ported term for term as
`waterFragment` in `packages/three-lighting/src/shaders.ts`):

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
  its whole colour (no blending) and no depth. Blended draws and particles follow, over the
  water, attenuated by it only with a water volume (#230, below). three.js: `main opaque` → sky →
  `main water` → `main blended`.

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

### Local reflections (#228)

The water reflects the banks, trees, props and characters around it, not only the sky or
environment map, switched on per viewport: `Viewport::set_water_reflections(Some(WaterReflections))`
(off by default; the frame is then drawn exactly as before, and the low tier keeps it off: the
environment-only reflection is the cheap fallback). `src/renderer/reflection.rs`.

- **Clipped planar reflections.** Each frame (or every `update_interval` frames) the engine
  takes the water instances the camera sees and is above, listed for the frame or retained in
  the `World` (#271), the horizontal plane through the middle of each one's bounds, nearest
  first; planes within `plane_tolerance` (0.25 m) share one (a lake and the stream feeding it at
  its level), and at most `max_planes` (2, at most 4) are drawn. For each, a `water reflection`
  pass before the main pass draws the opaque and
  alpha-masked scene through the camera's own projection times the mirror in the plane, culled
  against that mirrored frustum and the half space above the plane (so trees behind the camera or
  above the frame are drawn), at `scale` (½) of the render size, single-sampled, into one layer
  of an Rgba16Float array. What is under the plane is culled and its fragments discarded, so
  nothing under the water shows in it. No sky (alpha 0), water, blended draws or particles are
  drawn into it: no recursion, and the sky's reflection stays the environment's. The mirrored
  view shades with the lit pass's shader, lights (per-fragment loop), shadow maps (cascades chosen
  by the real camera's depth) and environment; fog covers the whole mirrored path. With a sky,
  a `water reflection haze` pass after each plane's blends the sky's aerial perspective over
  its layer (#272), as the sky pass does over the opaque scene the camera sees: the sky pass's
  shader on the layer's depth, without the sky where nothing was drawn, within the plane's
  scissor rectangle. Because the layer keeps the camera's projection, a texel's view ray and
  depth reach the mirrored scene's image under the plane, as far from the eye as the reflected
  light travels, so the camera's aerial-view LUT gives the haze over that whole way (its
  direction is the ray's continuation under the plane, not its mirror, which only the sun's
  phase notices). About 0.01 ms per plane.
- **Passes that add little (#271).** Each surface's rectangle on its plane is clipped to the
  camera's frustum: what it covers of the frame and water's Fresnel reflectance where it is seen
  nearest grazing. A plane is skipped when that reflectance stays under `min_reflectance` (2.5 %:
  looking steeply down, where water reflects 2 %), when its surfaces cover less than
  `min_coverage` of the frame (0.1 %: a far pond), and while the eye is inside the viewport's
  water volume over them. A drawn plane's pass is cut to the part of the frame its surfaces
  cover, with the reach of the water's ripple bend and blur around it: a scissor rectangle and
  the mirrored frustum cut to it, so its cost follows its size (byte-identical on the water;
  with `update_interval` > 1 the whole frame, since the water then reads an older layer). Both
  thresholds at 0 draw every plane.
- **Hidden water and slivers of it (#301, #357).** Coverage clips a surface to the frustum,
  not to what hides it: a lake behind a ruin still drew its pass (mmorpg's Wolfrun glade spent
  2.7 ms on one, mmorpg#1719). With `skip_hidden` (on by default) the main pass's water part
  wraps each water draw whose surfaces lie on a counted plane in an occlusion query
  (`renderer/water_occlusion.rs`, up to 64 draws and 64 planes a frame; water in a draw past
  them keeps its plane), so each counts the samples of that water which pass the opaque
  scene's depth test, and the plane's samples over the frame's (render pixels times MSAA
  samples) are the share of the frame its water covers. The counts are read back without
  waiting: mapped two `prepare`s after their frame (by then the consumer has submitted it) and
  tagged with its number, so a frame encoded but never submitted reads as no count. A plane
  whose newest count (at most 8 frames old) is zero, or under `min_coverage` (0.1 %, about
  2 000 pixels at 1920 × 1080: a strip of a stream between roofs), draws no pass, and the next
  plane may take its place within `max_planes`; a plane without a count draws. The counted
  share is scaled by how much the plane's bounds grew since its frame, so a sliver draws again
  at once as the camera turns towards its water. A plane whose water covered `min_coverage`
  keeps its pass for 30 frames while its share falls (not when its water is hidden), so the
  reflection does not pop off as a lake slides out of view or a figure walks past, nor flicker
  about the threshold. When hidden water comes back into view its plane draws again once its
  count arrives, 2–3 frames later; until then that water shows the environment's reflection.
  The trade-off: a strip under the threshold shows the environment's reflection instead of the
  mirrored scene (`min_coverage: 0` keeps every plane whose water is seen). Only Vulkan counts
  samples: wgpu asks Metal, D3D12 and GL for a boolean, so there only hidden water is skipped
  (a count of exactly 1, which a non-precise Vulkan driver may return for any number, counts
  as seen too). Until #357 the main pass counted a box over each plane's water bounds instead:
  a curved stream's box covers far more than its water (and reaches 5 cm above it), and a
  few of its samples passing where no water did kept the pass (2 samples of 8.3 million at
  mmorpg's starter view: 2 ms for no water on screen).
  `skip_hidden: false` draws every plane. Not in browsers (#317): wgpu's WebGPU backend (30, and
  its trunk in December 2026) never passes a render pass's `occlusion_query_set` to the browser,
  so the queries failed validation and voided every frame's commands (black frames). On
  `Backend::BrowserWebGpu` the renderer counts nothing and every plane draws, as with
  `skip_hidden: false`; the browser gate's `water` step (`oracle/webgpu-smoke`, `water_run.rs`)
  renders the lake with it on and off and wants no validation error, a lit frame and identical
  images.
- **Coarser levels (#294).** The mirrored views draw each instance `lod_bias` levels of detail
  coarser than the camera (1 by default). The engine picks no level: the consumer draws the
  level it chooses for the camera and declares each level's next coarser one, part by part,
  with `World::set_coarser_level(mesh, Some(CoarserLevel::Mesh(coarser)))`, or
  `CoarserLevel::Dropped` for a part the coarser level lacks (a tree's leaf cards, which its
  shell replaces). A mirrored view follows those links from the camera's mesh, stopping at a
  mesh without one, and draws the result with the instance's transform, material and skin
  (so the levels share their vertex streams and materials, as asset-tooling's levels do; a link
  to other streams is not followed). Without links, or at 0, nothing changes; the camera's
  view never does. Per viewport, so a quality tier can keep the camera's levels. Why a level
  offset over links, not a reflection mesh per instance: the consumer's level choice stays its
  own (hysteresis, cross-fades), the links are declared once per mesh rather than per instance
  and frame, and the instance rows stay as they are. Native and WebGPU, with the reflections;
  three-lighting has neither on WebGL 2 (`waterReflectionSupport`).
- **On the water.** Because the camera's projection is kept, a water fragment finds what it
  reflects at its own screen position in the layer of the plane nearest it (within the
  tolerance), moved by its ripples' tilt and blurred over five taps with its roughness. Where the
  layer has something (its alpha), the environment's specular reflection that the lit BRDF
  added is taken out again and the mirrored scene put in, both weighted by water's F0 and the
  split-sum terms at the surface's roughness and N·V, less the foam's share. The rest of the
  surface (Fresnel, sun glints, ripples, refraction, foam, caustics) is unchanged.
- **Why not screen-space reflections.** SSR could reuse the water part's scene depth and colour
  without a pass, but a stream or lake seen from above reflects what is above the frame or
  behind the camera (the trees along a stream looked down on, the far bank from a shore), which
  is not on screen, so SSR would fall back to the environment over most of the water in exactly
  the views that matter; it also needs a depth march per fragment with its own holes at
  silhouettes. The planar pass reflects everything above the plane that the mirrored camera
  sees, at a bounded, measured cost (below); SSR was not built.
- **Fallbacks.** Not with `Culling::GpuIndirect` or a GPU-selected cut (opt-in experiments whose
  compute passes know only the camera's and the shadow views): the water keeps the
  environment. three-lighting reports it unsupported on WebGL 2 (`waterReflectionSupport`).
  Surfaces the camera is under, skipped planes, and fragments farther than the tolerance from
  every drawn plane (a steep stream away from its plane's height), keep the environment.
- **Memory.** `ViewportMemory::water_reflection_texture_bytes`: `max_planes` layers of 8 bytes
  and one depth target of 4 per pixel at the scaled size (1080p at ½ with two planes: 9.9 MiB),
  held while reflections are on; they follow the render scale.

Not a Bevy term either (Bevy 0.20 has no planar or water reflections): `tests/reflections.rs`
checks it analytically (below).

### Underwater (#230)

The view from inside a body of water, its waterline and the transparent draws in and behind it,
switched on by the consumer per viewport: `Viewport::set_water_volume(Some(WaterVolume))`
(off by default, and a frame without a volume is drawn exactly as before). The consumer owns the
geography and the camera, so it says which body the camera is in or next to, from its own
authoritative water data; the engine infers no volume from meshes and owns no swimming, breath or
physics. A `WaterVolume` is an axis-aligned box whose top face is the flat surface, with the
water's absorption and scattering (`WaterVolume::new(min, max, &water_material)` copies them, so
the view from inside matches the surface from above). The helpers are
`src/shaders/water_volume.wgsl`.

- **Where a view ray starts.** On the camera's near plane, per pixel (per MSAA sample in the
  underwater part), not at the eye: a camera half under water sees a waterline across the frame
  exactly where the near plane cuts the surface mesh, and as the camera crosses the surface the
  line sweeps across the frame over the near plane's height (±0.036 m at a 0.1 m near plane and
  40° field of view) instead of the whole frame switching at once. A thin line (≈ 0.2 % of the
  frame height, at least 1.5 px) where the near plane meets the surface is darkened by up to half,
  the meniscus, which also hides the per-sample seam between the two media.
- **The underwater part.** While the near plane may reach into the box (tested on the CPU each
  `prepare`), the main pass gains an `underwater` part after the opaque draws and the sky and
  before the water part, with the depth attached read-only: one fullscreen draw per MSAA sample,
  the frame times `T = exp(-absorption · d)`, `d` the metres of the sample's view ray inside the
  box between the near plane and its depth (the sky: followed out of the box), plus the water's
  in-scattered light `S · (1 − T)`, with dual-source blending (per-channel `T`, as the sky's
  pass). Per sample, so no light from one medium leaks across an MSAA edge. Without dual-source
  blending it is two draws: `T` per sample, then `S` times one minus the pixel's mean `T` per
  pixel, which resolves to the same pixel (both blends are linear in the frame). The water's scene
  colour is resolved after this part.
- **In-scattered light.** `S` is the volume's scattering albedo lit as a diffuse surface facing
  up: the sun (its shadow at the point and its light refracted into the water, through the
  surface's Fresnel transmission and absorbed on its way down), the moon, and the environment and
  ambient light absorbed over the depth; taken halfway along the ray's way through the water, at
  most one mean absorption length in. At the surface it is the water material's scattering term,
  so deep water looks the same colour from just under the surface as from above. Local lights do
  not light the water body.
- **No double fog.** The underwater part covers the water on a ray; distance fog covers only the
  ray's way through air (`apply_fog_over`), for opaque draws seen from inside, blended draws and
  shaded particles. The sky's aerial perspective over geometry still counts the whole distance (a
  few per cent over a lake's tens of metres).
- **The surface from below.** The water pipelines draw both faces; without a volume
  `water_fs` discards a single-sided surface's underside (as when it was culled). From inside, the
  surface shows what is above it (already attenuated by the water up to the surface) through its
  Fresnel transmission, with Schlick's term at the refracted angle on the air side, and nothing
  past the critical angle (48.6°: total internal reflection); the rest is `S` at the surface,
  attenuated on its way to the eye like all else in the water. Far off it has the colour of the
  water before it, as the frame below the horizon has, so no line shows where a bed ends. The ripples bend the view through it like the view of
  the bed from above, a bent lookup landing in front of the surface keeping the straight one.
- **Blended draws and particles.** Each attenuates itself by the water on its own view ray, from
  either side, like fog: lit blended draws and shaded particles `c · T + S · (1 − T)` (additive
  particles only `c · T`), unshaded particles `c · T`, an alpha-blended one also fading by the
  mean transmittance into what is behind it (they ignore the scene's light, as they ignore fog).
  Where the ray crosses the top face the alpha takes the surface's Fresnel transmission (none
  past the critical angle from below). A draw straddling the surface is split per fragment.
- **Costs and fallbacks.** No new texture or buffer: four vec4s in the frame uniform and three in
  the particle view. Native and WebGPU; three-lighting reports it unsupported on WebGL 2
  (`underwaterSupport`): the water is drawn from above only and blended draws and particles over it
  unattenuated, as before. Every quality tier keeps it (it is correctness, and cheap; numbers
  below).

Not a Bevy term: Bevy has no water material, so there is no oracle scenario. The contract is
checked analytically instead (below).

### Pipelines (#245)

A game that draws no water compiles none of its pipelines. The water part's variants compile on
the first frame that draws a water surface with them, the underwater part's on the first frame
inside a volume and the reflections' on the first frame with reflections on. `Warmup { water:
true, underwater: true, .. }` compiles them behind a loading screen instead
([pipeline compilation and warm-up](consumer-integration.md#pipeline-compilation-and-warm-up-245)).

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
- Underwater, `tests/underwater.rs` (any adapter): a volume the camera is outside (a lit,
  fogged, shadowed scene with water, a bed and a blended pane above the surface) gives the same
  bytes as no volume and no `underwater` part; from inside, an unlit wall 4 m away matches
  `wall · exp(−absorption · (4 − near))` within 2 of 255, and dense distance fog changes nothing
  (no air on the ray); with in-scattering, a wall 45 m away is the open water's colour and one
  0.5 m away shows through; looking up inside Snell's window the ceiling matches
  `(1 − F) · exp(−absorption · d)` with Schlick's `F` at the refracted angle, and past the
  critical angle nothing of it comes through; a blended pane and additive and alpha-blended
  particles 0.5 m under the surface seen from above match `(1 − F) · exp(−absorption · path)`;
  and the eye crossing from 6 cm above to 6 cm under the surface in 5 mm steps changes under a
  fifth of the frame per step while the first and last frames differ in over a third; the two-draw
  path of a device without dual-source blending matches the single draw within 2 of 255.
- Local reflections, `tests/reflections.rs` (any adapter): with nothing above the water but the
  sky, the frame with reflections is byte for byte the frame without them (one `water reflection`
  pass, its memory reported); an unlit wall on the bank seen in mirror-flat water at N·V = 0.16
  matches `wall · (F0 · A + B)` (the split-sum terms at the water's roughness) within 2 of 255,
  where the environment-only water is black; a bright block just under the surface changes no
  pixel (clipped); a figure above the top of the frame, seen only in the water, moves in it
  (and changes nothing without reflections); a pond and a pool 1 m higher take a plane each
  (one with `max_planes` 1, one shared within a 1.5 m tolerance), and at render scale ½ the
  targets shrink with it. #271: water retained in the `World` gives the frame listed water gives;
  looking straight down, a far 0.5 m pond and the eye inside the water volume draw no pass (one
  with both thresholds at 0); a pass cut to its pool leaves the frame byte-identical. #272:
  under a low sun with a sky, a black wall 2 km beyond the water shows the haze in its
  reflection (about 20 of 255) where the same wall 10 m beyond shows none, and a `water
  reflection haze` pass follows each plane's only with a sky.
- Existing FLIP gates are untouched: frames without water draw exactly the passes and shaders
  they drew before (the water entry point is appended to the lit module but only its own
  pipelines use it; without a volume the lit and particle shaders take one uniform branch, and
  the water's underside, now rasterised, is discarded as it was culled).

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

### Hidden water evidence (#301, #357)

`water -- --time` (or `--time-hidden` for this table alone) adds `lake_hidden`: the lake seen
from behind its shore through a wall that hides all of its water (the trees above it stay in
view), `lake_sliver`: the same wall with a 5 mm slit, through which a strip of the water a few
pixels wide shows (well under `min_coverage`), and `lake_shore_day`, where the lake fills most
of the view; at 1920×1080 on an RTX 3060 Ti, after six frames for the counts to arrive, GPU ms
p50 over 200 frames with `skip_hidden` on, the fastest of three alternated rounds per side under
`scripts/gpu-timing.sh ab` (spread under 0.01 ms; the run was clean), before #357 (a box per
plane's water bounds in the opaque part) and after (each water draw counted, `min_coverage`):

| View | Before | After | Reflection passes after | Pixels that change |
| --- | ---: | ---: | ---: | ---: |
| `lake_hidden` | 1.375 | 1.374 | 0 (none before either) | 0 |
| `lake_sliver` | 1.459 (1 pass, 0.053) | 1.393 | 0 | 50 |
| `lake_shore_day` | 1.602 | 1.595 | 1 (0.046) | 0 |

The hidden lake's frame is byte-identical to `skip_hidden: false`, as is the open lake's; the
strip loses its mirrored trees in 50 pixels (it shows the environment's reflection there). The
boxes cost 0.007 ms where the lake fills the view; counting the water draws themselves costs
nothing measurable. The synthetic lake's pass is cheap, so the savings here are small; a plane
skipped this way saves its whole pass and haze. In mmorpg's native `outpost_frame_time`
(1920×1080, high, main at 760291c9 with the engine before and after #357 as path patches,
median GPU ms over 200 frames, fastest of three alternated rounds per side, spread under
0.15 ms, clean):

| View | Before | After | Water's share of the frame | Reflection |
| --- | ---: | ---: | ---: | --- |
| `starter` | 9.43 | 7.51 | 0 (the box's 2 samples of 8.3 million) | skipped |
| `outpost-gate` | 10.63 | 8.45 | 0 | skipped |
| `hub` | 10.48 | 8.65 | 0.06 % (the brook under the mill wheel) | skipped |
| `crowd` | 8.16 | 8.14 | 0 (hidden before too, most frames) | skipped |
| `outpost-market` | 9.45 | 9.45 | 0.2 % (the brook by the market) | kept |
| `lake` | 11.08 | 11.04 | 37 % | kept |

The frames are byte-identical except `hub`'s, where 2 904 pixels of the brook at the frame's
edge show the environment's reflection instead of the mill's (at most 10 of 255).
`tests/reflections.rs` checks that a hidden lake's plane goes within six frames without
changing the frame, that visible water and `skip_hidden: false` keep theirs, and that it draws
again within four frames of the wall going (`hidden_water_draws_no_plane`); that a strip under
`min_coverage` loses its plane while `min_coverage: 0` keeps it, that water covering enough
keeps its plane and its frame, and that a plane whose water shrinks to a strip is held for 30
frames (`a_sliver_of_water_draws_no_plane`).

### Local reflection evidence (#228)

The same example adds trees along the stream's banks and around the lake, a figure walking along
the lake's shore and a raised stone pool beside the lake whose water is 0.75 m up (a second
plane), and renders every shot at time 0 with reflections (`<shot>.reflect.png`) and with the
environment-only reflection (`<shot>.props.png`); `--reflections` adds 48 frames (12 a second)
of a camera moving over the lake towards the shore while the figure walks, both ways
(`lake_reflect_NNN.png`, `lake_reflect_env_NNN.png`).

| | Environment only | Local reflections |
| --- | --- | --- |
| Lake from the shore | ![environment](water/lake_shore_day_env.jpg) | ![reflections](water/lake_shore_day_reflect.jpg) |
| Stream, close, dusk | ![environment](water/stream_close_dusk_env.jpg) | ![reflections](water/stream_close_dusk_reflect.jpg) |
| Lake from above | ![environment](water/lake_above_day_env.jpg) | ![reflections](water/lake_above_day_reflect.jpg) |

Near grazing the trees and the far bank stand in the water, broken up by its ripples; from
above, Fresnel keeps them faint (restrained, freshwater); the stones in the stream mirror at
their waterline; a tree beside the camera, outside the frame, shows at its edge in the water.
Over the moving sequence, the walking figure's reflection follows it. Frame to frame, the water
(the frame's lower half) changes by 7.77 steps on average with reflections against 7.55
without (the ripples moving), and departs from its neighbours' mean by 6.21 against 6.04, at
most 6.60 against 6.41: no flicker of its own.

Cost (`--time`, 1920×1080, RTX 3060 Ti, Vulkan; GPU p50 / p95 of 200 frames, the reflection
passes' summed p50, CPU `prepare` + `encode` averaged over 300 frames, memory):

| View | Reflections | GPU ms | Reflection passes | Planes | CPU µs | Memory |
| --- | --- | --- | --- | --- | --- | --- |
| stream_close_day | environment only | 1.361 / 1.476 | | 0 | 178 | |
| | default (½ size) | 1.410 / 1.525 | 0.038 | 1 | 205 | 9.9 MiB |
| | ¼ size | 1.394 / 1.509 | 0.024 | 1 | 193 | 2.5 MiB |
| stream_above_day | environment only | 1.568 / 1.703 | | 0 | 179 | |
| | default (½ size) | 1.619 / 1.753 | 0.037 | 1 | 191 | 9.9 MiB |
| | ¼ size | 1.606 / 1.617 | 0.026 | 1 | 194 | 2.5 MiB |
| lake_shore_day | environment only | 1.438 / 1.556 | | 0 | 182 | |
| | default (½ size) | 1.503 / 1.620 | 0.053 | 2 | 213 | 9.9 MiB |
| | ¼ size | 1.485 / 1.604 | 0.036 | 2 | 209 | 2.5 MiB |
| lake_above_day | environment only | 1.758 / 1.772 | | 0 | 180 | |
| | default (½ size) | 1.829 / 1.846 | 0.045 | 2 | 217 | 9.9 MiB |
| | ¼ size | 1.815 / 1.829 | 0.035 | 2 | 212 | 2.5 MiB |

Each plane is one more pass over the opaque scene its mirror sees, so its cost grows with the
consumer's scene: these synthetic scenes have a few dozen draws. The rest of the difference is
the water's five extra taps. Since #271 `lake_shore_day` draws one plane (the raised pool covers
too little of the frame: 0.054 → 0.039 ms for its passes); the others are unchanged.

Greyhaven (#271; mmorpg's `greyhaven_water_shots` at mmorpg b14b74ab with render-engine patched
in, 1280×720, high, RTX 3060 Ti/Vulkan; the reflection passes' median GPU ms over 60 frames on
main, then two runs with #271, on a shared machine): `under` 1.30 → 0.12 / 0.10 (the eye inside
Stillwater's volume: its plane is no longer drawn); shore-day 3.64 → 3.81 / 3.64, lake-panorama
5.64 → 5.85 / 5.15, waterline 3.75 → 3.64 / 6.02, within the runs' noise. In those views the
water spans most of the lower frame and is seen near grazing, so their passes are still drawn
and cut to nearly the whole frame; the mirrored trees are the cost.

Coarser levels in the mirror (#294; `kit_showcase --reflection-lod`, 1920×1080, RTX 3060 Ti,
Vulkan, GPU p50 / p95 of 300 frames, one run): 320 Greyhaven conifers and broadleaf trees
around a 50 m lake, each at the level mmorpg's picker chooses for the camera (59 at L0, 261 at
L1), their levels linked part by part, under a sun with four cascades and the default
reflections (half size, two planes):

| `lod_bias` | Frame GPU ms | Water reflection GPU ms | Triangles in shadow and reflection views |
| ---: | ---: | ---: | ---: |
| 0 | 4.38 / 4.48 | 0.70 / 0.71 | 1,923,686 |
| 1 | 3.79 / 3.89 | 0.12 / 0.12 | 1,604,039 |

The frames differ only in the lake's rows (547–786 of 1080; nothing above or below the water
changes). Top bias 0, middle bias 1, bottom their difference ×4: the reflected trees keep their
silhouettes, masses and colours, the L1 leaf cards becoming L2's leaf shells.

![The lake at bias 0, at bias 1 and their difference](water/reflection_lod.jpg)

### Underwater evidence (#230)

The same example renders the lake from inside its volume (a box over the 34 m surface, 3.2 m
deep), with a translucent lit pane straddling the surface and one under it, a column of lit,
alpha-blended bubbles rising through the surface and additive sparks above and below it: under
water towards the shelf (day, dusk), up at the surface (Snell's window, total internal
reflection beyond it) and half in, half out (the waterline; day, dusk), each with the volume
(`<shot>.native.png`) and without it, as before #230 (`<shot>.before.png`). `--dive` adds 192
frames (12 a second) of the camera swimming towards the deep water, crossing the surface four
times at up to 2.3 cm a frame (`lake_dive_NNN.png`, and `lake_dive_before_NNN.png`).

| | Before #230 | With the volume |
| --- | --- | --- |
| Under water, day | ![before](water/lake_under_day_before.jpg) | ![under water](water/lake_under_day.jpg) |
| Up at the surface | ![before](water/lake_up_day_before.jpg) | ![Snell's window](water/lake_up_day.jpg) |
| Waterline, day | ![before](water/lake_waterline_day_before.jpg) | ![waterline](water/lake_waterline_day.jpg) |
| Under water, dusk | | ![dusk](water/lake_under_dusk.jpg) |

Before, the camera under the surface saw the scene as if in air: the bed unattenuated, the
surface culled from below, the panes and particles at full strength. With the volume, the bed and
stones fade into the water's own colour with distance, the sky shows only inside Snell's window,
past it the surface mirrors the water body (deep water's colour), the pane straddling the surface
is split at it, and bubbles and sparks under it fade with depth.

Frame continuity over the dive (`--dive`, frame to frame, the share of pixels changing by more
than 8 of 255): median 14.5 %, p95 34.5 %, largest 45.0 % with the volume, against 21.8 %,
37.1 % and 47.2 % for the same camera without it: the camera's own motion, with no jump where it
crosses the surface (the waterline sweeps across the frame over about four frames).
`tests/underwater.rs` checks the same in 5 mm steps.

Cost (`--time`, 1920×1080, RTX 3060 Ti, Vulkan; GPU p50 / p95 of 200 frames with the volume and
without it, the `underwater` part's own p50, CPU `prepare` + `encode` averaged over 300 frames).
The part is one fullscreen draw per MSAA sample (dual-source), so it costs about the same whatever
is in view; it adds no texture or buffer and nothing while the camera is out of the water.

| View | GPU ms with volume | without | `underwater` part | CPU µs with / without |
| --- | --- | --- | --- | --- |
| lake_under_day | 1.740 / 1.850 | 1.048 / 1.158 | 0.575 | 192 / 182 |
| lake_up_day | 1.727 / 1.827 | 0.932 / 1.031 | 0.558 | 193 / 183 |
| lake_waterline_day (half the frame in water) | 1.750 / 1.863 | 1.255 / 1.369 | 0.488 | 203 / 188 |

The rest of the difference is the water surface seen from below (drawn now, culled before) and
the blended draws and particles attenuating themselves. A first version with two draws (the
transmittance per sample, the in-scattered light per pixel with the sun's 13-tap shadow) cost
1.05 ms for the part: two passes over the 4× HDR target. Two draws remain the path for devices
without dual-source blending (not timed).

## Gaps

- Local reflections (#228): planes are horizontal and one per surface's bounds, so a stream
  that drops more than the tolerance along its length keeps the environment where it is far from
  its plane's height (more planes or a consumer-split mesh help); the reflected image is the
  mirror at the plane, not at the rippled surface, and its bending by the ripples is a screen-space
  approximation; blended draws, particles, the sky's disc and other water are not reflected (the
  environment stands in for the sky); the reflection target is single-sampled at reduced size,
  so thin far objects alias in it; with `update_interval` > 1 the reflection lags a moving camera.
  Not on WebGL 2.
- Underwater (#230): one volume per viewport, a box with a flat top, so a sloping stream has no
  view from inside (nobody dives in one) and blended draws or particles under a second body of
  water in view are not attenuated; the consumer passes the body the camera is in or next to.
  Blended draws are fogged by the water like by distance fog: exact over a background at their
  own depth, approximate over a nearer or farther one, and the Fresnel share they cover at the
  surface (at most F · (1 − F) of the difference) is not exact. Under water the surface mirrors
  deep water's colour past the critical angle, not the underwater scene; local lights do not light
  the water body; there are no god rays or bubbles of the engine's own. Not on WebGL 2.
  The surface is the consumer's mesh, displaced by nothing: the waves are normals only.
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
