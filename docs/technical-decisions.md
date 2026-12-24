# Technical decisions

Current direction, owner-approved 2026-10-30 and extended 2026-11-08 (D10). Source code and the
oracle prove what is implemented; GitHub issues track remaining work.

## D1 — Bevy is the oracle and the performance baseline

render-engine provides lighting and particles for the owner's games. It is built against Bevy
the way [physics-engine](https://github.com/moritzbrantner/physics-engine) is built against
Rapier:

- **Lighting:** `bevy_pbr` (Bevy 0.20.1) is the visual reference.
- **Particles:** `bevy_hanabi` (GPU particles) is the reference. Its latest release (0.19.0) is
  built on Bevy 0.19, and its Bevy 0.20 port (djeedai/bevy_hanabi#576) is only on `main`. The
  oracle therefore pins a `main` commit (`d277555d4a`) and moves to the first 0.20 release once it ships (D9).

Both stay on their latest stable releases. Bevy is a dev/oracle dependency only (`oracle/`); the
engine itself never depends on Bevy, and the games do not ship it.

## D2 — Our own API, shaped by the consumers

The engine is a small wgpu renderer, not a Bevy clone. Its scene description
(`render_engine::scene`) uses Bevy's physical conventions so the oracle can translate it field by
field: metres, directional illuminance in lux, ambient brightness in cd/m², exposure as EV100,
linear RGB colours, the metallic/roughness/reflectance material model and reverse-Z depth.

Consumers, in priority order:

1. **mmorpg native client** (`moenarch-games/mmorpg`, `crates/mmorpg-client`): wgpu 30 plus the
   `three-d-*` crates from `moritzbrantner/3d-lab`. The engine stays on the same wgpu major so it
   can render into the client's device and passes. First feature consumer: mmorpg#529 (Greyhaven
   sun/sky, shadows, ambient/IBL).
2. **mmorpg web client** (three.js 0.186), through a three.js port (see D8).

This order says whose needs shape the API. It is not a migration plan: adoption stays opt-in (D10).

## D3 — The gate

Every parity scenario renders headless on both engines. The oracle (`oracle/`) fails a scenario
when:

| Gate | Default | Where enforced |
| --- | --- | --- |
| Mean [NVIDIA FLIP](https://research.nvidia.com/publication/2020-07_FLIP) error, render-engine vs Bevy | ≤ **0.005** | everywhere (CI + local) |
| 99th-percentile per-pixel FLIP error | ≤ **0.05** | everywhere (CI + local) |
| Median GPU frame time, render-engine vs Bevy | ≤ **1.10×** Bevy (at most 10% slower) | hardware adapters only |

- FLIP comes from [`nv-flip`](https://crates.io/crates/nv-flip) (gfx-rs bindings to NVIDIA's
  BSD-licensed reference implementation), LDR mode at the default 67 pixels per degree.
- The p99 term exists because the whole-image mean dilutes local defects: on `sun_shadows`, a
  renderer with shadows switched off scores mean 0.0104 but p99 0.748. Calibration on the first
  scenario (RTX 3060 Ti): parity 0.0005 / p99 0.0008; Lambert instead of Burley diffuse 0.0180;
  no multiscatter compensation 0.0128; no normal bias 0.0014 / 0.0059 (passes with the 2×2
  filter). The wide Gaussian filter is more sensitive: on `sun_cascades`, missing Bevy's √2
  normal-bias factor scored 0.0048 / p99 0.052 (fails); with it, 0.0004 / 0.0029, and
  `sun_shadows` went from 0.0005 to 0.0000.
- GPU time is measured with timestamp queries, the same quantity on both sides: the sum of a
  frame's pass spans. Bevy's is the sum of the top-level `RenderDiagnosticsPlugin` spans
  (`render/<span>/elapsed_gpu`: mesh preprocessing, shadow views, main pass, upscaling, …);
  render-engine writes a begin and an end timestamp on every pass. Gaps between passes, where a
  shared GPU runs other processes' work, count on neither side.
- Measurement protocol (#28): 300 frames per side and round; render-engine renders 0.5 s of
  untimed frames first and then submits frames back to back in batches of 64. The rounds
  alternate (Bevy, render-engine, Bevy, render-engine) and each side's time is the median of its
  fastest round, since other work on the GPU and lower power states only slow a round down. A
  scenario still over the margin gets up to two more rounds before it fails. Before #28,
  render-engine submitted one frame and waited for it; the mostly idle GPU then dropped to a
  lower power state part-way through some runs and the same frame timed exactly 4× slower
  (`sun_cascades` 0.20 → 0.80 ms within one run), which made the local gate flip between 0.7×
  and 4× from run to run without any code change. Bevy, when the host's CPU is saturated, shows
  the same 3.3× step (0.27 → 0.88–0.92 ms).
- A scenario's thresholds may only be loosened in the PR that adds it, with the measured numbers
  and the reason in that PR.

## D4 — How CI renders

GitHub-hosted runners have no GPU. CI installs Mesa's **lavapipe** (`mesa-vulkan-drivers`) and
sets `WGPU_FORCE_FALLBACK_ADAPTER=1`; Bevy and render-engine both honour that variable (and
`WGPU_ADAPTER_NAME`), so both sides run on the same software Vulkan device.

- On lavapipe the **image gates are enforced**; GPU times are printed and marked advisory, because
  CPU-rasterised timings say nothing about GPU cost.
- On a hardware adapter (the owner's RTX 3060 Ti) **both gates are enforced**. Run the oracle
  locally before merging work that touches render passes or shaders, and put its table in the
  PR.
- The images agree across devices with the same gate; there is no per-device rule. Every f16
  rounding happens at the same stage as on Bevy, in the device's own `Rgba16Float` store
  (main pass, tone-mapping target, then a blit into the output). Emulating the tone-mapped f16
  store with `pack2x16float` instead (until #22) rounded to nearest where lavapipe's store does
  not: about 5% of pixels came out exactly one 8-bit step brighter than Bevy, never darker, for
  p99 up to 0.045 on lavapipe against 0.0007 on the RTX 3060 Ti. Since #22 every scenario
  scores mean 0.0000 and p99 ≤ 0.0005 on lavapipe and ≤ 0.0007 on the RTX 3060 Ti, and a fog
  density 10% off still fails on lavapipe (mean 0.021–0.026, p99 0.062–0.077).

## D5 — Pinned Bevy configuration per scenario

The Bevy side configures each scenario explicitly instead of relying on Bevy defaults, so a Bevy
upgrade that changes a default shows up as a deliberate scenario change:

- an `Hdr` camera with the scenario's `Tonemapping` (`AcesFitted` for the shadow scenarios,
  `TonyMcMapface` and `AgX` with Bevy's `tonemapping_luts` in `tonemap_range`),
  `DebandDither::Disabled`, `Msaa::Sample4`, default `ColorGrading`, an `Rgba8UnormSrgb` image
  target. render-engine embeds Bevy's own LUT files (`src/luts/`, licences kept there) and
  tone maps into an `Rgba16Float` target that it blits into the output, like Bevy's
  tonemapping and upscaling nodes. The `color_grading_*` scenarios (#275) give the camera
  their `ColorGrading` (`scenarios::color_grading_settings`, field by field) and
  `color_grading_emerald_amber` `DebandDither::Enabled`; render-engine branches on uniform
  flags where Bevy specialises the pipeline (hue rotation, white balance, sectional grading,
  dither);
- sun shadows: the scenario's full `CascadeShadowConfigBuilder` (cascade count, minimum and
  maximum distance, first cascade far bound, overlap), its `ShadowFilteringMethod` on the camera
  (`Hardware2x2` or `Gaussian`), `DirectionalLightShadowMap` 2048 and Bevy's depth/normal biases
  (0.02 m, 1.8 texels). `sun_shadows` keeps one cascade with 2×2 PCF; `sun_cascades` uses
  Bevy's defaults (4 cascades, 10 m / 150 m, overlap 0.2, Gaussian). Shadow maps are rendered
  with unclipped depth like Bevy's directional shadow views (`DEPTH_CLIP_CONTROL`; on adapters
  without it, Bevy's fragment-depth emulation). Clamping per vertex instead bends the stored
  depth of large ground triangles that reach towards a low sun; it hid the self-shadowing Bevy
  shows in the fog inscattering lookup (`fog_*_sun` scored 0.014 / 0.20 before);
- `GlobalAmbientLight` for ambient (brightness 0 in the IBL scenarios);
- image-based light: an `EnvironmentMapLight` on the camera (intensity in cd/m², no rotation)
  whose diffuse and specular `Image`s are built from the same decoded texels render-engine
  uploads, with Bevy's default (trilinear, clamped) sampler. The maps are prefiltered once,
  offline, from a committed CC0 HDRI (`assets/ibl/`, provenance in its README) by the oracle's
  `bake_ibl`: the glTF IBL Sampler's split-sum layout that Bevy documents (GGX specular with
  perceptual roughness `mip / (mips - 1)`, Lambertian diffuse), written as zstd `rgb9e5` KTX2 by
  KTX-Software. Both sides therefore sample identical cube maps; render-engine owns the
  sampling and the BRDF terms. These scenarios do not use Bevy's runtime
  `GeneratedEnvironmentMapLight`; the sky does (below);
- distance fog: a `DistanceFog` on the camera with the scenario's colour, falloff and
  directional-light colour/exponent (`fog_modes`: every `FogFalloff`, each without and with sun
  inscattering, clear colour = fog colour). render-engine ports `apply_fog` and `fog.wesl`
  term by term on the exposed colour, including the inscattering's shadow lookup with the view
  direction as normal. Volumetric fog was out of scope until the owner lifted that on
  2026-12-07 ([ADR 0003](adr/0003-height-and-volumetric-fog.md), #279): height fog and mist
  volumes extend the distance fog without a Bevy counterpart, gated by a CPU reference and
  three-lighting, and light shafts march their sun glow through the sun's cascades per quality
  profile, gated by tests against the analytic glow rather than by Bevy's `VolumetricFog`,
  whose medium differs ([fog](fog.md));
- point and spot lights: `PointLight`/`SpotLight` entities with the scene's lumens, range,
  radius, cone angles and Bevy's shadow biases (point 0.08 m / 0.6 texels, spot 0.02 m /
  1.8 texels, near plane 0.1 m), `DirectionalLightShadowMap` 2048 (spot maps share its array,
  after the sun cascades) and `PointLightShadowMap` 1024, and the `experimental_pbr_pcss`
  feature so `point_spot_soft` can switch on soft shadows. Both sides assign lights to
  clusters (Bevy's default `ClusterConfig`; render-engine's default
  `LightAssignment::Clustered` on the same 16 × 9 × 24 grid shape, [#94](https://github.com/moritzbrantner/render-engine/issues/94))
  and loop over each cluster's lights in Bevy's order (point lights, then spot lights, each
  with the shadow casters first, then the sun). Outside its range a light contributes exactly
  zero, so the sums equal render-engine's per-fragment reference loop over the whole list,
  which stays available (`LightAssignment::PerFragment`) and renders byte-identical frames
  ([experiment](forward-plus-experiment.md)). `many_lights` (the Forward+ bench's
  `dungeon_64_shadowed` hall: 64 overlapping point and spot lights, four of them shadowed)
  gates the clustered default on many local lights with the same Bevy configuration. The
  temporal shadow filter (it needs TAA) and light textures are out of scope;
- consumer meshes and textured materials: `textured_props` reads CC0 glTF props
  (`assets/props/`) once in the oracle (`content.rs`, following Bevy's glTF loader: base
  colour, normal, metallic-roughness, occlusion and emissive textures, alpha mode, double-sided,
  `COLOR_0`, MikkTSpace tangents through the same `bevy_mikktspace` crate when a normal map needs
  them) and gives both sides the same vertex attributes, texels, box-filtered mip chains and
  samplers, but for generated tangents: Bevy generates its own from the same geometry and UVs
  (`Assets::generated_tangents`, #355), so the engine's generator is checked against Bevy's;
  authored tangents pass through unchanged. Bevy gets `Mesh`, `Image` and `StandardMaterial`
  assets built from that data rather than `bevy_gltf`'s scene spawner, which keeps the
  translation field by field like every other scenario. The props use alpha mask (in the main
  and the shadow pass), a blended sphere and a mirrored instance. render-engine ports
  `pbr_input_from_standard_material`, `apply_normal_mapping`, `alpha_discard` and
  `prepass_alpha_discard`. It normalises normals and tangents per vertex and leaves the
  interpolated normal unnormalised for the shadow biases, as Bevy does. Mirrored instances get a
  clockwise pipeline instead of Bevy's `winding_corrected_front_facing`; for double-sided
  materials the two agree, and single-sided mirrored meshes keep their outside faces.
  `procedural_materials` and
  `procedural_materials_low_sun` ([#210](https://github.com/moritzbrantner/render-engine/issues/210))
  load asset-tooling's procedural PBR materials the same way: a material board
  (`assets/materials/`) whose base colour, normal and ORM maps are the pinned kit's own mip level
  at 256 px, under the `textured_props` light and under a low sun in the atmosphere;
  `anisotropic_ground` ([#262](https://github.com/moritzbrantner/render-engine/issues/262)) lays
  the board's cobble maps over a 400 m ground seen from 1.7 m, each `Image` sampled with
  `anisotropy_clamp` 16 as render-engine's `Sampler::anisotropy_clamp` asks; `baked_maps_uv1`
  ([#337](https://github.com/moritzbrantner/render-engine/issues/337)) gives masonry blocks
  `Mesh::ATTRIBUTE_UV_1`, the rock's colour and ORM tiling on the first set and a tangent-space
  normal map and occlusion baked onto the second (`normal_map_channel` and `occlusion_channel`
  `UvChannel::Uv1`), its tangents from the first UVs as Bevy's; `tangent_handedness` (#355)
  lays planes with ordinary and mirrored UVs, generated and authored tangents each, under a sun
  that lights a normal map tilted towards its +Y (decreasing v) and darkens it tilted the other
  way; `parallax_mapping` and `parallax_occlusion`
  ([#362](https://github.com/moritzbrantner/render-engine/issues/362)) give ambientCG's bricks a
  `depth_map` (`parallax_depth_scale` 0.09 and 0.1, `ParallaxMappingMethod::Relief { max_steps: 4 }`
  over 32 layers and the default `Occlusion` over 16) on a cube and the ground, their tangents
  generated by Bevy from the same meshes, under a 16° sun;
- time-of-day sky: an `Atmosphere::earth` with `ScatteringMedium::earth(256, 256)` (placed by
  Bevy's hook 6 360 km below the origin), `AtmosphereSettings::default()` (LUT mode) and an
  `AtmosphereEnvironmentMapLight` (128², intensity 1) on the camera, a `SunDisk` on each
  directional light, raw sunlight (`lux::RAW_SUNLIGHT`) and a second, unshadowed directional
  light for the moon (`sky_day_cycle_*`: sun at 60°, 15°, 2° and −10° on one `DayCycle`, the
  moon in the night view). render-engine ports the atmosphere passes term by term
  (`src/shaders/sky/`): the CPU-built medium LUTs (`Rgba32Float`, so a sky needs
  `FLOAT32_FILTERABLE`), the transmittance, multiscattering, sky-view and aerial-view LUTs every
  frame (the three.js port only when their inputs change, below), the fullscreen `render_sky` pass between the opaque and the blended draws (reading the
  MSAA depth's first sample, dual-source blending where the device has it, as Bevy chooses),
  and the sun and moon transmittance and visible-disc share in the main pass. Ambient light
  follows the sky through Bevy's own runtime filter: the sky-view LUT rendered into a 128² cube,
  its mip chain, the GGX radiance filter per mip (hash noise; the oracle has no
  `bluenoise_texture`) and the 1024-sample irradiance cube, all ported from
  `GeneratedEnvironmentMapLight`, so both sides filter identically. The mip chain matters:
  Bevy's single-pass downsampler samples the first level at the centre of each block's first
  texel (`(uv + 0.5) * inverse_input_size`), i.e. it point-samples rather than averages; a box
  filter there scored mean 0.0015–0.0062 / p99 0.024–0.034, the port of it 0.0001 / ≤ 0.0034.
  Bevy filters one frame behind (its filter runs before the atmosphere passes); render-engine
  filters the current frame's sky, which agrees once Bevy has warmed up and does not lag in a
  running day cycle. Bevy's raymarched mode, volumetric fog and stars are out of scope;
- frustum culling (#28): Bevy's CPU culling (`check_visibility` and the light views'), with
  GPU occlusion culling off as Bevy has it by default (#59 measured Bevy's two-phase Hi-Z on
  an RTX 3060 Ti: it never beat the no-prepass path, see `docs/occlusion-experiment.md`). Each mesh's local `Aabb` is computed
  once when the `World` uploads it; per frame, every instance's box under its model matrix is
  tested against each view's half spaces (`ViewFrustum::intersects_obb`): the camera without
  its far plane, each sun cascade without its near plane (casters between the sun and the
  cascade still cast; depth is pancaked), spot maps and point-light cube faces with their far
  plane at the light's range after Bevy's light-sphere test. Every view gets its own draws over
  a run of visible instance indices, so a view only draws what it can see. Both sides share
  shape meshes and materials between objects (as a game shares handles), so Bevy's batching and
  ours see the same groups. `many_instances` (22 400 props on a 400 × 350 m field, four
  cascades) measures it;
- GPU skinning (#34): `skinned_figure` gives Bevy the same `Mesh` with
  `ATTRIBUTE_JOINT_INDEX`/`ATTRIBUTE_JOINT_WEIGHT`, a `SkinnedMesh` whose joints are
  unparented entities at `world_from_local * model_from_joint` and the file's inverse bind
  matrices, so Bevy's `joint_global * inverse_bindpose` equals render-engine's
  `world_from_local * palette[j]`. The pose is set on joint transforms (no `AnimationPlayer`,
  so no clock to match). render-engine ports `skin_model` and `skin_normals` (inverse transpose
  of the skinned matrix, tangents through the matrix itself); its palette is mesh-local so the
  instance transform keeps placing the figure, where Bevy's joints are world-space and replace
  the mesh entity's transform. Culling uses per-joint bind-pose boxes like Bevy's
  `SkinnedMeshBounds`; Bevy only does that with `DynamicSkinnedMeshBounds`, so its figures get
  `NoFrustumCulling` (they are always in view). Mesh streams are split (positions, normals,
  surface attributes, joints and weights) so a CPU-side pose can rewrite positions and normals
  alone; Bevy interleaves, which does not change the image;
- foliage back faces (#278): `foliage_cards_flip` gives Bevy `double_sided: true` and
  `cull_mode: None`, `foliage_cards_keep` (`BackFaceNormals::Keep`) `double_sided: false` with
  `cull_mode: None`, which draws back faces without flipping their normals. Bevy has no mirrored
  mode;
- alpha-to-coverage (#276): `alpha_to_coverage_grass` gives Bevy `AlphaMode::AlphaToCoverage`
  under the camera's `Msaa::Sample4` (its alpha-to-coverage pipeline, alpha sharpened around 0.5
  by `fwidth`, prepasses and shadows cut out at 0.05). render-engine discards fragments whose
  sharpened alpha covers no sample before shading them, which leaves the image as Bevy's and
  saves the shading of the cards' empty texels;
- temporal anti-aliasing (#356): `taa_tufts` gives Bevy's camera `TemporalAntiAliasing` (with its
  required `MipBias(-1)`) and `Msaa::Off`, render-engine `TemporalAntiAliasing::BEVY` and
  `Msaa::Off`; both follow `scenarios::taa_path` frame by frame (Bevy in an `Update` system after
  `drive`), reset the history at frame 4 and capture frame 29. Bevy's prepass writes no motion
  vectors for the sky (0); render-engine reprojects it by the camera's rotation, which changes
  nothing over a clear colour;
- foliage translucency (#274): `foliage_translucency` gives Bevy the material's
  `diffuse_transmission` and `thickness` and its entities a `TransmittedShadowReceiver`, as
  render-engine always shadows the transmitted light. render-engine's forward scatter is off
  there (Bevy has none);
- irradiance volumes (#669): `irradiance_room` gives Bevy a `LightProbe` with an
  `IrradianceVolume` per volume, the same `Rgb9e5Ufloat` texels as its 3D texture. render-engine
  filters them in the shader from a storage buffer. Bevy divides the volumes' light by their
  weight and drops the environment's diffuse light from every fragment of a view that has a
  volume; render-engine fills a weight below 1 with the environment, so an edge fades into it,
  and lights a translucent back from the volume too. Everything the scenario shows has weight 1
  and no transmission;
- decals (#598): `decal_road` gives Bevy the material's `DepthBias::constant` as `depth_bias`,
  without a slope term, which Bevy has none of. Bevy also adds the bias to the distance it sorts
  blended draws by, render-engine does not; the scenario's have the same one;
- HUD overlay (#101): `hud_overlay` draws `sun_shadows` with `Scene::overlay` as Bevy UI
  `Node`s (`PositionType::Absolute`, `Val::Px` position and size, a linear `BackgroundColor`,
  `UiTargetCamera` on the scenario's camera, `GlobalZIndex` in list order) with
  `UiAntiAlias::Off` on the camera, from the `bevy_ui_render` feature. Bevy draws UI into its
  `Rgba16Float` main texture after tone mapping, before its upscaling blit, with straight-alpha
  source-over blending; render-engine draws the same quads with the same blend at the end of
  its tone-mapping pass, into its `Rgba16Float` target before the blit. Blending into the
  `Rgba8UnormSrgb` output instead (after the blit) rounds the frame to 8 bits under the
  translucent quads first and scored FLIP mean 0.0039 against 0.0000 now. The three.js side
  does not port it: the web client draws its HUD in CSS.
- Overlay shapes and images (#163): `hud_overlay_shapes` adds rounded nodes (`Node::border_radius`
  as `BorderRadius::px`) and image nodes (`ImageNode` with the quad's colour as its tint, a
  `rect` in texels and `NodeImageMode::Stretch`, the image from the scenario's texture with its
  sampler). Bevy anti-aliases UI edges by default (`saturate(0.5 - distance)` on the signed
  distance, its `ui.wesl`), which render-engine's overlay shader does for every quad; whole-pixel
  square edges come out hard either way, so `hud_overlay` keeps `UiAntiAlias::Off` and a scenario
  with rounded quads leaves it on.

Later scenarios lift these one at a time (temporal filtering).

## D6 — Order: lighting first, then particles

Lighting scenarios come first because mmorpg#529 is waiting on them: cascaded shadows,
point/spot lights, ambient/IBL, time-of-day sky, fog. Then the mmorpg native integration (opt-in,
D10) and the web path. The particle track (bevy_hanabi oracle, emitters, GPU simulation, lit/soft particles)
starts after that. Its oracle side and parity rules are in D9.

## D7 — Ownership boundary

render-engine is rendering-only (owner decision 2026-11-08, #70). This table is the authority
boundary:

| Owner | Owns |
| --- | --- |
| render-engine | GPU resources, pipelines, materials, lighting (light evaluation, shadows, sky/fog/ambient), visibility (culling per view), drawing, tone mapping, particle simulation and rendering |
| Game | Entities and ECS, scene composition (what exists, what is retained and what is listed each frame), camera intent, world state, gameplay, the game loop, the day clock that drives the sun, runtime asset loading, UI, the wgpu device, queue and frame |
| [physics-engine](https://github.com/moritzbrantner/physics-engine) | Physics |
| [asset-tooling](https://github.com/moritzbrantner/asset-tooling) | Asset source and processing |

Scene data crosses this boundary from the game to the engine. The consumer uploads meshes, textures and
materials once into a `World` (stable handles, incremental `set_*` updates), describes each frame
as a `Scene` (camera and light values) plus its instances (mesh, material, transform): retained in
the `World` under handles until it edits or removes them (#95), or listed for that frame alone. It
has `Renderer::encode` record into its encoder and colour target. Its UI draws on top afterwards.
The engine keeps its MSAA, HDR, depth and shadow targets in a `Viewport`. The headless path uses
the same calls. See [consumer integration](consumer-integration.md), which has a small example of
this data.

Despite their names, `World` is a store of GPU resources and `Scene` a per-frame render
description; neither is a game scene. Retained instances are render values the game set, like
meshes, not game entities. Renderer-internal instance or visibility caches are
allowed, but they are derived from what the game passed and are never the source of truth for
game state. The engine reads no files and adds no asset or scene framework of its own. Its
format helpers (`Cubemap::from_ktx2` on bytes the consumer passes, `MeshData::generate_tangents`)
are conveniences for the upload call, not an asset pipeline.

## D8 — Web path: a three.js port gated by the same oracle

Owner decision 2026-10-31 (#10, option B). The web client gets parity through a **three.js
port** of the lighting, using three.js built-ins where they pass the gate and custom TSL/shader
chunks where they don't. Each web scenario is checked against the **same Bevy oracle
scenarios** through a headless Chromium side with the same FLIP thresholds (D3); GPU time is
advisory there. Option A (render-engine compiled to WASM/WebGPU) was held back at the time for
particles only, if three.js GPU particles could not meet the gate (a CPU-simulated three.js
side now meets it, #126). D10 widens that: the browser
is now a target of the crate itself; a smoke build ran the oracle's fixtures in Chromium WebGPU
([assessment](webgpu-browser-assessment.md), #75). Owner decision 2026-11-20 (#128): a
**consumer-facing browser build** now exists, `render-engine-web` (`web/`, its own manifest like
`oracle/`; [consumer guide](consumer-integration.md#browser-webgpu)), so the owner's games can show
the engine in the browser on WebGPU, the shooter's frames first (`web/showcase/`). It changes no
consumer: the three.js port stays the web client's path (mmorpg#80 stands) unless a WebGPU build
passes D10's adoption gate for that game, and it stays the WebGL 2 fallback of a page that offers
WebGPU ([WebGL 2 fallback](webgl2-fallback.md)).
Scope of the first step: #11.

### Browser lanes: WebGPU primary, WebGL 2 a reduced tier (#670)

Decided 2026-12-23 on the recommendation of the owner-approved plan
([asset-tooling#1290](https://github.com/moritzbrantner/asset-tooling/issues/1290), L3.4); the owner
may override it. **WebGPU is the primary browser lane; WebGL 2 (three-lighting) is an explicitly
reduced tier.**

- A new rendering feature lands natively and on WebGPU. It is ported to three-lighting only when a
  consumer asks for it on WebGL 2; otherwise it is a tier gap: an entry in `three_side::GAPS` and a
  line in the [tier list](webgl2-fallback.md#the-webgl-2-tier).
- Shading that three-lighting already draws stays in step: a change to it in the engine makes the
  same change there, so WebGL 2 frames do not go wrong. No existing feature is removed.
- A quality profile resolved on WebGL 2 reports what the tier lacks (`Degradation::Unsupported`).

This settles where features are built, not which renderer a game ships: the mmorpg web client stays
on three.js until a WebGPU build passes D10's adoption gate for it.

### As built (#11)

- **Package.** `packages/three-lighting`, published from the repository root as
  `@moritzbrantner/three-lighting` (consumers pin `github:moritzbrantner/render-engine#<commit>`,
  like 3d-lab's renderer). It targets three.js 0.186's `WebGLRenderer` (the mmorpg web client's
  renderer), so the custom parts are GLSL ES 3.0 `ShaderMaterial`s ported term for term from
  `lit.wgsl` and `tonemap.wgsl`, not TSL (TSL needs the WebGPU/node renderer).
- **Built-ins that pass:** `ShaderMaterial`, multisampled `WebGLRenderTarget`s, `DepthTexture`
  comparison sampling for the 2×2 PCF taps, three's `FullScreenQuad`, its KTX2 libraries
  (`ktx-parse`, `zstddec`) for the IBL cube maps and LUTs, and its `ACESFilmicToneMapping` (the
  same Stephen Hill fit as Bevy's, with `toneMappingExposure` 0.6 to cancel its 1/0.6).
- **Custom, because the built-ins differ from Bevy by more than the gate:**
  `MeshStandardMaterial` (Lambert instead of Burley diffuse, no multiscatter compensation, no
  specular ambient term; D3 measured Lambert alone at FLIP 0.018), three's `CSM` addon (its own
  splits and fitting; Bevy snaps cascades to texels and rounds their diameter), `PMREMGenerator`
  (its own cube-UV filtering, not Bevy's split-sum maps; the port samples the same prefiltered
  KTX2 maps as render-engine), `Fog`/`FogExp2` (view depth and a smoothstep, not distance),
  `AgXToneMapping` (an analytic fit, not Bevy's LUT), Tony McMapface (not in three.js) and the
  `Sky` addon (Preetham's analytic model, not Bevy's Hillaire LUTs).
- **Shadow pass like Bevy's pipeline:** with `EXT_clip_control` and `EXT_depth_clamp` the cascades
  render in zero-to-one clip space with rasterizer-clamped (pancaked) reverse-Z depth into
  `DEPTH_COMPONENT32F`; without them the depth is remapped and clamped per fragment. The sun-glow
  fog term samples the shadow with the view direction as normal, which sits on the edge of
  self-shadowing; only the native pipeline reproduces Bevy's result there.
- **Point and spot lights (#38)** port render-engine's passes rather than three's `PointLight`/
  `SpotLight` shadows (their own falloff, projection and filters): Bevy's clustered order (points,
  then spots, casters first, then the sun), range window, sphere-light specular and cone falloff;
  spot maps at the cascades' size, point lights in a `WebGLCubeRenderTarget` with a
  `CubeDepthTexture` (three allocates it as `DEPTH_COMPONENT24`; Bevy uses 32-bit float). Both
  render with Bevy's infinite reverse-Z projection and clipped depth; cube faces render upside
  down, because GL stores a face's NDC y = −1 in row 0 where wgpu stores +1. WebGL 2 cannot
  linearly sample a depth texture without comparison, so the local passes also write their depth
  into an R32F target that the soft-shadow (PCSS) blocker search reads. Shader macros are
  `LIT_*`: three.js rewrites `NUM_POINT_LIGHTS` and its other light counts in every shader.
- **Textured materials (#40)** port render-engine's `StandardMaterial` path into `LitMaterial`
  rather than mapping onto `MeshStandardMaterial`: per-material `LIT_*` defines select the
  textures, alpha mode, double-sided and unlit code; `tangent` and `color` are declared by the
  shader (three only declares them for its own materials), with `defaultAttributeValues` of zero
  (no tangents) and white. Masked and blended casters and double-sided ones draw their shadows
  with a per-material variant of the shadow material (base-colour alpha discard, both faces)
  instead of `scene.overrideMaterial`. The main pass sets three's opaque and transparent sorts to
  Bevy's phases (opaque, then masked, then blended back to front by object origin; three's own
  transparent sort uses the bounding-sphere centre) and draws double-sided blended meshes in one
  pass (`forceSinglePass`). Textures upload with the engine's mip chain and sampler
  (`textureFromData`).
- **Main pass upside down (#42).** WebGL stores NDC y = −1 in row 0 where wgpu stores +1, so a
  GL frame is mirrored relative to Bevy's, and so is the 4× MSAA sample pattern: silhouette
  pixels resolved a sample or two differently (`many_instances` FLIP 0.0058 / 0.0869, failing;
  `textured_props` 0.0016 / 0.0438). `Lighting.render` therefore draws the HDR pass upside down:
  it negates the camera projection's y and inverts the winding, so culling and `gl_FrontFacing`
  hold, and stores the frame top row first like wgpu; the output pass reads it back flipped,
  so consumers' canvases and targets stay upright. three derives the winding from each
  object's world matrix alone (no camera or per-pass hook; toggling `material.side` would swap
  programs and flip normals), so the pass wraps `renderer.state.setMaterial` and restores it,
  and the projection, in a `finally`. The local lights' noise reads `gl_FragCoord.xy` directly,
  which is now wgpu's. Caveat: a consumer shader that reads `gl_FragCoord.y` in the main pass
  sees it mirrored. With it, every exported scenario matches Bevy about as closely as
  render-engine does (table in the README).
- **Sky, moon and the sky's ambient light (#39)** port `src/sky.rs` and `src/shaders/sky/` term
  by term (`packages/three-lighting/src/sky.ts`, `sky-shaders.ts`). WebGL 2 has no compute shaders,
  so every LUT texel and cube texel is a fragment of a fullscreen pass that writes it at its
  `gl_FragCoord` (GL and wgpu both put row 0 at t = 0, so cube faces and LUTs need no flip);
  the medium LUTs are built on the CPU as `Rgba32Float` like Bevy's, so a sky needs
  `OES_texture_float_linear` (Bevy: `FLOAT32_FILTERABLE`) and `EXT_color_buffer_float` for the
  float targets. Where a compute pass shares work, the port keeps its arithmetic: the
  multiscattering LUT evaluates the 64 directions of a texel in one fragment and sums them in the
  workgroup's tree order; the aerial-view LUT marches its 32 slices in order, several per pass
  (one colour attachment per slice's layer of the 3D LUT, each stored in log space, beside the
  two that carry the running inscattering, throughput and last sample distance to the next pass
  in `Rgba32Float` targets; six slices and 6 passes with eight draw buffers, mmorpg#1115).
  Unlike Bevy, the port draws a LUT only when its inputs changed at all (exact comparison, so the
  image is unchanged): the transmittance LUT once, the multiscattering LUT with the ground albedo,
  the sky-view LUT with the camera position or a light, the aerial view also with the camera's
  rotation or projection. Bevy's downsampler writes each mip of
  the source cube while reading the previous one, which WebGL forbids within one texture
  (feedback loop), so each level goes through a scratch array and is copied back; the first
  level keeps Bevy's point sample (D5). The radiance and irradiance filters write a level's six
  faces side by side into an atlas in one draw, as Bevy dispatches them together, and copy them
  into the cube: one draw per face left the GPU mostly idle (three.js sky frames 8.6–9.5 ms on the
  RTX 3060 Ti, now 3.1–3.7 ms; Bevy 1.6–1.7 ms; advisory). `bitfieldReverse` is GLSL ES 3.1, so
  the Hammersley sequence reverses bits by hand. **Dual-source blending:** Bevy blends the sky as
  `inscattering + dst × transmittance`, with the per-channel transmittance as the second blend
  source where the device has `DUAL_SOURCE_BLENDING` (lavapipe and the RTX 3060 Ti do;
  render-engine follows). WebGL 2 has no second source (`WEBGL_blend_func_extended` exists in
  some browsers; three.js does not expose it), and Bevy's fallback, the mean transmittance in
  alpha, would grey the aerial perspective. The equivalent: the sky pass runs three times, each
  writing one colour channel (`colorMask`) with that channel's transmittance in alpha and the
  blend `src + dst × src alpha`, so every channel is blended once, exactly as with dual-source
  blending. A first version that multiplied by the transmittance and then added the
  inscattering in two passes rounded the HDR frame to f16 twice and scored 0.0012–0.0016 /
  ≤ 0.021; the per-channel passes score 0.0001–0.0002 / ≤ 0.0048, render-engine 0.0001 /
  ≤ 0.0022. The sky pass reads the opaque draws' depth from a `DepthTexture` that three resolves
  the MSAA depth into after each draw call (one sample per pixel, as Bevy reads the first), and
  reconstructs the distance with three's projection (three's main camera keeps standard depth,
  so "nothing drawn" is depth 1 where Bevy's reverse Z has 0). The main pass is split like
  Bevy's: opaque and masked materials, the sky, then blended (`transparent`) materials, with
  the others' `visible` cleared for each half. With the sky, the three.js side rendered every
  lighting scenario of the time; what came later is in the [tier list](webgl2-fallback.md#the-webgl-2-tier).
- **Oracle side.** `oracle --no-three` skips it; otherwise the oracle exports every lighting
  scenario the port covers (`oracle/src/three_side.rs`: scene in Bevy units plus vertex data) and
  renders them in one headless Chromium run (`oracle/three/render.mjs`, Playwright) through
  ANGLE on Vulkan, into an sRGB target like Bevy's output. On a software adapter Chromium gets
  lavapipe's ICD, the device Bevy runs on: lavapipe and SwiftShader round sRGB stores
  differently (one 8-bit step on about a sixth of the pixels, FLIP mean 0.023 on
  `sun_shadows`), so only the same device compares the shading. Each scenario reports
  `three.status`: passed, failed (fails the run) or a tier gap (`three_side::GAPS`: not rendered,
  with the missing feature and its issue). GPU time is advisory
  (`EXT_disjoint_timer_query_webgl2` over the whole `Lighting.render`, where the browser has it).
- **Browser gate for the WebGPU build (#129): yes, on CI, in Firefox on lavapipe.** The
  crate compiled to wasm32 (the WebGPU smoke, `oracle/webgpu-smoke/`) renders every oracle
  scenario in the browser and is judged against the oracle's images with the same gates:
  lighting scenarios (the glTF props and skinned figure fetched by the page included) against
  Bevy with D3's thresholds, three of them again with `Culling::GpuIndirect` (their per-view
  counts must equal native's), the D9 particle scenarios by their tiers and spawn and alive
  counts (`particles_soft`, soft particles against Bevy's `StandardMaterial` quads, included), and
  two more particle scenarios with every emitter soft against native render-engine.
  `scripts/browser-gate.sh` runs it; the CI job `browser` runs it in Playwright's Firefox (under Xvfb: without a display
  Firefox offers no WebGPU) against
  the oracle slices' images and is required by `merge-ready`. Why Firefox: its WebGPU is wgpu on
  Vulkan, so on a runner it gets lavapipe, the device Bevy and native render-engine run on there.
  Measured here with only lavapipe's ICD visible, every capture is within D3's gates and
  byte-identical or within a few pixels of native render-engine on lavapipe (the alpha-blended
  particle scenarios differ by their alive-list order, as natively). Chromium's only software
  adapter is SwiftShader, which rounds sRGB stores differently from lavapipe (the D8 finding
  above): `sun_shadows` 0.0231 / 0.0492, `textured_props` 0.0211 / 0.0509, `sky_day_cycle_noon`
  0.0186 / 0.0803 against Bevy on lavapipe, so a Chromium gate on CI would measure the device,
  not the renderer. Chromium stays in the local hardware run (`scripts/browser-hardware.sh`,
  both browsers on the GPU). GPU time in the browser stays advisory.

## D9 — Particle parity: seeded replay, then statistics

Decided in #12. Particles are random, so an image comparison only works while both sides draw the
same random numbers for the same particles. Each particle scenario (`oracle/src/particles.rs`)
therefore runs at a **fixed timestep** of exactly 1/64 s. Every age and time is a multiple of a
power of two and adds up exactly in `f32`, so a fixed lifetime ends on the same frame on both
sides. Each scenario also has a **fixed seed** and fixed capture frames. The Bevy side is
Bevy 0.20.1 with `bevy_hanabi` (D1). The spawners start only once every effect's pipelines are
ready, and the frame before the first spawn is captured as the empty background ("plate").
Each capture is judged by one of two tiers:

| Tier | Captures | Gate |
| --- | --- | --- |
| **Exact** (seeded replay) | before any particle slot is recycled (until the first particle dies) | the lighting FLIP gate (D3): mean ≤ 0.005, p99 ≤ 0.05 |
| **Statistical** | after slots are recycled | per scenario: alpha coverage, spatial histogram and colour histogram distances under the scenario's `StatThresholds` |
| **Population**, every frame | all | alive-particle count and age statistics identical per emitter and frame |

- **Why the exact tier ends at the first death.** hanabi seeds each particle's random stream
  with `pcg_hash(slot ^ spawner_seed)` (`vfx_init.wesl`). `spawner_seed` is a CPU-side value
  that changes every frame (`StdRng::seed_from_u64(previous)` from the effect's `prng_seed`), and
  `slot` is the particle's index in the effect's buffer. Until a particle dies, a frame's spawns
  take the next free slots in a fixed order. render-engine can then reproduce the slot, the
  seed chain, `pcg_hash`, `to_float01` and the order in which the init modifiers draw from the
  stream, and get the same particles. Once particles die, the update pass returns their slots
  through GPU atomics, so which new particle gets which slot depends on hanabi's thread
  scheduling. render-engine cannot reproduce that, even though Bevy happens to repeat it
  bit-for-bit on the RTX 3060 Ti and on lavapipe (`--calibrate`, "rerun" rows).
- **Blending.** Additive blending does not depend on the draw order, and hanabi draws in its
  alive-list order, which also comes from atomics. hanabi does not sort an alpha-blended
  effect's particles (only ribbons), so that order shows over a blended background, and it
  changes from run to run: a Bevy rerun of `particles_alpha` scores FLIP p99 0.037–0.065 and
  colour 0.007 against itself. Alpha-blended scenarios are therefore judged by the statistical
  tier at every capture (#14). Between effects, Bevy's transparent phase sorts hanabi's
  effects back to front by their transform, additive and alpha-blended alike (hanabi queues
  both into `Transparent3d`); render-engine does the same (#15; before it drew the additive
  emitters first, which only `smoke_and_sparks`, sparks in front of smoke, tells apart).
- **Statistics** (`ImageStats`, both images against their own plate): *alpha coverage* is the
  share of pixels where some channel changed by more than 2/255, compared as the relative
  difference. The *spatial histogram* adds up, per cell of a 16 × 9 grid, each pixel's largest
  channel change. The *colour histogram* counts covered pixels over a 4 × 4 × 4 RGB grid. Both
  histograms are normalised and compared by total-variation distance (half the L1 distance).
- **Population.** hanabi spawns on the CPU (`EffectSpawner::spawn_count`, deterministic at a fixed
  timestep), and its init pass runs before the update pass in the same frame. A particle spawned
  on frame `s` therefore has age `(k − s + 1)·dt` after frame `k` and is alive while that is below
  its lifetime (`particles::population`). The report has every emitter's spawned and alive counts
  and its mean and maximum age per frame. Reading hanabi's GPU counter back is not needed: the spawn counts and
  fixed lifetimes determine it.
- **Thresholds per scenario, from calibration.** `oracle --calibrate` runs each particle
  scenario on Bevy against itself: a rerun, eight other seeds and gravity × 1.25. The
  statistical thresholds are about 1.5× the largest distance any other seed reaches, and must
  still reject the gravity change. For `particles_fountain` at 2.0 s, seed noise reaches
  coverage 0.107, spatial 0.104 and colour 0.083, so the gate is 0.16 / 0.15 / 0.12. Gravity ×
  1.25 scores spatial 0.203, which fails. The coverage and colour distances stay within seed
  noise under that change; the spatial histogram catches it. In the exact tier, every other seed
  scores FLIP mean ≥ 0.023 and p99 ≥ 0.92, so the FLIP gate rejects any difference in the random
  stream. The numbers are the same on the RTX 3060 Ti and on lavapipe to three decimals.
  `particles_100k` (#14): seed noise at 3.0 s reaches 0.0041 / 0.0146 / 0.0119, so the gate is
  0.006 / 0.022 / 0.018; gravity × 1.25 scores 0.072 / 0.173 / 0.134. `particles_alpha`: seed
  noise over both captures reaches 0.042 / 0.046 / 0.064, so the gate is 0.065 / 0.07 / 0.095;
  buoyancy × 1.25 scores coverage 0.087 at 1.0 s and 0.139 / spatial 0.087 at 3.0 s.
  `particles_textured` (#15): seed noise at 2.5 s reaches 0.061 / 0.068 / 0.074, so the gate is
  0.092 / 0.10 / 0.11. Gravity × 1.25 scores 0.028 / 0.064 / 0.022 there, inside seed noise (the
  sparks' arcs move by a few pixels), so here the exact capture is what rejects it (FLIP mean
  0.0155, p99 0.53; other seeds ≥ 0.019 / 0.57). `smoke_and_sparks` (#15): seed noise over both
  captures reaches 0.061 / 0.090 / 0.061, so the gate is 0.09 / 0.135 / 0.09; gravity and
  buoyancy × 1.25 score spatial 0.160 at 1.0 s.
- **Engine side.** `render_engine::particles` replays hanabi step by step. On the CPU
  (`World::step_particles`): `EffectSpawner::tick` for the spawn count, and the effect seed set
  to `prng_seed` when the emitter is added and advanced by `StdRng::seed_from_u64(seed).random()`
  after every step, active or not. On the GPU (#14, `particle_sim.wgsl`, one compute pass per
  step for all emitters, which share one slot pool like hanabi's slabs): `init`, one thread per
  spawn, takes the slot in dead-stack row `alive + i` (`dead_index` starts as `0, 1, 2, …`),
  then `pcg_hash(row ^ seed)` (below), `frand`/`frand3`/`frand4` and the init modifiers in
  their listed order; `prepare` caps the alive counts at capacity and writes the update dispatch and the draw
  arguments; `update`, one thread per alive particle, ages, reaps, does `v += a·dt` and
  `p += v·dt` (the particles just spawned included), returns a dead slot at the decremented
  alive count through an atomic and appends a survivor to the next alive list through another,
  writing its quad (size and colour over life, the flipbook's sprite index, the velocity) for
  the render pass. Each emitter is one
  indirect draw. Like hanabi, which slot a recycled spawn takes then depends on the atomics.
  Unlike hanabi, the stream is seeded by the spawn's dead-stack row, `pcg_hash(row ^ seed)`
  (#289): the row equals hanabi's slot until slots are recycled, so the exact tier is
  unchanged, and after that a spawn no longer depends on the atomics' order, which other
  emitters' work in the same dispatches shifts (mmorpg's lake mist looked thinner once idle
  ambient-life emitters joined its steps).
  hanabi compiles an effect, and sets its seed, on app update 1, so the Bevy side reports the
  update on which its spawners started (`first_spawn_update`). The engine side adds its emitters
  inactive and steps them `first_spawn_update − 1` times before activating them, so both seed
  chains are at the same link on the first spawn. With the chain off by one step,
  `particles_fountain@t0500` scores FLIP mean 0.024 and p99 0.94, so the gate checks the chain.
  Particles are drawn in the main pass after the blended instances, as hanabi's quads (the
  unit quad, 4× MSAA, depth tested but not written), all emitters back to front. The render
  modifiers follow hanabi's generated code: `OrientModifier` (`ParallelCameraDepthPlane`, or
  `AlongVelocity`: x along the velocity, y = view ray × x), the size over life as an (x, y)
  pair, `FlipbookModifier`'s uv offset (`(ij + uv) · 1/grid`, the scale computed on the CPU),
  then in the fragment stage `ParticleTextureModifier` (its three sample mappings, the
  texture's own sampler) and `RoundModifier`'s mask. hanabi leaves the sprite index to the
  effect; render-engine's flipbook runs once over the particle's life, `i32(age / lifetime ·
  frames)` after the age step, which the oracle gives hanabi as a `SetAttributeModifier
  (SPRITE_INDEX)` in the update pass.
- **Lighting, fog and soft particles: out of scope** (#15). At the pinned `d277555d4a`,
  hanabi's render pass (`vfx_render.wesl`) binds only the view, the simulation parameters, the
  particle buffers and the effect's own material textures. It reads no light, shadow,
  environment or fog data, and no built-in modifier shades a particle: `RenderContext::
  needs_normal` exists ("for lighting effects") but nothing sets it, and the README's feature list
  has no lighting entry. Bevy's `DistanceFog` lives in `bevy_pbr`'s mesh shaders, which hanabi
  does not use, so particles are not fogged, and Bevy's exposure (applied in those shaders) does
  not scale them either. There is no soft-particle (depth fade) modifier: the pass cannot reach
  the view's depth or prepass textures (a material slot takes an asset `Image`, and the
  fragment stage has no frag-coord expression), so particles meet geometry with the hard edge of
  the depth test (`smoke_and_sparks` shows it where the smoke meets the ground and the box).
  Collision with the depth buffer is unchecked on the README's roadmap. render-engine therefore
  renders particles unlit, unfogged and without depth fade by default, like its oracle; the lit
  set around `particles_textured` and `smoke_and_sparks` (sun with a shadow cascade, ambient
  light, a point light) lights the geometry only. hanabi v0.20.0 (the pinned commit) still has
  none of the three.
- **Opt-in beyond hanabi** (owner decision 2026-11-10, after the asset-kit renders of #82 showed
  hard edges on terrain, smoke glowing at night and particles unfogged in fog). Soft, lit and
  fogged particles are built as opt-in emitter options; every default stays hanabi parity, so
  the particle scenarios above are unchanged. Lit and fogged particles are gated against Bevy
  `StandardMaterial` camera-facing quads (#84, `particles_lit_fog`). Soft particles have no Bevy
  counterpart; they are checked by engine tests, the kit scenes and, since #130,
  `particles_soft` (below):
  - **Soft particles** (#83, `Emitter::depth_fade`): over the last `depth_fade` metres of view
    distance in front of the opaque scene, alpha is scaled by `clamp((scene − particle) /
    depth_fade, 0, 1)`, with the scene's distance from sample 0 of the multisampled depth
    (reverse-Z infinite: distance = near / depth; depth 0 is infinitely far). The particles
    of a frame with a soft emitter draw in a pass of their own after the main pass, with the
    depth target attached read-only and bound as a texture; a frame without one keeps them in
    the main pass and renders as before. **Oracle** (#130): `particles_soft` puts lit and unlit,
    alpha and additive puffs into the lit set's ground and in front of its boxes, beside a hard
    control and a puff with nothing behind it, as `Reference::StandardQuads`. The Bevy side
    extends each soft quad's `StandardMaterial` (`ExtendedMaterial`, `oracle/src/soft_quad.wesl`)
    with the same fade, read from sample 0 of a depth prepass, on the base colour's alpha
    before `pbr.wesl`'s lighting (emissive light is zero, so this equals fading after shading).
    The reference is thus the engine's formula on Bevy's shading, depth and blending, not a Bevy
    feature. Both captures are exact: on the RTX 3060 Ti render-engine scores FLIP mean 0.0000
    and p99 0.0006, the three.js side p99 ≤ 0.0011 (lavapipe: 0.0000 and ≤ 0.0001); the
    three.js side with the fade switched off scores mean 0.0057–0.0063 and p99 0.22–0.26 and
    fails. `--calibrate` gives 0 for every variant: there are no random draws and no gravity.
    GPU time is 0.138 ms against Bevy's 0.265 ms.
  - **Lit and fogged particles** (#84, `Emitter::lighting`, `Emitter::fog`): a lit particle is
    shaded as a Bevy `StandardMaterial` on its camera-facing quad. Its base colour is the
    particle's colour after its texture, its roughness, metallic and reflectance come from
    `ParticleLighting`, and its normal is the quad's, turned towards the camera.
    `lit.wgsl`'s `lit_radiance` shades it, so the lights, sun shadows, ambient and environment
    light and the exposure are those of lit geometry. The fragment stage does not use the
    clustered light lookup. A fogged particle, lit or not, goes through `apply_fog` like Bevy's
    `main_pass_post_lighting_processing`, alpha kept. Like Bevy's unlit `StandardMaterial`, an
    unlit particle is not exposed. These emitters draw with pipelines compiled from
    `lit.wgsl`, `particles.wgsl` (its groups moved to 2 and 3) and `particles_shaded.wgsl`.
    The pipelines bind the lit pass's frame and lighting groups; unlit, unfogged emitters keep
    hanabi's shader. **Oracle:** `particles_lit_fog` runs in the lit set under exponential fog
    with sun inscattering (`Reference::StandardQuads`). On the Bevy side hanabi does not run.
    Instead Bevy draws each particle's state (`particles::quad_states`) as a unit `Rectangle`
    with its own `StandardMaterial`. That material is lit or unlit, sets `fog_enabled` per
    emitter, uses `AlphaMode::Blend` or `Add`, has `NotShadowCaster`, and takes the camera's
    rotation. The states come from the emitters without random draws: one puff per emitter,
    spawned on frame 1 at a fixed position and velocity, stepped like the engine's update pass.
    Both sides therefore draw the same particles, and they sort the emitters by the same
    positions, so every capture is in the exact tier (the FLIP gate). The gate is on the
    shading alone; the hanabi scenarios gate the simulation. GPU time compares render-engine's
    simulation plus rendering with Bevy's rendering of the quads, since hanabi has nothing to
    simulate. On the RTX 3060 Ti and on lavapipe both captures score FLIP mean 0.0000 and p99
    ≤ 0.0009. Rendering the same particles unlit scores mean 0.0067–0.0103 and p99 0.26–0.28;
    rendering them unfogged scores mean 0.0038–0.0060 and p99 0.12–0.13. Both fail the gate.
    `--calibrate` gives 0 for a rerun and for every other seed, since there are no random
    draws. Gravity × 1.25 moves the puffs by 1.6 mm at 0.5 s, which passes (p99 0.022). At
    2.5 s it fails with p99 0.20. GPU time is 0.151 ms against Bevy's 0.274 ms.
- **Consumer-fed particles and triggered bursts** (#86). Particles whose state comes from the
  game (physics debris, server-authoritative projectiles) or whose timing does (impacts) go
  through two `World` calls, so render-engine never depends on a physics engine or a network
  layer. `World::set_particles` replaces an emitter's particles with plain `ParticleState`s in
  world space (position, velocity, age, lifetime, size, colour). It writes them into the
  emitter's slots `0..n` with the dead stack, the alive list the next step reads, the counters
  and the quads, so the next frame draws them through the emitter's render modifiers, and later
  steps animate them cosmetically like spawned particles. `World::burst(id, count,
  world_from_emitter)` queues a burst for the next step. Each burst is an extra entry of the
  step, with its own transform, right before the emitter's spawner entry; only that last entry
  ages and moves the emitter's particles. A burst's spawns take the dead-stack rows after the
  earlier entries' (`row_offset`) and use the step's seed, so a burst on an inactive emitter
  draws hanabi's `SpawnerSettings::once` stream exactly.
  **Oracle:** `particles_snapshot` is `particles_fountain` under another seed, with Bevy
  running hanabi as there. render-engine triggers the burst on frame 1 (`Driver::Trigger`). It
  draws the fountain from snapshots (`Driver::Snapshot`): the oracle replays hanabi's effect on
  the CPU (`particles::Emitter::replay`, from Bevy's spawn counts and the seed chain) as a game
  would hand its states over, and sets them after every step. Both captures (0.5 s and 1.0 s,
  before the first death) are in the exact tier and score FLIP mean 0.0000 and p99 0.0000 on the
  RTX 3060 Ti and on lavapipe. A replay seeded one bit off scores mean 0.0058 and 0.0091, p99
  0.031 and 0.40, which fails. GPU time is 0.067 ms against Bevy's 0.164 ms.
- **Velocity cones** (#87). asset-tooling's burst presets throw particles in a cone
  (`direction`, half-angle `spread` in radians, `speed: [min, max]`); hanabi has no cone
  modifier. `InitModifier::VelocityCone` draws, from the particle's stream in this order, the
  polar angle's cosine `c = 1 − frand()·(1 − cos spread)` (uniform over the cone's solid
  angle), the azimuth `φ = frand()·τ` and the speed, and sets `v = (t₁·sin θ cos φ + t₂·sin θ
  sin φ + d·c)·speed`, with `(t₁, t₂)` glam's `any_orthonormal_pair` around the unit axis `d`.
  **Oracle:** `particles_cone` gives hanabi the same velocity as a `SetAttributeModifier
  (VELOCITY)` expression (three `rand(Float)`, the basis as literals; hanabi evaluates a binary
  expression's left operand first and stores each `rand` once, so it draws in the same order).
  Three bursts (spread 1.1 straight up, 1.4 sideways and away from the camera, 2.6 over more
  than a hemisphere) and a narrow jet (0.35, 512 a second). At 0.5 s (exact tier) both sides
  score FLIP mean 0.0000 and p99 0.0000 on the RTX 3060 Ti; every other seed scores mean ≥
  0.062 and p99 ≥ 0.979, gravity × 1.25 mean 0.054 and p99 0.978. At 2.5 s seed noise reaches
  coverage 0.0152, spatial 0.0555 and colour 0.0395, so the gate is 0.023 / 0.083 / 0.06;
  gravity × 1.25 scores 0.082 / 0.202 / 0.066. GPU time is 0.080 ms against Bevy's 0.173 ms.
- **Recycling in practice.** On the RTX 3060 Ti and on lavapipe, both sides' atomics happen to
  recycle slots in the same order for `particles_fountain` and `particles_100k`, so their late
  captures also match nearly exactly (FLIP mean ≤ 0.0002, statistics 0.000). The statistical
  tier still gates them, since other GPUs or scenarios need not schedule the same way.
- **GPU time** of a particle scenario covers simulation plus rendering on both sides, in steady
  state after the last capture. render-engine: each timed frame steps the world (its compute
  pass is timed like any other pass) and renders. Bevy: the frames after the last capture (300
  locally), the median of the top-level render diagnostic spans plus the median of hanabi's
  compute work. hanabi writes no timestamps of its own and records all its compute passes in one
  system of Bevy's `RenderGraph` schedule (`bevy_hanabi::render::simulate`), so the oracle adds
  a system right before and one right after it that each write a timestamp into their command
  encoder (`bevy_side::HanabiTimer`, found by system name, which needs Bevy's `debug`
  feature); Bevy submits the encoders in system order. Rounds alternate as for lighting, each
  side keeping its fastest, and the local gate applies as for lighting.
- **Web (three.js) side** (#126). `packages/three-lighting/src/particles.ts` runs render-engine's
  emitters on WebGL 2 for the WebGL 2 fallback: a CPU simulation that replays the engine's GPU
  one (the spawner, the seed chain with its ChaCha12 `StdRng`, `pcg_hash` streams, the dead-slot
  stack and the init and update passes, pinned to each other by test vectors on both sides) and
  instanced quads in `Lighting`'s HDR pass. The oracle exports each `Reference::Hanabi` scenario
  with the engine's own emitter descriptions (`three_side::export_particles`), drives them as it
  drives render-engine, and judges them by the same tiers and counts. Every hanabi scenario
  passes. Lit and fogged emitters (#130) shade through `LitMaterial`'s fragment stage
  (`litShading`) with their own `main`, as `particles_shaded.wgsl` follows `lit.wgsl`; soft ones
  read the opaque draws' depth, which `Lighting` resolves after them (WebGL 2 cannot sample the
  multisampled depth), so a frame with one splits its main pass like a frame with a sky.
  `particles_lit_fog` and `particles_soft` pass on this side too.
  Its update runs in alive-list order, one valid order of the engine's atomics, so with the
  engine and Bevy recycling slots in the same order (above) its late captures match too.

## D10 — Direction: a Rust-first wgpu/WebGPU renderer, adopted on evidence

Owner decision 2026-11-08 (#70). render-engine develops as a **Rust-first, wgpu/WebGPU rendering
library for native and browser targets**. Near term it complements mature renderers; long term it
may become an independent backend for several games, if consumer evidence supports adoption. It
stays rendering-only (D7), and D1–D9 stand as updated here: Bevy remains the oracle.

- **Lighting architecture.** Forward+ (clustered lighting) is the initial preference. It must not
  make deferred or hybrid alternatives impossible, so the consumer API keeps describing surfaces
  and lights, not a shading technique.
- **GPU-driven rendering.** Selective: adopted where the measured benefit exceeds its overhead,
  with a suitable reference or fallback path retained.
- **No mandatory migration.** No game has to move to this renderer, the mmorpg included, and
  adopting it does not bring a duplicate asset or scene framework.

### Agreed strategy versus what is implemented

| Item | Status |
| --- | --- |
| Forward pass, every point and spot light evaluated for every fragment | **Implemented**, the reference path for light assignment (`LightAssignment::PerFragment`) and the fallback where clustering is unsupported |
| CPU frustum culling per view, instanced draws from the per-frame instance list | **Implemented**, the reference path; contracts in [consumer integration](consumer-integration.md#work-contracts) |
| Retained instances (Bevy's retained render world) | **Implemented** ([#95](https://github.com/moritzbrantner/render-engine/issues/95)): `World::add_instance` keeps instances across frames and each viewport writes only the changed ones, beside the listed path, with the same image. On Greyhaven it takes `prepare` from about 3.1 to 1.4 ms and the upload from 4.2 to 1.0 MB a frame; the game's adoption is [mmorpg#728](https://github.com/moenarch-games/mmorpg/issues/728). |
| Compute simulation and indirect draws for particles | **Implemented**, for particles only |
| three.js port for the web client | **Implemented** (D8) |
| Two-phase Hi-Z occlusion culling | **Not adopted**: a negative result ([#59](https://github.com/moritzbrantner/render-engine/issues/59), [experiment](occlusion-experiment.md)) |
| Forward+ clustered lighting | **Implemented, the default** (stage 4; owner decision 2026-11-11, [#94](https://github.com/moritzbrantner/render-engine/issues/94)): `LightAssignment::Clustered` is byte-identical to the per-fragment reference on every tested scene ([experiment](forward-plus-experiment.md), [#72](https://github.com/moritzbrantner/render-engine/issues/72)), and on the mmorpg's Greyhaven frames (13 point lights, [baseline](greyhaven-baseline.md)) it cut 2.7–6.4 ms of GPU time per frame on an RTX 3060 Ti with no measurable `prepare` change. Every oracle lighting scenario now gates the clustered path, `many_lights` with 64 local lights; `LightAssignment::PerFragment` stays the reference and the fallback where a device lacks the fourth bind group or storage buffers. |
| GPU-driven visibility and indirect draws for meshes | **Not adopted as default** ([experiment](gpu-driven-experiment.md), [#71](https://github.com/moritzbrantner/render-engine/issues/71)): an opt-in, experimental `Culling::GpuIndirect` path reproduces the reference path's images on the tested scenes (byte-identical) and saves `prepare` CPU (0.44–0.64 ms at 22.4k instances) but makes draw-bound scenes slower. Stage 1 result; needs consumer evidence to go further. |
| render-engine in the browser (WASM/WebGPU) | **The primary browser lane; browser build implemented, adopted by no game.** New rendering features land natively and here; WebGL 2 is an explicitly reduced tier that gets them when a consumer asks ([D8](#browser-lanes-webgpu-primary-webgl-2-a-reduced-tier-670), [#670](https://github.com/moritzbrantner/render-engine/issues/670), [tier list](webgl2-fallback.md#the-webgl-2-tier)). The build ([#128](https://github.com/moritzbrantner/render-engine/issues/128), owner decision 2026-11-20, after the [assessment](webgpu-browser-assessment.md) of [#75](https://github.com/moritzbrantner/render-engine/issues/75)): `render-engine-web` (`web/`) gives a page the canvas surface, the device, a frame loop and device-loss recovery around the unchanged `Renderer`; its showcase renders the shooter's frames live. On the RTX 3060 Ti in Playwright's Chromium 159 and Firefox 159, 8 showcase views per browser are byte-identical to native render-engine (FLIP 0), GPU time is within 13 % of native, `prepare` 1.3–1.5× native in Chromium and 3–4× in Firefox (wasm32, no SIMD or threads), the first frame is drawn 0.41–0.44 s (Chromium) and 0.57–0.58 s (Firefox) after navigation, and the page loads 0.67 MB gzip (the #75 smoke: 2.34 MB). Device loss recovers in both; Firefox then stops serving the page animation frames (unexplained). Numbers in the [consumer guide](consumer-integration.md#browser-webgpu). Since [#129](https://github.com/moritzbrantner/render-engine/issues/129) every oracle scenario runs in the browser against Bevy with D3's gates (glTF and skinned content fetched by the page, `many_lights` on the clustered path, `Culling::GpuIndirect`, every D9 particle scenario, soft particles), the diagnostic readbacks are async, and CI gates it in Firefox on lavapipe (D8). A real consumer's frame is not covered in the browser; adoption by a game is its own D10 step. At the scale of one ([#172](https://github.com/moritzbrantner/render-engine/issues/172): a synthetic scene of mmorpg's Greyhaven counts, 22 000 instances in 5 views, 2 900 draws) the main thread spends 2.1–2.3 ms a frame in Chromium and 2.6 ms in Firefox on `prepare`, `encode` and `submit` (native 2.4 ms; 11 500 calls since [#174](https://github.com/moritzbrantner/render-engine/issues/174)), and frames submitted back to back take 2.5–2.8 and 3.3 ms each (native 2.5 ms), where mmorpg's three.js frame spends 8–15 ms of the main thread in its `render` phase ([assessment](webgpu-browser-assessment.md#at-the-scale-of-a-game-frame-172)). Without WebGPU a page falls back to the three.js port on WebGL 2 (`selectBackend`, [WebGL 2 fallback](webgl2-fallback.md)): wgpu's WebGL 2 backend cannot run the renderer (storage buffers, compute, cube-array and multisampled depth textures), and porting it there would be a second renderer. The scene is still composed once: a wasm consumer builds its `World` on a device or mirrored (`World::mirrored`), which three-lighting draws on WebGL 2 ([#551](https://github.com/moritzbrantner/render-engine/issues/551), [one World on WebGL 2](consumer-integration.md#one-world-on-webgl-2-551)). |
| Deferred or hybrid rendering | **Not planned**; kept possible, needs its own evidence and issue |
| Independent backend for several games | **Long-term possibility**, decided at stage 4 below |

### Staged adoption

| Stage | What it is | It moves on when |
| --- | --- | --- |
| 0. Reference path | Today's renderer and oracle. It stays as the baseline and the fallback. | A bounded experiment has a specific bottleneck to test. |
| 1. Bounded experiment | The smallest opt-in prototype, compared with stage 0 on identical content, without changing game data (#71, #72). | Its report covers every evidence row below. A negative result ends it, and is a valid outcome. |
| 2. Opt-in renderer path | Its own implementation issue. Stage 0 stays available. | It passes the oracle, updates the work contracts and has a defined behaviour where a feature is missing. |
| 3. Consumer pilot | A real consumer enables it on its own workload, by its own choice. | It shows the gain there, at an integration cost that consumer accepts. |
| 4. Default path or independent backend | Changing a default, or offering the engine as a backend to more games. | An owner decision on independent consumer evidence, recorded here. |

### Evidence

Every stage from 1 on reports each row, per target it claims:

| Evidence | What is measured |
| --- | --- |
| Correctness | FLIP against Bevy with the D3 thresholds; where Bevy has no like-for-like path, the same thresholds against the reference path. Includes silhouettes, near-plane crossings, shadows, mutation and removal, camera cuts and overflow cases. |
| GPU frame cost | D3's timestamp protocol on a hardware adapter at equal output, with the new path's own passes (compute, compaction, cluster assignment) attributed separately. |
| CPU frame cost | `prepare`, `encode` and submission on the same hardware, and the frame of the consumer that claims the gain. |
| Memory | GPU buffers and textures added at their high-water mark, and retained CPU state. |
| Work counts | `viewport.work()` and `world.work()`, with [the contracts](consumer-integration.md#work-contracts) and `tests/work.rs` updated for any change of class ([#61](https://github.com/moritzbrantner/render-engine/issues/61)). |
| Consumer integration complexity | From a real consumer: what code changes, what new data it must supply, whether the D7 boundary holds, and whether it can turn the path off. |
| Native and browser features | Which [adapter features and limits](consumer-integration.md#native-and-browser-targets) it needs, and its fallback where they are absent. |

A path is adopted only if it improves on the reference on a representative consumer workload
after its own overhead, with no regression in the other rows. Beyond D3's gates no number is set
in advance: each experiment reports its crossover. Measure the bottleneck the target actually has.
On native, #59 found Hi-Z removed 93 % of the camera's vertex work and still never beat the
no-prepass path. In the browser,
[mmorpg#615](https://github.com/moenarch-games/mmorpg/issues/615) found Greyhaven bound by CPU
draw-call submission, so 15 % fewer shadow triangles did not raise the frame rate.

The first real-consumer numbers are in the [Greyhaven baseline](greyhaven-baseline.md) (#74),
now split into `prepare`, `encode` and GPU passes. On those frames the clustered path (#72) cuts
the GPU frame by 32 to 50 % with 13 point lights, so it has consumer evidence for stage 2
([#94](https://github.com/moritzbrantner/render-engine/issues/94), the owner's decision). GPU
culling (#71) does not beat the CPU path there, as #59 found for Hi-Z.

## Standing rules

- **Experimental API:** pick the cleanest API for the consumers; no deprecation windows, shims or
  back-compat layers.
- **Lean harness:** no attestation, fingerprints or evidence packaging; the oracle prints a table,
  writes the PNGs, the FLIP heat map and `report.json`.
- **Free sources only:** HDRIs and textures used by scenarios are CC0 (e.g. Poly Haven).
