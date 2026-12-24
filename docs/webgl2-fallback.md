# WebGL 2 fallback in the browser

What a page does when browser WebGPU is unavailable: it falls back to the three.js port on
WebGL 2 (`packages/three-lighting`, D8), an explicitly [reduced tier](#the-webgl-2-tier), and shows an error naming both reasons when neither
starts. render-engine's own wgpu renderer is **not** run on wgpu's WebGL 2 backend; the probe
below shows why. Native rendering is unchanged, and no engine code changed for this.

## Result

- **wgpu 30's WebGL 2 backend cannot run the existing renderer** without a second binding model:
  storage buffers in the vertex and fragment stages, a cube-array texture, 11 compute pipelines,
  indirect buffers and a sampled multisampled depth texture, the last of which aborts the wasm
  module. Working around them is a renderer rewrite, so it was not attempted.
- **The fallback is `three-lighting`**, which already is the WebGL 2 port of `lit.wgsl`,
  `tonemap.wgsl` and the sky passes, gated against the same Bevy scenarios on CI (D8)
  except those of its [tier gaps](#not-drawn) (`three_side::GAPS`). No second renderer was written.
- **Backend selection** is `selectBackend` in `packages/three-lighting/src/backend.ts`
  (`@moritzbrantner/three-lighting/backend`): WebGPU first, then WebGL 2, then
  `NoGraphicsBackendError`. A backend whose initialiser throws falls through to the next one.
- In headless Chromium and Firefox, the WebGL 2 frames of `sun_shadows` and `textured_props`
  (textured glTF props, sun shadows, a blended sphere) are within D3's gates against Bevy (FLIP
  p99 ≤ 0.0010), on lavapipe and on an RTX 3060 Ti with Bevy on the same GPU.
- With Bevy on the same hardware GPU, 41 of the fallback's 45 frames differ from Bevy's in at
  most 0.27 % of pixels, and in almost none by more than one 8-bit step. The other four are
  the alpha-blended particle captures, whose draw order is the GPU's (D9's statistical tier). The rounding offset and the sky and foliage
  differences measured on the Intel Arc were the mismatched GPUs, not the port
  ([below](#on-a-hardware-gpu-rtx-3060-ti)).

## Feasibility: render-engine on wgpu's WebGL 2 backend

`oracle/webgpu-smoke` has a `probe` mode: wgpu with only `Backends::GL` (the `webgl` feature, in
the smoke's manifest only), an adapter from a canvas, a device with the adapter's own limits
(`Limits::default()` is refused: WebGPU's compute and storage limits are above WebGL 2's zero),
then `Renderer::new` and one `sun_shadows` frame with every validation error collected:

```sh
node oracle/webgpu-smoke/run.mjs target/oracle probe sun_shadows
```

Adapter: `Gl`, ANGLE on llvmpipe (OpenGL ES 3.2), Chromium 159 headless shell. Its limits:
0 storage buffers and storage textures per stage, 0 compute workgroups, 16 sampled textures per
stage, 64 KiB uniform bindings. Downlevel flags it lacks include `COMPUTE_SHADERS`,
`VERTEX_STORAGE`, `FRAGMENT_STORAGE`, `INDIRECT_EXECUTION`, `CUBE_ARRAY_TEXTURES`,
`VIEW_FORMATS`, `SURFACE_VIEW_FORMATS` and `DEPTH_BIAS_CLAMP`.

| Engine use | Error on WebGL 2 | What running it there would take |
| --- | --- | --- |
| Point-light shadows: `texture_depth_cube_array` in `lit.wgsl` and the shaded particles | `CUBE_ARRAY_TEXTURES` required | One cube per light, or an atlas: new bindings and shadow sampling |
| Instances, visible indices and joint matrices in storage buffers (group 0, vertex stage) | `VERTEX_STORAGE` required | Instance data as vertex attributes or uniform arrays, joints in a texture: every lit and shadow pipeline and `prepare` |
| The light list in a fragment storage buffer (group 1) | 0 fragment storage buffers | A fixed-size uniform array |
| Sky LUTs (4), environment filter (4), particle simulation (3) | `COMPUTE_SHADERS` required, at `Renderer::new` | Fragment-pass versions of the sky, a CPU particle simulation |
| Particle counters and indirect args | `INDIRECT_EXECUTION` required | Direct draws with CPU counts |
| The 4× MSAA depth, sampled by the sky pass | **Aborts the module** in glow (`texStorage2DMultisample` is ES 3.1) | A resolved depth copy |
| The sRGB view of an `rgba8unorm` canvas | `VIEW_FORMATS` absent (not reached) | A different presentation path |

Every row is a renderer-wide change: together, a second backend of the renderer. Each of them
is something `three-lighting` already does in GLSL ES 3.0 (point lights in their own cube
targets, PCSS through an R32F depth copy, the sky's LUTs in fragment passes; D8).

## Backend selection

```js
import { selectBackend, NoGraphicsBackendError } from '@moritzbrantner/three-lighting/backend';

try {
  const { backend, value, attempts } = await selectBackend({
    webgpu: async () => startEngine(canvas), // render-engine compiled to wasm
    webgl2: async () => startThreeLighting(canvas), // WebGLRenderer + Lighting
  });
  // attempts: [{ backend, reason }] for what failed before `backend`
} catch (e) {
  if (e instanceof NoGraphicsBackendError) showError(e.message); // names both reasons
  else throw e;
}
```

- **Probe, then initialise.** WebGPU needs `navigator.gpu` and an adapter (it is not kept: wgpu
  requests its own). WebGL 2 needs a context with `EXT_color_buffer_float` (the port's half-float
  HDR targets); the probe context is released. A sky also needs `OES_texture_float_linear`.
- **Initialisation failures fall through**: an initialiser that throws (device creation, pipeline
  validation, a scene the build cannot load) is recorded and the next backend is tried.
- **`backends`** restricts and orders the candidates, e.g. from a page's `?backend=webgl2`.
- The module imports nothing, so a page decides before loading the wasm or three.js. It does not
  handle device or context loss after start.

`oracle/webgpu-smoke`'s `select` mode is the page that uses it: WebGPU renders the scenario with
the wasm build, WebGL 2 with the oracle's own three.js scene module (`oracle/three/scene.js`, from
the scenario's export), and with neither the page shows the error.

## The WebGL 2 tier

**WebGPU is the primary browser lane and WebGL 2 an explicitly reduced tier** (decision
[D8](technical-decisions.md#browser-lanes-webgpu-primary-webgl-2-a-reduced-tier-670), #670). A new
rendering feature lands natively and on WebGPU. It is ported to three-lighting only when a consumer
asks for it on WebGL 2; otherwise it is a tier gap: an entry in `three_side::GAPS`
(`oracle/src/three_side.rs`) and a line under [Not drawn](#not-drawn). Shading the tier already
draws stays in step with the engine's.

The lists below follow the rows of the [engine map](engine-map.md).

### Drawn

Every oracle scenario that belongs to no gap passes against Bevy on this side
([consumer guide](consumer-integration.md#web-client-threejs)).

- **Lights and shadows:** sun cascades, the moon, point and spot lights with PCSS, image-based and
  ambient light, the sky and day cycle, cloud shadows.
- **Air and output:** distance fog, height fog with mist, tone mapping, colour grading and
  debanding, 4× MSAA or temporal anti-aliasing.
- **Materials:** every `StandardMaterial` field, among them textures on two UV sets, object-space
  normal maps, parallax mapping and its depth offset, depth bias, alpha-to-coverage, translucency,
  back-face normals, card fade, crown volume, impostors, layered surfaces, non-repetitive
  sampling, detail normals, moss, wetness, wear, baked occlusion, specular anti-aliasing and wind.
- **Water:** the surface from above with waves, foam, caustics and currents, reflecting the
  environment.
- **Content:** skinned meshes, instances with tint and dither fade, procedural grass with its
  scatter and trampling, particles (lit, fogged and soft ones too), asset-tooling's kits.
- **Mirrored `World`** (#551, [below](#one-world-for-both-lanes-551)): all of the above except
  particle emitters, which `World::add_emitter` refuses there; a page draws them with
  `ParticleEmitter`. The consumer guide lists
  [each call it covers and what it does not](consumer-integration.md#one-world-on-webgl-2-551).

### Not drawn

Each row is an entry in `three_side::GAPS`. A quality profile resolved against
`webgl2Capabilities` reports all but the last two as degradations, in Rust and in JavaScript:
`noLightShafts` where the profile asks for shafts, `unsupported` with the feature's name for the
others.

| Feature | Effect on the WebGL 2 frame | Reported by |
| --- | --- | --- |
| HDR bloom (#233, [bloom](bloom.md)) | Bright emissive surfaces have no glow around them. | `bloomSupport`, `Capabilities.bloom` |
| Screen-space ambient occlusion (#232, [ambient occlusion](ssao.md)) | Creases and contacts are not darkened; baked occlusion maps still apply. WebGL 2 has no compute or storage textures. | `ambientOcclusionSupport`, `Capabilities.ambientOcclusion` |
| Local water reflections (#228, [water](water.md#local-reflections-228)), with their hidden-plane skipping (#301) and coarser levels (#294) | Water reflects the environment only, as on render-engine's low tier: no banks, trees or buildings in it. | `waterReflectionSupport`, `Capabilities.waterReflections` |
| Underwater view (#230, [water](water.md#underwater-230)) | Water is drawn from above only: no surface from below, no murk around a submerged camera, and blended draws and particles over it are unattenuated. | `underwaterSupport`, `Capabilities.underwater` |
| Light shafts (#279, [fog](fog.md)) | The height fog's sun glow stays analytic: trees and walls cut no shafts into it. | `Capabilities.lightShafts` |
| Dynamic render resolution (#203, [consumer guide](consumer-integration.md#dynamic-render-resolution-203)) | The scene is always drawn at the output's resolution; a page that needs it cheaper lowers its renderer's pixel ratio. | `Capabilities.renderScale` |
| HUD overlay (#101, `Scene::overlay`) | No overlay quads: a page draws its HUD in CSS over the canvas. | `Capabilities.overlay` |
| Dithered shadows of fading instances (#277) | An instance in a dither fade casts its whole shadow until it is gone. | This list |
| Irradiance volumes (#669, [consumer guide](consumer-integration.md#irradiance-volumes-669)) | Interiors and caves keep the environment's diffuse light, as outdoors. The voxels are a storage buffer, which WebGL 2 has not. | This list |

### Drawn by another path

WebGL 2 has no compute, storage buffers or indirect draws, so these take a path of their own. They
change what a frame costs, and its image only where the row says so.

| Engine path | On WebGL 2 |
| --- | --- |
| Light assignment | Every point and spot light for every fragment, the engine's reference path (`LightAssignment::PerFragment`). No clustering. |
| Shadowed local lights | At most four point and four spot lights cast shadows, the nearest to the camera first; the others light the scene without them. |
| Mist grid (#301) | Every fragment integrates the mist volumes, the engine's reference path. |
| Masked depth prepass (#327) | None: hidden cut-out fragments may be shaded. |
| Layered surfaces' texture arrays | WebGL 2 builds a mirrored world's mips by box filtering, not from the consumer's own levels. |
| Virtual geometry and compact vertices (#165) | Cluster meshes draw at their source clusters, compact meshes at full precision. |
| Persistent pipeline cache (#391), hardware calibration (#211) | None: the browser caches programs, and there is no GPU path to choose. `Lighting.prepare` compiles ahead. |
| Culling | CPU: three.js frustum culling, plus `culling.js` per shadow view for instanced meshes. No `Culling::GpuIndirect`. |
| Particles | CPU-simulated: `ParticleEmitter` replays the engine's emitters on the CPU and draws instanced quads (#126); every bevy_hanabi scenario passes against Bevy, and so do lit, fogged and soft particles (#130). |
| Temporal anti-aliasing | Ported (#360, [temporal anti-aliasing](temporal-anti-aliasing.md#webgl-2-three-lighting-360)): `Lighting.temporalAntiAliasing`, the engine's jitter, motion vectors through a second render target and resolve; it replaces the main pass's 4× MSAA. `temporalAntiAliasingSupport('webgl2', gl)` reports it unsupported without `EXT_color_buffer_float`. Without it the main pass always has 4× MSAA (no `Msaa::Off` on its own). |
| Procedural grass | CPU-placed (#304, [vegetation](vegetation.md#webgl-2-three-lighting-304)): `GrassField` places the blades per 8 m square in module workers (#333; on the main thread where there are none), kept until the camera needs more, and shapes, bends and lights them per vertex like the engine; `grassSupport('webgl2')` reports `placement: 'cpu'`. Its scatter of kit meshes (#368) is placed beside the blades the same way and drawn as an `InstancedMesh` per species, level and part through the kit's `LitMaterial`s with their dither fades (#369, [vegetation](vegetation.md#scatter-on-webgl-2-369)); `grassScatterSupport('webgl2')` reports `placement: 'cpu'`. |

Limitations: it is a second implementation of the shading, so a change to shading it draws is
ported by hand (the tier rule above), and its CPU cost is three.js's.

### One World for both lanes (#551)

The scene need not be composed twice: a wasm consumer builds its `World` once, on a device for WebGPU or `World::mirrored()` for this fallback, whose changes,
grass and per-frame settings (`World::mirror_frame`: the scene, its environment maps and the
`ViewSettings` with wind, water effects, height fog, cloud shadows and grading)
three-lighting's `WorldMirror` draws ([consumer guide](consumer-integration.md#one-world-on-webgl-2-551):
what it covers, what not yet, and its costs). The showcase (`web/showcase/`) has both lanes, and
the oracle's three.js side builds every scenario through it.

On an opaque frame (`Lighting.clearAlpha = 1`), tone mapping uses the colour resolved by MSAA
and presents it with full opacity. The alpha values generated by alpha-to-coverage control
sample coverage at leaf edges. They can survive the resolve even over an opaque backdrop,
where dividing colour by them makes bright fringes. Transparent clears continue through
the premultiplied-colour path. The WebGL tests check soft edges, an opaque field with the
same colour on both sides of a cut-out edge, and normal blending over a transparent clear.

## Comparison

On software adapters: headless Chromium 159 and Firefox 159 on a machine with no hardware GPU
(llvmpipe/lavapipe, WSL2), 2026-11-20. The same comparison on a hardware GPU, with Bevy on it,
is [below](#on-a-hardware-gpu-rtx-3060-ti).
Bevy, native render-engine and the oracle's three.js frame come from the oracle
(`--only sun_shadows --only textured_props`, lavapipe). FLIP mean / p99, D3's gates 0.005 / 0.05.

| Scenario | WebGL 2 fallback vs Bevy | vs native engine | vs browser WebGPU (engine wasm) | vs oracle three.js (differing px) | Native engine vs Bevy |
| --- | --- | --- | --- | --- | --- |
| `sun_shadows` | 0.0000 / 0.0000 | 0.0000 / 0.0000 | 0.0243 / 0.0493 | 0.0000 / 0.0000 (14) | 0.0000 / 0.0000 |
| `textured_props` | 0.0000 / 0.0006 | 0.0000 / 0.0005 | not run (glTF from disk; the page fetches it since #129) | 0.0000 / 0.0002 (96) | 0.0000 / 0.0005 |

Playwright's Firefox 159 gives the same WebGL 2 numbers (its WebGL 2 is also on llvmpipe), and its
WebGPU (behind `dom.webgpu.enabled`; wgpu on the same llvmpipe Vulkan driver) renders
`sun_shadows` byte-identically to native render-engine: 0 differing pixels, FLIP 0.0000 / 0.0000
against Bevy.

The WebGL 2 frames ran through ANGLE on llvmpipe (OpenGL ES); the oracle's three.js side uses
ANGLE on Vulkan, hence the few differing pixels. The browser's WebGPU column is the software
adapter Chromium exposes here (wgpu reports no name): 99.9 % of its pixels are within one 8-bit
step of native and about 700 differ on shadow edges. That is the adapter, not the engine: the
same WebGL 2 page rendered through ANGLE on SwiftShader is identical to that WebGPU frame (FLIP
0.0000) and shows the same offset against Bevy, as #75 found for SwiftShader. On the RTX 3060 Ti,
#75 measured WebGPU against Bevy at 0.0000 / 0.0000 on `sun_shadows`.

### Particles

The oracle's three.js side runs every particle scenario (bevy_hanabi and `StandardMaterial` quad
references) with `ParticleEmitter`, driven as it drives render-engine, under D9's gates
(lavapipe, headless Chromium through ANGLE on Vulkan; FLIP mean / p99, and coverage / spatial /
colour distances for statistical captures):

| Scenario | Capture | three.js vs Bevy | render-engine vs Bevy |
| --- | --- | --- | --- |
| `particles_fountain` | 0.5 s exact, 2.0 s statistical | 0.0000 / 0.0000; 0.000 / 0.000 / 0.000 | the same |
| `particles_100k` | 0.75 s exact, 3.0 s statistical | 0.0001 / 0.0016; 0.000 / 0.000 / 0.000 | 0.0000 / 0.0011; 0.000 / 0.000 / 0.000 |
| `particles_alpha` | 1.0 s, 3.0 s statistical | 0.000 / 0.009 / 0.030–0.051 (gate 0.065 / 0.07 / 0.095) | 0.000 / 0.004 / 0.034 |
| `particles_textured` | 0.625 s exact, 2.5 s statistical | 0.0001 / 0.0017; 0.000 / 0.000 / 0.001 | 0.0000 / 0.0011; 0.000 / 0.000 / 0.000 |
| `smoke_and_sparks` | 1.0 s, 3.0 s statistical | 0.000 / 0.002–0.005 / 0.001 | 0.000 / 0.001–0.002 / 0.000 |
| `particles_snapshot` | 0.5 s, 1.0 s exact | 0.0000 / 0.0000 | the same |
| `particles_cone` | 0.5 s exact, 2.5 s statistical | 0.0000 / 0.0000; 0.000 / 0.000 / 0.000 | the same |
| `particles_lit_fog` | 0.5 s, 2.5 s exact | 0.0000 / 0.0000 | the same |
| `particles_soft` | 0.5 s, 2.5 s exact | 0.0000 / 0.0001 | 0.0000 / 0.0000 |

The spawn and alive counts match Bevy's on every frame of every scenario. `particles_alpha`'s
colour distance varies between runs because Bevy's GPU decides the alpha-blended draw order
within an emitter; the three.js side's is deterministic.

### On a hardware GPU (RTX 3060 Ti)

`scripts/browser-hardware.sh` on the owner's desktop (Linux 7.0, RTX 3060 Ti, driver 595.99.02,
headless Chromium 159.0.8154.6 and Firefox 159.0), 2026-11-23, #154. Bevy, native render-engine,
the oracle's three.js side (ANGLE on Vulkan) and both browsers all ran on the RTX. Chromium 159
needs `--use-angle=vulkan` here: without it, its GPU process starts on SwiftShader, and WebGPU and
WebGL 2 both run on that. The smoke now passes it. Firefox offers WebGPU only with a display, so
the script runs under `xvfb-run` when there is none.

| Browser | Backend selection (5 cases) | `sun_shadows`: WebGL 2 vs Bevy / vs WebGPU | `textured_props`: WebGL 2 vs Bevy / vs native |
| --- | --- | --- | --- |
| Chromium 159 | all pass | 0.0000 / 0.0000; 0.0000 / 0.0000 | 0.0000 / 0.0008; 0.0000 / 0.0007 |
| Firefox 159 | all pass | 0.0000 / 0.0000; 0.0000 / 0.0000 | 0.0000 / 0.0010; 0.0000 / 0.0008 |

Chromium's forced WebGL 2 frames are byte-identical to the oracle's three.js frames. Firefox's
differ from them in 3 and 46 pixels.

**The one-step offset is gone with Bevy on the same GPU.** The oracle's three.js frames (ANGLE on
Vulkan on the RTX), against Bevy on the RTX, in the same columns as the Arc table below. Outside
the alpha-blended particle captures, at most 0.27 % of pixels differ at all, and at most 0.02 %
by more than one step. The Arc's 10–99 % of pixels one step off came from comparing two GPUs.

- **Sky, grazing angles.** No pixel is more than one step off in any sky view (0.00 %, against
  1.25–2.66 % on the Arc). The ground band does not persist.
- **`textured_props` foliage edges.** 0.04 % of pixels differ, none by more than one step (0.24 % on
  the Arc). This does not persist either.
- Neither needs a shading issue under D8.
- `particles_alpha` and `smoke_and_sparks` differ as on lavapipe and the Arc. Inside an
  alpha-blended emitter, the draw order is the GPU's alive-list order (D9's statistical tier).
  Their p99 is above D3's FLIP gate, so the oracle judges them by its statistics, which pass.

| Frame | FLIP vs Bevy (mean / p99) | Pixels off by > 0 steps (%) | > 1 step (%) | > 2 steps (%) | three.js GPU ms |
| --- | --- | --- | --- | --- | --- |
| `fog_atmospheric` | 0.0000 / 0.0002 | 0.01 | 0.00 | 0.00 | 0.23 |
| `fog_atmospheric_sun` | 0.0000 / 0.0009 | 0.03 | 0.00 | 0.00 | 0.31 |
| `fog_exponential` | 0.0000 / 0.0001 | 0.01 | 0.00 | 0.00 | 0.23 |
| `fog_exponential_squared` | 0.0000 / 0.0002 | 0.01 | 0.00 | 0.00 | 0.23 |
| `fog_exponential_squared_sun` | 0.0000 / 0.0009 | 0.03 | 0.00 | 0.00 | 0.31 |
| `fog_exponential_sun` | 0.0001 / 0.0014 | 0.05 | 0.00 | 0.00 | 0.31 |
| `fog_linear` | 0.0000 / 0.0002 | 0.01 | 0.00 | 0.00 | 0.23 |
| `fog_linear_sun` | 0.0000 / 0.0010 | 0.03 | 0.00 | 0.00 | 0.33 |
| `ibl_materials` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.12 |
| `ibl_materials_sun` | 0.0000 / 0.0002 | 0.01 | 0.00 | 0.00 | 0.22 |
| `many_instances` | 0.0000 / 0.0009 | 0.03 | 0.00 | 0.00 | 0.79 |
| `many_lights` | 0.0000 / 0.0005 | 0.02 | 0.00 | 0.00 | 3.66 |
| `particles_100k t0750` | 0.0001 / 0.0035 | 0.15 | 0.00 | 0.00 | – |
| `particles_100k t3000` | 0.0002 / 0.0055 | 0.23 | 0.00 | 0.00 | – |
| `particles_alpha t1000` | 0.0014 / 0.0567 | 2.58 | 1.51 | 0.92 | – |
| `particles_alpha t3000` | 0.0031 / 0.0696 | 6.02 | 2.41 | 0.95 | – |
| `particles_cone t0500` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | – |
| `particles_cone t2500` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | – |
| `particles_fountain t0500` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | – |
| `particles_fountain t2000` | 0.0000 / 0.0000 | 0.01 | 0.00 | 0.00 | – |
| `particles_lit_fog t0500` | 0.0000 / 0.0004 | 0.03 | 0.00 | 0.00 | – |
| `particles_lit_fog t2500` | 0.0000 / 0.0009 | 0.04 | 0.00 | 0.00 | – |
| `particles_snapshot t0500` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | – |
| `particles_snapshot t1000` | 0.0000 / 0.0000 | 0.01 | 0.00 | 0.00 | – |
| `particles_soft t0500` | 0.0000 / 0.0011 | 0.04 | 0.00 | 0.00 | – |
| `particles_soft t2500` | 0.0000 / 0.0009 | 0.03 | 0.00 | 0.00 | – |
| `particles_textured t0625` | 0.0001 / 0.0018 | 0.06 | 0.00 | 0.00 | – |
| `particles_textured t2500` | 0.0001 / 0.0050 | 0.23 | 0.00 | 0.00 | – |
| `point_spot` | 0.0000 / 0.0010 | 0.04 | 0.00 | 0.00 | 0.39 |
| `point_spot_hardware` | 0.0000 / 0.0010 | 0.04 | 0.00 | 0.00 | 0.27 |
| `point_spot_soft` | 0.0001 / 0.0020 | 0.13 | 0.02 | 0.00 | 0.56 |
| `skinned_figure` | 0.0000 / 0.0003 | 0.01 | 0.00 | 0.00 | 0.27 |
| `sky_day_cycle_dusk` | 0.0002 / 0.0043 | 0.20 | 0.00 | 0.00 | 1.43 |
| `sky_day_cycle_golden` | 0.0001 / 0.0025 | 0.11 | 0.00 | 0.00 | 1.44 |
| `sky_day_cycle_night` | 0.0002 / 0.0053 | 0.27 | 0.00 | 0.00 | 1.55 |
| `sky_day_cycle_noon` | 0.0001 / 0.0033 | 0.16 | 0.00 | 0.00 | 1.44 |
| `smoke_and_sparks t1000` | 0.0006 / 0.0208 | 1.14 | 0.57 | 0.28 | – |
| `smoke_and_sparks t3000` | 0.0032 / 0.0710 | 6.68 | 3.22 | 1.81 | – |
| `sun_cascades` | 0.0000 / 0.0005 | 0.02 | 0.00 | 0.00 | 0.23 |
| `sun_shadows` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.11 |
| `textured_props` | 0.0000 / 0.0008 | 0.04 | 0.00 | 0.00 | 0.41 |
| `tonemap_range_dim_agx` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.12 |
| `tonemap_range_dim_tony` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.11 |
| `tonemap_range_noon_agx` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.11 |
| `tonemap_range_noon_tony` | 0.0000 / 0.0000 | 0.00 | 0.00 | 0.00 | 0.11 |

GPU time is the oracle's three.js timer-query median and is advisory (D8). The step counts are
the largest per-channel difference per pixel between `<frame>.three.png` and `<frame>.bevy.png`.

### On an integrated GPU (Intel Arc 140V)

WSL2 exposes the Windows GPU only through D3D12 (`/dev/dxg`), which no Vulkan driver reaches, but Mesa's
D3D12 OpenGL driver does. With `GALLIUM_DRIVER=d3d12` and ANGLE on OpenGL
(`THREE_BACKEND=gl` for `oracle/three/render.mjs`, `SMOKE_ANGLE=gl` for the smoke's `select`
mode and `KIT_ANGLE=gl` for `examples/kit_web/`),
headless Chromium 159's WebGL 2 runs on the Intel Arc 140V (integrated; ANGLE reports
`D3D12 (Intel(R) Arc(TM) 140V GPU (16GB)), OpenGL ES 3.1`). Firefox 159's WebGL 2 reaches it too
(it reports `Intel(R) Arc(TM) A750 Graphics, or similar`) and its `sun_shadows` frame has the same FLIP against Bevy.
Browser WebGPU here is still SwiftShader and native wgpu is still lavapipe, so Bevy and native
render-engine are lavapipe's frames. 2026-11-23, commit 83f9462.

```sh
WGPU_FORCE_FALLBACK_ADAPTER=1 cargo run --release --locked --manifest-path oracle/Cargo.toml -- --no-timing
cp -r target/oracle target/oracle-arc
GALLIUM_DRIVER=d3d12 THREE_BACKEND=gl THREE_FRAMES=100 node oracle/three/render.mjs target/oracle-arc <scenario>...
oracle/target/release/oracle --flip-images target/oracle/<frame>.bevy.png target/oracle-arc/<frame>.three.png <heat map>
```

All 36 exported scenarios render on the Arc. **Against lavapipe's Bevy frames they are outside
D3's FLIP gates (0.005 / 0.05)**, because the GPU's 8-bit sRGB stores round differently, not
because the shading differs. The fallback renders on lavapipe at 0.0000 FLIP because both sides
round the same way, while on the Arc 10–99 % of pixels are one 8-bit step off. Almost no pixel is
off by more, and on flat dark backgrounds a one-step difference costs FLIP about 0.03. The
exceptions are the
sky scenarios (1–3 % of pixels more than one step off, in a band of ground at grazing angles
below the horizon, up to about four steps) and `textured_props` (0.24 %, isolated pixels on
alpha-cut foliage edges and specular highlights), both precision or coverage differences of the
hardware path. `particles_alpha` and `smoke_and_sparks` are statistical captures whose
multi-step differences are the same as on lavapipe. This is not a gate: a hardware gate needs
Bevy on the same GPU. With Bevy on the same GPU (the RTX 3060 Ti, [above](#on-a-hardware-gpu-rtx-3060-ti)),
the offset, the sky band and the foliage edges all disappear.

GPU time is the median of 100 `Lighting.render` calls with `EXT_disjoint_timer_query_webgl2`, at
1280×720 and advisory.

| Frame | FLIP vs Bevy (mean / p99) | Pixels off by > 0 steps (%) | > 1 step (%) | > 2 steps (%) | > 1 step on lavapipe (%) | GPU ms |
| --- | --- | --- | --- | --- | --- | --- |
| `fog_atmospheric` | 0.0068 / 0.0461 | 16.09 | 0.00 | 0.00 | 0.00 | 0.84 |
| `fog_atmospheric_sun` | 0.0067 / 0.0461 | 16.04 | 0.01 | 0.01 | 0.00 | 1.15 |
| `fog_exponential` | 0.0044 / 0.0328 | 10.42 | 0.00 | 0.00 | 0.00 | 1.91 |
| `fog_exponential_squared` | 0.0077 / 0.0456 | 19.06 | 0.00 | 0.00 | 0.00 | 3.21 |
| `fog_exponential_squared_sun` | 0.0077 / 0.0456 | 19.16 | 0.01 | 0.01 | 0.00 | 4.26 |
| `fog_exponential_sun` | 0.0044 / 0.0290 | 10.77 | 0.01 | 0.01 | 0.00 | 3.94 |
| `fog_linear` | 0.0060 / 0.0530 | 14.39 | 0.00 | 0.00 | 0.00 | 2.00 |
| `fog_linear_sun` | 0.0061 / 0.0530 | 14.76 | 0.01 | 0.01 | 0.00 | 4.08 |
| `ibl_materials` | 0.0315 / 0.0464 | 90.39 | 0.00 | 0.00 | 0.00 | 1.13 |
| `ibl_materials_sun` | 0.0223 / 0.0492 | 50.47 | 0.00 | 0.00 | 0.00 | 2.81 |
| `many_instances` | 0.0238 / 0.0477 | 55.87 | 0.00 | 0.00 | 0.00 | 10.32 |
| `many_lights` | 0.0082 / 0.0252 | 29.79 | 0.00 | 0.00 | 0.01 | 49.14 |
| `particles_100k t0750` | 0.0314 / 0.0338 | 96.83 | 0.02 | 0.02 | 0.01 | – |
| `particles_100k t3000` | 0.0299 / 0.0331 | 93.14 | 0.05 | 0.04 | 0.01 | – |
| `particles_alpha t1000` | 0.0018 / 0.0638 | 3.01 | 1.52 | 0.82 | 1.50 | – |
| `particles_alpha t3000` | 0.0037 / 0.0783 | 7.14 | 2.53 | 1.31 | 2.44 | – |
| `particles_cone t0500` | 0.0326 / 0.0366 | 98.69 | 0.00 | 0.00 | 0.00 | – |
| `particles_cone t2500` | 0.0327 / 0.0342 | 99.03 | 0.00 | 0.00 | 0.00 | – |
| `particles_fountain t0500` | 0.0329 / 0.0348 | 99.69 | 0.00 | 0.00 | 0.00 | – |
| `particles_fountain t2000` | 0.0329 / 0.0332 | 99.49 | 0.00 | 0.00 | 0.00 | – |
| `particles_lit_fog t0500` | 0.0078 / 0.0439 | 18.44 | 0.01 | 0.00 | 0.00 | – |
| `particles_lit_fog t2500` | 0.0081 / 0.0441 | 19.60 | 0.01 | 0.00 | 0.00 | – |
| `particles_snapshot t0500` | 0.0330 / 0.0350 | 99.73 | 0.00 | 0.00 | 0.00 | – |
| `particles_snapshot t1000` | 0.0329 / 0.0333 | 99.58 | 0.00 | 0.00 | 0.00 | – |
| `particles_soft t0500` | 0.0073 / 0.0449 | 16.51 | 0.03 | 0.01 | 0.00 | – |
| `particles_soft t2500` | 0.0073 / 0.0449 | 16.83 | 0.04 | 0.01 | 0.00 | – |
| `particles_textured t0625` | 0.0073 / 0.0452 | 16.12 | 0.00 | 0.00 | 0.00 | – |
| `particles_textured t2500` | 0.0076 / 0.0452 | 17.08 | 0.00 | 0.00 | 0.00 | – |
| `point_spot` | 0.0066 / 0.0264 | 19.30 | 0.00 | 0.00 | 0.00 | 5.55 |
| `point_spot_hardware` | 0.0066 / 0.0264 | 19.30 | 0.00 | 0.00 | 0.00 | 3.57 |
| `point_spot_soft` | 0.0092 / 0.0347 | 25.47 | 0.02 | 0.00 | 0.02 | 8.53 |
| `skinned_figure` | 0.0282 / 0.0496 | 63.55 | 0.02 | 0.00 | 0.00 | 3.56 |
| `sky_day_cycle_dusk` | 0.0117 / 0.0522 | 25.24 | 1.25 | 0.12 | 0.01 | 18.34 |
| `sky_day_cycle_golden` | 0.0133 / 0.0526 | 28.88 | 2.23 | 0.29 | 0.01 | 14.59 |
| `sky_day_cycle_night` | 0.0097 / 0.0339 | 33.36 | 0.12 | 0.12 | 0.01 | 15.10 |
| `sky_day_cycle_noon` | 0.0129 / 0.0590 | 27.46 | 2.66 | 0.43 | 0.01 | 15.12 |
| `smoke_and_sparks t1000` | 0.0077 / 0.0465 | 16.81 | 0.52 | 0.23 | 0.51 | – |
| `smoke_and_sparks t3000` | 0.0110 / 0.0746 | 23.99 | 3.17 | 1.92 | 3.20 | – |
| `sun_cascades` | 0.0257 / 0.0486 | 58.96 | 0.00 | 0.00 | 0.00 | 3.59 |
| `sun_shadows` | 0.0237 / 0.0492 | 54.76 | 0.00 | 0.00 | 0.00 | 2.04 |
| `textured_props` | 0.0236 / 0.0491 | 55.46 | 0.24 | 0.06 | 0.00 | 3.91 |
| `tonemap_range_dim_agx` | 0.0130 / 0.0397 | 48.34 | 0.00 | 0.00 | 0.00 | 2.02 |
| `tonemap_range_dim_tony` | 0.0065 / 0.0413 | 22.96 | 0.00 | 0.00 | 0.00 | 2.07 |
| `tonemap_range_noon_agx` | 0.0150 / 0.0506 | 48.12 | 0.00 | 0.00 | 0.00 | 2.02 |
| `tonemap_range_noon_tony` | 0.0108 / 0.0493 | 25.34 | 0.00 | 0.00 | 0.00 | 2.03 |

The backend selection (`check-backends.mjs` with `SMOKE_ANGLE=gl`) passes all five cases, the WebGPU
ones on SwiftShader. The forced WebGL 2 frames of `sun_shadows` and `textured_props`
(`compare select`) match the oracle's three.js frames on the Arc to the pixel. The kit bursts
are in [the kit showcase](particle-kit-showcase.md#the-kits-on-webgl-2-126).

## Tests

- `packages/three-lighting/backend.test.js` (`bun test packages`, on CI): WebGPU preferred;
  fallback without `navigator.gpu`, without an adapter and when `requestAdapter` rejects; a
  WebGPU initialiser that throws; the error naming both backends; forced backends; the WebGL 2
  probe's extension check and context release.
- `scripts/browser-backends.sh` (local, like the WebGPU smoke; not on CI): `check-backends.mjs`
  runs the `select` page in headless Chromium with WebGPU available (the engine renders
  `sun_shadows`; `textured_props` with its glTF files withheld, `assets=0`, fails to initialise in
  wasm and falls back), with WebGPU off
  (WebGL 2 renders both) and with WebGPU and WebGL off (the error on the page), then
  `compare select` fails if a WebGL 2 frame is outside D3's gates against Bevy. `SKIP_WEBGPU=1`
  skips the WebGPU cases, `SMOKE_BROWSER=firefox` runs Firefox (the switches become prefs).
- `scripts/browser-hardware.sh` (local, for a machine with a hardware GPU): the oracle on the GPU,
  the WebGPU smoke against native and Bevy in Chromium and Firefox, the backend selection and the
  fallback's frames in both, and browser GPU and CPU time against native, into
  `target/browser-hardware/report.md`. A failed step is recorded and the run goes on.
- The fallback's rendering of every lighting scenario is already gated on CI by the oracle's
  three.js side.

```sh
cargo run --release --locked --manifest-path oracle/Cargo.toml -- --only sun_shadows --only textured_props
bash scripts/browser-backends.sh
```

## Not verified

- Safari, Chrome or Firefox on a real window, and mobile browsers: everything here ran headless
  in Playwright's Chromium and Firefox. The hardware GPUs are an RTX 3060 Ti, with Bevy on the same
  GPU, and the Intel Arc 140V, without it. Other vendors and drivers are not covered.
- A real consumer: the mmorpg web client stays on three.js (mmorpg#80) and has no WebGPU build
  to fall back from; there is no consumer-facing wasm build (D10, #75's prototype scope).
- WebGL context loss and WebGPU device loss after start, and WebGL 1.
- The probe stops at the multisampled depth texture, so later failures on the GL backend (draws,
  presentation) were not reached.
