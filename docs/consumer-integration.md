# Integrating render-engine into a consumer

render-engine draws into a frame the consumer owns. The consumer keeps its window, wgpu device,
queue, surface, game loop, asset loading and UI. The engine keeps its own render targets: a 4×
MSAA HDR colour target, its depth buffer, shadow maps and the tone-mapping targets. It writes
the finished, tone-mapped frame into the consumer's colour view. The example below is written for
the mmorpg native client (`crates/mmorpg-client`), the first consumer. Adoption is opt-in: this
is how to integrate if a game chooses to, not a required migration (technical decisions D10).

## Objects

| Type | Lifetime | Role |
| --- | --- | --- |
| `renderer::Renderer` | one per device and output format | pipelines, samplers, tone-mapping LUTs |
| `world::World` | one per device, for as long as the content lives | meshes, textures, materials, joint palettes, retained instances and particle emitters behind stable handles (`MeshId`, `TextureId`, `MaterialId`, `SkinId`, `InstanceId`, `EmitterId`) |
| `renderer::Viewport` | one per output surface | the engine's targets for one size, plus per-frame buffers (instances, lights, shadow maps) that it reuses and grows |
| `scene::Scene` | rebuilt every frame (plain values) | camera, sun, moon, sky, point and spot lights, ambient light, environment map, fog, HUD overlay quads (rounded, with images) |
| `world::Instance` | retained in the `World` until edited or removed, or listed for one frame | `{ mesh, material, world_from_local, skin }`, one per drawn copy |

## What the game provides

The authority boundary is [technical decisions D7](technical-decisions.md#d7--ownership-boundary):
the game decides what exists and where the camera goes, and the engine decides how to draw it.
The game turns its own state into plain values: the frame's camera and lights each frame, its
instances either each frame or, for what stays put, once ([retained instances](#retained-instances)).
The engine keeps nothing of the game's entities, and `World` and `Scene` are not a game scene. Physics stays in physics-engine and asset
processing in asset-tooling; the game passes the engine their results as transforms and uploaded
content.

```rust
// Game-owned: the engine never sees these types.
struct Prop { resource_key: ResourceKey, material: MaterialId, transform: Mat4 }
struct Torch { position: Vec3, lumens: f32 }

// Draw and instance data: one entry per copy. The engine sorts and culls per view.
let instances: Vec<Instance> = props.iter().map(|p| Instance {
    mesh: mesh_ids[&p.resource_key],
    material: p.material,
    world_from_local: p.transform,
    skin: None,
    shadow: ShadowCasting::ALL,
    appearance: Appearance::DEFAULT,
}).collect();

// Light data, in Bevy's units.
let point_lights: Vec<PointLight> = torches.iter().map(|t| PointLight {
    position: t.position,
    color: TORCH_COLOR,      // linear RGB
    intensity: t.lumens,
    range: 12.0,             // metres
    radius: 0.05,
    shadows: None,
}).collect();

// The camera the game wants, over the zone's lighting (a `Scene` the game keeps).
let scene = Scene {
    camera: Camera { eye, target, up: Vec3::Y, fov_y, near: 0.2, ev100, shadow_filter, tonemapping },
    point_lights,
    ..zone_lighting.clone()
};
renderer.prepare(&mut viewport, &world, &scene, &instances);
```

[Every frame](#every-frame) has the whole frame. Forward+ clustered lighting
([results](forward-plus-experiment.md)) and GPU-driven culling
([results](gpu-driven-experiment.md)) are opt-in experiments; both work from this same data and
neither is the default.

## Setup

```rust
// The consumer's own device. Request DEPTH_CLIP_CONTROL where the adapter has it, so sun
// shadows use unclipped depth natively (otherwise a fragment-shader fallback is used), and
// DUAL_SOURCE_BLENDING (the sky's per-channel transmittance, else its mean). A `Scene::sky`
// needs FLOAT32_FILTERABLE (Bevy's Rgba32Float medium LUTs); `prepare` panics without it.
// PIPELINE_CACHE (Vulkan) lets a game keep its compiled pipelines between launches
// ([persistent pipeline cache](#persistent-pipeline-cache-391)).
let features = adapter.features()
    & (wgpu::Features::DEPTH_CLIP_CONTROL
        | wgpu::Features::DUAL_SOURCE_BLENDING
        | wgpu::Features::FLOAT32_FILTERABLE
        | wgpu::Features::PIPELINE_CACHE);
let (device, queue) = adapter.request_device(&wgpu::DeviceDescriptor {
    required_features: features,
    memory_hints: renderer::memory_hints(),
    ..Default::default()
}).await?;
let format = /* the sRGB surface format, as today */;

let renderer = Renderer::new(&device, &queue, format);
let mut world = World::new(&renderer);
let mut viewport = Viewport::new(&renderer, config.width, config.height);
```

`Renderer` and `World` keep clones of the device and queue, so later calls do not take them.

`memory_hints` keeps a native game a good neighbour. wgpu's default reserves upload memory in blocks
of 64 MiB, then 128. On a discrete card without resizable BAR (an RTX 3060 Ti on this board) they lie
in the 256 MiB window through which every program and the desktop map its memory, and a desktop that
finds it full can take the driver down. The hints ask for blocks of 4 to 32 MiB. `World` also submits
the textures it is given every 32 MiB, natively, so kits loaded before the first frame do not all wait
there. `examples/vegetation` left 30 MiB of the window free before and 134 after, with the same frame
time.

### Pipeline compilation and warm-up (#245)

`Renderer::new` and `Viewport::new` compile none of the draw pipelines: the main pass's lit
variants (rigid or skinned, with or without a second UV set × mirrored × double-sided × opaque,
masked or blended, under the per-fragment and the clustered light assignment), the water and
underwater parts, the water reflections, the shadow casters, the ambient occlusion prepass, the
particle pass, the sky and tone mapping each compile on the frame that first draws with them. A
game pays at startup only for what its scene uses, which matters with a cold
driver shader cache (first launch, or after a driver or engine shader change) and on a first visit
in the browser.

A variant that first appears mid-play (a skinned figure spawning, water coming into view, the
camera diving) compiles on that frame. To keep that off the play, name what the game will draw
and compile it behind the loading screen:

```rust
use render_engine::renderer::Warmup;

// What the loaded world's meshes, materials, emitters and retained instances can draw with,
// plus what only the scene decides: listed mirrored instances, the sky, the camera underwater,
// local shadows.
let warmup = Warmup {
    sky: true,
    underwater: true,
    local_shadows: true,
    ..Warmup::of(&world)
};
let compiled = renderer.warm_up(&viewport, &warmup);
```

`warm_up` compiles for the viewport's current multisampling and temporal anti-aliasing, light
assignment, ambient occlusion, water reflections, light shafts, mist grid and tone mapping (call
it again after changing those; set the anti-aliasing first, #371: a warm-up for 4× MSAA compiles
nothing a viewport under temporal anti-aliasing draws with, and the switch then compiles its
variants again),
skips what is compiled already, and returns how many pipelines it compiled. `Warmup::ALL`
compiles every variant, as `Renderer::new` and `Viewport::new` did before. `Warmup::of` covers
every variant the world's meshes, materials, emitters, grass and retained instances can draw
with: skinned and compact meshes, mirrored and fading retained instances (#277: a fading opaque
instance draws with the masked variants), double-sided, masked, blended, alpha-to-coverage, wind
and water materials, particles and grass (`tests/warm_up.rs` draws such a world after its
warm-up and checks that nothing more compiles).

For particles, `Warmup::of` selects the exact combinations of blend, soft depth and
shading used by the world's emitters, including inactive bursts (#614). Lit and fogged
particles share a shaded variant. To include a future emitter, set
`warmup.particles = warmup.particles.with(&emitter)`. Use
`render_engine::renderer::ParticleWarmup::ALL` in place of the old `particles: true`
when the effects are unknown. The default selects no particles. New variants can
still compile on first use. The viewport selects the sample count at warm-up time.

Natively the main-pass, water, shadow, prepass,
tone-mapping, particle, grass-blade and temporal anti-aliasing variants compile in parallel on the
pipeline workers (half the machine's threads, at most four, #335, #371) while the calling thread compiles the rest. The renderer
is `Sync`, so the warm-up can also run on a thread of its own while the game loads:

```rust
std::thread::scope(|s| {
    s.spawn(|| renderer.warm_up(&viewport, &warmup));
    load_the_rest_of_the_game();
});
```

A frame that needs a pipeline the warm-up thread is compiling waits for that one pipeline. In
the browser `warm_up` runs on the page's thread like everything else. `Renderer::compiled_pipelines`
counts the compiled variants, for startup evidence.

`cargo run --release --example shooter_frame -- --startup [--warm-up]` times it on the
shooter's first fixture: device and `Renderer::new`, `Viewport::new`, each frame by the wall
clock, and a water surface coming into view at frame 61. On an RTX 3060 Ti (NVIDIA 595.99.02,
Vulkan), a cold start emptying the driver's cache for each run
(`__GL_SHADER_DISK_CACHE_PATH=<empty dir>`), on a machine shared with other builds (load 8–30 on
16 threads, so the spread is wide), in milliseconds:

| | `Renderer::new` | `Viewport::new` | warm-up | first frame | startup to the first frame | water's first frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| before (805fbe9), cold | 2 928–23 909 | 1 856–9 080 | – | 12–79 | 5 123–35 291 | 1–4 |
| lazy, cold | 140–942 | 13–83 | – | 806–4 400 | 1 432–7 866 | 531–2 179 |
| lazy with `--warm-up`, cold | 141–254 | 13 | 1 320–1 780 | 7–8 | 1 797–2 823 | 0.7–0.8 |
| before, warm | 184–260 | 92–140 | – | 7–10 | 563–869 | 0.8–1.0 |
| lazy, warm | 22–32 | 9–16 | – | 17–23 | 384–432 | 5.7–6.1 |
| lazy with `--warm-up`, warm | 20–22 | 9–10 | 14–15 | 7 | 351–367 | 0.8–1.0 |

Before, `Renderer::new` and `Viewport::new` compiled all 111 of these pipelines. The shooter's
frame needs 5, plus 1 for the water; `--warm-up` compiles 7 (`Warmup::of` plus `water`) before the first frame. The
frames are byte-identical either way (`shooter_frame`'s PNGs before and after).

#### What a lit pipeline costs to compile

On a first visit the browser compiles every shader from nothing, and terrain or trees cannot be
drawn before theirs is ready. Drivers inline every call, so a function called from two places is
compiled twice. The lit stages therefore run the lighting, the fog and the wear from one site
each: impostors and cards decide what they keep and then share `shade_cut_out`, and the fog
follows the water volume instead of sitting in both branches. The light water scatters in before a
fragment is compiled only into blended pipelines (`LIT_BLENDED`), which alone show it.

Compiled one at a time in Chromium (worldgen's pipelines with temporal anti-aliasing, no driver
cache, RTX 3060 Ti, medians of three alternated rounds on a shared machine):

| Pipeline | Before | After |
| --- | ---: | ---: |
| Opaque (`lit_motion_fs`): terrain, rocks, trunks | 2.7 s | 2.2 s |
| Masked (`lit_masked_fs`): leaves | 5.1 s | 2.2 s |

Frames cost the same (`translucency --time`, high: 0.75 ms before, 0.73–0.74 ms after;
`shooter_frame --time`: 0.235 and 0.312 ms before, 0.243 and 0.314 ms after).

**Do not loop the lights.** One loop over the sun, the moon and the transmitted lobe, one over the
two cascades and one over point and spot lights cut the compile further (1.7 s for both
pipelines), but drew 13–37 % slower: the driver no longer folds each light's constants.
`renderer::lit_size` counts the copies in each stage and fails when one of the shared ones comes
back.

**A material compiles only the optional features it uses.** A driver compiles every branch it is
given, taken or not. So each lit pipeline is one of five kinds (`pipelines::LitKind`), switched by
constants in `lit.wgsl`; compiled one at a time as above (medians of three, on a busier machine):

| Kind | Materials | Opaque | Masked |
| --- | --- | ---: | ---: |
| Everything | wear, parallax, impostors, and mixtures of the kinds below | 4.0 s | 4.8 s |
| Layered | `layered` | 2.3 s | 2.6 s |
| Foliage | `translucency`, `foliage_volume`, `card_fade` | 2.1 s | 2.3 s |
| Sampled | `sampling` | not timed | not timed |
| Plain | none of these (detail normals, moss, wetness and the maps are in every kind) | 1.8 s | 1.9 s |

- `Warmup::material` declares a material's kind with it. For a ground whose layer textures are
  still loading use `Warmup::layered`.
- A pipeline with every feature draws the same image, so it serves any material whose own is not
  compiled. That is what a warm-up of flags alone compiles.
- With background compiles, a surface whose own pipeline is not ready is drawn without its optional
  feature by one that is, rather than left out: a ground shows its plain colours until its layers'
  pipeline is ready. Impostors, wear and parallax have no such stand-in.
- Read a feature through its function in `lit.wgsl` (`has_layers()`, not the flag);
  `renderer::lit_size` fails otherwise.

Frames are byte-identical and draw faster, since a fragment no longer runs past the branches it
does not take: `translucency --time` (high) 0.74 → 0.69 ms with foliage and 0.68 → 0.60 ms
without, `budget_frame` 0.92 → 0.83 ms, `shooter_frame --time` 0.241 → 0.208 and 0.314 → 0.270 ms
(two alternated rounds each, within 0.01 ms). worldgen's first visit in Chromium, which also
declares its ground with `Warmup::layered` (as under
[What is created at startup](#what-is-created-at-startup), medians of nine alternated rounds):

| | Before | A pipeline per kind |
| --- | ---: | ---: |
| Terrain first drawn | 9.8 s | 5.9 s |
| Ground with its textures | 9.8 s | 6.9 s |
| Grass first drawn | 11.4 s | 8.6 s |
| Trees first drawn | 11.1 s | 8.9 s |
| Longest frame | 2.7 s | 2.8 s |

With warm shader caches (medians of fifteen) the terrain drew after 2.2 and 2.3 s and trees after
3.9 and 4.3 s, within the runs' spread: more pipelines are read from the cache.

#### What is created at startup

A browser's GPU process takes modules (about 0.1 s for each copy of the lit shader) and synchronous
pipelines one after another. Until it is done the page freezes, a background compile issued after
them waits, and one that finished meanwhile is not handed over. So:

- With `set_async_pipelines(true)`, `warm_up` compiles no pipeline on that thread for a scene of
  surfaces, sky, water, grass, scatter and bloom, compute passes included (the contract's
  `blocking_startup_compiles`, 0). It first starts two of the surfaces the named materials draw
  with, then the sky, the other surfaces, the grass's placement and the rest. Name the materials
  (`Warmup::materials`) and set the anti-aliasing before it.
- Nothing is created for what a game does not use: the particle simulation compiles for the first
  emitter (or a `Warmup::particles` that names one), the 4× MSAA module and sky pass only for a
  viewport with MSAA, and the scatter's placement only with `Warmup::grass_scatter`
  (`Warmup::of` sets it for a world with `set_grass_scatter`). Set these flags ahead for content
  that arrives later, or its first frame compiles them.

worldgen's first visit in Chromium (fresh profile, no driver cache, RTX 3060 Ti, medians of seven
alternated rounds at a machine load of 30–50, so everything is slower than on an idle machine):

| | Before | [Lighting compiled once](#what-a-lit-pipeline-costs-to-compile) | And this order |
| --- | ---: | ---: | ---: |
| Terrain first drawn | 11.3 s | 8.9 s | 8.2 s |
| Trees first drawn | over 15 s | 11.0 s | 10.0 s |
| Longest frame | 3.9 s | 3.8 s | 2.9 s |

What was left of the freeze, 3.3 s of the GPU process's own thread in a trace, was compute pipelines
(1.7 s, the grass's placement 0.6 of it and the sky's eight 0.8), the sky's, haze's, bloom's and
tone mapping's render pipelines (0.7 s) and shader modules (0.9 s). With the first two compiled in
the background (medians of five alternated rounds, 2026-12-23, machine load 52–71 and Blender on the
GPU, so again slower than an idle machine; `scripts/time-tree/first-visit.mjs`):

| | Before | After |
| --- | ---: | ---: |
| Longest frame | 3.6 s | 1.6 s |
| Frames over 0.1 s, in all | 8.1 s | 4.9 s |
| Sky | 5.2 s (when the freeze ends) | 3.5 s |
| Terrain first drawn | 6.7 s | 5.4 s |
| Trees first drawn | 12.2 s | 10.0 s |
| Grass first drawn | 15.0 s | 10.1 s |

The modules were left, 0.1 to 0.25 s each and seven in a row. A module is created now when the first
pipeline that needs it gets its turn to compile (`renderer/lazy_module.rs`; the contract's
`modules_before_their_pipeline`, 0), so they are parsed one at a time over the first 8 s, and one
nothing draws with never is. Medians of five alternated rounds, main menu open, machine load 40–67:

| | Before | After |
| --- | ---: | ---: |
| Longest frame | 1.3 s | 0.6 s |
| Frames over 0.1 s, in all | 3.6 s | 3.5 s |
| Sky | 2.4 s | 1.9 s |
| Terrain first drawn | 4.9 s | 5.0 s |
| Grass first drawn | 10.4 s | 9.2 s |

In what is left the ambient occlusion's three pipelines, the main pass's module and tone mapping's
pipeline follow one another.

### Materials declared ahead and background compiles (#322, #335)

A material's alpha mode, double-sidedness, wind and [kind](#what-a-lit-pipeline-costs-to-compile)
(layered, foliage, sampled without repetition, none or several of these) pick its pipelines. Its
other surface features (detail normals, moss, wetness, specular anti-aliasing, baked occlusion) are
branches of the lit shader on its uniforms. A game that adds materials later (a kit
still loading, detail maps arriving mid-flight) declares them so the warm-up compiles their
variants before they first draw:

```rust
renderer.warm_up(&viewport, &Warmup::of(&world).materials(&kit_materials));
```

A warm-up moves compiles ahead of play; it does not make them cheaper, and a kit loaded mid-play
or a variant nobody named still stops the frame that first draws it: seconds with a cold driver
cache, and in the browser the whole page, since wgpu creates pipelines with WebGPU's synchronous
`createRenderPipeline` (the page's thread does not wait, but the GPU process compiles each before
anything queued after it). `Renderer::set_async_pipelines(true)` compiles the main-pass, water,
shadow, prepass, reflection, tone-mapping, particle and grass-blade variants and temporal
anti-aliasing's resolve (#371) in the background instead: a draw whose pipeline is not ready is
left out, or drawn without its optional feature, until it is (a frame whose resolve is not ready is the main pass's, unresolved) (`EncodeWork::compiling` counts those
draws), and `warm_up` starts its variants compiling and returns. `Renderer::pipelines_compiling()`
counts those not ready, so a loading screen can wait for 0 (in the browser, yielding to it
between checks). Once ready, the pipeline is the same one, and so are the frames.

- **Natively** (#335) the variants compile on the pipeline workers, which frames recorded
  meanwhile do not wait for. Dropping the renderer cancels the queued compiles and waits for those
  running: a process that exited while a worker was inside the driver crashed in NVIDIA's driver.
- **In the browser** (#322) they compile with `createRenderPipelineAsync`, through the
  `GPUDevice` wgpu exposes: the engine swaps its `createRenderPipeline` for the length of its own
  wgpu call (`renderer/async_pipelines.rs`), queues wgpu's descriptor and later answers the same
  call with the compiled pipeline. A quarter of `navigator.hardwareConcurrency` (1 to 4) compile at
  once (#335): handed every variant at once, Chromium's GPU process held frames up (below).
  Compute passes compile alike (`createComputePipelineAsync`), up to 8 at once in a queue of
  their own: what they feed waits for them, and behind the draws' variants that took seconds. On
  wgpu's WebGL 2 backend the switch changes nothing.

**The order they compile in** matters, since the flags of a `Warmup` are crossed: worldgen's name
48 background variants, and its first five seconds draw with 10. `warm_up` therefore starts with
what the declared materials themselves draw with (`Warmup::named`: one opaque and one cut-out
surface first, then the others, their shadows last), then tone mapping, temporal
anti-aliasing and the grass, the water and its reflections, and last the rest of the cross
product. In the browser a variant that a frame leaves a draw out for goes before all of them.
So declare materials rather than set `masked` or `double_sided` by hand where you can. worldgen
on WebGPU in Chromium, seconds from opening the page until the first draw of each, medians
(2026-12-22, RTX 3060 Ti shared with Blender; twelve loads with warm shader caches, five in a
fresh profile with NVIDIA's disk cache off):

| | terrain | grass | trees | last variant ready |
| --- | ---: | ---: | ---: | ---: |
| warm, in the order named | 1.94 | 2.03 | 2.66 | 3.26 |
| warm, needed first | 1.53 | 1.70 | 2.72 | 3.28 |
| cold, in the order named | 5.67 | 13.00 | 10.97 | 13.05 |
| cold, needed first | 5.54 | 6.64 | 8.64 | 13.33 |

On the native pipeline workers the same warm-up order holds, but a frame's draw does not overtake.

**The sky, bloom and the grass** compile in the background too. Without its placement the grass
has no blades to draw, and without its pipelines bloom adds no glow. The sky lights everything, so
while the passes a warm-up started for it compile, nothing it lights is drawn (it would be black);
the overlay is. A sky no warm-up named compiles on its first frame instead, so turning one on in
play never blanks the scene: name it (`Warmup::sky`) ahead to avoid that stall.

The ambient occlusion, underwater part, light shafts, mist grid, particle simulation and the first
frame's fixed passes (the pipelines `Renderer::new`, `Viewport::new`, `World::new` and the viewport's setters create) still
compile on the frame that first needs them, or in `warm_up`. The default, off, keeps every frame
whole, as the oracle, the browser gate and screenshots need.

What to call once the kits are loaded:

- **Native:** `renderer.warm_up(&viewport, &Warmup::of(&world).materials(&kit_materials))` behind
  the loading screen (in parallel on the workers), or on a thread of its own while the game
  loads; with `set_async_pipelines(true)` for kits loaded while the game runs.
- **Browser (WebGPU):** `set_async_pipelines(true)` and the same `warm_up`; keep the loading screen
  up until `pipelines_compiling()` is 0 where a first frame without the kit is unwanted. A
  `warm_up` without the switch returns at once there but freezes the page while the GPU process
  compiles (below).
- **WebGL 2 (three-lighting):** `Lighting.prepareMaterials` or `Lighting.prepare` (next).

On the WebGL 2 lane, three-lighting's `Lighting.prepareMaterials(renderer, materials, camera)` is
`Lighting.prepare` for materials no object draws with yet: it compiles each declared `LitMaterial`
(`{ material, instanced: true }` for an `InstancedMesh`) on a stand-in for every pass and links
them in parallel where the browser has `KHR_parallel_shader_compile`; the first frame that draws
them on real meshes compiles and links nothing (`packages/three-lighting/prepare.test.js`).

Evidence, RTX 3060 Ti (NVIDIA 595, Vulkan), a machine at load 18–30, each run with an empty driver
shader cache. A plain ruin draws, then a dressed one replaces it (detail normals, moss, wetness, a
triplanar boulder, a cut-out double-sided card, a blended pane; in the browser also a water
surface). Native, `cargo run --release --example surface_detail -- --first-draw [--warm-up]`, CPU
milliseconds of `prepare`, `encode` and submit:

| | first frame | the dressing's first frame | warm-up |
| --- | ---: | ---: | ---: |
| lazy | 1 364–3 812 | 3 288–5 787 | – |
| `Warmup::of(&plain).materials(&dressing)` | 1.8–23.9 | 0.4–0.8 | 5 240–10 365 (12 pipelines) |

Browser, Chromium 159 in a fresh profile (`SMOKE_COLD=1 node oracle/webgpu-smoke/run.mjs <out>
first-draw ruin async=0|1 [warm=1]`, the browser gate's first-draw step), each frame to its
readback:

| | longest frame | the dressing ready after | warm-up |
| --- | ---: | ---: | ---: |
| compiled on the frame (`async=0`) | 7 058–8 224 (the dressing's first; the first frame 2 812–3 467) | its first frame | – |
| in the background (`async=1`) | 498–502 (the first frame's fixed passes; then ≤ 22) | 5.1 s of 4–8 ms frames | – |
| declared warm-up, in the background (`async=1 warm=1`) | 25–27 | its first frame | 5 065–5 484 |

All three end on the same frame, byte for byte.

#### A whole kit's first draws (#335)

`examples/first_draws.rs` and its browser counterpart (`web/examples/first_draws`,
`scripts/web-first-draws.sh`) draw `examples/first_draws/scene.rs`: plain ground and boxes, then
at frame 60 a kit of every kind of variant coming into view at once (double-sided masked cards in
the wind, alpha-to-coverage cards, a blended pane, a rock with a detail normal, moss and wetness,
a skinned figure, water, a mirrored and a fading copy, lit particles, a point light casting
shadows; since #371 also a patch of grass, and `--aa taa` for temporal anti-aliasing, measured in
[TAA's startup](temporal-anti-aliasing.md#startup-371)), with `--mode` `first-draw` (compiled on
the frame), `warm-up` (`warm_up` of the 78 variants it could draw before #371, before the first
frame), `async` (`set_async_pipelines(true)`) and
`async-warm-up` (both). Each run is a fresh process or browser profile with an empty NVIDIA
shader cache (`__GL_SHADER_DISK_CACHE_PATH`), the modes alternated over three rounds, on the RTX
3060 Ti on a machine at load 36–63 (other agents' builds and browsers), so the spread is wide.
Milliseconds; a frame natively is `prepare` to the GPU finishing it, in the browser the time
between animation frames:

| | longest frame before the kit | longest frame from the kit on | the kit drawn whole after | `warm_up` |
| --- | ---: | ---: | ---: | ---: |
| native, `first-draw` | 1 651–9 636 (the first) | 8 597–21 564 | its first frame | – |
| native, `async` | 54–139 (the first) | 43–166 | 13 039–14 644 | – |
| native, `warm-up` | 5–93 | 18–95 | its first frame | 10 308–28 174 |
| native, `async-warm-up` | 43–114 (the first) | 58–188 | 16 293–32 408 | 0.5–0.6 |
| Chromium 159, `first-draw` | 3 606–4 488 | 10 564–15 254 | its first frame | – |
| Chromium, `async`, every compile at once (#328) | 500–807 | 444–635 | 6 972–7 937 | – |
| Chromium, `async`, four at once | 502–563 | 121–171 | 8 262–11 757 | – |
| Chromium, `async-warm-up`, four at once | 705–801 | 107–627 | 11 754–12 175 | 4.5–9.8 |

Natively the frames never wait for a variant, and the kit is drawn whole once the workers have
compiled its 17 variants; a `warm_up` that waits compiles the 78 on the workers in parallel:
14 738–15 457 ms against 23 355–35 803 ms one after another on the calling thread (the same build
with the workers left out, alternated, load 35–48). In Chromium the frames before the kit hold
one long frame of 0.5–0.8 s in every background mode: the GPU process compiling the first frame's
fixed passes, not variants. Handing the browser every compile at once (as #328 did) held a frame
up for 0.4–0.6 s when the kit appeared; four at a time kept it to 0.1–0.2 s (once 0.6 s, with
the warm-up, at load 60) and drew the kit up to 4 s later. An earlier sweep of the same queue
before it was ported onto #328 (load 19–51, three rounds each) gave, for 1, 2 and 4 at once and
all: 70–193, 87–109, 93–104 and 298–392 ms from the kit on, the kit drawn whole after 13.3–14.1
(once over a minute), 8.1–11.3, 6.1–8.4 and 5.7–6.2 s. A `warm_up` that waits returns in
milliseconds in the browser, since `createRenderPipeline` only queues the work, and the GPU
process then showed no new frame for 13–15 s while it compiled the 78 (those earlier runs).

Firefox 159 could not be measured on this GPU: under `xvfb-run` it was refused a WebGPU device
("Not enough memory left") or lost it to an out-of-memory error, as
[the assessment](webgpu-browser-assessment.md) found before. On lavapipe
(`VK_DRIVER_FILES=…/lvp_icd.json`, one run each, 0.4–0.6 s software frames) the background path
works there too: the longest frame from the kit on was 7.5 s against 16.9 s compiled on the
frame. Firefox's `createRenderPipelineAsync` seems to hold up its GPU process while it compiles,
so there the background shortens the stalls rather than removing them.

### Persistent pipeline cache (#391)

A warm-up moves compiles ahead; a persistent pipeline cache makes a second launch's compiles
cheap. On Vulkan (`wgpu::Features::PIPELINE_CACHE`), `Renderer::with_pipeline_cache` takes a
`wgpu::PipelineCache` that the renderer passes to every render and compute pipeline it creates:
`Renderer::new`'s, the variants compiled on the frame, in `warm_up` and on the pipeline workers,
and the sky, grass, ambient occlusion, bloom, TAA, culling and particle passes created later
(a unit test in `src/renderer/pipeline_cache.rs` fails on any descriptor in `src/` that
leaves it out).
The game creates it from the bytes it stored last time, or empty, and stores
`PipelineCache::get_data()` after the warm-up and on exit:

```rust
use render_engine::renderer::{Renderer, create_pipeline_cache};

// With PIPELINE_CACHE requested where the adapter has it ([Setup](#setup)).
// One file per adapter, driver and backend; `None` off Vulkan.
let path = wgpu::util::pipeline_cache_key(&adapter.get_info())
    .map(|key| cache_dir.join(key));
let bytes = path.as_ref().and_then(|p| std::fs::read(p).ok());
// SAFETY: the bytes are the game's own, written below into its own cache directory.
let cache = unsafe { create_pipeline_cache(&device, bytes.as_deref()) };
let renderer = Renderer::with_pipeline_cache(&device, &queue, format, cache);

renderer.warm_up(&viewport, &warmup);
// After the warm-up, and again on exit: to a temporary file renamed over the old one.
if let (Some(path), Some(data)) = (&path, renderer.pipeline_cache().and_then(|c| c.get_data())) {
    let temporary = path.with_extension("tmp");
    std::fs::write(&temporary, data)?;
    std::fs::rename(&temporary, path)?;
}
```

`create_pipeline_cache` returns `None` on a device without the feature (WebGPU, WebGL 2, Metal,
DX12, or a Vulkan device that did not ask for it), and `with_pipeline_cache(…, None)` is
`Renderer::new`. It is `unsafe` because wgpu cannot prove where the bytes came from: it checks
their header (format, wgpu's ABI, backend, adapter, the driver's cache UUID, length) and falls back
to an empty cache on a truncated, foreign or outdated file (`fallback: true`), but not crafted
bytes past that header. `Headless::with_pipeline_cache(bytes)` does the same for tools and tests.
Frames are the same with or without the cache, from stored bytes or rejected ones
(`tests/pipeline_cache.rs`, on lavapipe, whose driver keeps nothing in the cache, and natively on
NVIDIA).

`cargo run --release --example first_draws -- --mode warm-up --pipeline-cache <file>` reads the
file when it exists and writes it after the last frame. On the RTX 3060 Ti (NVIDIA 595.99.02,
Vulkan), with the driver's own disk cache off (`__GL_SHADER_DISK_CACHE=0`), each line three runs
alternated under one GPU lease (another agent's headless Chromium shared the GPU), milliseconds:

| `--aa` | | warm-up | startup to the first frame | cache file |
| --- | --- | ---: | ---: | ---: |
| `msaa` (100 pipelines) | no cache | 5 606–6 313 | 5 968–6 690 | – |
| | first run (writes) | 5 710–5 802 | 6 097–6 252 | 2.4 MB |
| | second run (reads) | 139–140 | 414–461 | |
| | driver cache on, no `--pipeline-cache` | 5 542–8 583 | 5 781–8 860 | – |
| `taa` (101 pipelines) | no cache | 5 665–7 658 | 6 042–8 045 | – |
| | first run (writes) | 5 786–8 876 | 6 178–9 615 | 2.2 MB |
| | second run (reads) | 176–204 | 459–573 | |
| | driver cache on, no `--pipeline-cache` | 5 601–7 525 | 5 862–7 924 | – |

The driver's own cache did not help here: this machine's `~/.cache/nvidia/GLCache` sits at its
1 GB limit, shared by every Vulkan and OpenGL program that runs on it, and missed every run. A
game's own cache does not depend on what else the player runs.

## Uploading content once

Load glTF the way the client does today (`gltf::import_slice`), but hand the engine the
attributes and textures instead of baking colours into vertices:

```rust
let mut mesh = MeshData {
    positions, normals,              // POSITION, NORMAL
    uvs,                             // TEXCOORD_0; empty if absent
    uvs_1,                           // TEXCOORD_1 (#337); empty if absent
    tangents,                        // TANGENT; empty if absent
    colors,                          // COLOR_0 as linear RGBA; empty if absent
    joints, weights,                 // JOINTS_0, WEIGHTS_0 for skinned meshes; else empty
    wind,                            // _WIND (foliage wind weights, #312); empty if absent
    indices,
};
if has_normal_map && mesh.tangents.is_empty() {
    mesh.generate_tangents()?;       // MikkTSpace, identical to Bevy's
}
let mesh_id = world.add_mesh(&mesh);

let base = world.add_texture(&TextureData {
    width, height,
    format: wgpu::TextureFormat::Rgba8UnormSrgb,   // colour; Rgba8Unorm for normal/MR/occlusion
    levels,                                         // level 0 first; the engine never makes mips
    sampler: Sampler::default(),                    // glTF default: repeat, trilinear
});
let material = world.add_material(&StandardMaterial {
    base_color: Vec4::from(pbr.base_color_factor()),
    base_color_texture: Some(base),
    metallic_roughness_texture: Some(mr),           // G = roughness, B = metallic
    normal_map_texture: Some(normal),
    alpha_mode: AlphaMode::Mask(0.5),
    double_sided: material.double_sided(),
    ..StandardMaterial::default()
});
```

`oracle/src/content.rs` (`Assets::load_gltf`) is a complete glTF-to-engine mapping that follows
Bevy's glTF loader. Copy it as a starting point.

Handles stay valid until they are removed. In the client, the `resource_key → GpuMesh` cache in
`graphics/frame.rs` becomes `resource_key → MeshId`. Unlike the current `Weak` pointer check,
nothing is uploaded again unless the consumer asks for it:

- `world.set_mesh(id, &data)` rewrites every stream of a mesh and its indices, in place when
  the vertex and index counts are unchanged. Use it when the topology or the surface
  attributes change, not for a new pose.
- `world.set_mesh_positions_normals(id, &positions, &normals)` rewrites only a mesh's positions
  and normals (two buffer writes, nothing re-interleaved, no index rewrite). It is the
  per-frame call for meshes still posed on the CPU; see [Skinned meshes](#skinned-meshes) for
  the GPU path.
- For hit flashes and animated glow, use `world.set_material_colors(id, base_color, emissive)`.
  It writes the linear base RGBA and emissive RGB of a standard material in one 32-byte
  uniform update on wgpu. It keeps textures and the alpha mode in place.
- Use `world.set_material(id, &material)` to change other fields. With the same textures it
  writes the full material uniform. A texture change builds a new bind group.
- `remove_mesh`, `remove_texture` and `remove_material` free a handle. A removed texture stays
  alive for as long as a material still uses it.

### Handles and texture ownership (#397)

Every handle (`MeshId`, `TextureId`, `MaterialId`, `SkinId`, `EmitterId`, `InstanceId`,
`GrassTileId`) holds a slot and the generation that filled it. A removed slot is reused under the
next generation, so a removed handle is never handed out again and never names a newer item:
using it panics like any removed handle, and removing it again does nothing. Handles are opaque;
compare them for equality only.

A material binds its textures when it is added or set and keeps them, with their samplers,
whatever happens to their handles afterwards:

- `remove_texture` frees the handle; the GPU texture lives on in the materials that bind it and
  goes with the last of them (removed, or set to other textures).
- `set_texture_anisotropy` rebinds every material whose bound textures change sampler, removed
  textures included; the others are not touched.
- `set_material` with the removed texture's old handle keeps what the material already binds
  through it (a tint every frame stays a uniform write). A removed handle the material does not
  bind, in `add_material` or `set_material`, panics; nothing is ever rebound to whatever took
  the slot.
- Emitters and overlay images name their texture per frame: `add_emitter` and `set_emitter`
  panic on a removed texture, and a frame that draws one panics. Stop using a texture there
  before removing it.

Before #397 a removed handle was handed out again by the next upload, and a material edited
with it rebound to the new texture. Consumers that relied on that pass the new handle instead.

The `Material` fields used today map as follows:

| Today | `StandardMaterial` |
| --- | --- |
| `color` | `base_color.xyz` |
| `opacity` | `base_color.w`; set `alpha_mode: AlphaMode::Blend` when it is below 1 |
| `emissive` | `emissive` |
| `unlit` | `unlit` |
| `double_sided` | `double_sided` |

Procedural `mmorpg-presentation` geometry keeps its per-vertex colours in `MeshData::colors`.

## Skinned meshes

The engine skins on the GPU the way Bevy does (`SkinnedMesh`): the mesh keeps its bind pose,
each instance names a joint palette, and the vertex shaders (main and shadow passes) blend
four joint matrices per vertex. A new pose uploads one 64-byte matrix per joint instead of the
mesh.

```rust
// Once per mesh: the bind pose with JOINTS_0 / WEIGHTS_0.
let body = world.add_mesh(&MeshData { joints, weights, ..bind_pose });
// Once per figure: a palette, then a new pose each frame.
let skin = world.add_skin(&palette);
world.set_skin(skin, &palette);
// Every instance of a mesh with joints names a skin; instances may share one.
Instance { mesh: body, material, world_from_local: unit_transform, skin: Some(skin) }
```

`palette[j]` is joint `j`'s transform relative to the skinned mesh times its inverse bind
matrix, `local_from_joint * inverse_bind[j]`. That is glTF's joint matrix without the
mesh node's inverse global transform, and Bevy's `joint_global * inverse_bindpose` without the
world part: `world_from_local` still places the figure, so the palette stays the same wherever
the unit stands. Culling follows the pose: each mesh keeps a bind-pose box per joint (Bevy
`SkinnedMeshBounds`), and `prepare` unions them under the palette. `oracle/src/content.rs`
(`Assets::load_skin`) computes a palette from a glTF skin; the `skinned_figure` oracle scenario
renders one against Bevy.

**Switching the mmorpg native client** (`crates/mmorpg-presentation` CPU skinning,
`graphics/frame.rs` uploads):

1. Upload each skinned unit mesh once in its bind pose with `joints` and `weights`, keyed by
   resource as other meshes are; drop the per-unit posed copies.
2. Give each moving unit a `SkinId` (`add_skin` when it spawns, `remove_skin` when it
   despawns).
3. Each frame, where the client now evaluates the animation and skins vertices, stop after the
   joint matrices: build the palette (`model_from_joint * inverse_bind`, which the CPU skinning
   loop already computes per joint) and call `set_skin`. Delete the vertex loop and the
   `set_mesh` call.
4. Put `skin: Some(id)` on the unit's instances and keep `world_from_local` as the unit's
   transform; every other instance gets `skin: None`.

Until step 3 lands, a CPU-skinned unit should call `set_mesh_positions_normals` instead of
`set_mesh`. Measured with `cargo run --release --example mesh_upload` (89 figures, 110 k
vertices, RTX 3060 Ti, including submit and the GPU taking the writes): `set_mesh` 2.48 ms
per frame (27.9 µs per mesh), `set_mesh_positions_normals` 1.01 ms (11.3 µs), `set_skin` with
65-joint palettes plus the whole `prepare` 0.39 ms (4.4 µs), of which `prepare` alone takes
0.09 ms. GPU skinning also removes the client's own CPU skinning (about 6 ms per frame in
mmorpg#588).

## Every frame

```rust
let frame = surface.get_current_texture()?;
let view = frame.texture.create_view(&Default::default());

// The game's clock (Greyhaven's day cycle) gives the hour; the engine only needs directions.
let cycle = DayCycle { noon_elevation: 60f32.to_radians(), moon_lag_hours: 12.0 };
let scene = Scene {
    camera: Camera { eye, target, up: Vec3::Y, fov_y, near: 0.2, ev100, shadow_filter, tonemapping },
    clear_color: Vec3::ZERO,
    sun: Some(Sun { direction: -cycle.to_sun(hour), color: Vec3::ONE, illuminance: RAW_SUNLIGHT, shadows }),
    moon: Some(Moon { direction: -cycle.to_moon(hour), color: moon_tint, illuminance: 0.3 }),
    sky: Some(Sky::default()),       // sky, aerial perspective and the sky's ambient light
    ambient: Ambient { color: Vec3::ONE, brightness: 0.0 },
    environment: None,                // the sky's own environment light replaces it
    point_lights, spot_lights, shadow_maps: ShadowMapSizes::default(), fog: None,
    overlay: hud_quads(width, height),  // crosshair, health bar: see "HUD overlay" below
};
let instances: Vec<Instance> = draws.iter().map(|d| Instance {
    mesh: mesh_ids[&d.resource_key],
    material: d.material_id,
    world_from_local: d.model,          // a negative determinant (mirroring) is handled
    skin: d.skin_id,                    // Some for skinned meshes, else None
}).collect();

renderer.prepare(&mut viewport, &world, &scene, &instances);
let mut encoder = device.create_command_encoder(&Default::default());
renderer.encode(&mut encoder, &viewport, &world, &view, None);
// Other UI (text, menus) goes on top, as today: same view, LoadOp::Load, no depth.
egui_paint(&mut encoder, &view);
queue.submit([encoder.finish()]);
frame.present();
```

- **Order of draws.** `prepare` sorts the instances: opaque, then alpha-masked, then blended
  from back to front by instance origin (Bevy's phases). The consumer does not sort them.
- **Calls into the GPU (#221).** `encode` returns `EncodeWork`: the render passes it began, their
  draws, the state calls it made (`set`: pipelines, bind groups, vertex and index buffers) and
  those it left out because the pass had that state bound already (`skipped`). Each pass starts
  with nothing bound; within it a call is left out only for the same pipeline, the same bind
  group with the same dynamic offsets, or the same buffer at the same offset and size (and index
  format). A pipeline change keeps what is bound, as WebGPU's `setPipeline` does. Meshes share
  vertex and index buffers by kind, unskinned and skinned, so consecutive draws of different
  meshes mostly bind nothing. The same calls are made natively and in the browser, so a profile's
  call counts can be read from `EncodeWork` natively. Adopting it is a dependency update with no
  code change (`cargo update -p render-engine`, plus `-p render-engine-web` for the browser
  build); compare `EncodeWork` and `encode` times at the same views before and after.
- **Culling.** `prepare` frustum-culls every instance per view (the camera, each sun cascade,
  spot map and point-light cube face) against its mesh's bounds, which the `World` computes
  from the positions on `add_mesh`, `set_mesh` and `set_mesh_positions_normals` (skinned
  meshes: per joint, under the current palette). List the whole scene; the engine drops what a
  view cannot see.
- **GPU culling (experimental, off by default).** `viewport.set_culling(&renderer,
  Culling::GpuIndirect)` moves the frustum tests of opaque and alpha-masked unskinned instances
  into a compute pass and draws them with one indirect draw per run and view; blended and skinned
  instances stay on the CPU path in the same frame. It needs `INDIRECT_FIRST_INSTANCE` (request it
  alongside the features above) and five storage buffers per stage; where they are missing,
  `set_culling` returns `GpuCullingUnsupported` and the viewport stays on `Culling::Cpu`. See the
  [experiment](gpu-driven-experiment.md) before turning it on: it saves CPU work on instance-heavy
  scenes and costs it on draw-heavy ones.
- **Sun shadow cost (opt-in, #184).** Bevy draws every caster into every cascade every frame,
  and so does a default `SunShadows`. Two fields that are not Bevy's cut that, as
  `packages/three-lighting` does on the web:
  - `min_caster_texels: n`: in each cascade, an instance whose box's half diagonal is below `n`
    of that cascade's texels casts nothing there (its shadow would be a texel or two). Applied
    by the CPU culling and by `Culling::GpuIndirect` alike; `work().shadow_size_culled` counts
    what the CPU dropped.
  - `cascade_update_intervals: [1, 2, 2, 2]`: cascade `i` with an interval `k > 1` is redrawn on
    the frames where `(frame + i) % k == 0` (cascades of one interval take turns) and in between
    keeps its map and the matrices it was drawn with, so its texels stay put and nothing swims;
    a moving caster's shadow there lags by up to `k − 1` frames. A kept cascade is neither culled
    for nor drawn (`work().cascades_kept`, and `views` is that much lower). A staggered cascade
    is fitted with a margin of 5 % of its diameter in whole metres and redrawn early when the
    view slice no longer fits inside it with 8 texels to spare, when the sun turns by more than
    half a degree, or when the settings, the map size or the world change. A frame prepared but
    never encoded drew no map: the cascades it was to redraw are redrawn by the next frame.

  Both change the image only where they are meant to: the smallest shadows of a far cascade,
  and the exact texel grid of a staggered cascade.
- **Per-instance shadow casting (opt-in, #185).** `Instance::shadow` (`ShadowCasting`, default
  `ShadowCasting::ALL`, which is Bevy's) says which shadow views an instance casts into and with
  what mesh, as `packages/three-lighting`'s `userData` does on the web:
  - `casts: false` (`ShadowCasting::NONE`): no shadow anywhere (Bevy `NotShadowCaster`).
  - `sun_cascades: n`: only the `n` nearest sun cascades (spot and point views ignore it), for
    detail too small to show in the far ones.
  - `proxies: [Some(mesh), ..]` (`ShadowCasting::proxy(mesh)` for all): the mesh it casts with
    into each cascade, the first also into spot and point views; e.g. a unit casting through a
    simplified skinned mesh. The proxy draws with the instance's transform, material and skin,
    so it needs positions, the same skeleton's joints and weights when skinned, and UVs under
    an alpha-masked material. Culling keeps using the instance's own box.

  A static retained instance with a cascade limit stays in its grid cell (cells know the range
  of their instances' limits); a proxy costs no test of its own (#647). Under
  `Culling::GpuIndirect` an instance with anything but the default is culled on the CPU, with a
  CPU draw beside its group's indirect one.
- **Virtual geometry (opt-in experiment, #165).** `World::add_cluster_mesh` takes a mesh with a
  cluster hierarchy built consumer-side; `Viewport::set_virtual_geometry(VirtualGeometry::Cut {
  pixels })` draws its instances at a cut chosen per frame from the camera, in every view. Off
  (the default) they are ordinary meshes of their source clusters. `Viewport::set_cut_selection(
  &renderer, CutSelection::Gpu)` selects and culls the cut in a compute pass instead of in
  `prepare` (#195); it needs `MULTI_DRAW_INDIRECT_COUNT` and `INDIRECT_FIRST_INSTANCE` on the
  device and returns `GpuCutUnsupported` without them. Not for the games (ADR 0001);
  see [virtual geometry mode](virtual-geometry-mode.md) for the contract, the measurements and
  what is missing.
- **Clustered lighting (the default, #94).** `Viewport::new` assigns lights with
  `LightAssignment::Clustered(ClusterConfig::default())`: each fragment loops over its view-space
  cluster's lights instead of every point and spot light, with the same image. The lists are
  built on the CPU in `prepare`, with no extra pass. It needs four bind groups and five storage
  buffers per fragment stage; on a device without them `Viewport::new` falls back to
  `LightAssignment::PerFragment` (`viewport.light_assignment()` says which path is active, and
  `set_light_assignment` with `Clustered` returns `ClusteredLightingUnsupported`). A cluster over
  `max_lights_per_cluster` falls back to every light, with the same output.
  `viewport.set_light_assignment(&renderer, LightAssignment::PerFragment)` selects the reference
  loop, and `Clustered` with another `ClusterConfig` another grid or limit. The clustered
  pipelines compile once per `Renderer`, on the first viewport. See the
  [experiment](forward-plus-experiment.md): it costs CPU in `prepare` and saves GPU time, more as
  lights are added (2.7–6.4 ms of GPU per frame on Greyhaven's 13 point lights).
- **Resize.** Call `viewport.resize(&renderer, width, height)` together with
  `surface.configure`.
- **Units.** `Scene` uses Bevy's physical units: illuminance in lux, light power in lumens,
  ambient light in cd/m², exposure as EV100. The client's day cycle (`Environment::at`) has to
  produce these instead of today's unitless intensities.
- **Sky and day cycle.** With `Scene::sky`, the sun's illuminance is its light above the
  atmosphere (`RAW_SUNLIGHT`): the atmosphere's transmittance reddens and dims it towards the
  horizon and the disc's share above the horizon fades it out, so the client sets directions,
  not colour curves. The moon is a second, unshadowed directional light with its own disc. The
  sky also lights the scene: each frame it is filtered into diffuse and specular cube maps (Bevy
  `AtmosphereEnvironmentMapLight`), so leave `ambient` at 0 and `environment` at `None`. Only
  exposure is left to the client; the oracle's `sky_day_cycle_*` views use EV100 14.5 at noon,
  13.5 with the sun at 15°, 11 at 2° and 3.5 at night (sun 10° below the horizon).
- **HUD overlay (#101, #163).** `Scene::overlay` lists `OverlayQuad`s that `encode` draws over
  the tone-mapped frame, in list order (later on top), with no depth test, exposure, fog or tone
  mapping: a crosshair stays visible against a wall 0.1 m away and keeps its colour at any
  EV100. Positions and sizes are in output pixels from the top-left corner (CSS and Bevy UI
  `Val::Px`); `OverlayQuad::new(position, size, color)` makes a rectangle and
  `OverlayQuad::centered(center, size, color)` places a crosshair bar. `color` is linear RGB with
  straight alpha, like every scene colour, blended source-over in linear light as Bevy UI does;
  convert a CSS or sRGB colour with the sRGB transfer function first (Bevy
  `Color::srgba(..).to_linear()`), so the native HUD matches the browser's CSS one.
  `.rounded(radius)` rounds the corners (Bevy `BorderRadius`, clamped to half the shorter side,
  anti-aliased over a pixel as Bevy UI does). `.with_image(OverlayImage { texture, uv_min, uv_max })`
  shows part of a `World` texture tinted by `color` (Bevy `ImageNode` with a `rect`), sampled
  with the texture's own sampler: HUD icons, or text from a glyph atlas the client rasterizes
  (white texels, the glyph's coverage in alpha, at the size it is drawn) and grows with
  `World::write_texture(texture, origin, size, pixels)`, which rewrites a region of level 0 in
  place. The quads cost one draw per run of quads sharing an image in the tone-mapping pass, no
  extra pass. Each viewport keeps the packed rectangles. Only the span from the first to
  the last changed rectangle uploads, or the whole list when the buffer grows. Changing
  only the texture handle updates the draw bindings without uploading rectangle data.

  ```rust
  let centre = Vec2::new(width as f32, height as f32) / 2.0;
  let white = Vec4::new(1.0, 1.0, 1.0, 0.9);
  scene.overlay = vec![
      OverlayQuad::centered(centre, Vec2::new(24.0, 2.0), white),
      OverlayQuad::centered(centre, Vec2::new(2.0, 24.0), white),
      // A health bar as a pill, and a glyph from the client's text atlas.
      OverlayQuad::new(Vec2::new(40.0, height as f32 - 68.0), Vec2::new(220.0 * health, 14.0), red)
          .rounded(7.0),
      OverlayQuad::new(pen, glyph.size, white).with_image(OverlayImage {
          texture: atlas,
          uv_min: glyph.uv_min,
          uv_max: glyph.uv_max,
      }),
  ];
  ```
- **Depth.** The engine's depth buffer is reverse-Z and 4× MSAA, and stays internal. Picking
  keeps working because it uses CPU rays (`PickRay`) and does not read the depth buffer.
- **Headless.** `headless::Headless::render(&mut viewport, &world, &scene, &instances)` runs the
  same `prepare` and `encode` into an offscreen target and reads the pixels back. Tests and the
  oracle use it. For GPU timing, pass `FrameTimestamps { query_set, first }` to `encode`: it
  writes a begin and an end timestamp on each pass (`viewport.timestamp_queries()` in all);
  the frame's GPU time is the sum of the spans.

## Retained instances

Scenery that does not move need not be listed every frame. An instance added to the `World` is
drawn every frame, in every viewport, beside the frame's listed `instances`, until it is removed:

```rust
// Once, when the zone's scenery is built.
let scenery: Vec<InstanceId> = props.iter().map(|p| world.add_instance(Instance {
    mesh: mesh_ids[&p.resource_key],
    material: p.material,
    world_from_local: p.transform,
    skin: None,
    shadow: ShadowCasting::ALL,
    appearance: Appearance::DEFAULT,
})).collect();

// When a prop changes (a door opens, a level of detail switches):
world.set_instance(scenery[i], Instance { world_from_local: door_transform, ..world.instance(scenery[i]) });
world.remove_instance(scenery[j]);

// Every frame: only what moves (units, projectiles) is listed.
renderer.prepare(&mut viewport, &world, &scene, &units);
```

Bevy's retained render world is the model: a mesh entity's render data persists, and only changed
entities are extracted again. Each viewport keeps a copy of the world's retained instances and,
in `prepare`, derives rows for instances added, changed or removed since its last `prepare`
(`set_instance` with an unchanged value is no change), plus those whose mesh was
edited, or whose material was in a way that moves their draws (its alpha mode, sides or features). The viewport uploads listed rows together. Adjacent dirty retained rows share that write,
bridging up to 16 clean rows. More distant edits keep separate destination ranges.
`work().instance_uploads` counts those ranges and `work().upload_bytes` includes the clean
rows they span. On browser WebGPU, when dirty and listed rows total at least 8 KiB before
merging, one temporary mapped buffer supplies all ranges with ordered GPU copies (#586).
The browser fills that fresh mapping directly from WASM in one write, avoiding a copy
of its initial contents into WASM (#621). The browser pipeline test checks both
directions of the transfer on a mesh upload.
This trades one allocation (included in `work().allocations`) and a submission for fewer
blocking browser writes. Small updates and native rendering keep direct queue writes.
Mesh uploads use the same threshold per mesh (#588). One transfer supplies its vertex
streams and padded indices across buffers. A pose update writes only positions and normals,
leaving the topology intact. Mesh batches estimated above the device's single-buffer
limit keep direct writes.
Textures of 8 KiB and more go the same way in browsers, every mip in one mapped buffer: a queue write
waits while the browser's GPU process is busy, as it is while a page loads and compiles. worldgen's
startup spent 283 ms inside its texture writes and 85 this way (`write_texture` for a region still
writes).

An added, removed or changed instance joins or leaves its grid cell, draw or list by
itself (`work().regrouped`), so nothing is re-sorted whole however many instances the game adds
and removes a frame; blended ones are ordered by depth and skinned ones posed from their skin
every frame.

- **Culled by grid cell (#183).** The static retained instances (not skinned, not blended, none
  reaching more than 8 m from its centre) sit in a 16 m grid. Each view tests the cells and drops
  or takes a cell whole when it lies clearly outside or inside, testing one by one only the
  instances of the cells it straddles. The cells' tests are conservative, so every view keeps
  exactly the instances testing each one keeps. Listed, skinned, blended and large instances are
  tested one by one, as before. A cell's bounds grow with what joins it and stay as they were
  when instances leave; once about half the instances in cells have left one, the grid is
  rebuilt tight.
- **Same image.** Retained instances take the instance buffer's first rows, one per handle slot,
  so among otherwise equal instances they draw first: the static ones by cell, the others by
  slot. `tests/retained_instances.rs` checks the image is the one of listing them first,
  bit for bit, also under `Culling::GpuIndirect`.
- **Lifetimes.** A retained instance's mesh, material and skin must outlive it; `prepare` panics
  on a removed one, as for a listed instance. A removed instance's slot may be reused, never its handle ([Handles and texture ownership](#handles-and-texture-ownership-397)).
- **Cost.** On Greyhaven Vale in the mmorpg native client (`outpost_frame_time`, its scenery
  batches and trees retained in a local trial, about 616 units and props still listed; RTX 3060 Ti,
  Ryzen 7 5700X, three runs), `prepare` falls from 2.98–3.28 to 1.29–1.54 ms on the four views,
  the upload from 4.1–4.4 to 0.96–0.99 MB a frame and `render_ms` by 1.7 to 2.2 ms; GPU time and
  the culled counts and draws are unchanged. What remained was mostly culling (`N · V` box
  tests), which the grid cuts (#183: `scale_frame`'s 22 000 retained instances in five views,
  `prepare` 1.06 → 0.32 ms).
  `cargo run --release --example retained_instances` reproduces the saving without the game
  (26 016 instances, five views: 3.27 → 1.18 ms, 3.43 → 0.10 MB).
- **The game owns what is retained.** The engine draws a retained instance exactly as set; the
  game's entities stay the source of truth (D7).

### Per-instance tint and fade (#277)

`Instance::appearance` gives each instance a linear RGB `tint` multiplying its base colour (one
material for every biome or variety tint) and a dither `fade` in −1..=1 for LOD and distance
cross-fades that dissolve instead of popping. A fade `t` keeps that share of the instance's pixels
by a screen-space dither (interleaved gradient noise); `t − 1` keeps exactly the complement, so an
outgoing LOD at `t` and the incoming one at `t − 1` together cover each pixel once:

```rust
let t = 1.0 - blend; // 1 → 0 over the transition
world.set_instance(old_lod, Instance { appearance: Appearance { fade: t, ..look }, ..old });
world.set_instance(new_lod, Instance { appearance: Appearance { fade: t - 1.0, ..look }, ..new });
```

The tint is stored in the instance row's padding and the fade in 16 bits of its flags, so rows
stay 112 bytes and `Appearance::DEFAULT` costs nothing. An opaque instance draws with the masked
pipelines while it fades (the opaque ones keep early depth testing); its shadows and SSAO prepass
dither alike, blended materials multiply their alpha by `|fade|` instead. `world::fade_keeps` is
the dither's reference. On the web, the tint is three's `InstancedMesh.setColorAt` and the fade
`new LitMaterial({ instanceFade: true })` with an `instanceFade` `InstancedBufferAttribute` (one
float per instance); there shadows draw whole.

Cost, `cargo run --release --example instance_fade` (20 000 retained rocks, 1920×1080, RTX 3060 Ti,
median GPU ms over 300 frames): plain / tinted / every fourth rock mid cross-fade (two dithered
copies each) — low 0.542 / 0.543 / 0.648, medium 0.630 / 0.631 / 0.749, high 0.801 / 0.801 /
0.965. Tints are free; fading instances cost what drawing both LODs through the masked
pipelines costs, and only while they fade.

## Work contracts

`Viewport::work().cpu_triangles` and `cpu_shadow_triangles` count submitted indexed
triangles in the main and shadow views, respectively, after CPU frustum culling and
before clipping/rasterization. They multiply each draw's triangle count by its visible
instance count. GPU-indirect draws are excluded because their instance counts require
readback; these counters must not be reported as the total with GPU culling enabled.

The engine's CPU-side frame work and edit costs are counted where they happen and held to
these growth bounds by `tests/work.rs`, with exact counts over 64, 1 024 and 22 400 instances
(the size of the oracle's `many_instances`), sparse (8 visible) and dense (all visible). GPU
time stays the oracle's local gate (D3). `viewport.work()` reports the last `prepare`,
`world.work()` the edits so far; subtract two readings of the latter.

Run `coding-tooling performance work --root .` for the native and WebGL scaling
checks. It needs the locked Cargo and Bun dependencies, a native adapter supporting
GPU culling, clustered lighting and SSAO, and Playwright Chromium. CI collects the
samples during its normal Rust and Chromium tests. [.performance/contract.json](../.performance/contract.json)
names the dimensions, scale points and bounds. [Render coverage](render-coverage.md)
maps the frame stages to their correctness tests and timing workloads.

`retained_slots_examined` counts the candidates checked by retained-instance synchronization.
Each world keeps its last 256 instance edits. A viewport uses its own last synchronization
tick to gather recent edits and processes the affected slots in slot order. Multiple edits to a
slot take one derivation. An unchanged world has zero candidates. New meshes and materials
cannot invalidate existing handles. First synchronization, a replaced mesh or material, and
history too old for the journal use a complete slot scan. Rebuilding the grid after heavy
churn is counted separately by `regrouped`.

`world.work().particle_step_rows` counts parameter rows uploaded to the particle simulation.
An emitter starts with no update row or indirect draw (#626). Its CPU spawner, seed
and cosmetic budget advance every step. The first spawn or live snapshot enables GPU
work, even for an inactive spawner. Only an empty snapshot (after filtering) or a change
in capacity resets it. The CPU never reads back counts to find the last death. Preparation
keeps the uniform slot so a burst stepped before encode can draw in that same frame.
A burst needs an additional row only if it can spawn at least one particle after cosmetic
thinning and the preceding bursts' capacity claims.
`spawn_count` continues to include requests beyond capacity.

With `N` instances (retained plus listed, `N_l` of them listed), `k` of them visible to the
camera, `V` views (the camera plus every sun cascade, spot map and point-light cube face), `L`
shadowed point or spot lights and `C` grid cells over the static retained instances:

| Operation | Contract |
| --- | --- |
| `prepare` | Culling runs every frame, whether or not anything changed. Each instance tested one by one (listed, skinned, blended, large, or in a cell the view straddles) costs one bounds test per view, plus one sphere test per light whose range it may reach, and a view skips the frustum test of an instance out of that light's range. The cells cost `C · V + C · L` `cell_tests`; a cell a view drops costs its instances nothing, a cell it takes costs a copy of their rows. Every listed instance is written (`N_l` rows, 128 bytes each); nearby changed retained rows can share their write (above). Hidden instances cost their test and, if listed, their instance data, and nothing else. The camera's visible indices (4 bytes each) and draws follow `k`; one draw per mesh/material/face run with a visible instance, retained and listed alike. |
| Unchanged frame | The same work as the previous frame, no GPU allocation, no `World` upload; no retained instance written (`instance_writes` is `N_l`, plus any skinned retained instances, posed each frame). |
| Moved listed instance | The same `prepare` work as an unchanged frame (no extra cost, no saving). |
| `add_instance`, `set_instance`, `remove_instance` | One `instance_edits` each and no upload in the `World`; the next `prepare` of each viewport writes an isolated edit in 128 bytes, independent of how many instances the world retains. It places that instance alone in its cell, draw or list (`regrouped` 1 for an added one or one moved to another cell or draw, 0 for a removed one or one that stays in its cell), except when the cells are rebuilt (`regrouped` then counts all). Setting an unchanged value is no edit. A viewport's first `prepare` on a world, or one whose instance buffer grows, writes every retained row once. |
| `set_mesh`, `set_mesh_positions_normals`, `set_material` | That mesh's or material's bytes alone, independent of what else the world holds. `prepare` never re-uploads content; it derives and writes again the retained instances that use the edited mesh or material. |
| `add_mesh`, and `set_mesh` of another size (#197, #221) | Meshes share sets of vertex and index buffers (slabs), unskinned and skinned meshes each their own kind, so draws of different meshes in a slab bind nothing in between. A mesh goes into the first slab of its kind with room; when none has, the last one grows: new buffers twice the size, the old contents copied on the GPU (`mesh_buffer_growths`; no upload), so growth is amortised over the meshes added. A slab grows up to 2 M vertices and 16 M indices (or the device's buffer limit); a kind whose slabs are all full opens another. Only a mesh too large for a slab gets buffers of its own. `remove_mesh` frees its ranges for later meshes. |
| `encode` (#221) | `EncodeWork` counts the frame's render passes, draws and state calls. An unchanged frame records the same calls. Per pass, a slab's buffers are bound once however many of its meshes draw in a row, and a state call that sets what the pass has bound already is left out (`skipped`). |
| Mutation, removal, mesh bounds, camera cut | Nothing culled is kept between frames, so each shows in the next `prepare`, for retained and listed instances alike. |
| `prepare` with `SunShadows::min_caster_texels` or `cascade_update_intervals` (opt-in, #184) | The size limit adds no test: an instance inside a cascade but too small there is counted in `shadow_size_culled` and left out of `shadow_visible`, the draws and the triangles. A kept cascade is not a view that frame: `views` is lower by `cascades_kept`, its tests are not made, and nothing of it is drawn. |
| `prepare` with `Culling::GpuIndirect` (opt-in) | The CPU tests only blended and skinned instances; the rest cost `gpu_bounds_tests` (`N · V`) on the GPU, with no sphere tests on the CPU. `visible` and `shadow_visible` count CPU-culled instances only (`read_gpu_culled` has the rest). One indirect draw per eligible run and view, emptied by culling or not. Upload drops the visible indices and adds the group and view tables and the indirect arguments. |
| `prepare` with `LightAssignment::Clustered` (the default) | The instance work above, plus one assignment pass over the lights each frame, whatever changed: `light_cluster_tests` box tests over the clusters each light's bounds reach, `light_cluster_entries` list entries, `cluster_overflows` clusters past the limit. The first upload writes the whole table (12 bytes per cluster). Later frames write a single span from the first to the last cluster occupied in either this frame or the previous one, clearing old cells. The index list uses 4 bytes per entry plus the all-lights run. Two consecutive empty assignments skip both uploads on the second frame. The counters are zero with `LightAssignment::PerFragment`. |

Listed instances are culled `O(N_l · V)`; the static retained ones by a one-level grid (#183),
`O(C · V)` plus the instances of the cells a view straddles and those it keeps. The grid and the
retained draw order are derived from what the game set and stay renderer-internal (D7). The Hi-Z
occlusion experiment (`docs/occlusion-experiment.md`) did not pay off. A change that adds work
that grows with hidden instances has to update these contracts and their tests.

## Particles

Emitters live in the `World` next to the meshes, under `EmitterId` handles; their particles live
on the GPU. The game steps them at its simulation rate by recording compute passes into its
encoder; every frame then draws all alive particles as quads in the main pass, after the
blended instances.

```rust
use render_engine::particles::*;

let sparks = world.add_emitter(&Emitter {
    capacity: 256,
    spawner: Spawner::rate(96.0),            // or Spawner::once(n), Spawner::burst(n, period)
    seed: 0x5eed_0001,
    // Applied in order; each random value draws from the particle's stream in this order.
    init: vec![
        InitModifier::PositionSphere { center: Vec3::ZERO, radius: 0.05, dimension: ShapeDimension::Volume },
        InitModifier::Velocity(Value::Uniform { min: Vec3::new(-0.4, 5.6, -0.8), max: Vec3::new(1.2, 6.4, 0.8) }),
        InitModifier::Lifetime(Value::Const(1.5)),
    ],
    accel: Vec3::new(0.0, -9.81, 0.0),
    // (x, y) in metres; with `Orient::AlongVelocity`, x is the streak's length.
    size_over_life: Some(Gradient::new(vec![(0.0, Vec2::new(0.24, 0.03)), (1.0, Vec2::new(0.08, 0.02))])),
    color_over_life: Some(ColorOverLife {
        gradient: Gradient::new(vec![(0.0, Vec4::new(1.5, 2.5, 4.0, 1.0)), (1.0, Vec4::new(0.1, 0.3, 0.8, 0.0))]),
        blend: ColorBlend::Overwrite,
    }),
    orient: Orient::AlongVelocity,           // or Orient::CameraPlane
    // A texture in the same world, optionally a flipbook run once over each particle's life.
    texture: Some(ParticleTexture {
        texture: spark_texture,
        mapping: TextureMapping::Modulate,
        flipbook: None,                      // Some(Flipbook { grid: UVec2::new(2, 2), frames: 4 })
    }),
    roundness: 0.0,                          // 0 = square quads, 1 = discs
    depth_fade: 0.0,                         // metres of soft edge against geometry; 0 = hard
    lighting: None,                          // Some(ParticleLighting::diffuse()): lit like a StandardMaterial quad
    fog: false,                              // true: the scene's distance fog applies
    blend: ParticleBlend::Add,               // or ParticleBlend::Alpha (emitters back to front)
    active: true,
    cosmetic: true,                          // ambient effect: thinned by a quality profile's budget
});
world.set_emitter_transform(sparks, torch.world_from_local);   // where new particles spawn

// In the game loop, once per simulation tick, into the frame's encoder before `encode`:
world.step_particles(&mut encoder, dt, None);
```

- **Units.** Positions in metres, velocities in m/s, lifetimes in seconds. Colours are linear
  HDR and are written as they are, without the camera's exposure (like hanabi's), unless the
  emitter is lit.
- **Stopping.** `set_emitter(id, &Emitter { active: false, ..desc })` stops spawning and lets
  alive particles finish; `remove_emitter` drops them at once.
- **Stepping.** `step_particles` ticks the spawners on the CPU and records one compute pass
  (spawn and init, then age, reap and move) for all emitters at once. Several steps can go into
  one encoder; a frame rendered without a step shows the last step's particles again. Pass
  `FrameTimestamps` to time the pass (two queries).
- **Statistics.** `world.spawn_count(id)` is the last step's spawn count (CPU).
  `world.read_alive_particles().await` reads every emitter's alive count back from the GPU, for
  tests and tools. It is async, like `Renderer::read_gpu_culled` and
  `Renderer::read_cluster_diagnostic`: natively the future completes on its first poll
  (`pollster::block_on`), in the browser once the GPU has written the counts (#129).
- **Limits.** At most 8 init modifiers per emitter and 8 keys per gradient.
- **Cosmetic budget.** `cosmetic: true` marks an effect the game does not depend on. Such an
  emitter spawns only `World::set_cosmetic_particle_scale` (a quality profile's
  `cosmetic_particles`, [Quality profiles](#quality-profiles-202)) of what its spawner and bursts
  ask for; the others always spawn everything.
- **Velocity cones.** `InitModifier::VelocityCone { direction, spread, speed }` throws each
  particle in a direction uniform over a cone of half-angle `spread` radians around
  `direction` (up to π, the whole sphere) at `speed`. asset-tooling's burst presets
  (`direction`, `spread`, `speed: [min, max]`) map onto it field for field, with
  `speed: Value::Uniform { min, max }`.
- **Simulation space.** Particles live in world space: moving the emitter moves where new ones
  spawn, not the ones already alive.
- **Draw order.** Emitters are drawn back to front by their transform's position, additive and
  alpha-blended alike (as Bevy sorts hanabi effects); inside an emitter the order is the GPU's
  alive-list order, as in hanabi.
- **Lit and fogged (opt-in).** By default particles are not lit by the scene's lights, the
  camera's exposure does not scale them and fog does not apply to them: bevy_hanabi renders
  them this way, and it is the oracle (technical decisions D9). `lighting:
  Some(ParticleLighting::diffuse())` shades each particle as a Bevy `StandardMaterial` quad
  facing the camera, its colour the base colour: the sun with its shadows, the moon, point and
  spot lights, ambient and environment light and the exposure apply, so smoke darkens at night
  and dust inside a shadow. `ParticleLighting::default()` is Bevy's default material (roughness
  0.5, reflectance 0.5); `diffuse()` drops the specular light, for smoke, dust, mist and spray.
  Give a lit emitter albedo-like colours (≤ 1). `fog: true` blends the scene's distance fog
  into the particle's colour, lit or not (keep fire and sparks unlit and fogged). Lit and
  fogged emitters bind the lit pass's lights and shadow maps and loop over every point and spot
  light (not the clustered lookup).
- **Soft edges (opt-in).** By default a particle is cut hard where it meets geometry (depth
  tested, as in hanabi). `depth_fade: 0.3` fades it out over the last 0.3 m in front of the
  opaque scene, for smoke, fire, mist and spray against the ground. A frame with a soft emitter
  draws all particles in one extra pass (`"particles"` in `Viewport::pass_labels`) that reads
  the depth target; nothing changes for frames without one. Keep it 0 for sparks and other
  small, fast particles, where the edge is not visible.
- **Triggered bursts.** `world.burst(id, count, world_from_emitter)` spawns `count` particles on
  the next step at that transform, through the emitter's init modifiers, on top of its spawner
  (usually inactive for impact effects). Several bursts in one step each spawn where they were
  triggered, so one emitter serves every impact of its kind; `spawn_count` includes them.
- **Consumer-fed particles.** For particles whose state the game owns (physics debris,
  server-authoritative projectiles), `world.set_particles(&mut encoder, id, &states)` replaces
  the emitter's particles with `ParticleState`s (world-space position and velocity, age,
  lifetime, size, linear colour; `..Default::default()` gives an infinite lifetime). The next
  frame draws them through the emitter's size and colour over life, flipbook, orientation,
  texture, lighting and fog. Steps after it age, accelerate and move them like spawned
  particles until the next snapshot, which smooths between server updates; for states that
  must stay put, give no velocity or acceleration. States past their lifetime and beyond the
  capacity are left out. To feed every frame, keep the emitter inactive and call
  `set_particles` after `step_particles` in the same encoder. render-engine never sees the
  physics or network types: convert to `ParticleState` in the game.

```rust
// An impact: sparks at the hit point, 24 of them, on the next step.
world.burst(impact_sparks, 24, Mat4::from_translation(hit.position));

// Debris from the physics engine, every frame after the step.
world.step_particles(&mut encoder, dt, None);
let states: Vec<ParticleState> = debris
    .iter()
    .map(|d| ParticleState { position: d.position, velocity: d.velocity, size: 0.1, ..Default::default() })
    .collect();
world.set_particles(&mut encoder, debris_emitter, &states);
```

- **Many emitters.** Each emitter is one indirect draw and 768 bytes of step upload per step,
  live particles or not; its texture's bind group is built once with the texture.
  `examples/emitter_cost.rs` measures about 1.7 µs of CPU per emitter and frame at 1000 to 2000
  emitters (#85). Remove emitters a game no longer needs rather than leaving them inactive.
- **Cost.** `particles_100k` (about 100k alive in one fountain plus 50 small effects) runs on
  the GPU; see the oracle report for its timings against hanabi.

## Dynamic render resolution (#203)

`Viewport::set_render_scale(&renderer, scale)` renders the scene at `scale` of the output size
per axis. `scale` is clamped to `MIN_RENDER_SCALE` (0.25) ..= 1, and `render_size()` gives the
scene's targets.
- Every scene pass draws into the smaller targets: shadows, the main pass, sky, water and
  particles.
- Tone mapping then samples that frame bilinearly up to the output size.
- The overlay is drawn after that, so **the HUD keeps the output's resolution**: an opaque quad's
  pixels are the same at any scale.
- At 1, the default, nothing changes (`tests/render_scale.rs`: bit-identical).
- A change of render size reallocates the scene's targets, like a resize. `resize` keeps the
  scale.

The engine never changes the scale on its own. `render_engine::render_scale` has the two pieces a
game wires up:

- **`RenderScaleController`.** It turns frame times into a scale, as plain deterministic
  arithmetic (the same trace gives the same scales), configured by `RenderScaleConfig`:
  - **Bounds:** `min` and `max`, default 0.5..=1. It starts at `max`.
  - **Target:** `target_ms`, default 15 ms (60 Hz with a margin), with `hysteresis` (±10 %) as a
    dead band.
  - **Pacing:** it averages `smoothing_frames` (15) frames and waits `cooldown_frames` (30) after
    each change.
  - **Steps:** the controller rounds candidate scales down in increments of `step` (0.05).
    Configured bounds can fall between steps. A fast frame can raise the scale by up to
    `max_rise` (0.1) or hold it. A slow frame can drop as far as the measured time asks
    (cost follows the square of the scale).
  - **Overrides:** `set_fixed(Some(s))` holds a scale and `None` releases it. `reset()` forgets
    the average, which a game calls after a resize or a device pixel ratio change.
- **`GpuFrameTimer`.** It gives the live GPU time of rendered frames from timestamp queries, read
  back without waiting (a few frames late, a frame skipped while every slot is in flight). It
  needs `TIMESTAMP_QUERY` and works the same natively and on WebGPU.

```rust
use render_engine::render_scale::{GpuFrameTimer, RenderScaleConfig, RenderScaleController};

let mut control = RenderScaleController::new(RenderScaleConfig { target_ms: 12.0, ..Default::default() });
let mut timer = GpuFrameTimer::new(&renderer); // None without timestamp queries

// Each frame:
renderer.prepare(&mut viewport, &world, &scene, &listed);
let mut encoder = renderer.device().create_command_encoder(&Default::default());
let stamps = timer.as_mut().and_then(|t| t.begin(&viewport));
renderer.encode(&mut encoder, &viewport, &world, &target, stamps);
if let Some(t) = &mut timer { t.end(&mut encoder); }
renderer.queue().submit([encoder.finish()]);
if let Some(t) = &mut timer {
    t.submitted();
    if let Some(gpu_ms) = t.poll(renderer.device()) {
        viewport.set_render_scale(&renderer, control.update(gpu_ms));
    }
}
// On resize (or a new device pixel ratio): viewport.resize(...); control.reset();
```

**Which time to feed.** Feed GPU time. A CPU-bound frame does not get cheaper at a lower scale,
and in a browser the frame interval is quantised to the display's refresh, which says little
about how close a frame is to its budget.

**In the browser** (`render-engine-web`):
- The canvas follows its CSS size times the capped `devicePixelRatio`, as before. That size is the
  output; the render scale applies inside it.
- `FrameInfo::resized` is the cue for `resize` plus `reset`.
- The showcase wires all of this up (`web/examples/shooter_showcase`): `?scale=auto` runs the
  controller on the timer, `?scale=0.5` holds a scale, and `task=time … scale=s` times a scale.

**Not here:**
- The three.js port (WebGL 2) has no render scale ([tier list](webgl2-fallback.md#not-drawn)).
- Timing is evidence, never a correctness gate.

## Colour grading and debanding (#275)

`Viewport::set_color_grading(ColorGrading { global, shadows, midtones, highlights })` grades the
frame in the tone-mapping pass the way Bevy's `ColorGrading` does: hue rotation, white balance
(`temperature`, `tint`), exposure and per-section saturation, contrast and ASC CDL lift, gamma
and gain before the operator, `post_saturation` after. Set it per frame for an art direction
that follows the time of day or a region, crossfading grades with `ColorGrading::lerp`
(mmorpg#1306's "emerald and amber" is the oracle's `color_grading_emerald_amber`).
`Viewport::set_deband_dither(true)` adds Bevy's screen-space dither (±½ of an 8-bit step in gamma
space) against banding in skies, fog and dark gradients. The default is the identity without
dither and changes no pixel. On the web: `lighting.colorGrading = { global: { temperature: 0.015,
postSaturation: 1.15 }, shadows: { lift: 0.01 } }` (missing fields the identity's,
`lerpColorGrading`) and `lighting.debandDither = true`.

Parity: `color_grading_emerald_amber` and `color_grading_hue` against Bevy and three.js, FLIP
0.0000 / p99 0.0000 on both. Cost: one fullscreen ALU pass that runs on every profile alike;
`sun_shadows` at 1280×720 on an RTX 3060 Ti takes 0.168 ms graded nothing and 0.184 ms with the
full emerald-and-amber grade and dither (+0.016 ms, about +0.04 ms at 1080p).

## HDR bloom (#233)

`Viewport::set_bloom(&renderer, Some(Bloom::EMISSIVE))` adds a glow around bright light before
tone mapping; `None`, the default, turns it off and frees its textures. It is optional: with it
off the frame is bit-identical to a viewport that never had it.

- **Presets.** `Bloom::EMISSIVE` is the restrained one for games: only exposed light above 1
  (emissive surfaces, spells, torches, muzzle flashes) glows, and it is added, so lit surfaces
  neither haze nor dim. `Bloom::NATURAL` is Bevy's default: everything glows a little, energy
  conserving.
- **Quality control.** `max_mip_dimension` (default 512) is the height of the chain's first level,
  whatever the render size; halving it quarters the chain's memory and drops a level. The chain
  has `ilog2(max_mip_dimension) − 1` levels, at most 10.
- **HUD.** The overlay is drawn after tone mapping at the output's size, so it never blooms.
- **Render scale and resize.** The chain reads the scene at its render size; a resize or a render
  scale change rebuilds it with the targets.
- **Cost.** `pass_labels()` lists `bloom downsample` and `bloom upsample` (one timed span each) and
  `memory().bloom_texture_bytes` the chain.
- **Backends.** Natively and on WebGPU it is the same pass. The three.js port (WebGL 2) does not
  have it: `bloomSupport(backend)` from three-lighting says so.

Settings, evidence and the comparison with Bevy are in [bloom](bloom.md).

## Screen-space ambient occlusion (#232)

`Viewport::set_ambient_occlusion(&renderer, Some(AmbientOcclusion::DEFAULT))` darkens the
environment and ambient light where nearby geometry hides the sky: creases, corners, the foot of a
rock or a crate, foliage interiors. `None`, the default, turns it off and frees its textures; with
it off the frame is bit-identical to a viewport that never had it. It returns
`Err(AmbientOcclusionUnsupported)` and stays off where the device cannot run it
(`Renderer::supports_ambient_occlusion`).

- **Device.** It needs compute, 5 storage textures per shader stage (WebGPU's default limit is 4:
  ask for `renderer::renderer_limits(&adapter.limits())`, as `Headless` and the browser smoke
  do) and R16Float storage (`TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, native) or filterable
  R32Float (`FLOAT32_FILTERABLE`).
- **Quality control.** `AmbientOcclusionQuality` from `Low` (4 samples a pixel, about 0.14 ms
  at 720p on an RTX 3060 Ti) to `Ultra` (54); `High` (18, about 0.31 ms) is Bevy's default.
  `radius` (0.73 m) and `thickness` (0.25 m) are Bevy's too.
- **What it touches.** Only indirect light of opaque and alpha-masked materials, never the sun,
  moon or local lights, and not blended materials, water or particles. With an occlusion texture
  the darker of the two applies, not both.
- **Draws.** It adds a single-sampled depth and normal prepass of the camera's opaque and masked
  draws: as many draw calls again as the main pass's opaque part. `depth:
  AmbientOcclusionDepth::MainPass` (#301) draws none: it works from the previous frame's main-pass
  depth, reprojected, with normals rebuilt from the depth (no normal maps), and the first frame
  after turning it on or a resize has no occlusion ([SSAO](ssao.md#from-the-main-passs-depth-301)).
  Worth it where the prepass costs more than about 0.1 ms (dense masked foliage and grass).
  The renderer prepares each depth source on first use (#616). A main-pass viewport skips the
  prepass shader and its depth and denoise pipelines. If the game switches sources, prepare
  the new one during loading. Later switches reuse the pipelines on the same renderer.
- **Render scale and resize.** Its targets follow the render size.
- **Cost.** `pass_labels()` lists `ssao prepass`, `ssao depth`, `ssao` and `ssao denoise`, and
  `memory().ambient_occlusion_texture_bytes` its textures (16.4 MiB at 1280×720).
- **Backends.** Natively and on WebGPU it is the same code. The three.js port (WebGL 2) does not
  have it: `ambientOcclusionSupport(backend)` from three-lighting says so.

Settings, evidence and the comparison with Bevy are in [ambient occlusion](ssao.md).

## Temporal anti-aliasing (#356)

```rust
viewport.set_msaa(&renderer, Msaa::Off);
viewport.set_temporal_anti_aliasing(&renderer, Some(TemporalAntiAliasing::DEFAULT));
```

Bevy's `TemporalAntiAliasing`: the camera jitters by a sub-pixel offset each frame and the frame
blends into a history reprojected along motion vectors, so thin, cut-out and dithered detail stops
shimmering. `None`, the default, turns it off; off, the frame is unchanged. Bevy runs it without
MSAA, and so should a game: it shimmers least and costs about what 4× MSAA did.

- **Moving instances.** Retained instances need nothing: the viewport remembers where it last drew
  them. A listed instance that moves sets `Instance::previous_world_from_local` to the matrix it
  was listed with the frame before; `None` means it stood still (only the camera moves it), and a
  moving instance without it smears. Skins, the wind and the grass need nothing either.
- **Camera cuts.** `viewport.reset_temporal_history()` when the view jumps (a teleport, a cutscene
  cut): the history starts over that frame. A resize, a render scale or turning TAA on do it too.
- **Settling.** At rest a frame converges over about a second (Bevy's blend falls to 1.5 %); in
  motion it blends 10 % of each frame. Blended draws, water and particles write no motion vectors:
  the reactive mask (`TemporalAntiAliasing::reactive`) keeps them from smearing.
- **Upscaling.** With a render scale below 1, `TemporalAntiAliasing::UPSCALE` puts the output's detail
  back together over the frames instead of stretching the smaller frame
  ([Upscaling](temporal-anti-aliasing.md#upscaling)).
- **Options.** `TemporalAntiAliasing::BEVY` is Bevy's resolve alone (the oracle's configuration);
  `DEFAULT` adds the disocclusion test and the reactive mask; `sharpening` (0–1) runs RCAS after
  the resolve; `mip_bias` (−1) sharpens material textures, as Bevy's `MipBias`.
- **Cost.** `pass_labels()` lists `taa` (and `taa sharpening`), `memory().temporal_anti_aliasing_bytes`
  its targets (about 87 MiB at 1920×1080).
- **Startup (#371).** Set the anti-aliasing before `Renderer::warm_up`: its single-sampled main
  pass with motion vectors, the grass blades' draws and the resolve are variants of their own,
  and a warm-up for 4× MSAA compiles none of them. They compile as fast as MSAA's and alongside
  them, on the pipeline workers or, with `set_async_pipelines(true)`, in the background; until
  the resolve is ready the frame is the main pass's, unresolved. The sharpening compiles only for
  a viewport that sharpens. Numbers: [TAA's startup](temporal-anti-aliasing.md#startup-371).
- **Backends.** Natively and on WebGPU. On WebGL 2 three-lighting has its port (#360,
  [below](#temporal-anti-aliasing-web-360)).

Evidence and the comparison with Bevy and MSAA are in [temporal anti-aliasing](temporal-anti-aliasing.md).

## Hardware calibration (#211)

`render_engine::calibration` measures the CPU and GPU paths of culling (`Culling`) and of virtual
geometry cut selection (`CutSelection`) **once per adapter, driver and engine version**, and
keeps the result as a small versioned text profile. Later launches select paths from it.

What the game owns:
- when calibration runs, and its time budget (`Calibrator::cancel`);
- the scenes it measures;
- where the profile is stored (`Profile::to_text` / `from_text`);
- the opt-in to each GPU experiment (`Allow`) and explicit overrides (`Overrides`).

What the engine guarantees:
- `select` keeps the CPU defaults without a profile, with a stale one (`Profile::check`: another
  adapter, driver, engine, benchmark or capability set, or a cancelled run), or without the
  opt-in.
- It never enables an experiment the game did not allow.
- Select once per loaded scene, not per frame.

In the browser the page owns the profile the same way (`web/scale/calibrate.html` keeps it in
`localStorage`); WebGPU measures culling only, since it has no GPU cut selection.

The protocol, the decision rules, the examples (`examples/calibrate.rs`, `scale_bench`'s
`calibrate`) and the measured evidence are in [calibration.md](calibration.md).

## Native and browser targets

The crate runs natively, and in the browser on WebGPU through `render-engine-web`
([below](#browser-webgpu), #128); the mmorpg web client runs on the three.js port further below, on
WebGL 2. The browser columns rest on the [feasibility assessment](webgpu-browser-assessment.md)
(`oracle/webgpu-smoke/`, the oracle's fixtures in Playwright's headless Chromium on an RTX 3060 Ti)
and the showcase (`web/showcase/`, the shooter's frames in Playwright's Chromium and Firefox on the
same GPU). "Ran in Chromium" below means those, on that adapter.

| Capability | Use in the engine today | Native (wgpu 30) | WebGPU | three.js `WebGLRenderer` |
| --- | --- | --- | --- | --- |
| `DEPTH_CLIP_CONTROL` | Unclipped sun-shadow depth; a fragment-shader fallback without it | adapter-dependent | optional `depth-clip-control`; ran in Chromium | not applicable |
| `DUAL_SOURCE_BLENDING` | The sky's per-channel transmittance; its mean without it | adapter-dependent | optional `dual-source-blending`; ran in Chromium on NVIDIA, absent on SwiftShader (fallback used) | not applicable |
| `FLOAT32_FILTERABLE` | Required by `Scene::sky`; `prepare` panics without it | adapter-dependent | optional `float32-filterable`; ran in Chromium on both adapters | the sky port needs `OES_texture_float_linear` |
| `TIMESTAMP_QUERY` | GPU timing only, at pass begin and end | adapter-dependent | optional `timestamp-query`; ran in Chromium on NVIDIA, present on SwiftShader | advisory timing through `EXT_disjoint_timer_query_webgl2` |
| Compute and write-only storage textures | The sky's environment filter, particle simulation | available | core; ran in Chromium | none in WebGL 2 |
| `draw_indirect` | Particle draws | available | core; ran in Chromium | none in WebGL 2 |
| 5 storage textures per shader stage, R16Float storage or filterable R32Float | The opt-in screen-space ambient occlusion (#232, [ambient occlusion](ssao.md)); `set_ambient_occlusion` reports it unsupported without them | `renderer_limits`; R16Float storage with `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES` | the limit where the adapter has it, R32Float with `float32-filterable`; ran in Chromium on NVIDIA and in Firefox on lavapipe | none in WebGL 2 |
| A read-only depth attachment also bound as a multisampled depth texture | Soft particles (`Emitter::depth_fade`), opt-in | available | core; ran in Chromium and Firefox (#129), on NVIDIA and in Firefox on lavapipe | the opaque depth resolved into a texture after the opaque draws (#130) |
| Indirect draws with a non-zero `first_instance` | Required by the opt-in `Culling::GpuIndirect`; it stays on the CPU path without it. Measured on the RTX 3060 Ti ([experiment](gpu-driven-experiment.md)) | `INDIRECT_FIRST_INSTANCE` | optional `indirect-first-instance`, present in Chromium on both adapters and in Firefox; the path ran in Chromium and Firefox (#129) with the same images and per-view counts as native | none in WebGL 2 |
| A fourth bind group and 5 fragment-stage storage buffers | Required by the default `LightAssignment::Clustered`; the viewport falls back to per-fragment without them. Measured on the RTX 3060 Ti ([experiment](forward-plus-experiment.md)) | adapter/limits-dependent | within the WebGPU defaults, 16 on NVIDIA and 10 on SwiftShader in Chromium; the showcase (#128) runs it in Chromium and Firefox on NVIDIA, byte-identical to native; the oracle's `many_lights` (64 lights) passes against Bevy in both (#129), and the async diagnostic readback runs (its counts differ from native, which has `SHADER_EARLY_DEPTH_TEST`) | none in WebGL 2 (no fragment storage buffers) |
| `multi_draw_indexed_indirect_count` | Required by the opt-in `CutSelection::Gpu` ([virtual geometry mode](virtual-geometry-mode.md), #195): each view draws the clusters its compute pass counted. Without it the cut is selected on the CPU. Not used by `Culling::GpuIndirect`: with one mesh per run it could only remove empty draws | `MULTI_DRAW_INDIRECT_COUNT`, Vulkan 1.2+ and DX12; on the RTX 3060 Ti and lavapipe | none: native-only in wgpu, so a browser selects the cut on the CPU | none in WebGL 2 |

Without `MULTI_DRAW_INDIRECT_COUNT`, wgpu may emulate multi-draw as a series of `draw_indirect`
calls, so do not assume it batches submission on every backend. Any new path states the features
and limits it needs and its fallback, and passes the [evidence](technical-decisions.md#evidence)
on each target it claims. The three.js port has no compute, indirect draws or fragment storage
buffers, so Forward+ or GPU-driven work in the crate does not by itself reach today's web client.

**Choosing a backend in the browser.** The crate does not run on wgpu's WebGL 2 backend (storage
buffers, compute, cube-array and multisampled depth textures; [WebGL 2 fallback](webgl2-fallback.md)).
A page that offers a WebGPU build calls `selectBackend` from
`@moritzbrantner/three-lighting/backend`: WebGPU first, else this port on WebGL 2 (per-fragment
lights, CPU culling, CPU-simulated particles; see [Particles (web)](#particles-web)), else `NoGraphicsBackendError`, whose message names
both reasons for the page to show.

### Quality profiles (#202)

Three profiles (`low`, `medium`, `high`) limit existing shadow options and set budgets for
shadowed lights and cosmetic particles (#204, [Quality budgets](quality-budgets.md)). A profile is
chosen independently of the backend and resolved against the device: native and WebGPU through
`render_engine::quality`, WebGL 2 through `@moritzbrantner/three-lighting/quality`. Both read the
same values (`packages/three-lighting/quality-profiles.json`; a test on each side keeps them equal).

- **High** is the default and keeps the scene as built. With the renderer's defaults, those are
  Bevy's, the frames the oracle gates; its column lists those defaults.
- **Medium and low** trade shadow detail, shadows of far lights and cosmetic particles for GPU
  time (and, on WebGL 2, CPU time).
- **Not here:** game LOD, vegetation density, draw distance and which effects are cosmetic stay
  the game's (D7). MSAA stays 4× on every profile.

| Setting | Low | Medium | High |
| --- | --- | --- | --- |
| Sun cascade and spot map (`ShadowMapSizes::directional`) | 1024 | 2048 | 2048 |
| Point-light cube face (`ShadowMapSizes::point`) | 256 | 512 | 1024 |
| Sun cascades, at most (`SunShadows::num_cascades`) | 2 | 3 | 4 |
| Shadow filter (`Camera::shadow_filter`) | `Hardware2x2` | `Gaussian` | `Gaussian` |
| Redraw every k frames, per cascade (`SunShadows::cascade_update_intervals`) | 1, 2, 2, 2 | 1, 1, 2, 2 | 1, 1, 1, 1 |
| Smallest caster, in cascade texels (`SunShadows::min_caster_texels`) | 2 | 1 | 0 |
| Point lights keeping their shadows, nearest first (`max_shadowed_point_lights`) | 1 | 2 | no limit |
| Spot lights keeping their shadows, nearest first (`max_shadowed_spot_lights`) | 2 | 4 | no limit |
| Share of spawns cosmetic emitters keep (`cosmetic_particles`) | 0.25 | 0.5 | 1 |
| Texture anisotropy, once applied (`texture_anisotropy`, #262) | 4 | 8 | 16 |

```rust
use render_engine::quality::QualityProfile;

let quality = QualityProfile::Medium.resolve(&renderer.capabilities());
for d in &quality.degradations {
    log::info!("render quality: {d}"); // what this device could not do
}
quality.apply_particles(&mut world); // once: emitters with `cosmetic: true` spawn fewer
quality.apply_textures(&mut world); // once: opt-in anisotropic filtering (textures stay at 1 without it)
// Each frame, after building the scene:
quality.apply(&mut scene);
```

```js
import { applyParticleQuality, applyQuality, lightingOptions, resolveQuality, webgl2Capabilities } from '@moritzbrantner/three-lighting/quality';

const quality = resolveQuality('medium', webgl2Capabilities(renderer.getContext()));
const lighting = new Lighting(luts, lightingOptions(quality)); // or lightingOptions(quality, ownSizes)
lighting.sun = sun;
applyQuality(lighting, quality); // again after replacing lighting.sun
for (const emitter of emitters) applyParticleQuality(emitter, quality); // `cosmetic: true` ones spawn fewer
```

`Renderer::capabilities()` (and `webgl2Capabilities` on WebGL 2) reports what the profiles and the
renderer depend on:
- the largest texture and texture array;
- MSAA samples for the HDR target;
- clustered lights, GPU culling and the sky;
- unclipped shadow depth and timestamps;
- how many point and spot lights can cast shadows: from the texture array layers natively and on
  WebGPU, 4 of each on WebGL 2;
- light shafts and the features a consumer turns on itself (`OptionalFeature`): bloom, ambient
  occlusion, local water reflections, the underwater view, the render scale and the HUD overlay.
  WebGL 2, the reduced browser tier, draws none of them ([tier list](webgl2-fallback.md#the-webgl-2-tier)).

Resolving names every way the device makes a profile give, in the same order on both sides:

| Degradation | When | What happens |
| --- | --- | --- |
| Shadow map size | It exceeds the largest texture | The map is clamped to that limit. |
| Shadowed lights | A budget exceeds what the device can shadow | The budget is that limit. `high` asks for no limit, so the limit applies without a degradation. |
| Per-fragment lights | Clustered assignment is unsupported | Always the case on WebGL 2. |
| MSAA | The device offers fewer than 4 samples for half-float targets | WebGL 2 only; three.js clamps the samples. |
| No sky | No filterable 32-bit float textures | The scene must leave `sky` out. |
| No light shafts | The profile asks for them on WebGL 2 | The height fog's sun glow stays analytic. |
| Anisotropy | The profile asks for more than the device filters | The level is that limit. |
| Unsupported feature | The device does not draw one of the features above: all of them on WebGL 2, ambient occlusion on some WebGPU and native devices | The frame renders without it, whether or not the consumer turns it on. |

Applying only limits the options above, and a scene already cheaper on one keeps its own value.
That means maps no larger, no more cascades, cascades redrawn no more often, casters dropped from
no smaller a size, and the hardware filter where the profile asks for it. Shadows are turned off
on the lights beyond the budgets, farthest from the camera first; the lights stay. `high` changes
nothing but clamping shadow maps to the texture limit and shadowed lights to the device's limit.
The cascades' distances and every other value stay the scene's. The cosmetic particle budget
applies to the world (three-lighting: each emitter), not to the scene, so it is set once.

Evidence:
- `cargo run --release --example scale_frame -- --quality low` times a profile at Greyhaven's
  scale.
- `oracle -- --quality-bench` writes each lighting scenario at each profile, with its FLIP
  against Bevy and its GPU time. It is captures, not a gate.
- `scripts/budget-bench.sh` times the budgets per profile natively, on WebGPU and on WebGL 2
  ([Quality budgets](quality-budgets.md), with the visual differences).
- `scripts/browser-backends.sh` starts each backend forced at `low`.

## Browser (WebGPU)

`render-engine-web` (`web/`, #128) runs the engine in a page on the browser's WebGPU. It is a
separate crate with its own manifest and lockfile, like `oracle/`: never a dependency or feature of
`render-engine`, so a native build is unchanged. It adds no scene description: the page builds
its `World` and `Scene` with the same calls as natively (D7), and the engine still reads no files,
so the page fetches its content and hands it over.

```toml
[target.'cfg(target_arch = "wasm32")'.dependencies]
render-engine-web = { git = "https://github.com/moritzbrantner/render-engine", rev = "<commit>" }
```

```rust
use render_engine_web::{App, DeviceLost, FrameInfo, Gpu, Options, wgpu};

struct Game { /* lives for the page: CPU-side content, input, UI */ }
struct OnDevice { world: World, viewport: Viewport }

impl App for Game {
    type State = OnDevice; // everything on one device

    fn init(&mut self, gpu: &Gpu, (width, height): (u32, u32)) -> OnDevice {
        let mut world = World::new(&gpu.renderer);
        // add_mesh, add_texture, add_material, add_instance … from the game's own data
        OnDevice { world, viewport: Viewport::new(&gpu.renderer, width, height) }
    }

    fn frame(&mut self, s: &mut OnDevice, gpu: &Gpu, target: &wgpu::TextureView, info: &FrameInfo) {
        if info.resized {
            s.viewport.resize(&gpu.renderer, info.width, info.height);
        }
        let scene = self.scene(info); // camera at info.width / info.height, lights, sky
        gpu.renderer.prepare(&mut s.viewport, &s.world, &scene, &[]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.renderer.encode(&mut encoder, &s.viewport, &s.world, target, None);
        gpu.queue.submit([encoder.finish()]);
    }

    fn device_lost(&mut self, lost: &DeviceLost) { /* tell the player */ }
}

let running = render_engine_web::start(canvas, Options::default(), Game::new()).await?;
```

- **Device.** `Gpu::new` requests a high-performance adapter and a device with the optional
  features the renderer uses where the adapter has them (timestamps, depth clip control,
  dual-source blending, filterable float, indirect first instance; `RENDERER_FEATURES`) and
  WebGPU's default limits, then creates the `Renderer`. Uncaptured validation errors go to the
  console and are counted (`Gpu::errors`) instead of panicking, so one bad frame does not abort
  the module. `start` fails if the first device or canvas cannot be created, so `selectBackend`
  falls through.
- **Canvas.** Browsers offer `rgba8unorm` or `bgra8unorm` canvases, not sRGB ones. The canvas is
  configured as the browser's preferred format (`navigator.gpu.getPreferredCanvasFormat()`) with
  an sRGB view, and the renderer writes that view (`Gpu::color_format`: `Rgba8UnormSrgb` in
  Chromium, `Bgra8UnormSrgb` in Firefox on Linux). Firefox 159 crashes on an `rgba8unorm` canvas.
- **Size.** The canvas follows its CSS box × `devicePixelRatio`, capped at
  `Options::max_pixel_ratio` (2) and the texture limit, checked every frame; `FrameInfo::resized`
  tells the app to resize its viewport and recompute the camera's aspect.
- **Frame loop.** `requestAnimationFrame` drives `App::frame`; the loop gets the canvas texture
  and presents it. `Running::render_now` draws a frame synchronously (to read the canvas back in
  the same task), `Running::suspend` pauses the loop for work that awaits the GPU, `Running::stop`
  ends it.
- **Device loss.** A lost device (GPU process crash or reset, driver update, `Gpu::destroy`) is
  noticed on the next frame or within 250 ms. The loop drops the app's `State`, calls
  `App::device_lost`, creates a new device, canvas configuration and renderer, and calls
  `App::init` again: the game re-uploads from its own data, which is why that data lives in the
  app, not the state. Five failed attempts end the loop with `App::failed`. `Gpu::destroy`
  records the loss at once but destroys the device only after the canvas has presented its last
  frame (two animation frames, then the queue's submitted work): headless Firefox 159 otherwise
  stops serving the page animation frames for good (#135, below).
- **Timing.** `timing::frame_times` is the async `Headless::gpu_frame_times`: GPU timestamps plus
  `prepare`, `encode` and submit per frame, offscreen, after a warm-up.
- **Content.** The engine reads no files, natively or in the browser (D7). The page fetches its
  glTF, buffers and textures (`fetch` → `ArrayBuffer` → `Vec<u8>` through wasm-bindgen), the
  game's own loader decodes them from bytes (with the `gltf` crate: `Gltf::from_slice`, each
  buffer and image resolved from the fetched bytes rather than `gltf::import`, which reads files)
  into `MeshData` and `TextureData`, and they go through the same `World::add_mesh`,
  `add_texture`, `add_material` and `add_skin` as natively. The oracle's loader
  (`oracle/src/content.rs`) works this way: the WebGPU smoke's page hands it the files of
  `textured_props` and `skinned_figure` (#129), which then match native render-engine and pass
  against Bevy in Chromium and Firefox.
- **Everything else runs** (#129): glTF and skinned content, particles (soft ones included), the
  default clustered light assignment and `Culling::GpuIndirect`. The diagnostic readbacks
  (`World::read_alive_particles`, `Renderer::read_gpu_culled`, `Renderer::read_cluster_diagnostic`)
  are async: `.await` them in the page (they complete once the GPU has written the counts; the
  frame loop must not be blocked waiting for them, so run them in `Running::suspend` or a
  spawned task). Every oracle scenario passes in the browser against Bevy ([browser
  gate](#browser-gate)).
- **Backend selection.** Offer the build as `selectBackend`'s `webgpu` initialiser, and the same
  world mirrored to three-lighting as its `webgl2` one ([one World on WebGL
  2](#one-world-on-webgl-2-551)). Without either, the page shows `NoGraphicsBackendError`'s
  message.

**Showcase.** `web/showcase/` renders the shooter's frames (`tests/fixtures/shooter/`, built by
`examples/shooter_frame/fixture.rs`) live under an orbiting camera on WebGPU or, without it (or
with `?backend=webgl2`), the same world mirrored to three-lighting on WebGL 2 (#551,
`web/showcase/webgl2.js`), with the frame, the view and a "lose device" button on the page. The page fetches the frame JSON (6 KB for both), so the wasm
carries no fixtures and shows any promoted frame. Build and open it:

```sh
bash scripts/build-web.sh        # release profile, wasm-bindgen, wasm-opt -O3; prints the sizes
python3 -m http.server           # from the repository root; open http://localhost:8000/web/showcase/
bash scripts/web-showcase.sh     # the evidence below, in Playwright's Chromium and Firefox
```

CI checks the production adapter and all shipped examples with
`cargo check --manifest-path web/Cargo.toml --locked --target wasm32-unknown-unknown --all-targets`.
The browser job also builds the shooter showcase and runs it in Firefox on software Vulkan.
At device pixel ratio 2 it resizes the canvas, reads a rendered frame, stops the loop during a
timing run and starts a fresh loop on the same canvas. After destroying the WebGPU device it
checks the recovered image and waits for 30 more animation callbacks and rendered frames.
To repeat this check with the browser gate's dependencies installed, run
`CARGO_PROFILE_DEV_DEBUG=0 SMOKE_BROWSER=firefox xvfb-run -a bash scripts/web-lifecycle.sh`.

**Evidence** (#128; D10's rows for this target). RTX 3060 Ti, driver 595.99.02, Linux 7.0,
Playwright's Chromium 159.0.8154.6 and Firefox 159.0, headless, on a desktop with other GPU
clients open; single runs, so timings are advisory.

| Load | Bytes | gzip -9 |
| --- | ---: | ---: |
| `shooter_showcase_bg.wasm` (release, LTO, wasm-opt `-O3`) | 1,118,483 | 645,377 |
| same without wasm-opt | 1,397,543 | 687,031 |
| JS glue, `main.js`, `index.html`, `backend.js` | 98,759 | 21,140 |
| Page total (the frame JSON fetched on top: 5,789 bytes) | 1,217,242 | 666,517 |
| #75's smoke, for comparison (oracle fixtures and IBL compiled in) | 3,034,187 | 2,350,287 |

The two tone-mapping LUTs the engine embeds are 0.37 MB of it, already compressed.

- **Images.** 8 views per browser (both frames: the viewer's eye and orbit 0°, 120°, 240°) at
  1280 × 720, read back from the canvas: byte-identical to native render-engine (FLIP 0, 0
  differing pixels) in Chromium and Firefox. The frame after a device loss and recovery is
  identical too.
- **Device loss.** Chromium: `Gpu::destroy` and a real GPU process crash (`Browser.crashGpuProcess`)
  both recover onto a new device with the same image and no errors. Firefox: `Gpu::destroy`
  recovers the same way. In both, the page's animation frames and the loop's frames keep coming
  after the recovery (30 of each within 10 s; `scripts/web-showcase.sh` fails otherwise). This
  needs `Gpu::destroy`'s deferral: headless Firefox 159 (Playwright's and the stock build, not a
  headed window) never completes the presentation of a canvas frame whose device is destroyed
  before it is presented, and once the canvas changes after that (configured for the new
  device), it serves the page no more animation frames at all. A plain JS page shows it
  (#135). A real GPU reset in Firefox was not tested (Playwright's Firefox has no way to cause
  one); one that lands while a frame is being presented may stall a headless Firefox the same way.
- **Resize.** At device pixel ratio 2 the canvas renders 2560 × 1440 for a 1280 × 720 CSS box,
  and follows CSS resizes (640 × 360 → 1280 × 720, 333 × 517 → 666 × 1034) without errors, in both
  browsers.

| GPU / `prepare` / `encode` / submit, ms (medians of 300 frames, 1280 × 720) | Chromium | Firefox | Native (Vulkan) |
| --- | --- | --- | --- |
| `tick1422` eye | 0.220 / 0.055 / 0.055 / 0.005 | 0.201 / 0.160 / 0.060 / 0.020 | 0.194 / 0.043 / 0.078 / 0.018 |
| `tick1422` orbit 0° | 0.225 / 0.040 / 0.055 / 0.005 | 0.215 / 0.120 / 0.060 / 0.020 | 0.208 / 0.032 / 0.078 / 0.017 |
| `tick1782` eye | 0.283 / 0.085 / 0.055 / 0.005 | 0.267 / 0.200 / 0.060 / 0.020 | 0.254 / 0.062 / 0.079 / 0.018 |
| `tick1782` orbit 0° | 0.247 / 0.060 / 0.060 / 0.005 | 0.228 / 0.140 / 0.060 / 0.020 | 0.219 / 0.039 / 0.074 / 0.017 |

GPU time is within 5 % (Firefox) and 13 % (Chromium) of native; Chromium's timestamps need
`--enable-webgpu-developer-features` to be unquantised. `prepare` is 1.3–1.5× native in Chromium
and 3–4× in Firefox, whose `performance.now()` has 20 µs steps here. `encode` and submit look
cheaper than native only because the browser's share of the work happens in its GPU process,
off this clock (as in #75). These scenes are small (36–38 instances, 10 point lights): the CPU
cost of a game-sized frame in the browser is still unmeasured (#615's bottleneck).

| Startup, ms from navigation start (3 launches) | Chromium | Firefox |
| --- | ---: | ---: |
| Page script starts | 31 | 123–127 |
| wasm fetch, compile and instantiate | 11 | 78–97 |
| Frame JSON fetch | 2 | 3 |
| Adapter + device | 88–96 | 99–103 |
| `Renderer::new` | 16–17 | 13 |
| World build | 2–3 | 1 |
| First frame drawn | 412–435 | 567–581 |

### Browser gate

`scripts/browser-gate.sh [out dir]` (#129) runs the oracle's own scenarios on the crate compiled
to wasm32 (`oracle/webgpu-smoke/`) in a browser and judges them against a full oracle run's
images: every lighting scenario against Bevy with D3's gates, `many_instances`, `many_lights` and
`textured_props` again with `Culling::GpuIndirect` and the clustered diagnostic (the browser's
per-view culled counts must equal native's), every D9 particle scenario by its tier and its spawn
and alive counts (read with the async `read_alive_particles` each frame; `particles_soft` tests soft
particles against Bevy), and
`particles_textured` and `smoke_and_sparks` with every emitter soft (`depth_fade` 0.5 m) against
the same run natively. CI's `browser` job runs it in Playwright's Firefox on lavapipe, under Xvfb (without a display
Firefox offers no WebGPU and reports it "disabled by blocklist"; the gate then stops at its first
scenario); Chromium's
software adapter (SwiftShader) cannot be compared with Bevy on lavapipe (D8).

**Evidence** (#129): RTX 3060 Ti, driver 595.99.02, Linux 7.0, Playwright's Chromium 159 and
Firefox 159, headless, against a full GPU oracle run (`scripts/browser-hardware.sh`); and
Firefox with only lavapipe's ICD visible against a lavapipe oracle run, as CI runs it. Every
scenario passes in all three. FLIP mean / p99 against Bevy (D3: 0.005 / 0.05), with the pixels
that differ from native render-engine on the same device:

| Scenario | Chromium (NVIDIA) | Firefox (NVIDIA) | Firefox (lavapipe) |
| --- | --- | --- | --- |
| `textured_props` (glTF fetched by the page) | 0.0000 / 0.0007, 0 px | 0.0000 / 0.0007, 0 px | 0.0000 / 0.0005, 0 px |
| `skinned_figure` (glTF fetched by the page) | 0.0000 / 0.0002, 4 px | 0.0000 / 0.0002, 4 px | 0.0000 / 0.0002, 5 px |
| `many_lights` (64 lights, clustered) | 0.0000 / 0.0004, 0 px | 0.0000 / 0.0004, 0 px | 0.0000 / 0.0002, 0 px |
| `many_instances`, `Culling::GpuIndirect` | 0.0000 / 0.0007, 1 px | 0.0000 / 0.0007, 1 px | 0.0000 / 0.0006, 3 px |
| `many_lights`, `Culling::GpuIndirect` | 0.0000 / 0.0004, 0 px | 0.0000 / 0.0004, 0 px | 0.0000 / 0.0002, 0 px |
| `textured_props`, `Culling::GpuIndirect` | 0.0000 / 0.0007, 0 px | 0.0000 / 0.0007, 0 px | 0.0000 / 0.0005, 0 px |
| Every other lighting scenario (24) | ≤ 0.0009 / ≤ 0.0143 (the sky views; native: ≤ 0.0001 / ≤ 0.0034) | ≤ 0.0001 / ≤ 0.0034 | ≤ 0.0001 / ≤ 0.0022 |
| D9 particle captures (18, 9 scenarios, `particles_soft` included) | all pass their tier; counts equal Bevy's; `particles_soft` 0.0000 / 0.0006, byte-identical to native | same | same; `particles_soft` 0.0000 / 0.0000, byte-identical |
| Soft particles vs native (4 captures) | ≤ 0.0013 / ≤ 0.0308 | ≤ 0.0013 / ≤ 0.0290 | ≤ 0.0013 / ≤ 0.0338 |

- The GPU-culled instance counts per view equal native's in every case. The clustered
  diagnostic's counters run but differ from native (`many_lights`: 1.72 M fragments looping over
  6.71 M lights in both browsers, 1.47–1.53 M and 5.47–5.75 M natively): native compiles the
  diagnostic with `SHADER_EARLY_DEPTH_TEST`, which WebGPU lacks, so the browser also counts
  fragments that later fail the depth test.
- Particle captures of the alpha-blended scenarios (`particles_alpha`, `smoke_and_sparks`) differ
  from native in up to 41k pixels: their draw order follows the GPU's alive list, which differs
  from run to run natively too (D9's statistical tier). Exact-tier captures differ in at most
  a few hundred pixels.
- Chromium's sky views differ from native in 7–14k pixels (the #75 finding, cause unknown);
  Firefox's, on wgpu like native, in at most 12.
- The page fetches 15 files (1.6 MB) for `textured_props` and 20 (3.1 MB) for `skinned_figure`
  in 39–69 ms from a local server.

### One World on WebGL 2 (#551)

A page that offers WebGPU with a WebGL 2 fallback composes its scene once, in Rust. Built with
`World::mirrored()` instead of `World::new(&renderer)`, a `World` keeps no GPU resources: every
edit the consumer makes (the same calls, `render-engine-kits`' `Loader` included) is kept as a
change, which the page hands to three-lighting each frame. three-lighting's `WorldMirror`
(`@moritzbrantner/three-lighting/world`) keeps three.js objects in step and `Lighting` draws
them. Only the world's constructor and the frame's last step differ between the lanes:

```rust
// The page's wasm: one composition for both lanes.
fn compose(world: &mut World, game: &Game) { /* add_mesh, add_material, add_instance, set_grass_species, add_grass_tile, … */ }
// The viewport's settings, composed once too (#551, slice 4): wind, grass view, water effects,
// height fog, cloud shadows, colour grading, dither.
fn view(game: &Game, quality: &ResolvedQuality) -> ViewSettings {
    let mut view = ViewSettings { wind: Some(Wind::default()), grass: Some(GrassView::MEDIUM), ..ViewSettings::default() };
    quality.apply_view(&mut view); // the profile's water effects, light shafts and cloud shadows
    view
}

// WebGPU (render-engine-web's App::init / frame, as above)
let mut world = World::new(&gpu.renderer);
compose(&mut world, &game);
let quality = profile.resolve(&gpu.renderer.capabilities());
viewport.set_view_settings(&view(&game, &quality));
quality.apply(&mut scene);
gpu.renderer.prepare(&mut viewport, &world, &scene, &listed);

// WebGL 2: the same world, mirrored; each frame its changes, the Scene and the settings go to
// the page. The profile resolves against three-lighting's `webgl2Capabilities(gl)`, which the page
// hands over once.
let mut world = World::mirrored();
compose(&mut world, &game);
let quality = profile.resolve(&render_engine_web::mirror::capabilities(&webgl2_capabilities));
#[wasm_bindgen]
pub fn frame(&mut self) -> js_sys::Object {
    self.quality.apply(&mut self.scene);
    // { commands, data, work }: the world's changes, then the scene's environment maps (once)
    // and the frame (the scene, and the view settings when they changed).
    render_engine_web::mirror::frame(&mut self.world, &self.scene, &view(&self.game, &self.quality), &self.listed)
}
```

```js
import { Lighting, loadToneMappingLuts } from '@moritzbrantner/three-lighting';
import { webgl2Capabilities } from '@moritzbrantner/three-lighting/quality';
import { WorldMirror, sceneCamera, sceneLightingOptions } from '@moritzbrantner/three-lighting/world';

const game = new Game(webgl2Capabilities(renderer.getContext())); // the wasm above

const mirror = new WorldMirror({ renderer }); // new batches held until compiled and uploaded (#558)
scene.add(mirror.root); // the page's own three.js scene, beside anything else it draws
let lighting = null;
function frame() {
  mirror.apply(game.frame()); // resources, batches, rows, counts, grass, removals, the frame
  lighting ??= new Lighting(luts, sceneLightingOptions(mirror.scene)); // the profile's shadow map sizes
  sceneCamera(camera, mirror.scene, width / height); // eye, target, up (the roll), a far plane beyond any scene; or the page's own camera
  mirror.prepare(lighting, camera, height); // the scene, its environment and the view settings onto Lighting; the grass for the camera; instance edits uploaded; held batches compiled, uploaded, shown
  lighting.render(renderer, scene, camera);
}
// A still waits for mirror.pending === 0, as it waits for Renderer::pipelines_compiling on WebGPU.
```

When a worker already decoded the texture, [import its RGBA levels directly](wasm-boundary.md#textures-decoded-outside-wasm)
with `World::reserve_mirror_texture` and `WorldMirror.importTexture` before the frame that uses it.

`mirror.prepare` is this lane's `Renderer::prepare`: it sets `Lighting` to the frame's scene
(`applyScene`: lights, sky, fog, exposure, tone mapping, time), the scene's environment cube maps
at its intensity, and the view settings (`applyView`: `wind`, `waterEffects`, `heightFog`,
`cloudShadows`, `colorGrading`, `debandDither`), then updates the grass field for the camera
drawing `height` pixels high at the view's `GrassView` (hidden without one). A page with its own
camera, input and UI keeps them (worldgen's React Three Fiber loop does). `Lighting`'s shadow map
sizes are constructor options: a page that changes profile makes a new `Lighting` from
`sceneLightingOptions(mirror.scene)`. `World::mirror_changes` with `render_engine_web::mirror::scene`
and `applyScene` remain for a page that sets `Lighting` itself (the showcase's WebGL 2 lane,
`web/showcase/webgl2.js`, does; the oracle's three.js side too).

**Batches drawn without stalls (#558).** three.js compiles a material's programs and uploads its
geometry, instance buffers and textures on the first frame that draws them, so the frame a kit's
batches arrive in stalls (worldgen: 6.0 s for about 55 programs). Given the renderer that draws
`root` (`new WorldMirror({ renderer, uploadBudget })`), the mirror holds a new batch out of
`root` and `prepare` works through what it holds, after setting the frame's lights:

- **Programs.** For a batch drawing like none before it (its material and the defines' version,
  instanced, single or skinned, its geometry's attributes, its shadow casting, cascades and
  proxies' attributes), `prepare` calls `Lighting.prepare` on that batch's own object with the
  material it will draw, so every pass and variant it draws in compiles: the sun cascades, the
  `instanceFade` variant, the tint, its geometry's attributes. It also compiles what the batch
  draws only later (#564): each cascade where a shadow proxy first casts (a shell without normals
  is a program of its own), and the untinted stand-in the shadow views draw a batch through once
  it has 64 instances or more, whatever its count now. Linking runs in the background where the
  browser has `KHR_parallel_shader_compile`. Where it does not (Playwright's Chromium on
  ANGLE/Vulkan has none), the compiles start one kind at a time until the frame has spent 8 ms,
  the rest in later frames. A batch shows only after its programs' first use: their link checked
  and their uniforms and frame block looked up, in a task between frames. Every compile still in
  flight must be done too, since it may have made the same programs. So the frame that draws the
  batch neither waits for a link nor queries a program. Batches drawing alike share those programs
  and need no compile.
- **Uploads.** Its textures, its geometry and instance buffers and its shadow proxies' geometry go
  up in the order the batches arrived, within `uploadBudget` bytes a frame
  (`MIRROR_UPLOAD_BUDGET`, 16 MiB, by default; one held resource goes up every frame, larger than
  the budget or beside edits that took it, so nothing waits for the world to stand still;
  `Infinity` sends everything at once). Textures through `renderer.initTexture`; buffers by drawing
  nothing (a stand-in sharing them, with an empty draw range, into a one-pixel target), since
  three.js uploads a buffer only for a draw. A new environment map goes up in the `prepare` that
  first sets it.
- **Edits to instances (#564).** Rows written and counts and spheres changed go up in `prepare`
  too, in the order the batches were edited and within the same budget. Edits come from chunks
  arriving and leaving, levels of detail changing and instances moving. Keep sending full rows
  for trees, rocks and other instances. The mirror compares each transform, tint and fade
  separately (#584). Replaying a row sends nothing. A fade alone sends four bytes and
  keeps the matrix version stable for shadow culling. One hidden geometry
  carries the frame's changed attributes together, without their static mesh data. Each stream uses
  runs (`bufferSubData` of the changed ranges, rows up to 16 apart in one), so a batch spanning the
  world (`set_mirror_cell(f32::INFINITY)`) uploads what changed, not all of it. A batch that
  outgrows its buffers grows to twice its capacity, or a quarter more than its rows, whichever is
  more, once per `apply`. The grown buffers go up whole, as one item of the budget. Until its
  edits are up a batch draws its buffers, count and sphere as they last went up. An edit larger
  than the budget goes up alone; one that does not fit beside the frame's others waits a frame.
  The buffers a batch grew out of are deleted with the upload of the grown ones (#571), on a
  geometry of their own that three disposes: the batch's object is not disposed, which would make
  three walk every geometry's vertex arrays.
- **The grass field (#571).** After the batches, the field's update appends the blades its
  workers placed while what the next render uploads for them fits in what the budget leaves (when
  nothing else went up, one band goes alone), and the pages it appended to go up in `prepare` on
  stand-ins too: a new page whole, a reused one the blades appended, the blade's index and
  positions once.
- **Reused objects (#571).** A dropped batch's `InstancedMesh` is kept (64 of each kind) with its
  instance buffers, uploaded, and its vertex arrays, and a later batch of its kind takes it,
  preferring one that drew the same mesh. Disposing it would make three walk every geometry's
  vertex arrays (`releaseStatesOfObject`) and Lighting's shadow culling rebuild its stand-ins. Its
  rows go up as edits, and the batch shows only once they are up, so no other batch's instances
  ever draw. A batch dropped with unpublished row edits releases its buffers because their CPU
  contents may already differ from the GPU copy.
- **Showing.** A batch joins `root` once its programs have linked and its resources are up: it
  appears a few frames after the `apply` that made it, as a draw whose pipeline is still compiling
  appears later on WebGPU. A shown batch whose material is set again keeps drawing the old one
  (kept alive meanwhile) until the new one's programs have linked and its textures are up, so it
  never leaves the frame. `mirror.pending` counts what is held, drawing an old material or waiting
  for its edits to go up; `mirror.compiled()` resolves when the programs compiling now have
  linked; `prepare` returns what it did (`MirrorPrepareWork`: batches shown, programs started,
  bytes uploaded, pending).
- **Grass.** The field shows once its blades' programs have linked (#595); its squares fill in
  meanwhile. The programs it draws with while something moves through it, and the trample map's
  stamp, link ahead too, in `prepare` or with `warm`, and are kept while no trail is fresh: a
  player's first step into the grass compiled three programs before, and each step after a trail
  had faded one. A page with a `GrassField` of its own compiles what `GrassField.warmUps` returns.
- **Not held.** Some edits to shown batches still draw from the next frame: a mesh set again,
  `positionsNormals`, `writeTexture`, a changed texture anisotropy. The grass field's scatter
  compiles its programs and uploads its instances on the frame that first draws them. The shadow views'
  stand-ins upload their visible instances' matrices in the view that draws them (`Lighting`'s
  `ShadowCulling`). The `Lighting`'s own passes (sky, tone mapping, shadow targets) compile in the
  first `prepare` that holds a batch and link in the first render. Without `renderer` nothing is
  held: every batch draws from the `apply` that made it, as the oracle's captures and
  `world-mirror.test.js` want.

`packages/three-lighting/world-mirror-hold.test.js` checks it in headless Chromium: the frame
that receives the fixture's batches draws none of them while their programs compile; no
`Lighting.render` creates a program, uses one for the first time or looks up its uniform blocks;
none uploads a buffer, row or texture of the world; every `prepare` uploads within a 16 KB
budget, over several frames; the shown batch whose material the edits set again stays in the frame
and then draws the new one. Two shown batches grow to 150 instances, into buffers of 187 rows. The
first goes up whole in one `prepare`, the second, which does not fit beside it, a frame later,
drawing its old count meanwhile. Three far-apart rows that move then upload 3 × 64 bytes. Once
nothing is pending the frames equal the mirror's drawn at once, after each step, to the pixel.
`prepare.test.js` checks the programs first used later: a tinted, masked instanced caster
prepared with 8 instances and a shell proxy without normals from the second cascade on, drawn
with 300. Its first frame and the grown frame create no program and link, first use or look up the
blocks of none. Before #564 the grown frame created 2. worldgen's bridge
(`holdUncompiled` in its `mirrorLane.ts`, which hid batches whose material had no programs and
compiled stand-ins) becomes `new WorldMirror({ renderer })`, and its `pipelinesPending` reads
`mirror.pending`.

**What stays in Rust.** The world's bookkeeping runs once, in `src/mirror.rs`, for both drawers:
handles and their lifetimes (a removed texture stays alive while a material binds it, #397), and
which batch each retained and listed instance draws in. A batch is one mesh, material, fade
(`Appearance::fade` below 1 draws through the material's `instanceFade` variant, as the engine
switches to its masked pipelines), shadow casting (`ShadowCasting`: none, its sun cascades, its
proxies) and `MIRROR_CELL` (256 m) cell of the instance box's centre; its rows stay dense (a removed
instance's place takes the last row) and its bounding sphere is computed there. On the page a
batch is an `InstancedMesh` with `instanceColor` (the tint), culled whole by three.js against
that sphere and per instance in each shadow view by `Lighting`'s `ShadowCulling`. Blended
instances are batches of one placed by their object's matrix, so three.js sorts them back to
front by origin as the engine does; skinned ones batch like the rest in a `SkinnedInstances`, an
`InstancedMesh` whose rows each name their palette's first joint in one texture of them all, so a
crowd of one mesh and material is one draw however each figure stands; mirrored ones (a negative
determinant) batch apart under an object that mirrors in x, so three.js turns their winding as the
engine does. `World::set_mirror_cell` sets the cell (`f32::INFINITY`: no cells). An unchanged frame
sends `[]`; a moved instance its row and its batch's count and sphere; a deformed mesh its vertices and
its batches' spheres. [What crosses between WebAssembly and JavaScript](wasm-boundary.md) has the cost
of each kind of edit.

**What crosses.** `MirrorChanges::commands` is a JSON array, `data` the bytes it points into
(`src/mirror.rs` lists every command). Meshes cross with every vertex stream they have (positions,
normals, both UV sets, tangents, colours, joints and weights, `_WIND` and both `_SURFACE_MASK` streams as
normalized bytes), textures with their mip chain and sampler, materials as `LitMaterialParameters`
and `WaterParameters`, field for field (`StandardMaterial` and `WaterMaterial`), with each texture
as `{"$texture": id}`. `World::mirror_texture_id` gives a texture's page id for page code that
uses it beside the world (an emitter's).

**Covered on WebGL 2:**

| World | On the page |
| --- | --- |
| `add_mesh`, `set_mesh`, `set_mesh_positions_normals`, `remove_mesh` | `BufferGeometry` with three-lighting's attribute names; set in place |
| `add_compact_mesh`, `add_cluster_mesh`, `add_compact_cluster_mesh` | Validated as on a device, then drawn at full precision (cluster meshes at their source clusters): no compact vertices or virtual geometry on WebGL 2 |
| `set_coarser_level` | Kept; the water reflections that follow it are WebGPU only (below) |
| `add_texture`, `remove_texture`, `write_texture`, `set_texture_anisotropy` | `textureFromData` (RGBA8, sRGB or linear) or a BC7 `CompressedTexture` (`EXT_texture_compression_bptc`); anything else is refused |
| `reserve_mirror_texture` (mirrored worlds only) | `WorldMirror.importTexture`: RGBA8 levels the page already decoded, which never enter wasm ([textures decoded outside Wasm](wasm-boundary.md#textures-decoded-outside-wasm)) |
| `add_texture_array` (a layered surface's `LayerLibrary`, #549) | A `DataArrayTexture` of its layers (RGBA8), crossing at level 0: WebGL 2 builds its mips, as `layerArray` does, so they are box-filtered rather than the consumer's |
| `add_material`, `set_material`, `remove_material` | `LitMaterial` with every `StandardMaterial` field (textures and UV channels, normal map space, baked occlusion, parallax and its depth offset, alpha modes and `blend_shadow_alpha_cutoff`, depth bias, double-sided back faces, unlit, wear, sampling, specular AA, wind, translucency, card fade, detail normal, moss, wetness, foliage volume, impostor, layered surface with its library arrays, second mask and hex-tiled layers) |
| `set_material_colors` | For hit flashes or a team changing colour, send just the standard material's linear RGBA and emissive RGB. The base and fading variants update in place. Use `set_material` for changes to textures or alpha mode |
| `add_water_material`, `set_water_material` | `WaterMaterial`; casts no shadow |
| `add_skin`, `set_skin`, `remove_skin` | A range of the one joint texture (`JointPalette`); a pose uploads its own joints and moves its batch's sphere |
| `add_instance`, `set_instance`, `remove_instance`, listed instances | Batches as above: transform, tint, fade, shadow casting and proxies |
| `set_grass_species`, `add_grass_tile`, `remove_grass_tile` (#551, slice 2) | One `GrassField` under `WorldMirror.root` (`mirror.grass`), made with the first grass command (`new WorldMirror({ grass: { workers, budgetMs } })` sets its options); the species as `GrassSpeciesParams`, each tile's heights and coverage crossing once. Tiles are checked as on a device; their handles stay in Rust. The field places its blades on the CPU, in workers (#304, #333), as three-lighting's own field does |
| `set_grass_scatter` | `GrassField.setScatter` with each part's mirrored geometry and its material's `instanceFade` variant (every placement dithers, as the engine draws them through its masked pipelines); set again when one of its meshes or materials is replaced. Checked as on a device (full, unskinned meshes; neither blended nor water materials) |
| `set_grass_interactors` (#590) | Crosses when the list changes; `prepare` stamps it into the field's trample map, which needs the mirror's `renderer` (`new WorldMirror({ renderer })`) |
| `add_emitter`, `set_emitter`, `set_emitter_transform`, `burst`, `remove_emitter`, `mirror_step_particles` | One `ParticleEmitter` each under `WorldMirror.root`, simulated on the CPU by the step that crosses. With the mirror's `renderer` it shows once its program has linked, as a batch does; an emitter without live particles is hidden and costs no pass |
| `Scene` (`World::mirror_frame`, or `mirror::scene_json`) | `prepare` (or `applyScene`): camera, exposure, tone mapping, shadow filter, clear colour, sun and cascades (`min_caster_texels`, `cascade_update_intervals`), moon, sky, point and spot lights, ambient light, fog, time |
| `Scene::environment` (`World::mirror_frame`, slice 4) | Its two cube maps (`Rgb9e5Ufloat` or `Rgba16Float`) cross once, when the scene's `Arc`s change, as `CubeTexture`s (`cubemapFromImage`, `loadCubemap`'s builder); `prepare` sets them on `Lighting.environment` at the scene's intensity |
| `ViewSettings` (`Viewport::set_view_settings`; `World::mirror_frame`, slice 4) | `prepare` (`applyView`): `wind` → `Lighting.wind`, `water_effects` → `waterEffects`, `height_fog` → `heightFog`, `cloud_shadows` → `cloudShadows`, `color_grading` → `colorGrading`, `deband_dither` → `debandDither`, `grass` → the grass field's `view` (`None` hides it). They cross when they change |
| `QualityProfile::resolve` against `render_engine_web::mirror::capabilities(webgl2Capabilities(gl))` | The profile resolves in Rust as on WebGPU (the same `Degradation`s): `ResolvedQuality::apply` limits the scene (shadow maps, cascades, intervals, filter, shadowed-light budgets) and `apply_view` the settings (water effects, light shafts, cloud shadows), `apply_textures` the world's anisotropy; all of it crosses with the frame |

**Not covered on WebGL 2.** WebGL 2 is the reduced browser tier (D8): a consumer that needs one of
these there asks for it in an issue, and what the tier does not draw at all is in the
[tier list](webgl2-fallback.md#the-webgl-2-tier).

| World | On a mirrored world | Instead |
| --- | --- | --- |
| `step_particles`, `set_particles` | Panic: they need a command encoder | `mirror_step_particles(dt)`; for particles the game owns, the page's own `ParticleEmitter` ([particles, web](#particles-web)) |
| `spawn_count` | Panics: the page's emitters count | `ParticleEmitter.spawnCount` |
| `add_irradiance_volume`, `set_irradiance_volume`, `remove_irradiance_volume` (#669) | Kept, not drawn: the place keeps the environment's diffuse light | None |
| `Scene::overlay` | Not drawn | CSS over the canvas |
| `set_coarser_level` | Kept, not used: water reflections are WebGPU only | None |
| `Instance::previous_world_from_local` | Does not cross: under `Lighting.temporalAntiAliasing` motion vectors reproject from what the batch's row held the frame before, so an instance that takes another's row has a wrong vector for that frame | None |
| `Renderer` calls with the world | Panic: it has no GPU resources | `WorldMirror.prepare` and `Lighting.render` |
| Settings of a `Viewport` outside `ViewSettings`: temporal anti-aliasing and MSAA | Set per lane | `Lighting.temporalAntiAliasing`; without it always 4× MSAA |
| Render scale, bloom, ambient occlusion, water reflections, the water volume | Not drawn | None: the profile resolved against `webgl2Capabilities` reports them |
| `ViewSettings::light_shafts` | Not drawn; the resolved profile turns it off with a `NoLightShafts` degradation | The height fog's analytic glow |

What it draws differently:

- Instances are culled by their cell's sphere on the camera; the engine culls each instance.
  At worldgen's scale (below) 684 batches of 64 m cells cost 0.1 ms to keep and three.js's
  culling and drawing of them is `Lighting.render`'s share; per-instance culling in JavaScript
  would cost more than it saves there, so it stays out (measure a denser scene before adding it).
- Mist volumes are integrated per fragment, the engine's reference path.
- `Lighting`'s shadow map sizes are constructor options: a profile change makes a new `Lighting`
  (`sceneLightingOptions(mirror.scene)`).
- The grass is placed on the CPU (#304): `GrassView::max_blades` thins each list as on the
  engine, but blades placed by workers appear a few frames after their squares come into view.
- three.js draws opaque objects in material order: a page's materials are made when they cross,
  the grass field's with the first grass command, so a world draws in the order it was built.

**Evidence.**

- `tests/mirror.rs` (no device): resources in order with their bytes, textures by id kept alive
  by their materials, batching by mesh, material and cell with dense rows, fades, proxies,
  blends, water and skins sorting apart, removals after the batches that used them, listed
  instances crossing only when they change, determinism, and the committed fixture
  (`tests/fixtures/mirror/`: a courtyard with each kind of thing, a frame of edits and the same
  end state built at once). `kits/tests/mirrored.rs`: the kit reader fills a mirrored world
  unchanged. Slices 2 and 4: grass species, tiles (bytes and order) and removals crossing once,
  the scatter's parts as page ids, the device's checks (blended materials, compact meshes, short
  tiles), the frame after the world's changes, the environment's maps crossing once by `Arc`,
  the view settings when they change and in `Lighting`'s names, a new viewport's settings being
  `ViewSettings::default()`, and `ResolvedQuality::apply_view` limiting them as `apply_water`,
  `apply_light_shafts` and `apply_cloud_shadows` limit a viewport, per profile (on a device). The
  fixture's courtyard now has a two-species grass field with scattered stones on two tiles (one
  replaced by the edits), an environment map and view settings with wind, height fog with a mist
  volume, cloud shadows, water effects and colour grading, each frame through `mirror_frame`.
- `packages/three-lighting/world-mirror.test.js` replays the fixture: the materials, textures and
  batches it describes, the grass field, its species and its scatter, the environment's cube
  maps, the scene and view settings; edits applied in place give what the end state built at once
  gives (batches, blades and stones placed for the same camera, the frame); and in headless
  Chromium the mirror's frame through `prepare` equals, to the pixel, three-lighting's frame of
  the same content composed directly (`fixtures/direct-scene.js`: one `InstancedMesh` per
  instance, a `GrassField` from the species, scatter and tiles, the cube maps from
  `cubemapFromImage`, `Lighting`'s fields set by hand), with the grass (3 859 pixels) and the
  frame's settings (every pixel) showing, and the edited world's frame equals the end state's.
- The oracle's three.js side now builds every scenario through `content::fill` into a mirrored
  world, the function the engine side fills its world with, and `applyScene`: every lighting
  scenario is gated against Bevy through the mirror on CI.

**Frames.** Every frame the oracle's three.js side renders through the mirror (68 captures:
every lighting scenario, the particle scenarios' plates and captures, TAA's camera path) is
byte-identical to the frame its direct composition rendered before, and every native engine frame
(74) is byte-identical to before the `World` split (both runs on lavapipe, as CI;
2026-12-12). The showcase's WebGL 2 frame of `tick1422` from orbit 0° differs from its WebGPU frame
in 12.6 % of pixels, 7 of them by more than two 8-bit steps (the port, as the [WebGL 2
fallback](webgl2-fallback.md) measures it).

**Costs** (`node oracle/webgpu-smoke/run.mjs <out> showcase <frame> task=time backend=webgl2
view=<view> frames=300`, the showcase's lane against the same content composed directly with
three-lighting, `fixtures/direct-scene.js`: one `InstancedMesh` per instance). RTX 3060 Ti through
ANGLE on Vulkan, Playwright's Chromium 159, 1280 × 720, under the GPU lease, three alternating
rounds; fastest of each side and the spread. **Contaminated**: another session's process and
`gnome-control-center` shared the GPU.

| Per lane | `tick1422`, orbit 0°: mirror | direct | `tick1782`, eye: mirror | direct |
| --- | ---: | ---: | ---: | ---: |
| Objects (batches) / draw calls per frame | 32 / 115 | 38 / 139 | 28 / 122 | 36 / 156 |
| Main-thread JS per frame, p50 (ms) | 0.485 (0.485–0.615) | 0.415 (0.415–0.505) | 0.500 (0.500–0.600) | 0.425 (0.425–0.455) |
| p95 (ms) | 0.820 (0.820–1.105) | 0.670 (0.670–0.985) | 0.965 (0.965–1.130) | 0.655 (0.655–1.065) |
| GPU per frame, p50 (ms) | 0.392 (0.392–0.394) | 0.394 (0.394–0.396) | 0.420 (0.420–0.422) | 0.421 (0.421–0.422) |
| Build: wasm world, changes and `apply` / three.js objects from the same data (ms) | 2.30 (2.30–2.94) | 1.91 (1.91–3.28) | 2.32 (2.32–3.53) | 1.76 (1.76–3.04) |
| of which `apply` (ms) | 1.57 (1.57–2.02) | – | 1.63 (1.63–2.69) | – |
| First frame after its programs, the uploads (ms) | 4.64 (4.64–5.87) | 2.37 (2.37–3.33) | 4.42 (4.42–5.64) | 2.76 (2.76–3.47) |
| Changes carried (commands / data) | 29.0 KB / 13.9 KB | – | 25.1 KB / 13.7 KB | – |

The mirror's frame adds 0.07 ms of main-thread work (taking the wasm's empty changes and the
scene, `apply`, `applyScene`) and saves draw calls by batching; the GPU time is the same. Its first
frame takes 1.7–2.3 ms longer (not analysed) and its build adds the wasm world and the
JSON round trip.

**The same comparison on a streamed world** (`cargo run --release --example mirror_bench --
target/mirror-bench 1800`, then `scripts/mirror-bench.mjs target/mirror-bench` with nothing,
`--direct` or `--hold`). `--direct` replays the same 1 799 frames onto three-lighting's objects kept
by hand (`packages/three-lighting/fixtures/direct-world.js`): the same `InstancedMesh`es, edits as
the same update ranges, its input already its own typed arrays. The world is the held batches'
below: 39 641 instances, 714 batches of 256 m cells. A streaming frame
is one of the 7 where chunks or the late kit arrive. RTX 3060 Ti through ANGLE on Vulkan, headless
Chromium, 1280 × 720, 2026-12-24. Each cell gives its runs in order. **Contaminated** by Blender,
and the machine was busier in the second runs. The held lane has one run: the third round did not
happen, because the driver logged a fault (Xid 32) and `gpu-timing.sh` stopped the bench.

| Main thread (ms) | mirror | direct | mirror, held |
| --- | ---: | ---: | ---: |
| Steady frame: `apply`, mean | 0.042, 0.073 | 0.033, 0.039 | 0.059 |
| `prepare`, mean (nearly all the grass field's update) | 0.42, 0.77 | 0.67, 0.76 | 0.96 |
| `Lighting.render`, mean | 4.8, 9.6 | 8.0, 9.2 | 8.9 |
| Streaming frame: `apply`, p50 | 16, 27 | 11, 13 | 24 |
| Streaming frame: `apply`, worst (the late kit) | 42, 64 | 20, 28 | 58 |
| First frame: `apply` | 189, 266 | 91, 53 | 267 |
| Worst frame after the startup | 618, 344 | 227, 273 | 80 |

| Uploads (MB; GL calls' ms) | mirror | direct | mirror, held |
| --- | ---: | ---: | ---: |
| Startup: buffers | 11.5; 3, 4 | 11.5; 4, 4 | 40.5; 26 |
| Startup: textures | 155; 130, 193 | 155; 186, 140 | 199; 78 |
| Flight: buffers | 711, 712; 163, 332 | 712, 712; 283, 326 | 717; 345 |
| Flight: textures | 112; 54, 62 | 112; 63, 68 | 120; 22 |
| Draw calls a frame, p50 | 924, 923 | 923, 923 | 922 |

- **A steady frame costs the mirror 0.01–0.03 ms of JavaScript** more than the page's own objects:
  parsing the frame's JSON. Grass, culling and drawing are three-lighting's either way, and their
  differences here are the machine's load.
- **Drawn at once, it uploads the same bytes.** Held, it also uploads what is not in view yet
  (29 MB of buffers and 43 MB of textures more at the startup), for no compile or upload of the
  world in the render: the worst frame is 80 ms, against 227–618.
- **Content arriving costs more in `apply`:** about 5–13 ms more on a streaming frame and
  100–210 ms on the first, whose 210 MB it copies out of the changes. The direct lane's own copy
  is made before its frame is timed. [`importTexture`](wasm-boundary.md#textures-decoded-outside-wasm)
  avoids it for textures the browser decoded.

Both lanes hold the same objects after the last frame. Their images of it differ in 7 of 921 600
pixels, by at most 7 of 255 (not analysed). Not in either column: the scene logic that decides
rows and batches, which is Rust's for the mirror (0.09 ms a steady frame natively, levels of
detail included) and which a page without it writes itself.

At scale, natively (`cargo run --release --example mirror_changes 20000 [cell]`, CPU only, fastest
of three): 20 000 retained instances of 8 meshes and 4 materials over 1 km² take 26 ms in their
first `mirror_changes` with 64 m cells (7 329 batches, 1.8 MB of commands) and 5.4 ms batched by
mesh and material alone (`set_mirror_cell(f32::INFINITY)`, 32 batches, 13 KB); 1.7 MB of rows
either way. An unchanged frame takes 1–40 µs; moving 200 of them 0.09–0.26 ms and 2 000 0.24–1.3 ms
(the cells' bounds are recomputed over their rows). Fine cells cull closer and draw more batches.

**At worldgen's scale, on the page** (#551, slices 2 and 4, measured before #558 gave the bench
its maps and its late kit; `cargo run --release --example mirror_bench -- target/mirror-bench
1300`, then `bash scripts/gpu-timing.sh run -- node scripts/mirror-bench.mjs target/mirror-bench`):
a 7 × 7 ring of 64 m chunks (65 × 65 terrain
lattices), 300 two-part trees, 160 rocks and 4 two-part buildings a chunk (37 681 retained
instances in 684 batches), a three-species grass field on every chunk (`GrassView::MEDIUM`, four
placing workers), sky, three sun cascades, wind and cloud shadows, the camera walking 12 m/s and
the ring streaming a column of 7 chunks out and in every 64 m; every frame through `mirror_frame`
and, on the page, `apply`, `prepare` and `Lighting.render` once per animation frame at 1280 × 720.
RTX 3060 Ti through ANGLE on Vulkan, Playwright's Chromium 159, three rounds under the lease;
fastest round and the spread. **Contaminated**: Blender and another session's wasm build shared
the GPU. Chromium's `performance.now()` is coarsened to 0.1 ms.

| Main thread (ms) | p50 | p95 |
| --- | ---: | ---: |
| Steady frame (1 295 a round): `apply` (the frame's JSON) | 0.0 (0.0–0.0) | 0.1 (0.1–0.1) |
| `prepare`: scene, view settings, grass field update | 0.4 (0.4–0.5) | 0.9 (0.9–1.0) |
| of which the grass field's update | 0.4 (0.4–0.5) | 0.9 (0.9–1.0) |
| `Lighting.render` (849 draw calls, about 435 000 blades) | 6.2 (6.2–7.9) | 10.2 (10.2–16.8) |
| Streaming frame (4 a round): `apply` (5 383 rows, 7 terrain meshes, 7 grass tiles, 14 drops of each) | 11.1 (11.1–13.4) | 15.3 (15.3–21.9) |
| `prepare` | 0.3 (0.3–0.4) | 0.5 (0.5–0.7) |

The first frame's `apply` (13.1 MB of meshes, rows and tiles, 37 681 rows) takes 60–118 ms and its
`prepare` 14–27 ms, and the workers place the first view's grass in 2.0–4.1 s (6–8 frames apart).
On the Rust side (`mirror_bench`'s own output) a steady frame's `mirror_frame` takes 11 µs and a
streaming frame's 10–14 ms with the chunks' building included. So a still or walking view costs the
mirror about 0.5 ms of JavaScript a frame, nearly all of it the grass field's update (as a page's
own `GrassField` costs); the frame's draw is three.js's and `Lighting`'s, the same either way. A
streaming frame's `apply` (rows written into instanced buffers, new geometries and tiles) is the
cost to watch: spread a column's chunks over several frames where it shows.

**Held batches at worldgen's scale** (#558; `cargo run --release --example mirror_bench --
target/mirror-bench 2400`, then `bash scripts/gpu-timing.sh ab --rounds 3 --a 'node
scripts/mirror-bench.mjs target/mirror-bench' --b 'node scripts/mirror-bench.mjs
target/mirror-bench --hold'`). The scene above, plus 2048² BC7 kit maps (210 MB mirrored in the
first changes). It also has a 512² ground map and material per chunk, cross-fading crowns (843
batches at the start, 1 623 by the end), and a kit of four textured materials arriving at frame 300
(56 MB of maps, 1 960 instances), as worldgen's kits arrive after its first chunks. 2 399 frames
after the startup. RTX 3060 Ti through ANGLE on Vulkan, Playwright's Chromium 159 (no
`KHR_parallel_shader_compile`), 1280 × 720, three alternating rounds under the lease. Each cell is
the fastest round, with the range in parentheses. **Contaminated**: Blender was resident on the
GPU, and steady frames took twice as long as in the quieter runs before (12–15 ms against 6).
"Drawn at once" is a `WorldMirror` without `renderer`, which draws as before #558.

| | drawn at once | held, 16 MiB a frame |
| --- | ---: | ---: |
| Startup: worst frame (ms; the first, with its `apply` of 194–244 ms) | 695 (695–977) | 426 (426–881) |
| Startup: until every batch draws (ms / frames) | 697 (697–979) / 1 | 1 049 (1 049–1 539) / 22–25 |
| Programs compiled inside `Lighting.render`, startup / the flight | 22 / 4 | 2 / 0 (the grass field's blades) |
| The late kit's frame (ms) | 254 (254–367), 194–274 of it `Lighting.render` | 60 (60–99), 43–71 of it `apply` |
| Worst frame of the flight (ms) | 254 (254–367) | 71 (71–99) |
| Frames over 50 ms of the flight | 3 (3–6) | 6 (6–9) |
| Steady frame p50 (ms) | 12.3 (12.3–15.1) | 12.3 (12.3–13.5) |

Holding removes the stall: the 22 programs and 210 MB that one frame compiled and uploaded at
the start, and the late kit's 4 programs and 56 MB. The startup's worst frame is now mostly
`apply` copying the changes (about 200 ms either way), and the kit shows 5 frames after it
arrives. Two costs remain:

- The frame where the late kit's batches first draw takes 43–63 ms in `Lighting.render`, with no
  program created and nothing uploaded in it. #564 found the cause: the programs' first use and
  their uniform blocks' lookup, which wait for the link, ran in that render (see below).
- A chunk crossing does more in the held lane. It uploads everything that arrives, visible or not,
  where drawing at once uploads only what is drawn. A new ground material per chunk is also a new
  kind of draw to compile. Under this load, some crossings pass 50 ms in the held lane where they
  stayed under in the other. A lower `uploadBudget` spreads them.

In quieter runs earlier the same day, before the late kit existed: startup's worst frame 634–653
ms drawn at once against 380–389 ms held, and chunk crossings 28–31 ms against 31–33 ms (p50).

**Nothing compiled, linked or uploaded in the render** (#564). The bench now batches as worldgen
does: each crown switches to a coarser level past 48 m (an instance moving between batches as the
camera walks). Crowns cast a shell without normals into the far cascades, and trunks cast into
the two nearest. `cargo run --release --example mirror_bench -- target/mirror-bench-inf 1800 inf`
batches the whole world (`set_mirror_cell(f32::INFINITY)`), so a crossing and every level change
edit batches already on screen. `scripts/mirror-bench.mjs` times the GL calls inside `prepare` and
`Lighting.render`: buffer uploads, and program work (compiles, links, first uses, block lookups).
`--dist` serves another three-lighting build for an A/B: before is `main` at ef40271, after this
change, both replaying the same frames. The same machine and browser as above, held, 16 MiB a
frame, 1 799 frames after the startup. Three alternating rounds under the lease (`gpu-timing.sh
ab`, inside `heavy --gpu`) on 2026-12-13; each cell is the fastest, with the range.
**Contaminated**: Brave's GPU process was on the GPU throughout.

| | before #564 | after |
| --- | ---: | ---: |
| Program work inside `Lighting.render`, the flight (ms) | 21 (21–32) | 0 |
| Program work inside `prepare`, the flight (ms) | 0 | 0 (0–0.1) |
| Buffer uploads inside `Lighting.render`, the flight (ms; MB) | 225 (225–316); 1 537 | 200 (200–204); 1 457 |
| Buffer uploads inside `prepare`, the flight (ms; MB) | 5 (5–9); 10 | 35 (35–40); 14 |
| Bytes `prepare` uploads a frame, p50 / p95 / max (budget 16.8 MB) | 0 / 0 / 11.4 MB | 456 B / 1 452 B / 12.0 MB |
| Program work inside `Lighting.render`, the startup (ms) | 192 (192–254) | 70 (70–76) |
| `Lighting.render` of the flight, p95 / worst (ms) | 5.9 / 26 (5.9–12.3 / 26–43) | 6.3 / 11 (6.3–6.7 / 11–12) |
| Startup: worst frame (ms; the first, with its `apply` of about 150 ms) | 355 (355–358) | 307 (307–308) |
| Startup: until every batch draws (ms) | 833 (833–908) | 784 (784–807) |
| Worst frame of the flight (ms; the late kit's: `apply` 40 ms, `prepare` 10 ms, `render` 4 ms) | 51 (51–57) | 54 (54–60) |
| Frames over 50 ms of the flight | 1 (1–2) | 1 (1–1) |

No frame of the flight spends more than 12 ms in `Lighting.render` after, and none compiles,
links or first uses a program there; the one frame over 50 ms is the late kit's `apply`, outside
the render. Every `prepare` stays within the budget. The render's p95 is 0.4–0.7 ms higher after
in every round (6.3–6.7 against 5.9–6.1 in the before rounds but the first); its GL buffer and
program time fell, and the cause was not found.

Before, held batches showed with programs whose first use (`getProgramInfoLog`, 190–225 ms in the
startup's renders) and uniform block lookup (`getUniformBlockIndex`, 21 ms in the flight) were
still to come. Without `KHR_parallel_shader_compile`, three reads every program as ready, so a
batch whose kinds shared programs with a compile in flight showed at once. The shells' shadow
programs were compiled in the render: `Lighting.prepare` compiled the first cascade alone. The
batches' edited rows went up in the render as one range from the lowest row written to the
highest. A level change moves a row to a batch's end and the last row into the hole, so that
range is nearly the whole batch (the render's uploads fell by about 80 MB over the flight). They
now go up in `prepare`, as runs: 14 MB, grown buffers included.

What `Lighting.render` still uploads is not the world's: the shadow views' stand-ins (about 1 GB
over the flight, as cascades move over batches spanning the ring) and the grass field's blades
(about 0.4 GB). It costs at most 2–3 ms a frame here. The startup's program work in the render is
the `Lighting`'s own passes and the grass field linking in the first frame.

**The batching cell after #564** (#560; `mirror_bench` with the 64 m cell, then the default, against `inf`,
the same three-lighting, two alternating rounds, contaminated as above). Edits upload about the
same either way now (15 MB against 14 MB over the flight), so the cell trades draws against
culling alone:

| | 64 m (1 651 batches) | `inf` (562 batches) |
| --- | ---: | ---: |
| Draw calls a frame (p50) | 1 559 | 630 |
| Frame p50 / p95 (ms) | 10.5 / 16.2 (10.5–15.6 / 16.2–24.8) | 6.3 / 9.8 (6.3–6.5 / 9.8–10.4) |
| Chunk crossing p50 (ms) | 47 (47–66) | 33 (33–33) |
| Frames over 50 ms of the flight | 2 (2–8) | 1 (1–1) |

**The default cell is 256 m** (#560). `mirror_bench` with four cells, held, 899 frames after the
startup, two alternating rounds under the lease on 2026-12-22 (RTX 3060 Ti, contaminated by
Blender and an editor); the fastest of each, with the other round:

| Cell | Draw calls, p50 | Triangles | Main thread, p50 (ms) | p95 (ms) | GPU, p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 m (the default before) | 1 626 | 4.41 M | 7.4 (8.2) | 10.3 (13.4) | 5.74 (5.77) |
| 128 m | 1 074 | 4.49 M | 5.9 (8.2) | 9.5 (12.4) | 5.71 (5.75) |
| 256 m | 913 | 4.84 M | 5.3 (7.9) | 7.9 (11.6) | 5.76 (5.81) |
| `inf` | 706 | 5.23 M | 5.0 (5.9) | 7.8 (8.8) | 5.78 (5.82) |

The triangles a coarser cell fails to cull cost this GPU nothing measurable; the draws it saves are
the main thread's time. 256 m keeps a world much larger than the view culled. A game that streams
a ring around the camera, as worldgen does, sets `f32::INFINITY`. A weaker GPU was not measured.

**Uploads without building stand-ins** (#569). After #564, every frame of worldgen's WebGL 2
river route took about 3 ms longer (moritzbrantner/worldgen#204). Its 30 s flight spent 5.7 s in
`#uploadBuffers`, for three reasons:

- every upload built a fresh stand-in for each geometry;
- for sorting, three computed each instanced stand-in's bounding sphere over its mesh's vertices
  (3.1 s);
- each stand-in created and deleted a vertex array.

The buffers now go up on stand-ins kept from upload to upload, and nothing is sorted:

- **Vertex and instance buffers** go up on hidden stand-ins. three uploads an object's buffers as
  it projects it, before it looks at the material, so a material three never draws uploads them
  with no draw, no program and no vertex array.
- **Indices** go up only when a draw binds them, so they go up on carriers. The carriers share one
  geometry with no attributes and an empty draw range, which takes each carrier's index as it
  draws.
- **Bounding spheres:** each stand-in and the carriers' geometry has one set, so three computes
  none.

All of `prepare` together creates one vertex array, and its uploads delete none.
`world-mirror-hold.test.js` checks this, and that no `prepare` computes a bounding sphere.
`MirrorPrepareWork.uploads` counts the geometries uploaded.

The setup is `mirror_bench` with the `inf` cell (`target/mirror-bench-inf 1800 inf`), held,
16 MiB a frame, 1 799 frames after the startup. Before is `main` at 7daa214, after is this change,
each served with `--dist`. The machine and browser are the same as above: three alternating rounds
under the lease (`gpu-timing.sh ab`, inside `heavy --gpu`) on 2026-12-13. Each cell is the fastest,
with the range. **Contaminated**: Brave's GPU process was on the GPU throughout (`gpu-timing.sh`
does not count it). A frame here is `apply`, `prepare` and `Lighting.render`, in milliseconds.

| | before (7daa214) | after |
| --- | ---: | ---: |
| Frame p50 / p95 | 5.2 / 7.3 (5.2–5.3 / 7.3–8.1) | 4.9 / 7.0 (4.9–5.4 / 7.0–7.8) |
| `prepare` p50 / p95 | 0.4 / 0.9 (0.4–0.5 / 0.9) | 0.4 / 0.8 (0.4 / 0.8) |
| `prepare`, the flight in all (JavaScript) | 936 (936–997) | 780 (780–858) |
| GL in `prepare`, the flight: buffer uploads / vertex arrays / programs | 36 / 32 / 0 | 35 / 2.6 (2.6–4.3) / 0 |
| Vertex arrays `prepare` created over the flight | 8 907 | 0 (the carriers' one in the startup) |
| `Lighting.render` p50 / p95 | 4.7 / 6.5 (4.7–4.9 / 6.5–7.3) | 4.6 / 6.3 (4.6–5.0 / 6.3–7.1) |
| Programs compiled, linked or first used in `Lighting.render`, the flight | 0 | 0 |
| Frames over 50 ms of the flight | 1 (1–1) | 1 (1–1) |
| Worst frame of the flight | 52.5 (52.5–58.0) | 54.4 (54.4–58.5) |

Uploads are the same on both sides:

- 8 907 geometries over the flight, in the 1 684 frames that upload anything;
- 4 / 8 / 493 geometries a frame (p50 / p95 / max);
- at most 12.0 MB in a frame, against a budget of 16.8 MB.

**The CPU profile.** One run each side with `--profile` (200 µs sampling, which slows the frames;
the flight only). Inclusive milliseconds:

| | before | after |
| --- | ---: | ---: |
| `prepare` | 969 | 771 |
| `#uploadBuffers` | 344 | 147 |
| three's projection of the stand-ins (`projectObject`) | 116 | 77 |
| three's buffer uploads in it (`updateBuffer`) | 50 | 54 |
| Building stand-ins and disposing their geometry (vertex arrays released) | 39 + 56 | 0 |
| Empty draws (`renderObjects`; before every stand-in's, after the carriers') | 58 | 33 |

What `prepare` still spends is mostly the grass field's update (522 ms; its `#append` is 230 ms),
then the GL uploads themselves. The bench's meshes have a few hundred vertices each, so the
sphere computation shows little here. Its cost grows with a mesh's vertices, and worldgen's kits
made it 3.1 s of a flight. Not re-measured here: worldgen's river route.

**Grass pages and batch objects kept for reuse** (#571). After #570, worldgen's WebGL 2 river
flight created 10 852 GL buffers (760 MiB) for the grass field inside `Lighting.render`, outside
the budget, and its render frames of 50–110 ms each stalled in one GL call
(moritzbrantner/worldgen#214). Every page a square took was a new geometry with its own index and
positions, whose blade arrays went up whole at full capacity. Dropping a batch disposed its
`InstancedMesh`, and each dispose made three walk every geometry's vertex arrays
(`releaseStatesOfObject`, about 0.8 s a flight there). Now:

- **Pages** come in powers of two from 1 024 blades. A page a square lets go of keeps its buffers
  for the next page of its size, up to 2¹⁹ blades of them, so a reused page uploads only the blades
  appended (the attributes' update ranges). Every page shares one buffer each of the blade's index
  and positions. This is buffer pooling with sub-range updates (three.js `addUpdateRange`).
- **The budget:** holding, `prepare` updates the field after the batches. The field appends
  blades while what the next render uploads for them fits in what the budget leaves; when nothing
  else went up, one band goes alone. The pages it appended to go up in `prepare` on the
  stand-ins, so nothing of the grass goes up in `Lighting.render`.
- **Batch objects:** a dropped batch's object waits for a later batch of its kind, with its
  buffers and vertex arrays. Buffers a batch grew out of are deleted with the grown ones' upload.
  Neither disposes the object.

`world-mirror-hold.test.js` checks this:

- no render uploads a grass page's buffer or creates one;
- `prepare` sends exactly the bytes it counts, within the budget;
- a field turning away and back creates no buffer on its later visits, and draws what a field of
  new pages draws;
- two batches made after drops take the dropped objects (one growing out of its buffers) and
  draw what new objects draw.

The setup is `mirror_bench`, held, 16 MiB a frame, 1 799 frames after the startup, with the `inf`
cell (`target/mirror-bench-inf 1800 inf`) and with the 64 m cell, then the default, whose batches drop as
chunks stream. Before is `main` at 9f318c4, after is this change, each served with `--dist`. The
machine is the same as above. Three alternating rounds a cell under the lease
(`gpu-timing.sh ab`, inside `heavy --gpu`) on 2026-12-14; each cell is the fastest, with the
range. **Contaminated**: Brave's GPU process was on the GPU throughout (`gpu-timing.sh` does not
count it), and the CPU was shared (load about 11 of 16; the third `inf` round was slow on both
sides). A frame here is `apply`, `prepare` and `Lighting.render`, in milliseconds.

| | `inf` before | `inf` after | 64 m before | 64 m after |
| --- | ---: | ---: | ---: | ---: |
| GL buffers created in `Lighting.render`, the flight | 4 835–4 900 | 80 | 6 102–6 107 | 1 254 |
| `bufferData` bytes in `Lighting.render`, the flight (MiB) | 276–281 | 2.5 | 278–280 | 2.7 |
| Buffer bytes in `Lighting.render`, the flight (MiB) | 1 379–1 384 | 958 | 459–463 | 38 |
| GL buffers created, the whole flight | 6 788–6 853 | 2 020–2 029 | 12 629–12 634 | 6 051–6 063 |
| GL buffers deleted, the whole flight | 4 498–4 553 | 316–331 | 8 353–8 358 | 2 644–2 662 |
| Buffer bytes in `prepare`, the flight (MiB) | 13.4 | 268 (268–279) | 14.1 | 262 (262–282) |
| Most bytes a `prepare` uploaded (MiB, budget 16) | 11.5 | 11.3 | 11.4 | 11.4 (11.4–11.7) |
| Frame p50 / p95 | 5.8 / 9.6 (5.8–9.8 / 9.6–18.1) | 5.4 / 12.3 (5.4–10.1 / 12.3–27.1) | 8.2 / 11.4 (8.2–9.0 / 11.4–13.1) | 7.9 / 11.2 (7.9–8.5 / 11.2–12.6) |
| `prepare`, the flight in all | 994 (994–1 412) | 1 031 (1 031–1 663) | 961 (961–1 029) | 837 (837–932) |
| `Lighting.render`, the flight in all | 10 427 (10 427–15 705) | 10 840 (10 840–18 760) | 13 975 (13 975–15 348) | 13 544 (13 544–14 813) |
| `apply`, the flight in all | 227 (227–273) | 239 (239–308) | 247 (247–272) | 234 (234–254) |
| Frames over 50 ms / render frames over 50 ms | 2 / 0 (2–4 / 0–1) | 1 / 0 (1–4 / 0–1) | 1 / 0 (1–2 / 0) | 1 / 0 (1–2 / 0) |
| Programs compiled, linked or first used in `Lighting.render` | 0 | 0 | 0 | 0 |

The buffers moved as meant. The buffers `Lighting.render` still creates are the shadow views'
stand-ins (`ShadowCulling`), and its remaining bytes are their visible instances' matrices. The
grass blades' bytes now go up in `prepare`: every new page whole, at most 2¹⁹ blades of retired
pages kept. The frame times barely move on this machine under this load. The `inf` cell's p95 is
noisier after than before, within the spread of either side. The bench's GPU process stalls
little, and worldgen's route is where the stalls were seen (not re-measured here).

**The CPU profile.** One run each side with `--profile` (200 µs sampling, which slows the frames;
the flight only, contaminated as above). Inclusive milliseconds:

| | `inf` before | `inf` after | 64 m before | 64 m after |
| --- | ---: | ---: | ---: | ---: |
| `Lighting.render` | 9 665 | 9 210 | 16 478 | 15 251 |
| `prepare` | 915 | 818 | 1 139 | 874 |
| `apply` | 197 | 206 | 303 | 236 |
| three's `createBuffer` | 103 | 31 | 160 | 54 |
| `bufferData` | 85 | 25 | 117 | 38 |
| three's `updateBuffer` (sub-range uploads) | 272 | 276 | 219 | 201 |
| `releaseStatesOfObject` | 5 | 3 | 122 | 58 |

Of what `releaseStatesOfObject` still costs on the 64 m cell, 45 ms is the shadow culling's
stand-ins, disposed as they grow (`ShadowCulling`, `Lighting`'s own), and 10 ms is dropped
batches' objects past the 64 a kind kept.

**Programs linked ahead, grass pages within the budget** (#575). After #571, worldgen's WebGL 2
river route still had 260–314 ms frames. Its context has no `KHR_parallel_shader_compile`
(Chromium 160, ANGLE on Vulkan), so a program's first use blocks the main thread for its whole
link. Seven programs linked mid-flight: the forest kits' lit variants (wind, the cross-fade,
detail normals, moss), whose batches first came into view or first faded there. A trace of
Chromium's GPU process explains the 166–204 ms `prepare` frames at route frames 79–80 that #575
could not place. They are the second half of a link: ANGLE runs a program's Vulkan pipeline
warm-up (`ProgramExecutableVk::warmUpGraphicsPipelineCache`, 137–212 ms on a worker with the
driver's shader cache off) after the link, and waits for it at the program's first draw. The GPU
process stops reading the page's commands meanwhile, and the page's command buffer fills
(`CommandBufferHelper::WaitForAvailableEntries`). The program linked at frame 66 is first drawn
at 78–79, when its batches' uploads are done. Separately, a new grass page went up whole at its
capacity, 4.5–9 MiB in one `prepare` under worldgen's 2 MiB budget.

The technique is precaching: compile the variants a material can need when it is loaded, not
when it is first drawn (Unreal Engine's PSO precaching, Unity's
`ShaderVariantCollection.WarmUp`). For the grass, the budget bounds what goes up whole, the
incremental-upload half of the OpenGL wiki's [Buffer Object
Streaming](https://www.khronos.org/opengl/wiki/Buffer_Object_Streaming).

- **Materials warm up.** Holding, a material no batch draws yet is queued when it crosses, and
  `prepare` compiles it within what is left of its 8 ms compile slice (one call at least when
  nothing else compiled). It compiles faded and not, as an instanced, tinted batch on a triangle
  with normals, casting its own geometry into the first cascade and a positions-only proxy into
  the others. three's programs depend on a geometry only by its normals, positions and morphs, so
  the batches of the material on any mesh with normals draw these programs.
  `WorldMirror.warm(lighting, camera)` compiles every queued material at once and resolves once
  they have linked: a loading screen's warm-up. `pending` counts the materials still to warm up
  or link, so a still waits for them. The bench's startup waits for them too.
- **Kinds compile with their other fade.** Beside the batch a kind of draw compiles on, a twin
  with the other fade compiles: the material faded or not, on the mesh with or without the
  instance fade, shadows cast alike. Its kind then counts as compiled, so a batch of a kind that
  starts or stops cross-fading draws programs that have already linked.
- **One per program signature.** Twins and warm-ups are keyed by what the programs depend on:
  the material's shaders, defines and the flags three's program key reads, and the object's
  shape. Every chunk's ground material, and a kit's materials of one kind, then share one twin or
  warm-up. Without this, the 64 m cell's startup took 1.5 s longer.
- **The carriers' program.** The program the mirror's index uploads draw with
  (`WorldMirror upload`) compiles with the first compile, not at the first index upload.
- **Grass pages within the budget.** A new page goes up whole, so `GrassField` gives a new page
  no more blades than `uploadBudget` sends in one frame beside the blade's own buffers (32 768
  blades, 1.1 MiB, at 2 MiB). A square that needs more fills more pages. A band too large for
  such a page takes a larger one, which goes up alone. That needs a budget under a few bands'
  bytes, since a band is at most 8 192 blades (288 KiB) on the workers. Under an infinite budget
  (`Lighting` without the mirror) the pages are as before.

Not covered: a material drawn only on meshes without normals, or only skinned, compiles when its
batch arrives, as before. Where the extension is present, linking still runs in the background
as before.

**Tests.** `world-mirror-hold.test.js`:

- materials registered before their batches warm up, in `prepare` or with `warm()`; the batches
  that arrive later link nothing, are used for the first time nowhere (prepare, render or between
  frames), and draw what the world drawn at once draws (0 pixels differ);
- batches of kinds that drew with the other fade (a faded wind-and-mask crown, an unfaded
  proxy-casting batch of a material that drew faded) link nothing and draw the same;
- no grass upload in a frame passes the budget, new pages included.

`grass.test.js`: a field ten times as dense under a 256 KiB budget makes no page over it, no
update uploads past it (without the budget its pages hold 16 384 blades, 576 KiB), and it draws
the same blades. Against main all three program tests and the grass budget test fail. The
fixture mirror's own grass never makes pages larger than the hold test's budget, on either build.

**Evidence.** Both on the RTX 3060 Ti machine above, with the NVIDIA shader disk cache off
(`__GL_SHADER_DISK_CACHE=0`), alternated under the lease inside `heavy --gpu`, on 2026-12-14.
**Contaminated**: Brave's GPU process was on the GPU throughout.

`mirror_bench` now takes `kits-first`: the late kit's maps, meshes and materials cross with the
first changes, as worldgen loads its kits, and only its instances arrive at frame 300.
`mirror-bench.mjs` counts programs linked in `prepare`, in the render and between frames (where
three-lighting gives a program its first use), the flight's longest GL calls (every call with
`--trace`) and the slowest `prepare`. Held, 2 MiB a frame, 1 799 frames, `--dist` A/B against
`main` 2618456, three rounds a cell. Each cell is the fastest, with the range:

| | `inf` before | `inf` after | 64 m before | 64 m after |
| --- | ---: | ---: | ---: | ---: |
| Programs linked in the flight | 5 (5–5) | **0** (0–0) | 5 (5–5) | **0** (0–0) |
| Program work between frames, the flight (ms) | 45 (45–45) | **0** | 43 (43–44) | **0** |
| Longest GL call in the flight (ms) | 35 (35–36), a first use | 0–3 | 32 (32–34), a first use | under 2 |
| Most bytes one `prepare` sent (MiB) | 9.0, a grass page | 5.3, a 2048² BC7 map | 9.0, a grass page | 5.3, a 2048² BC7 map |
| Slowest `prepare` (ms) | 7.2 (7.2–11.2) | 6.7 (6.7–8.1) | 11.2 (11.2–11.9) | 11.0 (11.0–11.8) |
| Frames over 50 ms | 0 | 0 | 0 | 0 |
| Frame p50 / p95 (ms) | 4.4 / 6.4 | 4.4 / 6.1 | 7.1 / 10.1 | 7.1 / 9.9 |
| `prepare`, the flight (ms) | 725 (725–746) | 658 (658–689) | 841 (841–875) | 802 (802–820) |
| Programs at the startup | 26 | 42 | 26 | 42 |
| Startup (ms) | 2 384 (2 384–2 401) | 2 604 (2 604–2 638) | 2 397 (2 397–2 429) | 2 628 (2 628–2 647) |
| Programs compiled, linked or first used in `Lighting.render` | 0 | 0 | 0 | 0 |

The 5.3 MiB is a kit map, larger than the budget, going up alone as the world's resources do.
The bench's links take 30–40 ms, against worldgen's 50–255 ms.

worldgen's river route (`river-route.py --lanes webgl2 --grass medium`, the review view), built
from worldgen `main` 240aeab against each side's three-lighting, two rounds a side. Each cell
gives both rounds:

| River route flight, WebGL 2, 2 MiB | before | after |
| --- | ---: | ---: |
| Frames over 50 ms | 10, 7 | **1, 0** |
| … of 50–110 ms, from frame 100 | 6, 4 | 1, 0 |
| Worst frame (ms) | 302 (frame 66), 293 (67) | **66 (1386), 45 (1594)** |
| Frames over 150 ms | 66: 302, 79: 206; 67: 293, 80: 182 | none |
| Programs created in the flight | 7, 7 | **0, 0** |
| Most bytes one `prepare` uploaded (MiB) | 9.0, 9.0 | **2.0, 2.0** |
| `prepare`s over 50 ms | 1, 1 | 1, 0 |
| Interval p50 / p95 (ms) | 9.0 / 18.9, 8.7 / 20.0 | 8.5 / 19.7, 8.7 / 19.4 |
| Startup (s) | 7.16, 7.38 | 7.52, 7.52 |
| Frames missing chunks | 99, 102 | 95, 90 |

One flight a side up to route frame 140 under a Chromium trace (untimed): before, the main thread
stalls over 80 ms at frames 58, 66 and 99–100 (`GetProgramiv`, a first use waiting for its link)
and at 78 (`WaitForAvailableEntries`, 157 ms of `warmUpGraphicsPipelineCache` in the GPU
process); after, none.

## Web client (three.js)

The web client gets the same lighting through `@moritzbrantner/three-lighting`
(`packages/three-lighting`, technical decisions D8), a three.js 0.186 `WebGLRenderer` port of the
shaders above, gated against Bevy by the oracle's three.js side. It is strict TypeScript (#345):
`packages/three-lighting/src` compiles with `tsc` into ES modules and their declarations, which CI
publishes on the `dist/three-lighting` branch after every push to `main`
(`scripts/publish-three-lighting.mjs`: the branch only fast-forwards, a commit only when the
package changed, its `SOURCE_SHA` naming the commit it was built from). Follow that branch, as
the owner's GitHub packages are followed by the branch they are published on; the lockfile pins
the commit:

```json
"@moritzbrantner/three-lighting": "github:moritzbrantner/render-engine#dist/three-lighting"
```

The import paths are the same as before the port (`@moritzbrantner/three-lighting`, `/backend`,
`/quality`, `/kits`) and so are the exported names; the declarations are generated from the
sources instead of written beside them. They import `three`'s types, so a TypeScript consumer has
`@types/three` matching its `three`.
`main` builds nothing on install: a dependency on `#main` or a commit of `main` after the port
finds no `packages/three-lighting/dist` (one from before it still has the JavaScript sources).


The consumer keeps its renderer, scene and camera; meshes use `LitMaterial`, and
`Lighting.render` replaces `renderer.render`:

```js
import { FogFalloff, Lighting, LitMaterial, loadCubemap, loadToneMappingLuts, POINT_LIGHT_SHADOWS, singleCascade } from '@moritzbrantner/three-lighting';

const lighting = new Lighting(await loadToneMappingLuts());
lighting.ev100 = 10.5;
lighting.tonemapping = 'tonyMcMapface';              // or 'agx', 'acesFitted'
lighting.clearColor = [0.3, 0.48, 0.75];             // linear, tone mapped, not exposed
lighting.sun = { direction: [0.6, -0.8, 0.2], color: [1, 0.95, 0.88], illuminance: 10_000, shadows: singleCascade(30) };
lighting.ambient = { color: [0.75, 0.85, 1], brightness: 1500 };
lighting.environment = { diffuse: await loadCubemap(diffuseUrl), specular: await loadCubemap(specularUrl), intensity: 2000 };
lighting.fog = { color: [0.4, 0.48, 0.58, 1], falloff: FogFalloff.fromVisibility(120) };
lighting.pointLights = [{ position: [0, 2.2, 0], color: [1, 0.82, 0.6], intensity: 8000, range: 12, radius: 0.08, shadows: POINT_LIGHT_SHADOWS }];
lighting.spotLights = [{ position: [4.5, 5, -3.5], direction: [-5, -5, 3.7], color: [1, 0.95, 0.85], intensity: 60_000, range: 15, radius: 0.1,
  innerAngle: 0.35, outerAngle: 0.56, shadows: null }];   // SPOT_LIGHT_SHADOWS, or { ...SPOT_LIGHT_SHADOWS, soft: true }

scene.add(new Mesh(geometry, new LitMaterial({ baseColor: [0.7, 0.08, 0.06], perceptualRoughness: 0.45 })));
lighting.render(renderer, scene, camera);           // or (renderer, scene, camera, renderTarget)
```

Values are Bevy's units, as in `Scene`. `Lighting.render` draws the sun's cascades (Bevy's
fitting, 2048² maps, Gaussian or 2×2 filtering), the spot maps (beside the cascades, at their
size) and point-light cube maps (1024² faces) with the same filters or soft shadows (PCSS), up to
four shadowed lights of each kind, a 4× MSAA `HalfFloat` HDR pass, the tone
mapping and the sRGB output. Environment maps are the same prefiltered KTX2 cube maps the
native client loads (`assets/ibl`); the tone-mapping LUTs ship with the package. The port
covers what the oracle's three.js side passes; the report lists the rest with its issues.

`Lighting.prepare(renderer, scene, camera)` (same arguments as `render`) compiles and links the
programs that frame will draw with, without drawing, and resolves once they have all linked
(in parallel where the browser has `KHR_parallel_shader_compile`). three's own
`renderer.compileAsync` cannot: the lighting gives its materials their light-count defines and
draws the shadow views with its own materials into its own targets only inside `render`, so the
first frame would still compile and link synchronously. `prepare` runs the passes of `render` with
a compile in place of each draw, so it compiles exactly what they set up. Configure the lights,
sky and scene as for the frame first, then call it while nothing needs to draw, such as during a
loading screen (#147).

Only active sun cascades allocate shadow maps. Both `prepare` and `prepareSteps` allocate them
ahead of the first draw. Without preparation, the first draw of each cascade allocates its map.
Reducing the cascade count keeps the maps for reuse until `Lighting.dispose()` (#636).

By default each point and spot light count selects a shader program. For changing lights such as
weapon flashes, set `lighting.pointLightCapacity = 16` before `prepare` to share a program from
zero through sixteen point lights. Set `lighting.spotLightCapacity` independently for spots.
Pass just the active lights. The shader loops over those, with the spots immediately after the
points. Extra lights still draw and can require a new program. Shadow map counts, soft shadows
and new materials can also trigger compilation. The reservations use space in the frame uniform
block. If they exceed the context limit the renderer uses the actual counts, and throws if those
also exceed the limit. Set both capacities to zero to restore the default (#620).

`Lighting.prepareSteps(renderer, scene, camera)` (#580) does the same in steps the consumer drives,
so the page can draw between steps. `step(budgetMs)` does about that much of the main
thread's work (one task, or one idle slice) and returns true once it is done. With a sky, it
checks shadow extension support before submitting sky programs and can yield between them
(#624). Without parallel shader compilation it leaves the first use of newly linked
programs to a later step. A single driver call can still exceed the budget. It creates the
programs over runs of the scene's meshes sized to the budget (each run a compile of the frame over
a stage listing those meshes and the scene's lights: three's programs depend on a mesh, its
material and the lights, not on other meshes), first uses them a few per step once all have
linked, then uploads the vertex, index and instance buffers of the visible meshes (the hidden
stand-ins and index carriers of `WorldMirror`, now `upload.ts`'s `BufferUploads`) and the
textures their materials sample, so the first frame uploads none of them. It prepares the scene
as it was when it began, so other content may draw between steps; the lighting must be configured
for the prepared frame whenever a step runs. `{ upload: false }` leaves the uploads to the frame.

When switching from a view without a sky, pass `{ warmSky: true }` to draw the atmosphere
tables offscreen and filter the first environment before the switch (#638). This adds a
`sky` phase after linking and any uploads. It also works with `upload: false`. Filtering can
yield between mip levels and face copies. Keep drawing the previous view between steps.
A real sky draw always finishes its own environment before sampling it. Preparation leaves an
already filtered environment in place, so changing an active sky still takes effect on draw.
The default skips this phase.

For a loaded scene about to enable sun shadows, pass `{ warmSun: true }` (#640).
The optional `sun` phase follows the sky if both are requested. It draws casters into a
one-pixel target, yielding between cascades. This prepares meshes outside the main camera,
shadow proxies, culled instances and vertex arrays even with `upload: false`. It adds draw
calls and one cascade can exceed the budget. The default skips this work.

Use the scene that will receive shadows. Each sun step visits its current visible objects,
runs their normal shadow draw callbacks and uses the camera captured at preparation.
Objects added or moved later can still need uploads. The live maps and their refresh schedule
stay intact if you abandon the job. The first displayed frame draws its own shadows.

The HDR pass renders upside down, as wgpu stores a frame, so its MSAA samples match Bevy's; the
output pass flips it back and the canvas or target comes out upright. Other three.js materials
in the scene still render correctly, since the projection and the winding flip together. The
one visible effect: a custom shader in the scene that reads `gl_FragCoord.y` sees it mirrored,
counting down from the top row.

### Textured glTF materials (web)

`LitMaterial` takes the same textured `StandardMaterial` as the engine: base-colour, emissive,
metallic-roughness, occlusion and normal-map textures (three `Texture`s sampling the mesh's `uv`,
or its `uv1` with `*Channel: 'uv1'`, [#337](#second-uv-set-and-baked-maps-337)),
the mesh's `color` attribute times the base colour, `alphaMode` `'opaque'`, `'mask'` (with
`alphaCutoff`) or `'blend'`, `doubleSided` and `unlit`. `Lighting.render` draws opaque, then
masked, then blended meshes (back to front by object origin, like Bevy), and masked and blended
materials cut their shadows out. For meshes from three's `GLTFLoader`, convert each material:

```js
gltf.scene.traverse((o) => {
  if (o.isMesh) o.material = LitMaterial.fromGltf(o.material);
});
```

`fromGltf` maps `MeshStandardMaterial` (glTF metallic-roughness) and `MeshBasicMaterial`
(`KHR_materials_unlit`) the way Bevy's glTF loader does; the loader's textures keep their glTF
samplers, and KTX2 textures keep their own mip chains. Normal maps need MikkTSpace tangents: use
the file's `TANGENT`, or generate them as the engine does (`computeMikkTSpaceTangents` from
`three/addons/utils/BufferGeometryUtils.js`, with its default `negateSign: true`): both give
glTF's and Bevy's bitangent sign (#355), so imported tangents are used as they are.
`textureFromData` uploads RGBA8 texels with an explicit mip chain and sampler, as the engine's
`TextureData` does. Each texture reads its glTF `texCoord` (`TEXCOORD_1` as three's `uv1`,
#337), and a material whose `extras` state `normalMapSpace: 'object'` gets an object-space
normal map. Not mapped: `normalTexture.scale`, texture transforms and the physical extensions,
which the engine does not cover either.

### Instanced meshes, other materials and a page background (web)

`LitMaterial` draws three's `InstancedMesh` like the engine's instances: each instance takes its
`instanceMatrix`, and its `setColorAt` colour (linear) multiplies the base colour, in the main
pass and every shadow pass. three draws plain meshes one draw call each, so keep repeated props
instanced. Each shadow view (sun cascade, spot map, point-light cube face) culls instances like
the engine: three culls a plain mesh by its bounding sphere, and an `InstancedMesh` draws there
nothing when no instance's bounding sphere meets the view, or, with at least 64 instances
straddling it, only the instances that do (through a stand-in with a compacted copy of
`instanceMatrix`). The spheres are cached and recomputed when the world matrix, the geometry,
the instance matrices (`instanceMatrix.version`) or `count` change. Draw calls, not triangles,
bound a busy browser frame (each costs CPU in three and in the browser's GPU process, in every
view), so fewer, larger `InstancedMesh`es pay off.

Different static meshes that share a `LitMaterial` (and an attribute layout) can go into one
three `BatchedMesh`: each instance takes its matrix and its `setColorAt` colour (linear, times the
base colour) like an `InstancedMesh` instance, and the whole batch is one multi-draw call per
view. In the main pass three culls (and sorts) its instances itself, when the batch asks for it
(`perObjectFrustumCulled`, `sortObjects`). Each shadow view culls them like an `InstancedMesh`'s
(#169), whatever those are set to: a batch straddling the view draws only the instances whose
bounding sphere meets it, through a draw list and indirect texture kept per batch and view and
uploaded only when the instances inside change, so a cascade draws its own part of a large batch
and a batch drawn whole in the main pass (no per-view list rebuild) still does not cast whole.
The spheres are recomputed when an instance's matrix, visibility or geometry changes.
Only `LitMaterial` objects cast shadows. An object that should not (a part hidden inside another
caster, a health bar) sets `object.userData.notShadowCaster = true`, Bevy's `NotShadowCaster`: it
is left out of every sun cascade and spot or point view, per object and not inherited by its
children (three's `castShadow` defaults to false, so it is not the switch). Small detail that
covers less than a texel of the far cascades sets `object.userData.shadowCascades = n` to cast
into only the nearest `n` sun cascades (per object, not inherited; spot and point views still draw
it).

Three more knobs cut the cost of the sun's cascades (#149); each is off by default, and the choices
(which meshes, which thresholds) are the consumer's:

- **Shadow proxies.** `object.userData.shadowGeometry` is drawn in place of the object's own
  geometry by the shadow views: one `BufferGeometry`, or an array per cascade (the last entry for
  later cascades; spot and point views take the first). A proxy keeps what the shadow pass reads:
  positions, `skinIndex`/`skinWeight` on a skinned mesh, and UVs where the material cuts out by
  alpha. An index-only simplification (the same vertices, fewer triangles) or a coarser LOD fits.
- **Projected-size culling.** `lighting.minCasterTexels = n`: in each cascade, a mesh, or an
  `InstancedMesh` or `BatchedMesh` instance, whose bounding sphere's radius is below `n` of that
  cascade's texels casts nothing there.
- **Staggered cascades.** `lighting.cascadeUpdateIntervals = [1, 2, 2]`: cascade `i` with an
  interval `k > 1` is redrawn on the frames where `(frame + i) % k === 0` (so cascades of one
  interval take turns) and in between keeps its map and the matrices it was drawn with, so its
  texels stay put and nothing swims; a moving caster's shadow there lags by up to `k − 1` frames.
  A staggered cascade is fitted with a margin of 5 % of its diameter in whole metres, and redrawn
  early when the view slice no longer fits inside it with 8 texels to spare, when the sun turns by
  more than half a degree, or when the settings or the scene change (`StaggeredCascades`).

Anything else in the
scene (sprites, overlays) is drawn into the HDR pass as three draws it, tone mapped but not exposed. A page that
paints its own backdrop behind a transparent canvas (`new WebGLRenderer({ alpha: true })`) sets
`lighting.clearAlpha = 0`: the output is premultiplied where nothing is drawn.

A frame is many `renderer.render(scene, camera)` calls (one per sun cascade, spot map, cube face
and main draw), and three walks the whole scene graph in each. `Lighting.render` walks it once
(#168) and gives each pass, as the scene's children for that call, only the nodes that draw in
it: those with a material visible there (a shadow view draws only casters, the main pass's opaque
and blended draws each their own) whose bounding sphere meets the pass's frustum, by the sphere
three itself tests (`frustumCulled`, `boundingSphere`). three still tests, sorts and draws what
it is given, so every pass draws what it drew before, and the scene it is called with is the
consumer's. While the passes run, `scene.children` is the current pass's list and a listed node
has no children (they are listed themselves); both are back when `render` returns, so code that
runs inside a pass (`onBeforeRender`) should not walk the graph. An `LOD` and a `Group` with a
`renderOrder` stay whole and are walked by three per pass. `lighting.frameWork` holds the last
frame's counts: the `nodes` the walk visited (it does not go below a hidden node, #177), and per pass the `objects` it handed three and the
`instances` it tested against the view.

### Skinned meshes (web)

`LitMaterial` skins three's `SkinnedMesh` on the GPU with the engine's linear blend skinning (four
influences from `skinIndex`/`skinWeight`, the blended palette replacing the model matrix, normals
through its inverse transpose), in the main pass and every shadow pass. three's palette is
`bone.matrixWorld × boneInverse` per joint, the engine's `local_from_joint × joint_from_bind`, with
three's `bindMatrix` around it; both bind modes work. A glTF figure from `GLTFLoader` needs only
the material conversion above: its bones sit in the scene, an `AnimationMixer` (or the game) poses
them, and three updates the skeleton once per frame. three culls a `SkinnedMesh` by a bounding
sphere it computes on the CPU from the first pose it sees; a figure whose pose moves far from that
calls `mesh.computeBoundingSphere()` after posing, or sets `frustumCulled = false`.

### Sky and day cycle (web)

`Lighting.sky` is the engine's `Scene::sky`: Bevy's atmosphere with the sun and moon discs,
aerial perspective over the scene and, with `environmentIntensity`, the sky's own ambient light
(it replaces `Lighting.environment`). `Lighting.moon` is the unshadowed second directional light.
The sun's illuminance is the light above the atmosphere (`RAW_SUNLIGHT`); the atmosphere dims and
reddens it, so the game only moves the sun and adjusts exposure. `DayCycle` maps an hour to sun
and moon directions like the engine's:

```js
import { DayCycle, DEFAULT_SKY, DEFAULT_SUN_SHADOWS, RAW_SUNLIGHT } from '@moritzbrantner/three-lighting';

const cycle = new DayCycle({ noonElevation: (60 * Math.PI) / 180, moonLagHours: 12 });
const negate = ([x, y, z]) => [-x, -y, -z];
lighting.sky = DEFAULT_SKY;                       // or { ...DEFAULT_SKY, environmentIntensity: null }
lighting.environment = null;                      // the sky's ambient light replaces it
lighting.ambient = { color: [1, 1, 1], brightness: 0 };
lighting.clearColor = [0, 0, 0];
// every frame, from the game's clock:
lighting.sun = { direction: negate(cycle.toSun(hours)), color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
lighting.moon = { direction: negate(cycle.toMoon(hours)), color: [0.8, 0.85, 1], illuminance: 0.3 };
lighting.ev100 = 14.5;                            // the oracle's views: 14.5 noon … 3.5 night
```

On first use, the WebGL and wgpu renderers build the same size Earth medium tables
as Bevy (#628). Each term samples density falloff once per column and scattering
phase once per row. The tables stay with the sky resources across frames.

Each frame `Lighting.render` recomputes the atmosphere LUTs, renders the sky into a 128² cube and
filters it into the specular and diffuse cubes (Bevy's `GeneratedEnvironmentMapLight`), all as
fullscreen WebGL 2 passes (about 220 small draws; the oracle's sky frames take 3.1–3.7 ms of GPU
time in all on an RTX 3060 Ti, Bevy's 1.6–1.7 ms); then the main pass draws opaque and masked
meshes, the sky over them, and the blended meshes. It needs `EXT_color_buffer_float` and
`OES_texture_float_linear`, which desktop and most mobile browsers have. Use the camera's real
near plane; its far plane must lie beyond the scene, since the sky fills what the depth buffer
leaves at the far plane.

The sky-view and aerial-view LUTs are drawn again whenever one of their inputs changed at all,
which under a day clock or a moving camera is every frame: seven fullscreen passes, the aerial
march's into eight float targets each. `lighting.skyReuse = { lightTurn, cameraMove, cameraTurn }`
(radians, metres, radians; #169) keeps them while the sun and moon turned and the camera moved no
more than that since the LUT was drawn, the aerial view also while the camera turned no more than
`cameraTurn`; a colour, disc, ground albedo or projection change still redraws at once. The
default (`NO_SKY_REUSE`, all 0) keeps the exact behaviour. A kept LUT lags by at most its
tolerances: the sky's gradient and the aerial perspective, both low-frequency, by a fraction of a
degree or a metre; the sun's and moon's discs and their light on the scene are never from a LUT
and never lag. In the mmorpg browser demo (1440×900, RTX 3060 Ti) `{ lightTurn: 0.05°,
cameraMove: 1, cameraTurn: 0.25° }` takes 1.5–3 ms off the GPU frame with a standing camera
(its sun moves with the clock) and about 1.2 ms while it walks and turns, where the aerial view is
still marched in about a third of the frames.

### Particles (web)

`ParticleEmitter` runs render-engine's emitters on WebGL 2: the same description as
[`Emitter`](#particles) in camelCase, simulated on the CPU the way the engine's GPU simulation
replays bevy_hanabi (same spawner, seed chain and per-particle random streams, so the same seed
gives the same particles as the native build), and drawn as camera-facing quads in `Lighting`'s
HDR pass after the blended meshes. Add it to the scene `Lighting.render` draws and step it at the
game's simulation rate:

```js
import { ParticleEmitter, Spawner } from '@moritzbrantner/three-lighting';

const sparks = new ParticleEmitter({
  capacity: 512,
  spawner: Spawner.rate(384),
  seed: 7,
  init: [
    { kind: 'positionSphere', center: [0, 0, 0], radius: 0.05, dimension: 'volume' },
    { kind: 'velocityCone', direction: [0, 1, 0], spread: 0.4, speed: { min: 2, max: 4 } },
    { kind: 'lifetime', value: 0.75 },
  ],
  accel: [0, -9.81, 0],
  sizeOverLife: [[0, [0.04, 0.04]], [1, [0.01, 0.01]]],
  colorOverLife: { gradient: [[0, [8, 4, 1, 1]], [1, [2, 0.5, 0.1, 0]]], blend: 'overwrite' },
  orient: 'alongVelocity',
  blend: 'add',
});
sparks.setTransform(new Matrix4().makeTranslation(0, 1, 0));
scene.add(sparks);

// Every simulation step:
sparks.step(1 / 64);
// An impact: 32 particles at a transform on the next step.
sparks.burst(32, impactMatrix);
// Or consumer-fed states (physics debris, server projectiles), as `World::set_particles`:
debris.setParticles(states.map((p) => ({ position: p.position, velocity: p.velocity, age: p.age, lifetime: p.lifetime })));
```

`setEmitter`, `setTransform`, `burst`, `setParticles`, `step`, `spawnCount` and `aliveCount`
match the `World` methods of the same name. A texture is a three `Texture` (`textureFromData` or
any loader) with its mapping and flipbook. The oracle checks every bevy_hanabi particle scenario
on this side against Bevy under D9's gates, `particles_lit_fog` and `particles_soft` included:
`lighting` and `fog` take `Lighting`'s lights, shadows, exposure and fog, and `depthFade` the
opaque depth `Lighting.render` resolves for it (#130). The simulation runs on the main thread: a step of 100k live particles
takes about 4 ms (median, Node 24 on an Intel Core Ultra 7 258V, one thread; measured
2026-11-20), plus the upload of their instance data, so very large emitters cost CPU time where
the native build pays GPU time.

### Temporal anti-aliasing (web, #360)

```js
import { TAA_DEFAULT } from '@moritzbrantner/three-lighting';
import { temporalAntiAliasingSupport } from '@moritzbrantner/three-lighting/backend';

if (temporalAntiAliasingSupport('webgl2', renderer.getContext()).supported) {
  lighting.temporalAntiAliasing = TAA_DEFAULT;   // or true; TAA_BEVY; { sharpening: 0.3 }
}
lighting.resetTemporalHistory();                 // at a camera cut
```

The engine's temporal anti-aliasing on WebGL 2 ([above](#temporal-anti-aliasing-356)): the same
jitter, motion vectors and resolve, with the same settings (`sharpening`, `mipBias`,
`disocclusion`, `reactive`; null, the default, leaves the frame as it was). It replaces the 4× MSAA
HDR pass: the main pass draws single-sampled, as Bevy and the engine run TAA.

- **Moving things.** Nothing to do: `Lighting` remembers each object's world matrix, the
  instances of an `InstancedMesh` (when `instanceMatrix.needsUpdate` marks a change) and of a
  `BatchedMesh`, each skeleton's palette, the wind's time and the grass blades' bend from the frame
  before. Only `LitMaterial` (opaque, masked, alpha-to-coverage) and `GrassField` write motion
  vectors; blended draws, water and particles lean on the reactive mask, and an opaque object with
  another three.js material smears where it moves.
- **Camera cuts.** `resetTemporalHistory()` when the view jumps. Turning it on and a new size start
  the history over too.
- **Compile ahead.** Set `temporalAntiAliasing` before `Lighting.prepare` or `prepareMaterials`:
  under it LitMaterials and grass compile with their motion vectors (the `LIT_TAA` and `GRASS_TAA`
  defines), and the resolve and the copies are programs of their own.
- **Custom passes.** `Lighting.motionVectors` is the last frame's motion vectors texture (RG16F,
  UV units, rows top first). Under TAA the sky, water and soft particles read the opaque scene's
  depth and colour from a copy (`sceneDepth` and `sceneColor` are the copy's).
- **Memory.** About 134 MiB at 1920×1080, in place of the 4× MSAA pass's 119 MiB.

Settings, evidence and the comparison with Bevy: [temporal anti-aliasing](temporal-anti-aliasing.md#webgl-2-three-lighting-360).

## Water surfaces

Streams and lakes use a renderer-owned water material (#200; [details and evidence](water.md)).
The game supplies the geometry: the bed, banks and stones as ordinary opaque instances, and
the water surface as a mesh whose normals point up out of the water. The engine reads the
opaque scene's depth and colour behind the surface, so shallow water shows its bed and deeper
water darkens and reflects.

```rust,ignore
let stream = world.add_water_material(&WaterMaterial {
    absorption: Vec3::new(0.55, 0.22, 0.28),   // 1/m, linear RGB (Beer–Lambert)
    scattering: Vec3::new(0.006, 0.012, 0.008), // linear albedo of the water body
    flow: Vec2::new(0.45, 0.0),                 // m/s along the ribbon's u (downstream)
    flow_space: FlowSpace::Uv,                  // TEXCOORD_0 in metres: u downstream, v across
    ripple_scale: 0.7,
    ripple_strength: 0.09,
    ..WaterMaterial::default()                  // calm, clear fresh water
});
world.add_instance(&Instance { mesh: stream_surface, material: stream, world_from_local, skin: None, shadow: Default::default(), appearance: Default::default() });
// Every frame: the presentation clock the ripples move with.
scene.time = clock.seconds();
```

- `WaterMaterial` (`render_engine::material`): `absorption`, `scattering`, `flow` +
  `flow_space` (`World` x/z for still water and lakes, `Uv` for streams that bend),
  `ripple_scale`, `ripple_strength`, `ripple_drift` (wind between the two ripple scales),
  `perceptual_roughness`, `refraction` (0 off), `fallback_depth` (metres where nothing is
  drawn behind the surface, times the vertex colour alpha), `double_sided`.
  `World::add_water_material` adds one; `World::set_water_material` edits it in place (a
  uniform write). `Scene::time` drives the ripples.
- Water casts no shadow and writes no depth; it receives sun, moon, local-light and
  environment or sky light, and fog. It draws after the opaque draws and the sky, before the
  blended draws and particles, which therefore draw over it unattenuated.
- The frame gains a `water` part of the main pass (`Viewport::pass_labels`) and one
  Rgba16Float texture of the viewport's size while water is in view
  (`ViewportMemory::water_texture_bytes`).
- Water v2 (#229), each effect off at zero: `waves` (slope; `wave_length`, `wave_direction`,
  zero meaning with the current), `foam` (0 to 1; `foam_depth` and `foam_width` bound the band
  along shores and stones), `caustics` (0 to 1; `caustic_scale`), and `vertex_inputs`, which reads
  the surface's vertex colour as the consumer's per-vertex inputs: `r` the local current as a
  factor of `flow` (0 slack water, above 1 riffles; the ripples then move by a flow map), `g` the
  foam allowed (0 none). The game owns the presets (a stream with waves, foam and caustics; a
  calm lake with waves near zero) and the inputs from its own geography.
- `Viewport::set_water_effects(WaterEffects)` switches the effects per viewport (all by
  default); `ResolvedQuality::apply_water` sets the profile's tier: none on low (the water as
  before #229), all but caustics on medium, all on high.

```rust,ignore
let stream = world.add_water_material(&WaterMaterial {
    waves: 0.035, wave_length: 0.25,        // small wavelets riding the current
    foam: 0.6, foam_depth: 0.05, foam_width: 0.35,
    caustics: 0.2, caustic_scale: 0.3,       // restrained, so the gravel stays readable
    vertex_inputs: true,                     // colour.r = local current factor, .g = foam allowed
    ..stream_v1
});
quality.apply_water(&mut viewport);
```

- Liquid that moves (sprays, puddles, runs down walls) and steam: `render_engine::fluid`'s
  `LiquidSurface` and `Steam` take a simulation's droplets and parcels each frame, with
  `WaterMaterial::liquid()` (`vertex_thickness`, `glow`, `bubbles`, `marbling`, `sheen`). [Details](fluids.md).
- Underwater (#230): `Viewport::set_water_volume(Some(WaterVolume::new(min, max, &lake)))` each
  frame the camera is in or next to a body of water, from the consumer's own geography (the
  engine infers none and owns no swimming or breath): a box whose top `max.y` is the lake's flat
  surface. While the camera's near plane reaches into it the frame gains an `underwater` part
  (the scene seen through the water, per pixel from the near plane, so a camera crossing the
  surface sees a moving waterline), the surface seen from below transmits by Fresnel (total
  internal reflection past 48.6°), and blended draws and particles in or behind the water are
  attenuated by it from either side; `None` (the default) draws exactly as before. WebGPU too;
  WebGL 2 reports it unsupported (`underwaterSupport`). [Details](water.md#underwater-230).

```rust,ignore
let lake_volume = WaterVolume::new(Vec3::new(-17.0, -3.2, -17.0), Vec3::new(17.0, 0.0, 17.0), &lake);
viewport.set_water_volume(camera_near_lake.then_some(lake_volume));
```

- Local reflections (#228): `Viewport::set_water_reflections(renderer, Some(WaterReflections::default()))`
  on medium and high quality: the banks, trees, props and characters mirrored in each visible
  water surface's plane (half size, the two nearest planes, every frame; `scale`,
  `max_planes`, `update_interval` and `plane_tolerance` bound the cost), a `water reflection`
  pass each before the main pass, `ViewportMemory::water_reflection_texture_bytes` held; `None`
  (the default, and the low tier) keeps the environment-only reflection and the frame as before.
  Not with `Culling::GpuIndirect`; WebGL 2 reports it unsupported (`waterReflectionSupport`).
  [Details](water.md#local-reflections-228).
- Hidden water and slivers of it (#301, #357): with `WaterReflections::skip_hidden` (on by
  default) the main pass counts each water draw's visible samples, and a plane whose water was
  hidden or covered less than `min_coverage` (0.1 % of the frame) a few frames ago draws no
  pass (held 30 frames once it covered enough, so it does not pop). The trade-off is a strip of
  water under the threshold showing the environment's reflection; `min_coverage: 0` keeps every
  plane whose water is seen. Counts need Vulkan; on Metal, D3D12 and GL only hidden water is
  skipped, and none in browsers.
- Coarser levels in the mirror (#294): declare each level's next coarser mesh, part by part,
  once per mesh, and the mirrored views draw `WaterReflections::lod_bias` levels (1 by default)
  coarser than the level the consumer chose for the camera; the camera's view is unchanged.

```rust,ignore
// A tree's L1 bark, leaf core and leaf cards; its L2 has bark and core only.
world.set_coarser_level(l1_bark, Some(CoarserLevel::Mesh(l2_bark)));
world.set_coarser_level(l1_core, Some(CoarserLevel::Mesh(l2_core)));
world.set_coarser_level(l1_cards, Some(CoarserLevel::Dropped));
```

On the web, `@moritzbrantner/three-lighting` has the same material:

```js
import { Lighting, WaterMaterial } from '@moritzbrantner/three-lighting';
const stream = new WaterMaterial({
  absorption: [0.55, 0.22, 0.28], scattering: [0.006, 0.012, 0.008],
  flow: [0.45, 0], flowSpace: 'uv', rippleScale: 0.7, rippleStrength: 0.09,
});
scene.add(new Mesh(surfaceGeometry, stream));
lighting.time = clock.getElapsedTime(); // every frame, before lighting.render
```

`setWater(params)` changes it in place. `Lighting` draws it in a `main water` part between the
opaque draws (and sky) and the blended ones (`Lighting.frameWork`). The v2 parameters are the
same in camel case (`waves`, `waveLength`, `waveDirection`, `foam`, `foamDepth`, `foamWidth`,
`caustics`, `causticScale`, `vertexInputs`; a `color` attribute of four components), and
`Lighting.waterEffects` (any of `localFlow`, `waves`, `foam`, `caustics`; `applyQuality` sets the
profile's) switches them.

## Outpost kit wear (#215)

Worn Outpost buildings: load the kit's `outpost.kit.wear-masks` entry (each `outpost-wear-<texture>`
material's base colour is a mask) as data, `Rgba8Unorm`, and give each kit material the mask of
its texture with its kind and the building's wear:

```rust
let kind = match name {
    "outpost-plaster" => (WearKind::Plaster, "plaster"),
    "outpost-timber" | "outpost-wood" => (WearKind::Wood, "wood"),
    "outpost-stone" => (WearKind::Stone, "stone"),
    "outpost-shingle" => (WearKind::Roof, "shingle"),
    "outpost-slate" => (WearKind::Roof, "slate"),
    _ => return material,
};
StandardMaterial { wear: Some(Wear { mask: masks[kind.1], kind: kind.0, amount }), ..material }
```

The wear is per material (draw), so buildings at different wear take different materials; a few
quantised levels keep the draws batched. Each instance's roof units go missing by its own
placement, so modules repeated along a roof or across a town do not repeat their holes. On the
web: `new LitMaterial({ ...params, wear: { mask, kind: 'roof', amount } })`. The model and its
checks: [Outpost wear](outpost-wear.md).

## Non-repetitive ground (#263)

A ground layer that should not show its repeat takes a sampling from its kit's declaration
(asset-tooling `docs/material-sampling.md`): world-planar mapping at the kit's `metresPerTile`,
hex tiling for `stochastic: hex` materials, and macro noise. Terrain chunks then need no UVs or
tangents, and the lattice runs on across them:

```rust
use render_engine::material::*;

let grass = StandardMaterial {
    sampling: Some(Sampling {
        mapping: Mapping::WorldPlanar { up: Axis::Y, metres_per_tile: 3.0 },
        stochastic: Stochastic::Hex(HexTiling {
            weight: HexWeight::HeightAlpha, // the kit's `weight: height`
            seed: 7,                        // one per layer
            ..HexTiling::default()
        }),
        macro_variation: MacroVariation::NOISE,
    }),
    ..grass
};
```

Structured materials (cobbles, planks) keep `Stochastic::None`. On the web:
`new LitMaterial({ ...params, sampling: { mapping: 'worldPlanar', metresPerTile: 3, hex: { weight:
'height', seed: 7 }, macro: {} } })`. Evidence, cost and the field mapping:
[Non-repetitive sampling](non-repetitive-sampling.md).

## Foliage cards (#278)

Grass and leaf cards whose authored normals point up or out of the plant keep them on their back
faces with `back_face_normals: BackFaceNormals::Keep` (or `Mirror`) on a double-sided material;
the default `Flip` is Bevy's and turns such cards dark on half their faces. On the web:
`new LitMaterial({ doubleSided: true, backFaceNormals: 'keep' })`. See [Foliage](foliage.md).

Foliage moves in the wind (#273) with `Viewport::set_wind(Some(Wind::default()))` and a
`FoliageWind` per material (`FoliageWind::grass(0.6)`, or `FoliageWind::tree(8.0)` for trees whose
glTF `_WIND` attribute carries branch and leaf weights, #312: read it into `MeshData::wind`,
`primitive.get(&Semantic::Extras("WIND".into()))` with the `gltf` crate's `extras` feature; their
`COLOR_0` keeps tinting), driven by `Scene::time`; shadows and SSAO move along. On the web:
`lighting.wind = { direction: [1, 0], strength: 0.5 }` and
`new LitMaterial({ wind: grassWind(0.6) })`; GLTFLoader names `_WIND` `_wind`, which
`treeWind(8)` reads.

## Procedural grass (#298)

Grass is not instances: the engine generates its blades every frame on the GPU from the ground
the consumer describes. Give the world up to eight species (`MAX_GRASS_SPECIES`, #591) and square
tiles of heights and a coverage per species (worldgen's `GrassSpeciesCoverage`, UNORM8 like
asset-tooling's masks): species 0 to 3 in `coverage`, 4 to 7 in `coverage_1`, which a tile
carries only where one of them grows (empty otherwise, costing nothing); draw
the terrain yourself and name the diagonal its lattice cells are split along
(`TileSplit::MainDiagonal` from (x, z) to (x + 1, z + 1), `AntiDiagonal` from (x + 1, z) to
(x, z + 1), #308) so the roots sit on it, and colour it under dense grass with
`GrassSpecies::ground_color()` so the grass hands over to it at the view's distance without a
line.

```rust
use render_engine::grass::{GrassSpecies, GrassTile, GrassView, TileSplit};

world.set_grass_species(&[GrassSpecies::MEADOW, GrassSpecies::SHORT, GrassSpecies::TALL_DRY]);
let tile = world.add_grass_tile(&GrassTile {
    origin: Vec2::new(x0, z0), // world x, z of the first sample (m)
    size: 32.0,                 // m, half-open: [origin, origin + size)
    samples: 33,                // per side; tiles may differ (each chunk LOD its own, #308)
    heights,                    // 33² world y (m), rows along +z
    coverage,                   // 33² × [u8; 4], one channel per species 0 to 3
    coverage_1: Vec::new(),     // 33² × [u8; 4] for species 4 to 7 (#591), or empty
    scatter: Vec::new(),        // 33² × [u8; 4] scatter channels (#368), or empty
    split: TileSplit::MainDiagonal, // the terrain mesh's own
});
viewport.set_grass(Some(GrassView::HIGH)); // the default; MEDIUM and LOW for cheaper profiles
// world.remove_grass_tile(tile) when the chunk streams out.
```

Every blade comes from a global lattice per species, so tiles never show seams and may be added
in any order; `grass::place` is the CPU reference of the placement. The wind (`set_wind`) bends
the blades with the same gust field as `FoliageWind` materials. See [Vegetation](vegetation.md).

Two species fields decide how clumped the grass reads. `clumping` (0 to 1) is how much a clump's
blades share height, colour, lean and facing, and how tufted its centre is. `cover_clumping`
(0 to 1) is how partial coverage thins: 0 keeps the coverage's share of the blades evenly
everywhere, an even, thinner sward; 1 grows whole clumps at full density with bare ground
between (#340), which shows the terrain under them, so colour it to suit; values between mix the
two. Ground at full or no coverage looks the same either way. three-lighting's species take the
same fields (`clumping`, `coverClumping`).

Tended ground (gardens, parks) takes `GrassSpecies::LAWN` (#591): a mown lawn, 4–8 cm, even and
dense, thinning evenly (`cover_clumping` 0), a fresh uniform green, stiff in the wind. It is a
species like the others, so give it a slot (the fifth when the first four are taken) and its
coverage where the lawn is; colour the ground under it with its `ground_color()` too.
three-lighting's tiles take the second set as `coverage1`.

`GrassView::max_blades` sizes the viewport's two blade lists (near and far, 32 bytes a blade). A
view that would place more thins that list evenly (#365), as a lower `density` would, with fewer
and wider blades covering the same ground, steady from frame to frame; so the cap is a budget, not
a size to keep clear of: no headroom is needed. `Renderer::read_grass_counts` reads back each
list's blades and the share it kept (`GrassCounts`, 1 within the cap).

### Scatter through the grass (#368)

Flowers, ferns, pebbles, mushrooms, litter: small kit meshes the grass field's compute pass
places on the same nested lattice as the blades and the main pass draws as instances, in place
of card patches the consumer lists every frame. Give the tiles up to four scatter coverage
channels (`GrassTile::scatter`, UNORM8 like the grass's; empty where nothing grows) and the world
up to 16 species, each a kit piece's levels as `(MeshId, MaterialId)` parts (a
`render_engine_kits::Model`'s primitives) with how densely, where and how they grow:

```rust
use render_engine::grass::{ScatterLevel, ScatterSpecies};

let level = |model: &Model, distance| ScatterLevel {
    parts: model.parts.iter().map(|p| (p.mesh, p.material)).collect(),
    distance, // drawn while nearer than this (m), cross-fading over its last tenth
};
world.set_grass_scatter(&[
    ScatterSpecies {
        coverage: 0.3, // its share of channel 0: three flowers, each in drifts of its own
        ..ScatterSpecies::flowers(vec![level(&yellow[0], 22.0), level(&yellow[1], 60.0)], 1.6)
    },
    ScatterSpecies {
        channel: 1, // the woodland floor
        ..ScatterSpecies::ferns(vec![level(&fern[0], 22.0), level(&fern[1], 55.0)], 0.6)
    },
    ScatterSpecies {
        channel: 2, // stony ground
        ..ScatterSpecies::stones(vec![level(&bed[0], 25.0), level(&bed[1], 70.0)], 0.06)
    },
]);
```

Coverage picks drifts (`drift_size`, `drifting`), as low grass coverage picks clumps (#340); a
species may gather in a grass species' lush clumps (`grass`, `lushness`; the `flowers` preset
follows species 0). Each placement takes a turn, a lean (`tilt`), the ground's slope (`align`), a
scale, a sink and a tint (`variation`) from its cell's hash; within `near` every plant grows,
beyond it the distance thins them as it thins the blades, each plant dithering in and out
(`Appearance::fade`, #277) rather than popping, and they are gone by `distance`. The materials
draw as they are: opaque, masked or alpha-to-coverage, with translucency, card fade, wind
(`FoliageWind`, the grass's gusts), through the masked depth prepass (#327) and, under temporal
anti-aliasing, with their motion vectors (#356); the meshes must be full and unskinned. They cast
no shadows. `grass::scatter` is the CPU reference of the placement.

`GrassView::scatter_density` keeps a share of the plants everywhere (1, 0.7 and 0.45 in `HIGH`,
`MEDIUM`, `LOW`) and `GrassView::max_scatter` caps the instances a frame (a placement's parts, 128
bytes each): over it the plants thin evenly, as the blades do over `max_blades`, steady from frame
to frame (the frame that finds the share places its plants twice, `ScatterCounts::placed_again`;
the frames after keep it and place once). `Renderer::read_grass_scatter` reads back the
instances, the share kept and each draw list's count (`ScatterCounts`). No `INDIRECT_FIRST_INSTANCE` is needed: each list draws with a
frame group of its own. On WebGL 2 three-lighting's `GrassField` scatters the same plants (#369,
below; `grassScatterSupport`).

On WebGL 2 (#304), three-lighting's `GrassField` draws the same blades. It has no compute pass,
so it places them on the CPU. The main thread and workers split a tile on sample boundaries,
aiming for 8 m regions with four to eight per axis where the grid permits. Each region uses
its own frustum bounds, nearest distance, blade density and segment count before the draw.
This trades some draw calls for fewer rejected vertices, as in
[Godot's spatial MultiMesh split](https://docs.godotengine.org/en/stable/tutorials/performance/using_multimesh.html).
The final per-blade shader checks stay in place. The field keeps each region's blades until the camera comes
close enough to need more (a square still being placed draws a coarser thinning of itself
meanwhile); the vertex shader shapes, bends and lights them as render-engine does. The placing
runs in a small pool of module workers (#333), nearest squares and those ahead first; the main
thread only culls, appends the placed blades and draws. A square's blades live on pages (an
instanced mesh each) of a power-of-two size; a page a square lets go of keeps its buffers for the
next page of its size (#571; up to 2¹⁹ blades of them), and every page shares one buffer of the
blade's index and positions, so a field streaming along creates few buffers and uploads only the
blades it appends. `field.work.pages` counts them; `uploadBudget` and `uploadSpent` cap what an
update appends by the bytes the next render uploads (`WorldMirror.prepare` sets them). Tiles and
species are the same data, in world coordinates:

```js
import { GrassField, GrassSpecies, GrassView, grassGroundColor } from '@moritzbrantner/three-lighting';

const grass = new GrassField({ species: [GrassSpecies.MEADOW, GrassSpecies.SHORT], view: GrassView.HIGH });
scene.add(grass);
const tile = grass.addTile({ origin: [x0, z0], size: 32, samples: 33, heights, coverage, split: 'mainDiagonal' }); // coverage: samples² × 4 bytes
// Each frame, before lighting.render: cull, append what the workers placed, queue what is missing, draw.
grass.update(camera, drawingBufferHeight);
lighting.render(renderer, scene, camera);
// grass.removeTile(tile) when the chunk streams out; grass.view = GrassView.MEDIUM for a cheaper profile.
// Before a capture: grass.update(camera, h); await grass.settled(); grass.update(camera, h).
```

For paths or beds narrower than a terrain cell, choose an integer subdivision count
`q >= 1`. Both grass sets span the tile with `1 + q * (samples - 1)` points per side,
row-major, four bytes per point. For example, 17 terrain samples across 32 m and
`q = 8` give 129 × 129 coverage points at 25 cm spacing. Zero all four corners of
every fine cell that must stay bare because coverage interpolates bilinearly.
Heights, terrain diagonals and scatter still use the original 17 × 17 grid.
Omit the second set if unused (`coverage_1` in Rust, `coverage1` in JavaScript).

`lighting.wind` and `lighting.time` bend it, the sun's cascades shadow it (it casts none) and the
fog covers it, as a `LitMaterial`. `placeGrass` is `grass::place` in JavaScript (the same blades,
checked against `tests/fixtures/grass/place.json`); `grass.work` reports each update's squares,
those still short of blades (`pending`), blades, workers and main-thread time;
`grassSupport(backend)` says where the blades are placed.

The scatter (#369) is the field's too: the same `ScatterSpecies` (`ScatterSpecies.flowers`,
`ferns`, `stones` from their levels and density), each level's parts a geometry and a
`LitMaterial` made with `instanceFade: true` (each placement dithers in and out, #277), and each
tile's `scatter` channels:

```js
import { GrassField, LitMaterial, ScatterSpecies } from '@moritzbrantner/three-lighting';

const petals = new LitMaterial({ ...kits.foliageCard(options), instanceFade: true });
const level = (parts, distance) => ({ parts: parts.map(([geometry, material]) => ({ geometry, material })), distance });
const grass = new GrassField({
  species,
  scatter: [
    { ...ScatterSpecies.flowers([level(yellowNear, 22), level(yellowFar, 60)], 1.6), coverage: 0.3 },
    { ...ScatterSpecies.stones([level(bedNear, 25), level(bedFar, 70)], 0.06), channel: 2 },
  ],
});
grass.addTile({ origin, size, samples, heights, coverage, scatter }); // scatter: samples² × 4 bytes, or none
// grass.setScatter([...]) changes them; grass.work.scatter reports the plants and instances drawn.
```

The workers place a square's plants beside its blades (`grass::scatter`'s placement: the lattice,
drifts, the grass's lushness, each placement and tint, checked against
`tests/fixtures/grass/scatter.json`; `placeScatter` is the reference itself in JavaScript), kept in
the order they thin out in; each update keeps those its distance keeps, culls them against the
frustum and writes an instance (model matrix, tint, dither fade) for each part of the level each
plant draws (and the next while they cross-fade), only when the eye, the view or the plants
changed, into an `InstancedMesh` per species, level and part. Over `GrassView.maxScatter`
instances they thin evenly, as a lower `scatterDensity` would (`grass.work.scatter.thin`). They
cast no shadow, and under temporal anti-aliasing they stand still (`userData.stillInstances`),
moving only in the wind. The field's own transform is ignored, as for the blades.

The workers are `grass-worker.js` beside `grass.js`, created with `new Worker(new URL(
'./grass-worker.js', import.meta.url), { type: 'module' })`: `vite build` bundles it with its
imports, and a page serving the package unbundled serves it as it is (it imports only
`grass-place.js` and `scatter-place.js`, no `three`). Vite 8's dev server finds it pre-bundled or
not; Vite 7's only when the package is not pre-bundled (`optimizeDeps: { exclude: ['@moritzbrantner/three-lighting'] }`,
as worldgen has for the LUTs): a copy Vite 7 pre-bundled looks for it beside the bundle in
`.vite/deps`, misses, and the field warns and places on the main thread (checked with Vite 7.3.7
and 8.4.1, dev and `vite build`, 2026-12-08). `new GrassField({ workers })` sets the pool's size (by default a
quarter of the cores, 1 to 4); `workers: 0`, a browser without `Worker` or a worker that fails to
load places on the main thread, within `budgetMs` (4 ms) an update, as before #333. With workers,
`budgetMs` bounds the update's appending instead.

### Grass that reacts to objects (#590)

Things moving through the grass push the blades aside, lay them flat behind them and let them
stand up again: give the world the frame's interactors, spheres or capsules in world space, every
frame they move. The consumer owns where they are (its physics' player capsule, a ball's body);
the engine keeps the trail in a trample map around each viewport's eye and bends the blades
(technique and numbers: [vegetation](vegetation.md#grass-that-reacts-to-objects-590)).

```rust
use render_engine::grass::GrassInteractor;

// Each frame, before `Renderer::prepare`: the player's capsule (feet to head) and a ball.
world.set_grass_interactors(&[
    GrassInteractor::capsule(feet + Vec3::Y * radius, head - Vec3::Y * radius, radius),
    GrassInteractor::sphere(ball_centre, ball_radius),
]);
// Nothing moving: an empty list. The trails recover over the species' `recovery`.
world.set_grass_interactors(&[]);
```

- The list stays until set again: set it every frame something moves, or once for still ones.
  The scene's `time` is the trample's clock (recovery advances with it; a clock going back or
  standing still holds the trails).
- Only what reaches into the grass counts: each interactor's underside is measured against the
  grass tiles' ground under its lower end, so an interactor over no tile, or above the tallest
  blade, does nothing. A frame stamps the 16 nearest the eye within the window.
- Per species: `GrassSpecies::recovery` (seconds to stand up again, at most 30) and `trail_tint`
  (the colour a laid blade is multiplied by, `Vec3::ONE` for none). Per view:
  `GrassView::trample_extent` (the window's side around the eye, m) and `trample_texels` (its
  resolution); `HIGH` keeps 64 m in 256 texels (25 cm).
- While nothing tramples, nothing is allocated and the blades draw exactly as without
  interactors; the map (2 × texels² × 8 bytes, 1 MiB at `HIGH`) exists from the first contact
  until every trail has recovered.
- The scatter (#368) does not react yet: its flowers and stones stand in a trail.

On WebGL 2, a mirrored world's interactors cross the mirror when they change and
`WorldMirror.prepare` (given its `renderer`) stamps them at the scene's time. A page driving
three-lighting's `GrassField` itself does the same in two calls after `update`:

```js
field.setInteractors([{ start: [x, y, z], radius: 0.4 }, { start: feet, end: head, radius: 0.3 }]);
field.update(camera, height);
field.stamp(renderer, lighting.time); // before lighting.render
```

`stamp` needs `EXT_color_buffer_float` (half-float render targets, which the lane's temporal
anti-aliasing needs too); without it the grass does not react and the field warns once.

## Alpha-to-coverage foliage (#276)

Leaf and grass cards cut out with `AlphaMode::Mask` get hard edges that shimmer as they move,
even under the main pass's 4× MSAA, since a discarded fragment covers all of a pixel's samples or
none. `AlphaMode::AlphaToCoverage` (Bevy's) lets the alpha, sharpened around 0.5 by its
screen-space derivative, cover part of the samples instead: anti-aliased edges with depth still
written and no sorting. It draws with the masked draws; its shadows and SSAO prepass cut out at
Bevy's 0.05; the single-sampled water reflections cut out at 0.5, as Bevy does without MSAA.
Fragments that cover no sample are discarded before shading (the image is Bevy's, the empty
texels cost nothing). On the web: `new LitMaterial({ alphaMode: 'alphaToCoverage' })`
(three's `alphaToCoverage` on `Lighting`'s 4-sample target).

Parity: the oracle's `alpha_to_coverage_grass` (FLIP 0.0000 / p99 0.0001 against Bevy, three.js
0.0028 / 0.0425). Cost, `cargo run --release --example alpha_to_coverage` (30 000 textured grass
cards, 1920×1080, RTX 3060 Ti, median GPU ms, mask → coverage): low 0.874 → 0.977, medium
2.487 → 2.833, high 2.873 → 2.937; most of it is the shadows' wider 0.05 cut-out.

## Object-space normal maps (#329)

A coarse level of detail keeps its silhouette and loses its shading; a normal map baked from the
full detail brings the shading back for one texture sample. Baked levels have unique UVs and often
no tangents, and terrain chunks are never rotated, so such maps are best kept in **object space**:

```rust
let level = world.add_material(&StandardMaterial {
    normal_map_texture: Some(baked),           // RGB = the mesh's local normal × 0.5 + 0.5, linear
    normal_map_space: NormalMapSpace::Object,  // default: Tangent (glTF)
    ..lod0_material
});
```

The map's normal goes through the instance's normal matrix (inverse transpose: non-uniform scales
and mirrors stay right), so it needs no tangents and no tangent basis shared with the bake.
Detail normals (#314) and specular anti-aliasing (#264) layer on it; a double-sided material's
back faces flip or mirror it as [`BackFaceNormals`](#foliage-cards-278) says; the SSAO prepass
reads it. Rigid meshes only (on a skinned one it turns with the instance, not the bones). With
`Sampling` (#263) only on the second UV set ([below](#second-uv-set-and-baked-maps-337)), which
the sampling leaves alone: on the first its hex tiling and projections would turn it. Load the
texture linear (not sRGB). three-lighting: `new LitMaterial({ normalMapTexture, normalMapSpace: 'object' })`.

What it buys, `tests/normal_map_space.rs`: finely bumped ground (a 5 cm egg crate, 131 072
triangles) against a flat two-triangle plane with a 256 px map baked from it, mean 8-bit
difference to the full detail 11.4 for the plane alone and 0.78 with its map (8.9 and 0.99 under a
1.4 × 1 × 0.7 scale); three-lighting 8.2 and 0.64. The bakes themselves are asset-tooling#1024
(kit LOD chains) and worldgen#158 (terrain).

### Layered surfaces over an object-space normal map (#609)

Textured ground (`StandardMaterial::layered`, #393) keeps an object-space map: one material per
terrain chunk, the shared `LayerLibrary` plus the chunk's own baked map.

```rust
let chunk = world.add_material(&StandardMaterial {
    layered: Some(ground_layers),              // shared: grass, litter, gravel, rock
    normal_map_texture: Some(chunk_normals),   // this chunk's bake
    normal_map_space: NormalMapSpace::Object,
    normal_map_channel: UvChannel::Uv0,        // or Uv1
    ..StandardMaterial::default()
});
```

The map's normal, through the instance's normal matrix, replaces the vertex normal as the base
everything layered builds on: the layers' triplanar weights, their slope and aspect cover terms,
their world-mapped normal maps, the detail normal's projections, the back-face facing, the lit
pass, the SSAO prepass and reflections. A flat map draws as no map. A tangent-space map still
falls back under layers (feature `normalMap`; the object-space one is `objectNormalMap`).
three-lighting: `new LitMaterial({ layered, normalMapTexture, normalMapSpace: 'object' })`.

`tests/normal_map_space.rs` checks it with rock under grass on slopes over the egg crate above:
mean 8-bit difference to the layered full detail 4.4 for the plane alone and 0.42 with its map, on
either UV set; three-lighting 4.8 and 0.59.

## Masked depth prepass (#327)

Cut-outs write their depth only after their fragment shader ran, so drawn by material and mesh
they were shaded in full wherever they ended up hidden: behind cards drawn after them, behind the
next crown, behind terrain. The main pass's opaque part therefore starts with its alpha-masked and
alpha-to-coverage draws (and fading instances, #277) into the depth alone, cut out from the base
colour's alpha (coverage from its sharpened alpha), no colour written. The opaque draws follow as
before, then the masked draws cut out again and shade where the depth kept is their own (`Equal`,
no depth writes): each visible sample of a cut-out is shaded once, whichever cards were drawn
first, and opaque fragments behind cut-outs are not shaded either. Their vertices run twice; the
lit vertex position is `@invariant`, so both draws compute the same depth, and the second cut-out
keeps coplanar surfaces apart (complementary fades). The image is the one before but for samples
where two cards cross. The single-sampled water reflections still cut out and shade at once.
Nothing to set up; `Viewport::set_fragment_statistics` takes a set of three, the prepass counting
into the third. The vegetation benchmark's after frames ([cost](vegetation.md#cost)) drop by
1.0–4.0 ms, their lit fragments per pixel by 56–86 %.

## Second UV set and baked maps (#337)

A kit built high to low (asset-tooling#1029) bakes the detailed source's normals and occlusion
onto unique UVs of the budget mesh, while its walls, crags and masonry keep their tiling colour
textures for close-up detail. The mesh then carries two UV sets and each texture says which it
reads, as Bevy's `StandardMaterial` (`UvChannel`, `*_channel`) and glTF's `textureInfo.texCoord`
do:

```rust
mesh.uvs = tiling_uvs;                       // TEXCOORD_0: metres over the tiling textures
mesh.uvs_1 = unique_uvs;                     // TEXCOORD_1: the bake's atlas
let wall = world.add_material(&StandardMaterial {
    base_color_texture: Some(rock),          // tiles on TEXCOORD_0 (the default channel)
    metallic_roughness_texture: Some(rock_orm),
    normal_map_texture: Some(baked_normals), // linear
    normal_map_space: NormalMapSpace::Object,
    normal_map_channel: UvChannel::Uv1,
    occlusion_texture: Some(baked_occlusion),
    occlusion_channel: UvChannel::Uv1,
    ..StandardMaterial::default()
});
```

Every texture slot glTF has takes a channel (`base_color_channel`, `emissive_channel`,
`metallic_roughness_channel`, `normal_map_channel`, `occlusion_channel`), and so does the moss
and wetness mask (`surface_mask_channel`, a mask baked from the source's cavities). The wear mask
and the detail normal tile with `TEXCOORD_0`. The lit pass, the masked depth prepass
([#327](#masked-depth-prepass-327)), masked and blended shadow cut-outs, the SSAO prepass and the
water reflections read each texture at its set. Without a texture on `Uv1` a material draws
byte-identically.

- **Normal maps on `Uv1`.** Object space ([above](#object-space-normal-maps-329)) is the baked
  case: no tangents, nothing to agree with the bake. A tangent-space map there turns along the
  mesh's tangents, which follow `TEXCOORD_0` (`generate_tangents`, glTF `TANGENT`), as Bevy's do:
  it is right only where the second set runs the same way as the first (the oracle's
  `baked_maps_uv1` lays its atlas out so); bake object space otherwise.
- **`Sampling` (#263)** maps only the textures on `Uv0`. Those on `Uv1` are baked to one place
  and read there as they are, under world mapping and hex tiling alike, so a triplanar rock
  colour and an object-space normal map baked on `Uv1` combine (on `Uv0` such a map would turn
  with the projections and hex copies).
- **Meshes without `uvs_1`** read `TEXCOORD_0` for `Uv1`, as Bevy falls back.

**What it costs.** The second set is a vertex stream of its own (8 bytes a vertex, location 8),
bound only for meshes that have one. Widening every mesh's surface stream instead (44 to 52
bytes) would have cost every vertex 8 bytes, 12 % of a rigid one (68 bytes) and 9 % of a skinned
one (88), and no pipelines. With the stream, a mesh without the set uploads and keeps what it
did (`tests/uv_channels.rs` checks the upload), and its pipelines read location 8 from the first
set's bytes: no new buffer, no new pipeline. Meshes with it are two more vertex kinds (rigid and
skinned; compact meshes refuse it) with slabs of their own and their own lit, masked and blended
shadow and prepass pipelines, compiled only where such a mesh is drawn or warmed up for
(`Warmup::uv1`, set by `Warmup::of` when the world has one): on a viewport without SSAO or water
reflections, `Warmup::ALL` compiles 123 pipelines without them and 48 more with them. Opaque
casters' shadows read positions alone and share the other kinds' pipelines. A level of detail
(`World::set_coarser_level`) or shadow proxy may drop the second set.

**Kit convention.** asset-tooling's kit descriptor states each baked material's
`normalMapSpace: object`, and its glTF material's `extras` repeat it (`{"normalMapSpace":
"object"}`), with the maps' `texCoord: 1`. The engine reads no files (D7): the consumer's loader
maps `TEXCOORD_1` to `MeshData::uvs_1`, each `texCoord` to its channel and the extras to
`normal_map_space`. three-lighting's `LitMaterial.fromGltf` does all three for three's
`GLTFLoader` (its `texture.channel` and `material.userData`); by hand,
`new LitMaterial({ normalMapTexture, normalMapSpace: 'object', normalMapChannel: 'uv1', ... })`
with the geometry's `uv1` attribute.

Parity: the oracle's `baked_maps_uv1` (masonry blocks with a tiling rock colour and roughness on
`TEXCOORD_0` and a tangent-space normal map and occlusion baked onto a 3 × 2 atlas on
`TEXCOORD_1`, Bevy's `UvChannel::Uv1`) passes against Bevy and on the three.js side.

## Decals lying on the ground (#598)

A road, a track, a puddle or a leaf drift lies on the ground it is drawn over: coplanar, it would
z-fight with it. `StandardMaterial::depth_bias` moves the depth it is tested and written with,
not the surface, so nothing has to be lifted:

```rust
let road = world.add_material(&StandardMaterial {
    alpha_mode: AlphaMode::Blend,
    depth_bias: DepthBias::DECAL, // { constant: 32, slope_scale: 1.0 }; default NONE
    ..road
});
```

- **Sign.** Positive is nearer to the camera, as Bevy's `depth_bias` (which is the constant
  alone); reverse Z needs no turning. On three.js, `new LitMaterial({ depthBias: DECAL_DEPTH_BIAS })`
  takes the same numbers and turns them into three's `polygonOffset`.
- **How far.** `slope_scale` × the depth's change per pixel is about that many pixels on screen, at
  every distance: what stands on a `DECAL` loses about a pixel row at its foot. It does most of the
  work; without it large ground triangles take a constant in the thousands. `constant` counts
  the depth buffer's steps, for surfaces seen face on: the engine's float depth makes `DECAL`'s 32
  at most 4 mm at a kilometre; WebGL 2's 24-bit depth about distance² / (near × 2²⁴) a step, 2 cm at
  30 m and 20 cm at 100 m with `near` 0.1.
- **What it covers.** Surfaces cut along the triangles they lie on, as worldgen's ribbons are. One
  that spans several of its ground's triangles is not coplanar with them, and where it dips well
  under one, no bias this small shows it.
- **Where.** The main pass and the water reflections, in every alpha mode. Shadows, the SSAO
  prepass and the order blended draws are sorted in stay the mesh's; decals over each other draw
  in that order.
- **Pipelines.** A bias is pipeline state, so each distinct one compiles the variants its materials
  draw with once more: share a few values. `Warmup::of` and `Warmup::material` name them.

`tests/depth_bias.rs` and `packages/three-lighting/depth-bias.test.js` draw a 200 m road cut along
its ground's triangles, a kilometre from the origin, along it, from above and from 160 m: whole
with `DECAL`, a fifth to two thirds missing without. The oracle's `decal_road` checks a road, a
puddle and a track against Bevy and on the three.js side, and in the browsers' WebGPU.

## Parallax mapping (#362)

A normal map changes how a surface is lit, not where its texels appear: cobbles, bricks, bark and
rock strata read flat at grazing angles. Parallax mapping moves the fragment's UVs along the view
ray through a height field before any texture is read, so the relief occludes itself. It is
Bevy's `StandardMaterial::depth_map` with its parameters and march. When the first sample is
zero, render-engine returns the original UV and zero hit depth immediately. This keeps relief
mapping on the mesh surface even with zero binary search steps (#430).

```rust
let bricks = world.add_material(&StandardMaterial {
    base_color_texture: Some(color),
    normal_map_texture: Some(normal),
    depth_map: Some(depth),                // linear, red: white deepest, black the surface
    parallax_depth_scale: 0.09,            // in UV units: 0.09 of one repeat (default 0.1)
    parallax_mapping_method: ParallaxMappingMethod::Relief { max_steps: 4 }, // default Occlusion
    max_parallax_layer_count: 32.0,        // edge-on; one layer head-on (default 16)
    parallax_fade: Some(ParallaxFade { start: 8.0, end: 24.0 }), // beyond Bevy; default None
    parallax_depth_offset: true,           // beyond Bevy (#382); default false
    ..StandardMaterial::default()
});
```

- **Depth map.** Bevy's convention: white is deepest. A displacement or height map (ambientCG's
  `Displacement`, white highest) is inverted; `assets/parallax/` keeps one. Load it as data (not
  sRGB). It is read at level 0 in the march, so a small, blurred map is cheap and steady.
- **Tangents.** The march runs in the tangent frame, so the mesh needs tangents (glTF `TANGENT`
  or `MeshData::generate_tangents`), as Bevy's does; without, the material draws unparallaxed.
- **Methods.** Both start with steep parallax mapping through between one layer (seen head-on)
  and `max_parallax_layer_count` (edge-on). `Occlusion` then interpolates between the last two
  layers (one more read); `Relief { max_steps }` binary-searches them
  (`ParallaxMappingMethod::DEFAULT_RELIEF_MAPPING`: 5 reads).
- **UV sets (#337).** `depth_map_channel` says which set the depth map is read and marched at;
  textures on the other set move by the same shift on the surface, carried over by the two sets'
  screen-space gradients. A mesh without `uvs_1` reads the same UVs for both, as Bevy parallaxes
  both alike (Bevy marches each set separately; with two distinct sets render-engine marches one).
- **Distance fade (beyond Bevy).** `ParallaxFade { start, end }` lowers the depth and the layers
  between `start` and `end` metres (a smoothstep, one layer kept until the end) and does not read
  the depth map past `end`: far ground pays nothing. `None` marches as Bevy at every distance.
- **Passes.** The main pass, the masked depth prepass and the shading over it
  ([#327](#masked-depth-prepass-327): both cut out at the same parallaxed UVs), the SSAO prepass
  (normals and cut-outs) and the water reflections (from their mirrored views) read the parallaxed
  UVs. Shadows cut out at the mesh's own UVs, as Bevy's prepass does, and depth, fog, SSAO and
  contact with other geometry see the mesh's flat surface unless the material asks for a
  [pixel depth offset](#pixel-depth-offset-382).
- **With `Sampling` (#263)** the depth map is marched as it is: world mapping reads no UVs, so
  only textures on the other set move; hex tiling moves with the parallaxed UVs, but its copies'
  relief is the depth map's untiled one. Keep parallax for UV-mapped materials.
- **Without a depth map** a material takes a branch on its flags and draws byte-identically (every
  oracle frame is unchanged); the march's code costs about 1 % of a fragment-bound frame
  ([below](#parallax-cost)). No pipeline variants: the material's group holds a ninth texture
  slot (16 sampled textures per fragment stage, WebGPU's limit, with the frame and lighting
  groups).

three-lighting: `new LitMaterial({ depthMap, depthMapChannel, parallaxDepthScale,
parallaxMappingMethod: 'occlusion' | 'relief', maxReliefMappingSearchSteps,
maxParallaxLayerCount, parallaxFade, parallaxDepthOffset })`, the same march in GLSL (`parallaxedUv` is the CPU
reference both ports are checked against). glTF has no depth map, so `fromGltf` sets none.

Parity: the oracle's `parallax_mapping` (Bevy's example settings: relief, 4 steps, 32 layers,
0.09) and `parallax_occlusion` (Bevy's defaults) draw ambientCG's bricks on a cube and the ground
under a 16° sun, against Bevy and on the three.js side. `tests/parallax.rs` and
`packages/three-lighting/parallax.test.js` check that a constant depth draws the texture where a
plane that much lower shows it (the march's direction and distance in the tangent frame, either UV
set, masked cut-outs through the prepass) and the fade. Cost: [below](#parallax-cost).

### Pixel depth offset (#382)

Parallax moves the texels, not the depth: where a cube stands on parallaxed cobbles or a rock
sits in a parallaxed wall, the intersection, the SSAO and what reads the depth afterwards follow
the mesh's flat surface. `parallax_depth_offset: true` (beyond Bevy, which has none; off by
default) writes the depth where the view ray met the depth map instead: the march's hit depth
(0 the surface, 1 `parallax_depth_scale` UV units below it; `material::parallax_hit` on the CPU)
into metres through the marched UV set's scale on the surface (the screen-space gradients of the
position and the set, exact over a triangle), along the view ray, through the camera
(`lit.wgsl`'s `parallax_march` and `offset_depth`). The written depth is the fragment's own plus
the shift's, so a fragment that does not march (no tangents, past a `ParallaxFade`'s end, depth 0)
writes the rasterised depth exactly, and it never moves nearer.

- **What follows the relief.** Every pass that tests or writes the camera's depth: the main pass
  (intersections with other geometry), the SSAO prepass (contact occlusion; with
  `AmbientOcclusionDepth::MainPass` the main pass's depth carries it), the water reflections'
  views, and what reads the main pass's depth after it (the water's depth fade, light shafts,
  soft particles, temporal anti-aliasing's resolve). Under TAA the motion vector is the relief
  point's, carried with the mesh from the frame before (exact for resting and moving instances,
  close for turning ones).
- **What stays the mesh's.** Shading (lights, fog and shadow lookups at the mesh's position, so
  the frame of a material alone is byte-identical with the offset and without), silhouettes and
  shadows: casters write the mesh's depth and receivers look up at the mesh's surface. A receiver
  looked up at the relief against flat casters would shadow itself (the offset is centimetres to
  decimetres, the shadow bias millimetres), and offsetting casters along the light's ray needs the
  march in the shadow pass; both are left out.
- **Pipelines.** Writing the depth turns early depth testing off, so depth-offset materials draw
  with variants of their own (`pipelines.rs`' slots 8–10: opaque, masked, alpha-to-coverage, and
  the SSAO prepass's and the reflections' alike) and every other material keeps early depth
  testing and its frames unchanged. Blended materials write no depth and ignore it. Masked ones
  skip the masked depth prepass's depth part ([#327](#masked-depth-prepass-327)): its `Equal`
  test would compare two separately compiled computations of the offset, so they are cut out
  and shaded at once, writing their depth, in its shading part (what lies behind them is shaded
  too, as without the prepass). Under MSAA the depth is written per pixel, not per sample:
  the intersection line is resolved at pixel resolution. `Warmup::depth_offset` (set by
  `Warmup::material`) warms the variants.

three-lighting: `LitMaterial({ depthMap, parallaxDepthOffset: true })` writes `gl_FragDepth`
alike (with three's ordinary or reversed depth buffer) and the relief's motion under its TAA.
`tests/parallax_depth_offset.rs` and `packages/three-lighting/parallax-depth-offset.test.js`
check it on the GPU: over a ground with a constant depth, a quad at 95 % of the depth shows
through and one at 105 % does not (occlusion and relief, masked, alpha-to-coverage, TAA, with
the SSAO prepass), and none does without the offset; over grooves the quad shows in the grooves
alone; a material alone draws the same frame with and without; and the TAA motion vector is the
relief's (`renderer::taa`'s `depth_offset_moves_with_the_relief`).

Cost, on `examples/parallax`'s ground and cubes (below; `--case <name>`), fastest of three
alternated rounds each (`scripts/gpu-timing.sh ab`, spread at most 0.0012 ms, clean lease,
2026-12-10), median GPU ms, all passes:

| Profile | Occlusion | with the offset | Relief | with the offset |
| --- | ---: | ---: | ---: | ---: |
| low | 0.567 | 0.610 (+0.043) | 0.701 | 0.757 (+0.055) |
| medium | 0.643 | 0.690 (+0.047) | 0.781 | 0.840 (+0.058) |
| high | 0.717 | 0.765 (+0.048) | 0.858 | 0.918 (+0.060) |

About 7 % of the frame: the parallaxed ground and cubes lose early depth testing (and pay the
offset's few instructions). The frames differ on 0.1 % of their pixels, along the lines where the
cubes meet the ground.

### Parallax cost

`examples/parallax` (`cargo run --release --example parallax`, under `scripts/gpu-timing.sh`)
draws the bricks on an 80 m ground seen from eye height, most of it at the grazing angles where
the march takes the most layers, and on 120 one-metre cubes under a 16° sun at 1920×1080. Median
GPU ms over 300 frames, all passes, RTX 3060 Ti (2026-12-09, clean lease):

| Profile | Normal map only | Occlusion, 16 layers | Relief, 32 layers, 4 steps | Occlusion, fade 8–24 m |
| --- | ---: | ---: | ---: | ---: |
| low | 0.397 | 0.567 (+0.170) | 0.700 (+0.303) | 0.524 (+0.127) |
| medium | 0.490 | 0.646 (+0.156) | 0.785 (+0.295) | 0.605 (+0.115) |
| high | 0.540 | 0.722 (+0.182) | 0.863 (+0.324) | 0.674 (+0.134) |

The profiles change the shadows, not the march: its cost is about the same under each, and the
fade takes a quarter of it off a view that reaches 40 m. Materials without a depth map draw the
same frames, but the shader's march is not free for them: on `examples/translucency`'s 24 000
leaf cards (high) the frame went from 0.644 to 0.651 ms (fastest of three alternated rounds each,
spread 0.005), and a build with the march compiled out measured as before, so it is the code's
presence (registers or instruction cache), about 1 %.

For the surface-hit case, run `examples/parallax --quality low --case relief --surface`
under the timing lease. The flag fills the same depth texture with zero. Three alternating
runs against `5675e45` measured 0.5007–0.5016 ms before and 0.4443–0.4445 ms after
(300-frame medians on the RTX 3060 Ti). With the ordinary brick texture, the same relief
case measured 0.7074–0.7085 ms before and 0.7086–0.7106 ms after. Blender and desktop
processes shared the GPU.

The runtime checks `parallax-wgsl` and `parallax-glsl` count sampler calls in each
shader’s march using controlled zero and full depths. They vary the layer limit
(7, 31, 127) independently of the binary search steps (2, 8, 32). At a surface hit both
methods use one read. Through full depth at the test angle, layers determine marching
work and each relief step adds one read. Both CPU references agree with their shader.

## Baked occlusion (#373)

Bevy darkens only ambient and diffuse environment light by a material's occlusion map, so the
joints of baked cobbles, bricks and rock still catch the full grazing sun and sky reflection.
`baked_occlusion: Some(BakedOcclusion::default())` on a material with an `occlusion_texture` adds
micro-shadowing of direct light (sun, moon, point and spot lights) and occlusion of the
environment's specular light by the map (with SSAO, the darker of the two), each on its own
switch, from the texel the fragment already reads; `None`, or no map, draws as Bevy. For opaque
stone, timber and ground with cavity occlusion baked from detailed geometry; three-lighting:
`LitMaterial({ bakedOcclusion: true })`. Evidence against detailed geometry and its cost (about
+1 % on a frame of nothing else) are in [baked occlusion](baked-occlusion.md).


## asset-tooling's kits (#347)

Every consumer read asset-tooling's kits on its own and rebuilt the foliage material by hand, so
each new kit convention had to be ported several times, and the copies drifted. `render-engine-kits`
(`kits/` in this repository) is the one reader. It is a crate of its own that depends on the
engine. The engine never depends on it, so the engine still reads no files (D7). It takes bytes
through `Files`: `Dir` for a kit directory natively, or a map of path to bytes (or `FromFn`) for
what a page fetched.

```rust
use render_engine_kits::{Dir, Kit, Loader, lod::{LodView, Tier}, presets::{self, Plant}};

let kit = Kit::open(Dir("kits/greyhaven-trees".into()))?;  // manifest.json + the descriptor
let mut loader = Loader::default();                         // textures uploaded once (RGBA8; `Encoding::Bc7` too)
let oak = loader.lods(&mut world, &kit, "greyhaven-trees.kit.oak", true)?;  // the chain's levels, baked variants preferred
oak.link_levels(&mut world);                                // World::set_coarser_level by material name (#294)
let chain = oak.chain.as_ref().unwrap();
let view = LodView { tier: Tier::High, fov_y: camera.fov_y, scale: instance_scale };
let switches = chain.switches(view);                        // [(level, where it ends in m)]
let Some(l) = chain.select(distance, view) else { return };  // None beyond the piece's maxDistance
for (i, part) in oak.levels[l].parts.iter().enumerate() {
    let plant = Plant::of(&oak.levels[0], &oak.levels[l]);
    let material = world.add_material(&presets::foliage(&part.standard, &plant, bark_detail));
    let shadow = oak.shadow(l, i, 2);                       // far cascades through the hull
}
```

**Transcoding in a worker (#559).** The loader transcodes each KTX2 map as it reads it, on the
`World`'s thread. A page on WebGPU has its `World` on the main thread, so it can transcode there
beforehand: a worker built from the same crate runs `texture::transcode(bytes, encoding)` and posts
the map's size and `Decoded::to_bytes()`; the page answers `Files::decoded(path, encoding)` with
`Decoded::from_bytes(…)`. The loader then neither reads nor transcodes that file, for models and
layered libraries alike. The bytes are the same for colour and data, and `None` falls back to the
file. PNG maps are always decoded by the loader. A `Files` that wraps another must pass `decoded`
on (`&T` and `Box<T>` do). A consumer that keeps or merges a texture's levels itself, rather than
through `Loader`, takes them from `Kit::texture_data`; `texture::decode` on the file's bytes would
transcode it again. In wasm (Node, 2026-12-22, median of four), loading every entry of a kit
took 557 ms from its files and 41 ms from transcoded maps for `greyhaven-trees` (74 maps, 17 MiB
in BC7), 218 and 17 ms for the outpost kit (21 maps, 9 MiB). `time_supplied_maps` in
`kits/tests/mirrored.rs` times a kit natively both ways (`KIT=<dir>`).

What it reads, so a consumer no longer does:

- **Manifest and descriptor.** `Kit::keys`, `variants`, `has`, `files_of` (a scene's glTF,
  buffers and images, for a page to fetch); the descriptor attachment (`Kit::descriptor_paths`);
  each entry's `Piece` (bounds, `kind`, `individual`, `crown`, `maxDistance`) wherever the
  descriptor lists it (`assets`, the crag's `outcrops.entries`, the surface-detail set's
  `maps`); `Kit::individuals` (`<key>`, `<key>-2`, `<key>-3`, asset-tooling#987) and
  `Kit::species` (by `kind`).
- **Scenes** (`scene::read`, `Kit::scene`): node transforms baked in, `POSITION`, `NORMAL`,
  `TEXCOORD_0`, `TEXCOORD_1`, `TANGENT`, `COLOR_0`, `_WIND` (#312), `_SURFACE_MASK` (#393),
  `_SURFACE_MASK_1` (#549), and
  the material's factors, alpha mode, sides, `KHR_texture_basisu`,
  `KHR_materials_emissive_strength`, `KHR_materials_unlit`, each texture's `texCoord` (#337), its
  glTF sampler, and `extras.normalMapSpace: "object"` (#329). The file's tangents are used where
  it has them (the kit's normal maps were baked against them). A tangent-space normal map without
  tangents gets MikkTSpace ones, with glTF's bitangent sign as Bevy's (#355). Morph
  targets are not read.
- **Skins** (#667). A figure's `JOINTS_0` and `WEIGHTS_0` go into `MeshData::joints` and
  `weights`, each skin into a `Skeleton`: joint names, parents, rest transforms and inverse bind
  matrices, in the file's order. `Model::instances` draws a figure at rest. One that moves has
  skins of its own, posed by its joints' transforms:

  ```rust
  let guard = loader.model(&mut world, &kit, "figures.guard", "default")?;
  let skins = guard.add_skins(&mut world);                    // at rest; remove_skin when it goes
  instances.extend(guard.skinned_instances(world_from_guard, &skins));
  for (skin, id) in guard.skins.iter().zip(&skins) {
      let mut pose = skin.skeleton.rest_pose();               // a Transform per joint
      if let Some(head) = skin.skeleton.joint("head") {
          pose[head].rotation *= turn;
      }
      world.set_skin(*id, &skin.skeleton.palette(&pose));
  }
  ```
- **Animations** (#668). The glTF's animations into `ModelSkin::clips` (`Skin::clips` of a
  `Scene`), bound to that skin's skeleton: translation, rotation and scale channels, step, linear
  and cubic spline. [Playing them](#playing-a-figures-clips-668) is `render-engine-animation`'s.
  Channels of nodes that carry no joint are left out; an animated node between or above the
  joints is an error, since a `Joint::base` is fixed.
- **Textures** (`texture::decode`): KTX2 (Basis Universal, ETC1S or UASTC) with the kit's own mip
  chain, transcoded to RGBA8 or BC7; PNG box-filtered into a mip chain (`texture::box_mips`:
  colour averaged as light, data and alpha as values).
- **Levels** (`lod::LodChain` from `Kit::lod_chain`): `lodChain` (`kit-lod-chain-v1`: tiers,
  silhouettes), else the older `lods`, with the descriptor's `lodPolicy` (tier scales and
  resolutions, 60° reference), each level's baked variant (the shipped `lodBake.levels` variant,
  else `<variant>.baked` if shipped, asset-tooling#1024), and the scatter `maxDistance`.
  Switch distances are inclusive. The last level enabled for a tier remains visible through
  `maxDistance`, or indefinitely when the piece has no distance cap.
  `Kit::lod_variants` lists a piece's levels without a declared chain (the Outpost's).
- **Surface detail.** `Kit::surface_detail(material, Some(key))` gives the descriptor's
  `surfaceDetail` fields (map, UV scale with the entry's own, strength, fade, moss, wetness;
  asset-tooling#1007), and `SurfaceDetailFields::apply` puts them on a material.
  `surface::SurfaceDetailSet::read` reads the `surface-detail` set's maps.
- **Layered surfaces** (#393, #549). `_SURFACE_MASK` and `_SURFACE_MASK_1` into
  `MeshData::surface_mask` and `surface_mask_1`, `Kit::surface_block` and
  `Loader::layered_surface` for a layered kit's `surface` block and shared library (uploaded once
  as two texture arrays), `Model::set_layered` to draw its pieces with it
  ([layered rock and ground](#layered-rock-and-ground-393)).

**Presets.** The treatments that need no kit data are `StandardMaterial` constructors in the
engine:

- `foliage_card(wind)`: alpha-to-coverage, `Translucency::FOLIAGE`, `CardFade::FOLIAGE`,
  `BackFaceNormals::Keep`, double-sided.
- `bark(wind, detail)`: wind, plus `DetailNormal::bark` and `Moss::BARK` up close.
- `baked_level(channel)`: an object-space normal map, with it and occlusion read at `channel`.

`FoliageWind::plant(height, weights)` and `.leaves()` give the plants' wind. The crate adds
`presets::foliage(material, plant, bark)`. It picks the card or bark treatment by alpha mode,
with the tree kits' bark repeats (`BARK_DETAIL_REPEATS`). three-lighting's `kits` module
(`@moritzbrantner/three-lighting/kits`) reads the same descriptors: `Kit`, `selectLevel`,
`lodSwitches`, `surfaceDetail`, `kitMaterialConventions` and the same presets as LitMaterial
options (`foliageCard`, `bark`, `bakedLevel`, `foliage`, `plantWind`). Both readers are checked
against one fixture (`kits/tests/fixtures/`).

**Migration for the consumers.** Each adopts it in its own PR; nothing in them changes with this
one.

- **worldgen.** `apps/wgpu-viewer`'s `meadow_kit.rs`, `outpost_kit.rs`, `forest_kit.rs` and
  `surface_detail.rs` become `Kit::open(Dir(..))` and `Loader::{model, lods}` (their
  `transcode_as` and accessor helpers go). `worldgen-forest`'s `foliage_material` becomes
  `presets::foliage`, with the same numbers (`SWAY_PER_METRE`, `BRANCH`, `FLUTTER`, the bark
  detail and moss are the engine's now). Its `casting` and `link_levels` become
  `LodModel::shadow` and `LodModel::link_levels`. The switch distances can come from
  `LodChain::switches` instead of `TREE_SWITCH` and `BUSH_SWITCH`. The browser's WebGPU lane
  feeds the same crate what `apps/web-render` fetched (`Kit::descriptor_paths`,
  `Kit::files_of`). The WebGL 2 lane (`forestLayer.ts`) takes `selectLevel` and `foliage` from
  three-lighting's `kits`. `Crown` replaces the forest crate's crown sphere where #342's crown
  volume wants the kits' ellipsoid.
- **mmorpg.** The native client's kit loaders (`crates/mmorpg-client`'s nature, ground and
  props loading) and `mmorpg-presentation`'s `foliage.rs` move onto `Loader` and
  `presets::foliage`. They then read the baked far levels (`loader.lods(.., true)`, which needs
  object-space normal maps) and the crag's and monuments' surface detail from the descriptor.
  The web client's loaders keep three's GLTFLoader and `LitMaterial.fromGltf` (which already
  reads `texCoord` and `normalMapSpace`) and take the LOD chains, individuals and presets from
  `kits`.
- **What changes in their frames:** kits that ship `TANGENT` (the crag, the Greyhaven terrain
  layers, the Outpost, and since #354 the tree and pine kits' bark and leaf normal maps) shade
  with the file's tangents. The examples here had regenerated them, with the opposite bitangent
  sign (fixed in #355: `generate_tangents` now gives glTF's sign, as Bevy's), so those normal
  maps' relief turns the right way up. With tangents regenerated as before, the migrated
  examples' stills are identical but for single pixels one level apart.

### Dressing a humanoid body

asset-tooling's generic humanoid bodies keep their clips in entries of their own and wear garments
of the garment library (`humanoid-clothing`). The reader joins the three:

```rust
let worn = [Garment {
    key: "humanoid-clothing.ranger.tunic",
    variant: "male",
    looks: &[
        ZoneLook { zone: "cloth", texture: "wool", colour: "woad" },
        ZoneLook { zone: "leather", texture: "leather", colour: "saddle" },
        ZoneLook { zone: "metal", texture: "brass", colour: "brass" },
    ],
}];
let figure = (&body_kit, "humanoid.body.male", "default");
let model = loader.dressed(&mut world, figure, &clothing_kit, &worn)?;
let clips = body_kit.clips("humanoid.body.male.clips", "base", &model.skins[0].skeleton)?;
```

- `Loader::dressed` leaves out the body regions a garment hides, and gives each garment zone its
  library texture at its own tiling and its palette colour. Every garment needs a look for each of
  its zones.
- The body and each garment have skins of their own with the same joints: pose every one of
  `model.skins` with the same pose.
- `dress::reads` lists the library entries an outfit reads, for a page to fetch.
- Clips are matched to joints by name. A clip that moves a node between two joints is refused.
- Not read: morph targets (ages, builds, faces). Hair is a kit of its own; a hood hides its absence.

### Playing a figure's clips (#668)

`render-engine-animation` (`animation/`) samples, blends and cross-fades clips into the joint
palette `World::set_skin` takes. It depends on `glam` alone, neither on the engine nor the kit
reader, so a server or a tool can pose figures with it. Add it beside the kit reader:

```toml
render-engine-animation = { git = "https://github.com/moritzbrantner/render-engine", branch = "main" }
```

Load, play, blend, `set_skin`:

```rust
let guard = loader.model(&mut world, &kit, "figures.guard", "default")?;
let ids = guard.add_skins(&mut world);                      // this figure's own
let skin = &guard.skins[0];
let (idle, walk) = (skin.clip("Idle").unwrap(), skin.clip("Walk").unwrap());
let rest = skin.skeleton.rest_pose();                       // joints no clip moves
let (mut pose, mut palette) = (rest.clone(), Vec::new());
let mut workspace = BlendWorkspace::default();              // one for all figures

// Playing one clip, every frame:
let mut clock = PlaybackClock::new(idle.duration(), PlaybackMode::Loop)?;
clock.advance(frame_seconds)?;
pose.copy_from_slice(&rest);
clock.sample(idle, &mut pose)?;
skin.skeleton.palette_into(&pose, &mut palette);
world.set_skin(ids[0], &palette);

// It sets off: the walk takes over within a quarter of a second, both playing on.
let mut fade = CrossFade::new(
    clock,
    PlaybackClock::new(walk.duration(), PlaybackMode::Loop)?,
    TransitionClock::new(0.25, TransitionCurve::SmoothStep)?,
);
// Every frame until `fade.transition().is_complete()`; then `fade.into_target()` plays alone:
fade.advance(frame_seconds)?;
fade.sample(idle, walk, &mut workspace, &rest, &mut pose)?;
skin.skeleton.palette_into(&pose, &mut palette);
world.set_skin(ids[0], &palette);
```

- **Clocks** add up seconds, so a figure's pose does not depend on the frame rate. They loop or
  clamp, run forward or in reverse, at a speed that may change (a walk's to the ground speed).
- **More than two clips** at once: `BlendWorkspace::sample` with a `ClipSample` (clip, time,
  weight) each. Weights count relative to their sum. A joint one of the clips leaves alone counts
  there as at rest.
- **Many figures:** `Clip::sample_with_cursor` with a `SampleCursor` per figure finds the next keys
  without a search. Nothing allocates per frame once the buffers have grown to the skeleton.
- Which clip plays when (state machines, layers, root motion) is the game's (D7).

`cargo run --release --example figure_animation [-- <kit directory> <key> [<clip> <clip>]]` draws
the loop as a strip of frames, of the reader's fixture or of any kit's figure. On this machine
(2026-12-23, release, other jobs running) 64 joints with two channels each took 6.7 µs to sample,
3.7 µs with a cursor, 16 µs in a cross-fade and 1.6 µs into a palette
(`cargo bench -p render-engine-animation`).

## Octahedral impostors (#388)

asset-tooling's tree, pine and bush kits end in an octahedral impostor (asset-tooling#1060): one
atlas of `frames × frames` orthographic views of the piece over its bounding sphere, with the
albedo and coverage, the normal in the piece's frame and the depth, and the translucency and
roughness. A material draws it with `StandardMaterial::impostor` on the card it makes:

```rust
use render_engine::impostor::{ImpostorLayout, OctahedralImpostor};

let atlas = OctahedralImpostor::new(ImpostorLayout::HemiOctahedral, 16, centre, radius);
let card = world.add_mesh(&atlas.card());                  // four corners; the shader places them
let material = world.add_material(&StandardMaterial {
    base_color_texture: Some(albedo),                      // sRGB albedo, coverage in alpha
    normal_map_texture: Some(normals),                     // mesh-frame normal, depth in alpha (linear)
    metallic_roughness_texture: Some(data),                // translucency in red, roughness in green
    alpha_mode: AlphaMode::AlphaToCoverage,                // or Mask; Opaque and Blend cut at 0.5
    translucency: Some(Translucency::FOLIAGE),             // scaled per texel by the red channel
    impostor: Some(atlas),
    ..StandardMaterial::default()
});
```

Each instance of the card faces the camera over the sphere (the light in the shadow maps); each
fragment blends the three frames around the view (Brucks' triangle), each where its ray meets the
surface its depth gives, and shades at that point with the blended normal through the instance's
normal matrix, so the sun, fog, cloud shadows, a crown volume (#342) and translucency light it as
they light the mesh. The wind (a `FoliageWind`) sways it whole on its main bend. Cross-fade it from
the last mesh level with `Appearance::fade` (#277) like any level. Under TAA it writes the card's
motion; alpha-to-coverage impostors cut out stochastically there. Not on skinned meshes or water
materials; `Sampling`, parallax mapping and detail normals do not apply to it.

The kit reader does all of it: a level whose material carries `extras.octahedralImpostor` reads as
that material's `impostor` on its card (`Loader::lods` gives it as the last level,
`Model::impostor` says which), `Piece::impostor` repeats the layout from the descriptor,
`presets::foliage` gives it the plant's crown, the cards' translucency and alpha to coverage and a
wind without branch or leaf motion, and `LodModel::shadow` and `link_levels` keep the hull, not the
impostor, as the far cascades' proxy and the reflections' coarsest level. three-lighting:
`new LitMaterial({ impostor, baseColorTexture, normalMapTexture, metallicRoughnessTexture })` on
`impostorCard(impostor)` (`LitMaterial.fromGltf` reads `userData.octahedralImpostor`; replace the
glTF's fallback quads with the card), `kits.impostorLayout`, `Kit.impostor(key)`. What it looks
like and costs, and how close it comes to full detail: [impostors](impostors.md).

## Layered rock and ground (#393)

asset-tooling's layered kits (scatter-scale stone, owner decision asset-tooling#567) ship pieces
without UVs or tangents, their masks in `_SURFACE_MASK` (R soil, G moss, B grass, A cavity), over
a shared library of tiling materials. `StandardMaterial::layered: Some(LayeredSurface { .. })`
blends them: a base layer and up to seven overlays (#549), each covering what is below it by a
mask channel (through a weathering threshold), slope and aspect, read triplanar in the instance's
frame or the world, then cavity darkening. `LayeredSurface::shares` is the CPU reference.

- **Textures.** A `LayerLibrary` of two 2D texture arrays (`World::add_texture_array`, one size,
  format, mip count and sampler each): the layers' sRGB colours and their normal maps. Each
  `SurfaceLayer` names its array layers (`SurfaceLayer::new(color_layer, metres_per_tile)`,
  `normal: Some(layer)`). The arrays take the emissive's and the depth map's slots, so a layered
  material reads none of its own maps and keeps its detail normal; moss and wetness (#314) still
  apply.
- **Masks.** Two RGBA8 masks, channels `LayerChannel::R`–`A` and `R1`–`A1` (a `Channel` names
  the first's): `MeshData::surface_mask` (sharing the wind weights' bytes: a mesh has one or the
  other) and `MeshData::surface_mask_1` (a stream of its own, only in meshes that set it; zero
  without), or the material's `surface_mask_texture` and `LayerMasks::Texture { second }`.
- **Hex tiling per layer** (#550). `SurfaceLayer::stochastic: Stochastic::Hex(HexTiling { .. })`
  breaks a layer's repeat with #263's hex tiling: each projection reads three randomly offset and
  rotated copies of the layer's colour and normal map, hashed in the layer's projection space, so
  a `LayerProjection::World` layer stays continuous across instances and terrain chunks. Give it
  to stochastic layers (grass, forest litter, gravel, rock, sand) and keep `Stochastic::None` for
  structured ones (cobbles, planks); give layers distinct `HexTiling::seed`s, since layers with
  the same seed and tile share the lattice. `HexWeight::HeightAlpha` reads the height from the
  colour array's alpha. Layers without it draw exactly as before. Hex tiling adds no pipelines
  and, since #563, no warm-up time: a hex-tiled surface compiles what a plain one does
  ([compile time](layered-materials.md#compile-time-563)).

```rust
// Ground such as worldgen's (grass, forest litter, gravel, rock): stochastic layers, hex tiled.
let hex = |seed| Stochastic::Hex(HexTiling { seed, ..HexTiling::default() });
let grass = SurfaceLayer { normal: Some(0), stochastic: hex(1), ..SurfaceLayer::new(0, 2.0) };
let litter = SurfaceLayer { normal: Some(1), stochastic: hex(2), ..SurfaceLayer::new(1, 2.0) };
let ground = LayeredSurface {
    projection: LayerProjection::World,              // continuous across terrain chunks
    ..LayeredSurface::new(library, grass)
}
.with(Overlay { layer: litter, cover: Cover::mask(Channel::R) });
```

Without a layered surface, frames are byte-identical. The kit reader does the rest:

```rust
let block = kit.surface_block().expect("a layered kit");     // the descriptor's `surface` block
let surface = loader.layered_surface(&mut world, &kit, "medium")?.unwrap();  // light, medium, heavy
for level in &mut rock.levels {
    level.set_layered(&mut world, &block.material, surface);
}
```

three-lighting: `LitMaterial({ layered })` with `sampler2DArray` libraries (`layerArray`), the
geometry's `_surface_mask` and `_surface_mask_1`, a layer's `hex: { .. }` (#550, the fields of a
sampling's `hex`; a mirrored World carries it), and `surfaceBlock`, `kitLayerLibrary`,
`kitLayeredSurface` in `kits`. The limits (array sizes and formats, eight layers, the mask
streams), the blend, the slots, the evidence at the Greyhaven game camera against the baked kit
and its cost (about +0.3 ms on a frame of 258 rocks; four against eight layers; hex tiling off
and on) are in [layered rock and ground](layered-materials.md).

## How material features compose (#399)

A material's features are resolved once, when it is added or set, into the features it is drawn
with; draws read that result and never decide again. `StandardMaterial::features()` returns it
(`render_engine::features::ResolvedFeatures`): `active`, and for each feature asked for but not
used, `fallback(feature)` says why (`Cause::ConflictsWith(f)` or `Cause::Requires(f)`).
three-lighting's `resolveFeatures` makes the same decisions and `LitMaterial.features` holds them
(`{ active, fallbacks }`). Both are checked against the shared cases in
`tests/fixtures/material-features.json`.

| Asked for | With | Result |
| --- | --- | --- |
| `impostor` | | always cut out (`cutOut` active) |
| `layered` | `impostor` | layered falls back: the atlas takes its slots |
| `cardFade` | `impostor` | card fade falls back: the card always faces the camera |
| `normalMap` (tangent space), `occlusionMap`, `wear`, `sampling`, `parallax` | `layered` | each falls back: the layers replace them |
| `objectNormalMap` (`NormalMapSpace::Object`, an impostor's) | `layered` | composes: the layers build on it ([#609](#layered-surfaces-over-an-object-space-normal-map-609)) |
| `detailNormal`, `moss`, `wetness`, `foliageVolume`, `bakedOcclusion` | `unlit` | each falls back: nothing is shaded |
| `cardFade` | not `cutOut` | falls back |
| `bakedOcclusion` | no active `occlusionMap` | falls back |
| `windAttribute` (`WindWeights::Attribute`) | `layered` with `LayerMasks::Attribute` | **rejected**: both live in the same four bytes of a native vertex |

Everything else composes: a layered surface keeps its detail normal, moss and wetness (every
layer's normal map is read beside the detail normal, the third overlay's included); an impostor
keeps parallax, a detail normal and wear; foliage cards keep wind, card fade, the crown's volume
and surface detail. `World::add_material` and `set_material` panic on a rejected material (with a
mirror too), `new LitMaterial` throws, both naming the two features. A fallback is not an error:
the material draws without the feature, as before.

Resolution adds nothing per draw, no texture uploads and no vertex bytes: a material without these
features resolves to an empty set and its uniform and bind group are byte-identical. On native
the wind weights and the first layered mask still share one vertex stream (no new stream for
every mesh); WebGL 2 has two attributes, but rejects the same materials so both backends accept
the same content.

## Cloud shadows (#374)

A cloud layer the scene does not draw can dim the sun's direct light in broad patches drifting
on `Scene::time` ([cloud shadows](cloud-shadows.md)):

```rust
let clouds = CloudShadows { coverage: weather.cloud_cover, velocity: wind_at_cloud_height, ..CloudShadows::default() };
quality.apply_cloud_shadows(&mut viewport, Some(clouds)); // off on the low profile
```

Every lit surface, grass blade, translucent leaf, water surface, caustic and reflection takes
the same shade, once; the sky, ambient and environment light, the moon and local lights keep
theirs. The engine owns no weather: `coverage`, `shade` and `velocity` are the game's, set as
its weather changes (`None` draws exactly as without). About 150 ALU per shaded fragment, no
pass, draw or texture. three-lighting: `lighting.cloudShadows = { coverage, velocity }` (the
other fields default as natively) and `applyCloudShadowQuality(lighting, resolved, clouds)`.
Shadow-only: the sky stays clear.

## Irradiance volumes (#669)

Indoors, `Scene::environment` (or the sky's own environment light) lights every wall as if it stood
in the open. A baked irradiance volume takes the place of that diffuse light inside a box:

```rust
let voxels = Arc::new(IrradianceVoxels::from_ktx2(&bytes)?); // or IrradianceVoxels::from_fn
let cave = world.add_irradiance_volume(&IrradianceVolume {
    // The unit cube (±0.5) onto the cave: its size, and where its centre lies.
    world_from_volume: Mat4::from_scale_rotation_translation(size, Quat::IDENTITY, centre),
    voxels,
    intensity: 1.0,                          // scales the voxels to cd/m²
    falloff: Vec3::new(0.0, 0.0, 0.1),       // the last tenth of its length fades to the sky
});
```

- **What it holds.** Bevy's `IrradianceVolume` texture: per voxel the irradiance / π arriving from
  six directions (an ambient cube), (x, 2 y, 3 z) texels. `from_ktx2` reads it as `Rgb9e5` or half
  floats; `from_fn` packs what your own bake computes. Bake *indirect* light only: the sun and the
  lamps still light surfaces directly. The oracle's `bake_irradiance` is a small example; baking a
  consumer's world is not provided yet.
- **What it replaces.** The environment's diffuse light on lit surfaces, leaves' backs, the light
  scattered in water and lit particles. Occlusion maps and SSAO darken it. **`Scene::ambient` is
  still added inside**, as in Bevy: a game that fills its outdoors with `Ambient` should use the
  environment's light instead where it wants dark caves. Specular reflections still come from the
  environment (no reflection probes yet): rough materials keep the leak small.
- **Edges.** `falloff` is, per axis, the share of the box over which the weight rises from 0 at
  each face to 1. Below 1 the environment fills in the rest, so a cave mouth fades from sky to
  baked light. Overlapping volumes average by weight; give two rooms the same ramp over their
  doorway. (Bevy leaves the environment out of a view with any volume, even beside the box.)
- **Placing it.** Let the box reach past the walls: a surface on its very face has no weight. Fill
  voxels that lie in rock from their neighbours, or walls darken towards them.
- **Cost.** A frame reads the 8 volumes nearest the camera; each costs a fragment a box test, and
  the ones that hold it 24 buffer reads. Voxels take 24 bytes each and are uploaded once;
  `set_irradiance_volume` with the same `Arc` moves or dims a volume without uploading them.
  Without volumes the frame is unchanged.
- **Not lit by them:** grass blades, which are lit per vertex and keep the environment's light.
  WebGL 2 draws without volumes ([tier list](webgl2-fallback.md#not-drawn)); a mirrored world takes
  the same calls.

## Not covered yet

- Stars, drawn clouds and moon phases: the sky is Bevy's clear atmosphere; the moon is a full
  disc. Clouds cast shade without being drawn ([cloud shadows](#cloud-shadows-374)).

- Morph targets, and more than four joint influences per vertex (`JOINTS_1`).
- Clustered lights in the three.js port: it keeps its own per-fragment loop (WebGL 2 has no
  fragment storage buffers); assignment changes no shading term, so the ports still match.
- GPU-driven visibility and indirect mesh draws as the default: an opt-in experiment
  ([results](gpu-driven-experiment.md), #71) reproduces the reference path but is not adopted (D10).
  Multi-draw batching is not implemented.
- glTF, skinned and particle content, the blocking diagnostics and the opt-in GPU paths in the
  browser build ([#129](https://github.com/moritzbrantner/render-engine/issues/129); see
  [Browser (WebGPU)](#browser-webgpu)).
- glTF features outside the core metallic-roughness model: texture transforms, clearcoat,
  transmission.
- Water: planar or screen-space reflections of nearby objects, caustics, foam, waves and
  underwater views ([water](water.md#gaps)).


### Translucent water shadows

Water surfaces have their own material ([Water surfaces](#water-surfaces)), which casts no
shadow. For another blended material, such as foam, set `StandardMaterial::blend_shadow_alpha_cutoff`
to `1.0` to suppress its opaque shadow silhouette while retaining main-pass alpha
blending and received shadows. The default remains `0.05`; opaque and masked
materials keep their existing shadow rules. This uses the existing material uniform
and shader paths, with no extra render pass. The browser's equivalent is the
blended `LitMaterial` shadow variant's `alphaCutoff` uniform.
