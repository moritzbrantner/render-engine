# Quality budgets for weaker GPUs (#204)

The quality profiles of #202 ([Quality profiles](consumer-integration.md#quality-profiles-202))
also set explicit budgets: how many point and spot lights keep their shadows, and what share of
their spawns the particle emitters a game marks cosmetic keep. They reuse the existing shadow
maps, forward (clustered or per-fragment) light assignment and particle simulation. There is no
second renderer. `high` stays the default and keeps every frame the oracle gates.

## Budgets

| Budget | Low | Medium | High |
| --- | --- | --- | --- |
| Shadowed point lights (`max_shadowed_point_lights`) | 1 | 2 | no limit |
| Shadowed spot lights (`max_shadowed_spot_lights`) | 2 | 4 | no limit |
| Share of cosmetic particle spawns kept (`cosmetic_particles`) | 0.25 | 0.5 | 1 |
| Texture anisotropy (`texture_anisotropy`, #262) | 4 | 8 | 16 |
| Light shafts (`light_shafts`, #279; `ResolvedQuality::apply_light_shafts`; WebGL 2 draws none) | off | half resolution | full resolution |
| Cloud shadows (`cloud_shadows`, #374; `ResolvedQuality::apply_cloud_shadows`) | off | on | on |

- **Shadowed lights.** Each frame, `ResolvedQuality::apply` (three-lighting: `Lighting`, with the
  budgets `applyQuality` sets) keeps the shadows of the shadowed lights nearest to the camera.
  Equally near lights keep the scene's order. The other lights still light the scene, without
  shadows. Whatever the profile, the device's own limit also applies:
  - natively and on WebGPU, `max_texture_array_layers / 6` point lights (a cube array) and
    `max_texture_array_layers − 4` spot lights (after the sun cascades);
  - on WebGL 2, 4 of each (`WEBGL2_SHADOWED_LIGHTS`, the maps the port's shader samples).

  A budget above the device's limit resolves to the limit and is listed as a `ShadowedLights`
  degradation. `high` asks for no limit, so the device's limit applies without a degradation.
- **Cosmetic particles.** `Emitter::cosmetic` (three-lighting: `cosmetic` in the description) is
  the game's mark for effects it does not depend on, such as ambient dust, embers and mist.
  `ResolvedQuality::apply_particles` sets `World::set_cosmetic_particle_scale` (three-lighting:
  `applyParticleQuality` sets each `ParticleEmitter`'s `cosmeticScale`). A cosmetic emitter then
  spawns that share of each burst, then of its spawner's count, carrying the fraction from step
  to step. At 0.25, one spawn a step becomes one every fourth step. Emitters not marked cosmetic,
  the seed chain and consumer-fed particles (`set_particles`) are untouched.
- **Texture anisotropy** (#262). `ResolvedQuality::apply_textures` sets
  `World::set_texture_anisotropy` (three-lighting: `applyTextureQuality` on the page's
  `textureFromData` textures, and `textureFromData`'s `anisotropy` for later ones). Every texture
  whose `Sampler::anisotropy_clamp` is `None` (three-lighting: `anisotropyClamp` unset) and that
  filters linearly takes the level; a texture with its own clamp keeps it, so a consumer can sharpen
  its ground and leave the rest at 1. Unlike the other settings it changes nothing until the
  consumer applies it: until then every texture samples at 1, as before. WebGPU and wgpu take up
  to 16 and clamp it to the hardware (`Capabilities::max_anisotropy` is 16); WebGL 2 reports
  `EXT_texture_filter_anisotropic`'s limit, 1 without it, and a lower limit is an `Anisotropy`
  degradation. Its cost on the material benchmark's field is in
  [material-bench.md](material-bench.md#anisotropic-filtering-262).

## Visual differences

On top of the shadow settings of #202 (smaller maps, fewer cascades, the hardware 2×2 filter on
`low`, staggered far cascades, small casters dropped):

- **Lights beyond the budget cast no shadows.** Their light passes through walls and props: a
  room lit by a far torch is no longer dark behind a pillar, and characters cast no shadow from
  it. The nearest lights keep theirs, so the difference grows with distance.
- **Cosmetic effects are thinner.** At `medium` they have half the particles alive, at `low` a
  quarter. Each particle looks the same: its size, colour, lifetime and motion do not change.
  Sparse effects such as a few embers can go missing for several frames, because the spawns are
  thinned evenly over time, not per burst.

In the bench scene below, `low` keeps the nearest point light's and the two nearest spot lights'
shadows and draws 2 000 of 8 000 motes. Each profile's frame is written to
`target/budget_frame/<profile>.{native,webgl2}.png`.

## Measurements

`bash scripts/budget-bench.sh` times `examples/budget_scene/scene.rs` at 1280×720 per profile:

- natively (`examples/budget_frame.rs`);
- on WebGPU through render-engine-web (`web/examples/budget_bench`, `web/budget/index.html`);
- on WebGL 2 through three-lighting (`web/budget/webgl2.js`), which builds the same scene.

The scene has a 60 m ground, 81 boxes, a sun with four cascades over 60 m, four shadowed point
lights, four shadowed spot lights and eight unshadowed point lights. Eight cosmetic emitters
spawn 500 particles a second each, living 2 s: 8 000 particles are alive at full budget. It is a
stress case for these budgets, not a game view. The particles step at 60 Hz in every timed frame.
The numbers are medians over 300 frames, evidence and not a gate.

Measured on 2026-12-03 on an RTX 3060 Ti (driver 595.99.02, Vulkan; Ryzen 7 5700X) with
Chromium 159 and Firefox 159 (headless, under `xvfb-run`). Load average 2.5, with other agents
on the machine.

GPU ms per frame (all passes; the particle simulation and the shadow passes are part of it):

| Backend | Low | Medium | High | Low / high |
| --- | ---: | ---: | ---: | ---: |
| Native (Vulkan) | 0.41 | 0.61 | 0.76 | 0.53 |
| — shadow passes | 0.03 | 0.14 | 0.21 | |
| — particle simulation | 0.019 | 0.020 | 0.024 | |
| WebGPU, Chromium | 0.44 | 0.70 | 0.89 | 0.49 |
| WebGPU, Firefox | 0.44 | 0.61 | 0.76 | 0.58 |
| WebGL 2, Chromium (ANGLE on Vulkan) | 0.56 | 1.18 | 1.50 | 0.37 |

CPU ms per frame:

| Backend | What | Low | Medium | High |
| --- | --- | ---: | ---: | ---: |
| Native | particle step + `prepare` + `encode` | 0.38 | 0.46 | 0.61 |
| WebGPU, Chromium | `prepare` + `encode` (step included) | 0.54 | 0.50 | 0.57 |
| WebGL 2, Chromium | particle step (CPU simulation) | 0.10 | 0.19 | 0.36 |
| WebGL 2, Chromium | `Lighting.render` | 0.66 | 0.99 | 1.44 |
| WebGL 2, Chromium | whole frame, read back | 1.80 | 2.82 | 3.85 |
| WebGL 2, Firefox | particle step | 0.14 | 0.24 | 0.44 |
| WebGL 2, Firefox | `Lighting.render` | 1.08 | 1.70 | 2.46 |
| WebGL 2, Firefox | whole frame, read back | 2.12 | 3.14 | 4.20 |

Firefox does not offer `EXT_disjoint_timer_query_webgl2`, so it has no WebGL 2 GPU time. Natively,
`Headless::gpu_frame_times` prepares once and times that frame, which redraws every cascade. The
browsers prepare every frame, so their medians include the frames where staggered cascades are
skipped. `render_engine_web::timing::frame_times` counts each frame's own passes (since #204;
before, a frame with fewer shadow passes than the first one read stale timestamps).

**What each budget buys:**

- **Shadowed lights.** The shadow passes go from 32 (4 cascades, 4 spot maps, 24 cube faces) to
  10 at `low` (2 cascades, 2 spot maps, 6 faces). That is most of the GPU difference between the
  profiles. It also saves CPU on WebGL 2, where each pass is a three.js render call (`Lighting.render`
  0.66 against 1.44 ms in Chromium).
- **Cosmetic particles.** On WebGL 2 the CPU simulation costs about 45 µs per 1 000 particles in
  Chromium and 55 µs in Firefox, linear in the alive count: 0.36 → 0.10 ms from `high` to `low`.
  On the GPU (native and WebGPU) the simulation is 0.02 ms for 8 000 particles. There, the budget
  mostly saves fill in the main pass, which is part of its 0.50 → 0.33 ms.

**Not the bottleneck.** In Greyhaven, lighting and particles are not where the frame goes.
mmorpg's hardware-tier benchmark (moenarch-games/mmorpg#1381, report
`docs/reviews/hardware-tiers/README.md` from mmorpg#1416) measured:

- the browser bound by its main thread (CPU frame p50 9–19 ms at 1080p);
- the browser's GPU by geometry and draw issue, not fill;
- native crowds bound by unit presentation.

Native shadows there are 0.75–2.2 ms of a 3.5–8 ms GPU frame, and the lake's particles 0.5–1.0
ms. Those are the follow-ups mmorpg#1420, render-engine#221 and mmorpg#1421, not this issue. This
stress scene costs at most 1.5 ms of GPU and 4.2 ms of whole frame at `high` on this card. Even
the spec-ratio extrapolation of that report for a Radeon 680M (3.0–4.8× slower) puts it at
4.5–7.2 ms of GPU, well inside a 33 ms frame. The budgets therefore stay explicit limits that
lower profiles apply, with the savings measured above. No further reduction was adopted: none was
demonstrated to be needed. That includes a cheaper per-fragment light loop on WebGL 2, because the
port's main pass with 12 point and 4 spot lights is part of the 0.56 ms `low` frame. The GTX 1660
and 680M tiers are not measured (no such hardware); the ratios above are estimates.

## Reproduce

```sh
bun install --frozen-lockfile
xvfb-run -a bash scripts/budget-bench.sh             # native, then Chromium and Firefox: WebGPU and WebGL 2
cargo run --release --example budget_frame -- --quality low   # one profile natively
node web/budget/run.mjs chromium webgl2               # one browser and backend, every profile
```
