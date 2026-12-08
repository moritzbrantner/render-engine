# Vegetation (#298, epic #300)

Procedural grass and the vegetation benchmark. Visual references, analysed frame by frame with
their narration:

- kodiakwhale, *How I made better foliage than 99% of games* (youtube GOfttJQ-FGw): grass
  normals turned up so a sward shades like the ground, a palette over low-frequency noise for
  colour, a scrolling smooth noise that both bends the grass and brightens it, chunked batches
  with lower detail far away; leaf-clump cards with normals out of each clump, separate shadow
  casters, edge-on card fade, darker clump interiors.
- *How grass works in Ghost of Tsushima* (Stylized Station, youtube G8HH_pMKOhk, after
  Wohllaib's GDC talk): blades generated on the GPU per tile as Bezier curves (compute
  placement with frustum and distance culling), clumps that share height, colour and facing,
  15- and 7-vertex LODs morphed into each other, 2-D noise wind scrolled downwind plus a
  per-blade bob, rounded normals, edge-on blades turned to the camera, and the terrain's own
  texture at far distance.

## Who does what (D7)

| Repository | Part |
| --- | --- |
| worldgen (`ScatterWorkbench`, worldgen#137) | Terrain and ecology: slope, moisture, water distance, **sun** exposure and **soil** fields; trees, shrubs and rocks with spacing competition; grass coverage thinned under tree crowns (**canopy competition**) and split between grass species by their responses (`grass_species`). Deterministic, tile-invariant. |
| asset-tooling | Trees, pines, bushes and rocks (Greyhaven kits). Individual variants and a wind-hierarchy attribute: asset-tooling#987. |
| render-engine | The grass blades (generated every frame), foliage shading, wind, LOD, culling and drawing; this benchmark. |

## Grass field

`World::set_grass_species` (up to four `GrassSpecies`) and `World::add_grass_tile` (heights and a
coverage per species on a square lattice); `Viewport::set_grass(Some(GrassView))` sets how far
and how dense. How to drive it: [consumer integration](consumer-integration.md#procedural-grass-298).

- **Placement** (`grass_place.wgsl`, CPU reference `grass::place`). Each species has a global
  lattice of cells `1/√density` on a side; cells are nested in five levels, each level's
  candidate jittered over its whole block so every level is a stratified sample, and each
  candidate has a rank. A candidate grows where its rank is under the coverage times the
  view's distance density: everything within `near`, then the density falls with the distance
  squared (about constant blades per pixel), faded out over the last quarter of `distance`.
  The kept share is exactly the threshold, coarser thresholds keep subsets, and a square of
  ground only evaluates the levels its nearest point can keep. Nothing depends on tiles: no
  seams, any tiling, any order. Blades grow in as their rank nears the threshold and widen as
  their neighbours thin out (the same coverage on screen), so the distance thinning has no band
  and no pop.
- **Variation.** Voronoi clumps per species (`clump_size`, `clumping`) share height, tone and an
  outward lean and are taller and denser at their centre (tufts); patches of taller and shorter
  grass (5.5 m) and a tone from the clump, the patch and the field (23 m) set brightness and hue
  between yellow-green and deep green; dry patches (9 m); coverage edges broken by noise
  (`edge_noise`), so clearings and soil have irregular borders.
- **Blades** (`grass.wgsl`). A quadratic Bezier from the root, rising at the base lean and
  arching to the tip's (`curvature`), length-preserving (Jahrmann and Wimmer's estimate);
  tapered; 7 segments (15 vertices) within `lod_distance` and 3 (7) beyond, the near blade
  folding onto the far one over the last quarter so the switch does not show; blades seen
  edge-on turn their plane up to 30° towards the camera; normals rounded across the blade.
- **Shading.** Each blade vertex runs the lit pass's own `lit_radiance` (sun and moon with the
  sky's transmittance, local lights, environment or the sky's light, ambient) with Bevy's
  diffuse transmission and a forward scatter towards the sun (#274), the sun shadow sampled
  once per vertex and shared by the transmitted lobe, then the distance and height fog; the
  fragments interpolate. Blades are thin and dense: per fragment, most of a blade's shading
  would run in its edge quads' helper lanes. The shading normal keeps a third of the ground's
  up close (kodiakwhale's upward normals) and all of it towards `distance`, so far grass shades
  as the terrain beyond it does; roots darken (`root_occlusion`), standing in for the
  self-shadowing shadow maps cannot resolve.
- **Hand-off.** Terrain under dense grass coloured with `GrassSpecies::ground_color()` (the
  blades' mean seen from above) takes over beyond `distance` without a line.
- **Wind** (#273, shared with `FoliageWind` materials). The gusts are a 2-D field: two octaves of
  value noise drifting downwind at `gust_speed`, the finer one faster and across the wind, so
  gusts are local patches that travel and change shape (`wind::gust`, three-lighting's
  `windGust`). Each blade bends with the gust at its root, sways and flicks at its own phase,
  divided by its species' `stiffness`; a gust brightens the blades it bends a little
  (kodiakwhale's wind colour).
- **Draws.** `prepare` culls each tile's 8 m squares against the frustum and the view's distance
  and lists one job per square, species and lattice level, nearest square first; a compute
  pass places, culls and shapes the candidates into a near and a far list; the main pass's
  opaque part draws both with two indexed indirect draws, a batch of 4096 or 8192 blades per
  instance through a static 16-bit index buffer. The counters reset in `encode`, so a prepared
  frame may be encoded more than once.

Presets: `GrassSpecies::{MEADOW, SHORT, TALL_DRY}`; `GrassView::{HIGH, MEDIUM, LOW}` (120, 90 and
60 m; full density within 12, 9 and 6 m; 100, 70 and 45 % of the blades). Like other vegetation
density, the view is the game's choice; the quality profiles leave it alone.

## Checks

- `tests/grass.rs`: the GPU placement keeps the CPU reference's blades at their roots and drawn
  heights (full density and the default thinning; within 3 per mille); grass draws and moves
  with the wind under both light assignments and stands still in still air; a world without
  grass tiles renders byte-identically and lists no grass pass.
- `grass::tests`: ranks keep exactly the threshold share; skipped levels keep nothing; one 32 m
  tile and four 16 m tiles give the same blades; farther ground keeps a subset; clearings stay
  clear; roots lie on the triangulated ground.
- `wind::tests` and the shared vectors in `tests/wind.rs` and `wind.test.js`: the gust field is
  local and travels downwind; `windGust` and `windDisplace` match the Rust reference.
- worldgen: tile invariance, defaults byte-identical, analytic sun, soil and canopy checks
  (worldgen#139, #140).

## Benchmark

`examples/vegetation.rs` runs worldgen's synthetic valley through worldgen's own chain (amplify,
erode, scatter with the settings in `examples/vegetation/valley.rs`: a denser forest,
broadleaves on deeper soil and conifers on thinner, shrubs in the sun, crowns taking 70 % of the
grass's light, and the grass split into a sun-loving meadow, a shade-tolerant woodland floor and
tall dry grass on sunny thin-soiled slopes) and dresses it with asset-tooling's Greyhaven tree,
pine and nature kits (`scripts/fetch-kits.sh`; tint, yaw and scale per individual from the
placement). Ground: worldgen's eroded heights, coloured by soil, litter under crowns and each
grass species' `ground_color`, broken up by a procedural grey detail texture (world-mapped hex
tiling with macro variation). Seven poses, under Bevy's atmosphere at 1920×1080:

| Pose | Shows |
| --- | --- |
| meadow | ground level across the valley meadow towards the forest edge |
| close | close to the grass at knee height |
| forest_edge | the meadow meeting the woodland on the western slope |
| woodland | inside the dense woodland, its floor grass under the crowns |
| slope | up the sunny eastern hillside and its dry grass |
| elevated | from 25 m over the valley: patches, clearings and edges |
| far | the whole valley from the eastern ridge: distant grass into terrain |

Two modes: **before** is what consumers draw today: asset-tooling's meadow-kit card patches
(2 × 1 m, on a jittered 1.6 m lattice kept by the same coverage, kit LOD at 40 m, cut off at
60 m) and the kit trees with their kit materials (masked, still, hard LOD switches). **After** is
the grass field on worldgen's per-species coverage and the same trees with alpha-to-coverage,
translucency (#274), wind (#273, height weights: the kits' `COLOR_0` is a tint), back-face
normals kept (#278), a tint per individual and dithered LOD cross-fades (#277).

```sh
bash scripts/fetch-kits.sh greyhaven-trees greyhaven-pines greyhaven-nature greyhaven-meadow
cargo run --release --example vegetation -- [--time] [--stability] [--quality medium|low] [--pose meadow] [--mode after]
cargo run --release --example vegetation -- --record meadow   # 4 s of wind at 30 fps
cargo run --release --example vegetation -- --maps            # worldgen's coverage, soil and canopy
```

### Before and after

| Pose | Before | After |
| --- | --- | --- |
| meadow | ![meadow before](vegetation/meadow.before.jpg) | ![meadow after](vegetation/meadow.after.jpg) |
| close | ![close before](vegetation/close.before.jpg) | ![close after](vegetation/close.after.jpg) |
| forest_edge | ![forest edge before](vegetation/forest_edge.before.jpg) | ![forest edge after](vegetation/forest_edge.after.jpg) |
| woodland | ![woodland before](vegetation/woodland.before.jpg) | ![woodland after](vegetation/woodland.after.jpg) |
| slope | ![slope before](vegetation/slope.before.jpg) | ![slope after](vegetation/slope.after.jpg) |
| elevated | ![elevated before](vegetation/elevated.before.jpg) | ![elevated after](vegetation/elevated.after.jpg) |
| far | ![far before](vegetation/far.before.jpg) | ![far after](vegetation/far.after.jpg) |

Wind over the meadow (after; 4 s, a crop at 640 px): ![wind](vegetation/wind-meadow.webp)

### Cost

RTX 3060 Ti, Vulkan, 1920×1080, `GrassView::HIGH`, 2026-12-08 (`--time --stability`). GPU: median
of 200 frames, every pass; grass: the same after frame with the grass view off, subtracted
(the blades draw inside the opaque part), of which placement is the compute pass. CPU:
`prepare` + `encode` + submit, median of 100 frames (other sessions were building on the machine:
indicative). Fragments: fragment-shader invocations of the main pass per pixel (helper lanes not
counted). Shimmer: mean 8-bit difference between the frame and the same frame with the camera
turned by a quarter pixel, wind off.

| Pose | GPU ms before → after | grass (placement) | CPU ms before → after | fragments/px | shimmer | blades near / far | triangles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| meadow | 4.75 → 6.21 | 1.54 (0.31) | 2.11 → 1.32 | 6.43 → 5.61 | 1.21 → 2.27 | 40 818 / 131 046 | 1.19 M |
| close | 5.45 → 6.07 | 1.47 (0.35) | 2.14 → 1.68 | 8.93 → 6.26 | 2.00 → 2.46 | 129 386 / 133 728 | 2.35 M |
| forest_edge | 7.41 → 9.42 | 1.85 (0.39) | 2.26 → 1.48 | 13.19 → 11.68 | 1.49 → 4.38 | 158 922 / 80 619 | 2.47 M |
| woodland | 6.29 → 7.87 | 0.29 (0.24) | 1.71 → 1.41 | 8.98 → 8.69 | 0.84 → 1.48 | 3 761 / 11 815 | 0.11 M |
| slope | 3.01 → 3.29 | 0.43 (0.25) | 2.03 → 1.34 | 3.64 → 3.03 | 0.82 → 2.02 | 3 255 / 40 710 | 0.25 M |
| elevated | 4.09 → 5.13 | 0.32 (0.14) | 1.76 → 1.50 | 5.43 → 5.51 | 1.11 → 2.04 | 0 / 68 825 | 0.34 M |
| far | 3.05 → 3.62 | 0.09 (0.05) | 1.22 → 1.19 | 3.32 → 3.38 | 0.98 → 1.46 | 0 / 7 660 | 0.04 M |

The rest of each after frame's growth is the trees' new materials: the after frame without its
grass costs 4.67, 4.60, 7.57, 7.58, 2.86, 4.82 and 3.53 ms (translucency's back lobe and
alpha-to-coverage on every leaf card). The edge-on card fade (#299), measured after this table,
adds 0.04–0.05 ms on the woodland and forest-edge poses.

Per view, grass GPU ms / whole frame: medium 0.44 / 5.13 (meadow), 0.77 / 5.37 (close),
1.06 / 8.64 (forest edge), 0.17 / 7.76, 0.19 / 3.06, 0.11 / 4.93, 0.03 / 3.57; low 0.21 / 4.90,
0.35 / 4.95, 0.59 / 8.18, 0.07 / 7.67, 0.09 / 2.96, 0.01 / 4.85, 0.00 / 3.55.

Memory: the world's grass is 1.05 MB (63 tiles of 33 × 33 samples, 8 bytes each, headers and
species); a viewport's 25.7 MB (`GrassView::HIGH`'s 400 000 near and far blades at 32 bytes,
jobs and arguments; 16 MB on medium, 7.7 MB on low). The before mode drew 2 000–3 400 instances
a frame (patches and trees), the after mode 560–800 (trees and ground): CPU time falls.

Worldgen's chain for the valley takes 0.9 s once (amplify, erode, scatter with sun, soil and
canopy); grass tiles are uploaded once and generate no per-frame CPU work beyond culling 8 m
squares (0.05–0.4 ms of GPU placement).

## Against the references

| | kodiakwhale | Ghost of Tsushima | Here |
| --- | --- | --- | --- |
| Blades | modelled tufts | GPU Bezier blades | GPU Bezier blades, tapered and arched |
| Density and LOD | chunks, low-detail swap | 15/7-vertex morph, distance thinning | 15/7-vertex morph, continuous thinning with width compensation, no band |
| Clumping | — | noise clumps (height, colour, facing) | Voronoi clumps (height, tone, outward lean, tufts) |
| Colour | palette over noise | per-type parameters, clump colour | root-to-tip, tone at three scales, dry patches |
| Normals | turned up | rounded | rounded, turned towards the ground's with distance |
| Edge-on blades | — | turned to the camera | turned up to 30° to the camera |
| Wind | scrolling noise bends and tints | scrolled 2-D Perlin + sine bob | advected 2-D gusts + per-blade sway and flick, gust brightening |
| Far distance | lower-detail models | terrain texture | terrain coloured by `ground_color` |
| Trees | clump normals, shadow proxies, edge-on fade, interior shade | — | kit card crowns; translucency, alpha-to-coverage, edge-on fade, wind, cross-fades |

Remaining deficiencies, with their follow-ups:

- **Trees are where the gap is largest.** Kit crowns are card clusters of one mesh per species;
  individuals differ only by tint, scale and yaw, and the wind bends whole plants (the kits'
  `COLOR_0` is a tint, so no branch hierarchy): asset-tooling#987. Edge-on cards fade out
  (#299, `CardFade::FOLIAGE`, [foliage](foliage.md#edge-on-card-fade-299)), but the pine kit's
  crowns keep their dark inner shells, which read as blobs at mid distance.
- **Shimmer is higher** than the card grass's at every pose (table): far more blade detail is on
  screen than the cards' sparse tufts, and the after trees' alpha-to-coverage and dither
  cross-fades move under sub-pixel motion too. A blade is never narrower than 1.2 px, so
  distant blades do not alias below a pixel; temporal anti-aliasing (Ghost of Tsushima has it)
  is the usual cure and the engine has none.
- **Grass casts no shadows** (root darkening stands in), is not in the SSAO prepass or the water
  reflections, and grows no flowers (kodiakwhale's and Ghost of Tsushima's meadows do).
  three-lighting (WebGL 2) does not draw it: the browser gets it through WebGPU only.
- **Measured on one GPU** (RTX 3060 Ti). The low and medium views keep the grass at
  0.01–1.06 ms there; the GTX 1660 and 680M targets of the quality profiles are unmeasured.
- The synthetic valley's terrain keeps its fixture's periodic relief (terraces in the far
  views), and the ground is vertex colours with a procedural detail texture, not the game's
  layered ground.

