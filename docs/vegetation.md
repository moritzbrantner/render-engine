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
| asset-tooling | Trees, pines, bushes and rocks (Greyhaven kits): three seeded individuals of each tree and pine (`<key>`, `<key>-2`, `<key>-3`) and per-vertex wind weights (`_WIND`: branch, leaf flutter, phase), asset-tooling#987; broadleaf trees grown by space colonization with twig-cluster crowns (asset-tooling#1015, #1020) and conifers in whorled branches carrying sprig sprays (asset-tooling#1016), no opaque crown cores or shells. |
| render-engine | The grass blades (generated every frame), foliage shading, wind, LOD, culling and drawing; this benchmark. |

## Grass field

`World::set_grass_species` (up to eight `GrassSpecies`, #591) and `World::add_grass_tile` (heights
and a coverage per species on a square lattice: species 0 to 3 in `coverage`, 4 to 7 in
`coverage_1` where they grow, [below](#a-mown-lawn-and-more-than-four-species-591));
`Viewport::set_grass(Some(GrassView))` sets how far
and how dense. How to drive it: [consumer integration](consumer-integration.md#procedural-grass-298).
On WebGL 2, three-lighting's `GrassField` draws the same blades ([below](#webgl-2-three-lighting-304)).

- **Placement** (`grass_place.wgsl`, CPU reference `grass::place`). Each species has a global
  lattice of cells `1/√density` on a side; cells are nested in five levels, each level's
  candidate jittered over its whole block so every level is a stratified sample, and each
  candidate has a rank. A candidate grows where its rank is under the share its coverage keeps
  there (clumps, below) times the view's distance density: everything within `near`, then the
  density falls with the distance squared (about constant blades per pixel), faded out over the
  last quarter of `distance`.
  The kept share is exactly the threshold, coarser thresholds keep subsets, and a square of
  ground only evaluates the levels its nearest point can keep. Nothing depends on tiles: no
  seams, any tiling, any order. Blades grow in as their rank nears the threshold and widen as
  their neighbours thin out (the same coverage on screen), so the distance thinning has no band
  and no pop.
- **Clumps at low coverage** (#340). Coverage picks clumps, not blades: each Voronoi clump has
  its own rank, and where the coverage is low only the clumps of lowest rank grow, from their
  centres out, at the species' full density with bare ground between; higher coverage grows more
  and larger clumps until they close up. A point is kept where its clump's rank mixed with how far
  out in the clump it stands (55 : 45) is under the coverage's level, the inverse of that mix's
  distribution, with a soft edge (`grass::clump_cover`); so the kept share of the ground is the
  coverage still (within 1 %), and the blade counts and cost hold. `cover_clumping` sets how
  much of the coverage goes by clumps: 1 whole clumps, 0 single blades thinned evenly everywhere
  (a thinner sward, as before #340), values between keep some single blades between the clumps.
  It is separate from `clumping` (the blades' shared looks, below): a sward can keep clumped
  blades and still thin evenly. The presets keep #340's look (`MEADOW` and `TALL_DRY` 1, `SHORT`
  0.8). The share depends only on the ground, so the distance's thinning keeps its prefix rule
  and stays continuous.
- **Variation.** Voronoi clumps per species (`clump_size`, `clumping`) share height, tone and an
  outward lean and are taller and denser at their centre (tufts); a clump is taller or shorter as
  a whole (up to ±40 % of the height range for a fully clumping species, #341); patches of
  taller and shorter grass (5.5 m) and a tone from the clump, the patch and the field (23 m) set
  brightness and hue between yellow-green and deep green; dry patches (9 m) and a few dry blades
  among the green (15 % of `dryness`); a few broad blades per clump (`broad_blades`, twice as
  wide, a little shorter and darker); coverage edges broken by noise (`edge_noise`), so clearings
  and soil have irregular borders.
- **Blades** (`grass.wgsl`). A quadratic Bezier from the root, rising at the base lean and
  arching to the tip's (`curvature`), length-preserving (Jahrmann and Wimmer's estimate);
  tapered; 7 segments (15 vertices) within `lod_distance` and 3 (7) beyond, the near blade
  folding onto the far one over the last quarter so the switch does not show; blades seen
  edge-on turn their plane up to 30° towards the camera; normals rounded across the blade; a
  quarter wider within `near / 4` of the camera, back to their width at `near` (#341).
- **Shading.** Each blade vertex runs the lit pass's own `lit_radiance` (sun and moon with the
  sky's transmittance, local lights, environment or the sky's light, ambient) with Bevy's
  diffuse transmission and a forward scatter towards the sun (#274), the sun shadow sampled
  once per vertex and shared by the transmitted lobe, then the distance and height fog; the
  fragments interpolate. Blades are thin and dense: per fragment, most of a blade's shading
  would run in its edge quads' helper lanes. The shading normal keeps a third of the canopy's
  up close (kodiakwhale's upward normals) and all of it towards `distance`, so far grass shades
  as the terrain beyond it does.
- **Volume** (#341, Ghost of Tsushima's and kodiakwhale's tricks). The placement stores each
  blade's canopy: the share of blades the ground keeps there (the clumps' share of the coverage
  times the tuft), the height of its clump's top (its centre's blades) and how far out in the
  clump it stands. Per vertex, its depth below that top times the share and `root_occlusion`
  darkens the ambient light (`exp(−2.4 · …)`) and the sun's light through the sward above
  (`exp(−1.3 · … / sin elevation)`): the tops of clumps catch the light, their depths, the
  shorter blades at their edges and the gaps between them fall into shade, and sparse grass
  stays lit, so the field reads as a volume from the ground and from above; this replaces the
  fixed root darkening. Near the camera the canopy's normal is each clump's dome, turning
  outwards towards its edge, so a clump shades as one soft mound (faded into the ground's normal
  from `near / 2` to `2.5 · near`). Tips standing at the canopy's top turn yellow-green; a
  Kajiya–Kay sheen on the blade's tangent (exponent 10; from `near / 4` to `1.5 · near` it turns
  to an upright blade's with exponent 4, so far grass neither sparkles nor shows the ground's
  lattice cells) gives a sunlit field its silky top, and a gust bending the blades sweeps it
  and brightens them (35 % at full gust); Bevy's diffuse transmission and the forward scatter
  keep the backlit glow, through the same canopy shade. Far off (from `near` to `3 · near`) a
  blade takes its mean depth and single dry and broad blades their neighbours' colour, so the
  field does not shimmer. The trees' shadows fall on the blades per vertex. The palettes are
  brighter than before (tips about 1.4× and fresher). The canopy's sun shade rides on the sun
  shadow the blade samples, so a viewport without sun shadows keeps only the ambient part.
- **Hand-off.** Terrain under dense grass coloured with `GrassSpecies::ground_color()` (the
  blades' mean seen from above) takes over beyond `distance` without a line.
- **Wind** (#273, shared with `FoliageWind` materials). The gusts are a 2-D field: two octaves of
  value noise drifting downwind at `gust_speed`, the finer one faster and across the wind, so
  gusts are local patches that travel and change shape (`wind::gust`, three-lighting's
  `windGust`). Each blade bends with the gust at its root, sways and flicks at its own phase,
  divided by its species' `stiffness`; a gust brightens the blades it bends
  (kodiakwhale's wind colour).
- **Draws.** `prepare` culls each tile's 8 m squares against the frustum and the view's distance
  and lists one job per square, species and lattice level, nearest square first; a compute
  pass places, culls and shapes the candidates into a near and a far list; the main pass's
  opaque part draws both with two indexed indirect draws, a batch of 4096 or 8192 blades per
  instance through a static 16-bit index buffer. The counters reset in `encode`, so a prepared
  frame may be encoded more than once.
- **Over the blade cap** (#365, [below](#over-the-blade-cap-365)). A list that would hold more
  than `GrassView::max_blades` thins evenly, as a lower `density` would: the same share of its
  blades everywhere, chosen by their ranks, the kept ones widened by the share's inverse square
  root. The placement counts each list's blades by the share that would still keep them, a
  one-workgroup pass picks the share that fits, and the next frame places at it; a list that
  still runs out of room is placed again at once. WebGL 2 thins its lists the same way
  (`GrassWork.thin`).
- **Scatter** (#368, [below](#scatter-through-the-grass-368)). Small kit meshes (flowers, ferns,
  pebbles, mushrooms, litter) placed by the same compute pass on the same kind of nested lattice,
  per `ScatterSpecies` by the tiles' scatter channels, and drawn as instances of their kit meshes
  through their own materials. On WebGL 2 three-lighting places the same plants in its workers
  ([#369](#scatter-on-webgl-2-369)).
- **Grass that reacts to objects** (#590, [below](#grass-that-reacts-to-objects-590)). Spheres
  and capsules the consumer sets every frame (`World::set_grass_interactors`) push blades away,
  lay them flat behind them and let them stand up again over each species' `recovery`, tinted by
  its `trail_tint`, through a trample map around the eye; on both ports, and free while nothing
  tramples.

Presets: `GrassSpecies::{MEADOW, SHORT, TALL_DRY, LAWN}` (`LAWN`, a mown lawn, #591,
[below](#a-mown-lawn-and-more-than-four-species-591)); `GrassView::{HIGH, MEDIUM, LOW}` (120, 90 and
60 m; full density within 12, 9 and 6 m; 100, 70 and 45 % of the blades). Like other vegetation
density, the view is the game's choice; the quality profiles leave it alone.

## Checks

- `tests/grass.rs`: the GPU placement keeps the CPU reference's blades at their roots and drawn
  heights (full density and the default thinning; within 3 per mille); grass draws and moves
  with the wind under both light assignments and stands still in still air; a world without
  grass tiles renders byte-identically and lists no grass pass. Over the cap (#365): with
  `max_blades` a quarter of the larger list, from above (all far; near and far each over at
  their own share) and from beside at the default thinning, every quadrant of the tile keeps
  its list's share within 5 %, the frame's grass covers its quadrants alike (within 0.1), three
  consecutive frames keep the same blades in the same order (#413) and are byte-identical (the
  first one placed again at once), four more under temporal anti-aliasing's jittered frustum keep
  the same blades in the same order, and the
  blades are the reference's at `density` × each list's share (within 3 per mille); a view
  exactly within its cap renders as with no cap, and a view back within it renders, a frame
  later, as if it had never been over.
- `tests/grass_trample.rs` (#590): over 19 frames of a ball rolling up a twisted slope while
  a body stands in the grass, something hovers above it and the window follows the eye, the GPU's
  trample map is the CPU reference's (`grass::TrampleField`) texel for texel (half-float
  rounding, at most 4 edge texels a frame); a ball leaves a trail that is half up after 2 s and,
  past every species' recovery, the frame is byte-identical to the untouched one and the map is
  gone; with a slower species keeping the map alive, recovered blades still draw byte-identically;
  something above the grass allocates nothing and changes nothing; trampled blades draw under
  temporal anti-aliasing. The reference's frames are `tests/fixtures/grass/trample.json`
  (`GRASS_FIXTURE=write`), which three-lighting's `grass-trample.test.js` stamps on WebGL 2.
  `grass::trample::tests`: crush and push of spheres and capsules on slopes, the toroidal window,
  a pass keeping its deepest crush, the bend's lean and rise, the clock's whole steps.
- `grass::tests`: ranks keep exactly the threshold share; skipped levels keep nothing; one 32 m
  tile and four 16 m tiles give the same blades; farther ground keeps a subset; clearings stay
  clear; roots lie on the triangulated ground.
- `tests/grass_scatter.rs` (#368): the GPU writes the instances the CPU reference
  (`grass::scatter`) keeps, list by list, each at the reference's model matrix (within 2·10⁻⁴)
  and fade (within 2·10⁻³), from above and from beside at `MEDIUM` (the distance's thinning, the
  dither fades and the levels' cross-fades; every list drawing), within 3 per mille; the plants
  draw, a still view renders byte-identically, the wind moves them, and under temporal
  anti-aliasing's jittered frustum six frames keep the same plants (but those at the frame's
  edges); over a cap of a third of the instances the plants are the reference's at that share,
  each quadrant keeping its share within 12 %, three frames byte-identical; grass whose tiles have
  no scatter coverage renders byte-identically and lists the same passes.
  `grass::scatter::tests`: one 32 m tile and four 16 m tiles give the same plants; a farther eye
  keeps a subset, whole up close and dithering far off; a coverage of a third keeps a third of the
  plants (within 6 %); two levels' fades cover a plant's share of pixels once; placements stand
  on the ground, upright within their lean, sunk as declared.
- `wind::tests` and the shared vectors in `tests/wind.rs` and `wind.test.js`: the gust field is
  local and travels downwind; `windGust` and `windDisplace` match the Rust reference.
- The WebGL 2 port (#304): `tests/grass.rs` writes `grass::place`'s blades for a 16 m tile of two
  thinned species, seen from beside it, to `tests/fixtures/grass/place.json` (`GRASS_FIXTURE=write`)
  and checks the committed file still holds them; `grass.test.js` places the same 777 blades in
  JavaScript (all of them, roots within 0.9 µm, shapes within 4·10⁻⁵), checks a `GrassField`
  draws exactly the reference's blades as the camera comes, goes and turns away (squares placing
  more, letting go and freeing theirs), and in headless Chromium that the field draws, bends in
  the wind, stands still in still air, and that a scene with an empty or removed field renders
  byte-identically.
- The scatter on WebGL 2 (#369): `tests/grass_scatter.rs` writes `grass::scatter`'s plants for a
  24 m tile of three species (flowers following the meadow's lush clumps over two levels, stones
  along the slope over two levels, ferns following the short grass), seen from beside it so the
  falloff, the far fade and the level switches cross it, to `tests/fixtures/grass/scatter.json`
  (`GRASS_FIXTURE=write`) and checks the committed file still holds them; `scatter.test.js` places
  the same 396 plants in JavaScript (all of them, grounds, model matrices and tints within
  1.5·10⁻⁶, ranks, thresholds, fades and blends within 10⁻⁵, every level), checks a `GrassField`
  draws exactly the reference's instances (list, origin, fade and tint) inside the frustum as the
  camera comes, goes and walks into the tile, on the main thread and in workers, that over a cap
  of a third it draws the reference's plants at that share, that a still view writes nothing and
  that a level's material without `instanceFade` is refused.
- worldgen: tile invariance, defaults byte-identical, analytic sun, soil and canopy checks
  (worldgen#139, #140).

## Benchmark

`examples/vegetation.rs` runs worldgen's synthetic valley through worldgen's own chain (amplify,
erode, scatter with the settings in `examples/vegetation/valley.rs`: a denser forest,
broadleaves on deeper soil and conifers on thinner, shrubs in the sun, crowns taking 70 % of the
grass's light, and the grass split into a sun-loving meadow, a shade-tolerant woodland floor and
tall dry grass on sunny thin-soiled slopes) and dresses it with asset-tooling's Greyhaven tree,
pine and nature kits (`scripts/fetch-kits.sh`; tint, yaw and scale per plant from the
placement). Ground: worldgen's eroded heights, coloured by soil, litter under crowns and each
grass species' `ground_color`, broken up by a procedural grey detail texture (world-mapped hex
tiling with macro variation). Ten poses, under Bevy's atmosphere at 1920×1080:

| Pose | Shows |
| --- | --- |
| meadow | ground level across the valley meadow towards the forest edge |
| close | close to the grass at knee height |
| forest_edge | the meadow meeting the woodland on the western slope |
| woodland | inside the dense woodland, its floor grass under the crowns |
| slope | up the sunny eastern hillside and its dry grass |
| elevated | from 25 m over the valley: patches, clearings and edges |
| far | the whole valley from the eastern ridge: distant grass into terrain |
| canopy | under the meadow's oak, looking up its trunk into the crown (#325) |
| game | mmorpg's game camera: 12 m over the meadow, pitched 0.42 rad down (#340, #341) |
| backlit | the meadow's oak against a low sun (13°, 17:00): its rim glows, its core stays dark (#342) |

Two modes: **before** is what consumers draw today: asset-tooling's meadow-kit card patches
(2 × 1 m, on a jittered 1.6 m lattice kept by the same coverage, kit LOD at 40 m, cut off at
60 m) and the kit trees with their kit materials (masked, still, hard LOD switches). **After** is
the grass field on worldgen's per-species coverage and the same trees with alpha-to-coverage,
translucency (#274), wind (#273; the tree and pine kits' `_WIND` weights, #312: trunks stiff,
branches swaying by their depth, leaves fluttering, each branch on its own phase; the nature
kit's bushes by height, their `COLOR_0` being a tint), back-face normals kept (#278), one of the
kit's three individuals per tree chosen by the placement's hash (asset-tooling#987; the before
mode keeps the first, as the games draw today), a tint per plant and dithered LOD cross-fades
(#277). Their bark takes asset-tooling's shared tiling bark normals (its `surface-detail` set:
broadleaf and conifer, 7 repeats a bark cell, so about 0.4 m on a big trunk, strength 2.5, faded
out from 15 to 40 m; `StandardMaterial::detail_normal`, #314) and moss on the tops of limbs
(`Moss`, #325). Each tree, pine and bush lights as its crown's volume (#342,
[foliage](foliage.md#crown-volume-342)): the crown its kit declares (asset-tooling#1023: the
descriptor's `crown`, an ellipsoid round the full-detail cards from their 2nd to 98th percentile
on each axis), else one inscribed in the full-detail level's leaf cards' bounds (the nature kit's
bushes), on the cards, the bark inside (its shade alone) and the coarsest level, with
`FoliageVolume::crown`'s tuning. The far sun cascades cast less: in the last (61 to 150 m) the
trunk casts the kit's crown hull (`lod2`; a bush's coarsest core) in the cards' place, and in the
one before it (25 to 61 m) the full detail casts the next level's cards and bark. `--no-crown` and `--no-proxies` turn either off.
Through the grass the after mode scatters the meadow kit's flower patches, the forest-floor kit
and the river-stones kit (#368, [below](#scatter-through-the-grass-368)); `--no-scatter` leaves
them out.

```sh
bash scripts/fetch-kits.sh greyhaven-trees greyhaven-pines greyhaven-nature greyhaven-meadow surface-detail greyhaven-forest-floor river-stones
cargo run --release --example vegetation -- [--time] [--stability] [--quality medium|low] [--pose meadow] [--mode after] [--aa taa|taa-msaa]
cargo run --release --example vegetation -- --record meadow   # 4 s of wind at 30 fps
cargo run --release --example vegetation -- --maps            # worldgen's coverage, soil and canopy
```

`--aa taa` renders with temporal anti-aliasing and MSAA off (`taa-msaa` over MSAA; #356,
[temporal anti-aliasing](temporal-anti-aliasing.md)), each still after 128 frames at its pose, into
`<pose>.<mode>.taa.png` and `report.taa.json`. Since #356 `--stability` averages eight
consecutive quarter-pixel turns of a slow pan rather than one, so the history's part shows; under
MSAA the numbers are the single turn's within 0.03.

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
| canopy | ![canopy before](vegetation/canopy.before.jpg) | ![canopy after](vegetation/canopy.after.jpg) |
| game | ![game before](vegetation/game.before.jpg) | ![game after](vegetation/game.after.jpg) |
| backlit | ![backlit before](vegetation/backlit.before.jpg) | ![backlit after](vegetation/backlit.after.jpg) |

The crown volume and shadow proxies (#342) alone: the after mode without them (left,
`--no-crown --no-proxies`) and with them (right), crops at full resolution.

| Pose | Without → with the crown volume |
| --- | --- |
| backlit | ![backlit crowns](vegetation/crown-backlit.jpg) |
| meadow | ![meadow crowns](vegetation/crown-meadow.jpg) |
| canopy | ![canopy crowns](vegetation/crown-canopy.jpg) |
| forest_edge | ![forest edge crowns](vegetation/crown-forest_edge.jpg) |
| woodland | ![woodland crowns](vegetation/crown-woodland.jpg) |
| game | ![game camera crowns](vegetation/crown-game.jpg) |

Against the low sun the oak's glow gathers at its sunward rim and its core goes dark, where
every card glowed alike; on the meadow and from above (elevated) the crowns have a lit top and a
shaded underside; under the canopy the clusters near the trunk darken against the outer ones. Near
leaves keep most of their own lean (the woodland's spruce at arm's length), so up close the
change is the interior shade. At mmorpg's game camera the crowns read as masses while the shadows
under them stay dappled (the next level's cards); only crowns beyond 61 m cast their solid hulls.

Wind over the meadow (after; 4 s, a crop at 640 px): ![wind](vegetation/wind-meadow.webp)

Wind in the woodland, the trees by their `_WIND` weights (after; 4 s, a crop at 640 px):
![wind in the woodland](vegetation/wind-woodland.webp)

### Clumps at low coverage (#340)

Where the coverage is low the field used to thin every blade alike, stubble over bare ground;
now it grows the clumps the coverage picks, each at full density, with bare ground between.
The close pose's thin edge and the meadow pose's path verge, before and after:

![close pose, low coverage](vegetation/clumps-close.jpg)
![meadow pose, path verge](vegetation/clumps-meadow.jpg)

worldgen's forest floor at the coverage of the owner's screenshot (seed `green hills`, short
grass at about half coverage on pale sand, from (−100, −80) looking west; worldgen `a0951f9` with
this branch patched in), WebGPU and WebGL 2 (the near ground's colour is worldgen#163):

![worldgen's forest floor](vegetation/clumps-worldgen.jpg)

The cost holds (RTX 3060 Ti, 2026-12-08, `--time`, after mode; fastest of three alternated runs
against `main` while other sessions shared the GPU; grass: the frame with it less the frame
without; blades: near / far kept):

| View | Pose | frame ms, main → #340 | grass ms (placement) | blades, main → #340 |
| --- | --- | --- | --- | --- |
| high | meadow | 3.50 → 3.52 | 0.87 (0.31) → 0.90 (0.34) | 40 818 / 131 046 → 41 365 / 131 315 |
| high | close | 4.13 → 4.15 | 1.46 (0.35) → 1.49 (0.38) | 129 386 / 133 728 → 130 366 / 134 325 |
| high | slope | 2.28 → 2.34 | 0.43 (0.26) → 0.48 (0.31) | 3 255 / 40 710 → 3 579 / 41 866 |
| high | game | 3.50 → 3.50 | 1.02 (0.33) → 1.06 (0.36) | 39 186 / 145 074 → 39 551 / 145 455 |
| medium | meadow | 3.06 → 3.07 | 0.43 → 0.43 | 11 185 / 52 639 → 11 134 / 52 984 |
| medium | close | 3.44 → 3.43 | 0.76 → 0.76 | 50 801 / 54 454 → 51 433 / 54 688 |
| medium | slope | 2.08 → 2.10 | 0.21 → 0.23 | 324 / 13 449 → 375 / 13 868 |
| medium | game | 2.91 → 2.91 | 0.44 → 0.45 | 146 / 60 620 → 147 / 60 875 |
| low | meadow | 2.82 → 2.82 | 0.19 → 0.19 | 3 434 / 11 398 → 3 371 / 11 524 |
| low | close | 3.01 → 3.01 | 0.33 → 0.33 | 10 391 / 18 173 → 10 621 / 18 212 |
| low | slope | 1.95 → 1.96 | 0.08 → 0.09 | 0 / 2 648 → 0 / 2 717 |
| low | game | 2.61 → 2.61 | 0.13 → 0.14 | 0 / 12 137 → 0 / 12 220 |

The blades kept stay within 3 % (the slope's few near blades 10 %: kept clumps favour their
centres, where the tuft is densest), and the grass within 0.05 ms: the placement pass takes
0.02–0.05 ms more, its cheap rejection no longer able to drop low coverage by the coverage alone
(a kept clump keeps every blade), so more candidates reach the clump search.

### Volume shading (#341)

The blades used to shade one by one as flat dark green. With the canopy's depth occlusion and
sun shade, the clump domes, sunlit tips, the sheen and the brighter palette the field reads as
a volume, near the ground and from mmorpg's game camera (12 m up), where a sunlit field gets its
silky top and the gaps between clumps their shade. #340 against #341:

![close and meadow poses](vegetation/volume-ground.jpg)
![game camera and slope](vegetation/volume-above.jpg)

worldgen's forest floor as in the owner's screenshot (worldgen `9c062b3`, main against this
branch's #340 and #341 patched in; the pale ground is worldgen#163), WebGPU and WebGL 2:

![worldgen's forest floor](vegetation/volume-worldgen.jpg)

Cost (RTX 3060 Ti, 2026-12-08, `--time`, after mode, fastest of three alternated runs against
#340 while other sessions shared the GPU; grass: the frame less the same binary's frame without
grass; shimmer: `--stability`, mean 8-bit difference after a quarter-pixel turn, wind off):

| View | Pose | frame ms #340 → #341 | grass ms #340 → #341 | shimmer #340 → #341 |
| --- | --- | --- | --- | --- |
| high | meadow | 3.50 → 3.60 | 0.90 → 0.95 | 2.51 → 2.56 |
| high | close | 4.13 → 4.30 | 1.48 → 1.61 | 2.55 → 2.57 |
| high | slope | 2.34 → 2.38 | 0.48 → 0.50 | 2.17 → 1.66 |
| high | game | 3.50 → 3.59 | 1.05 → 1.07 | 3.34 → 2.40 |
| medium | meadow / close / slope / game | 3.07 / 3.43 / 2.10 / 2.92 → 3.13 / 3.51 / 2.13 / 2.95 | 0.44 / 0.76 / 0.23 / 0.46 → 0.44 / 0.78 / 0.23 / 0.44 | |
| low | meadow / close / slope / game | 2.83 / 3.01 / 1.95 / 2.61 → 2.88 / 3.06 / 1.99 / 2.66 | 0.20 / 0.34 / 0.08 / 0.15 → 0.20 / 0.32 / 0.09 / 0.14 | |

At `HIGH` the grass costs 2–9 % more (the canopy, the sheen's sky transmittance and the wider
near blades, all per vertex), within the 10 % budget; at `MEDIUM` and `LOW` it is within the
noise; the placement pass takes 0.01 ms more (the canopy word). The frames without grass came out
0.03–0.07 ms slower on the #341 binary too, the order of the alternation, so the frame column
overstates it. Shimmer falls where the grass is far (the game camera −28 %, the slope −24 %):
beyond a few metres a blade takes its mean canopy depth, the sheen follows an upright blade
rather than each sub-pixel blade (nor the ground's normal, whose lattice cells and creases it
showed as bands in a first take), and single dry and broad blades fade into their neighbours.
Near the camera it holds (meadow +2 %, close +1 %: the brighter tips on blades a pixel or more
wide). The blade counts stay within 1 % of #340's, but for the slope pose's few near blades (3 579
→ 4 489), probably taller clumps passing the 4 mm a blade needs to be drawn.


### Cost

RTX 3060 Ti, Vulkan, 1920×1080, `GrassView::HIGH`, 2026-12-08 (`--time --stability`). GPU: median
of 200 frames, every pass; grass: the same after frame with the grass view off, subtracted
(the blades draw inside the opaque part), of which placement is the compute pass. CPU:
`prepare` + `encode` + submit, median of 100 frames (other sessions were building on the machine:
indicative). Fragments: fragment-shader invocations of the main pass per pixel (helper lanes not
counted; since #327 the lit ones, the masked depth prepass reporting its own as
`prepass_fragments_per_pixel`). Shimmer: mean 8-bit difference between the frame and the same frame with the camera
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

The table predates the kits' individuals and `_WIND` (asset-tooling#987, re-pinned by #320).
On the re-pinned kits, an after frame drawing each placement's own individual against the same
frame drawing every placement's first individual, fastest of three alternated runs (another
session was using the GPU): meadow 5.71 → 5.81 ms, close 6.30 → 6.28, forest_edge 9.64 → 9.69,
woodland 8.02 → 8.10, slope 3.34 → 3.29, elevated 5.25 → 5.27, far 3.69 → 3.74. The instances
are the same (561–804); the individuals cost at most 0.1 ms, a few more meshes to draw.

The grown broadleaf trees (asset-tooling#1015, re-pinned by #323) against the previous kit, the
same after frames, fastest of three alternated runs on a quiet GPU: meadow 5.69 → 6.41 ms,
close 6.22 → 6.53, forest_edge 9.64 → 9.77, woodland 8.06 → 8.08, slope 3.27 → 3.28, elevated
5.25 → 5.72, far 3.72 → 3.78. It is overdraw in the lit pass: the twig clusters overlap where
the opaque core used to hide what was behind it (main-pass fragments per pixel 5.76 → 6.82 on
the meadow pose, 5.41 → 6.13 elevated); shadows grow by 0.03 ms.

The bark's detail normals and moss (#325), on against off, fastest of three alternated runs:
canopy 3.37 → 3.41 ms, meadow 6.42 → 6.45, forest_edge 9.75 → 9.84, woodland 8.07 → 8.15,
elevated 5.73 → 5.75: one more texture sample on bark fragments within 40 m.

The masked depth prepass (#327, [consumer integration](consumer-integration.md#masked-depth-prepass-327)):
the main pass draws the cut-outs into the depth first, then the opaque draws, then shades the
cut-outs where the depth kept is theirs. The same after frames before and after it, fastest of
three to seven alternated runs (other sessions' browsers were using the GPU); the lit opaque part
includes the prepass, fragments are the lit ones:

| Pose | GPU ms before → after | lit opaque part ms | lit fragments/px | prepass fragments/px |
| --- | --- | --- | --- | --- |
| meadow | 6.49 → 3.91 | 4.55 → 1.94 | 6.82 → 2.05 | 5.80 |
| close | 6.63 → 4.52 | 4.73 → 2.60 | 6.86 → 2.99 | 4.88 |
| forest_edge | 9.91 → 5.88 | 7.36 → 3.27 | 11.95 → 3.59 | 12.51 |
| woodland | 8.27 → 5.03 | 4.93 → 1.67 | 8.99 → 1.29 | 11.55 |
| slope | 3.29 → 2.32 | 1.88 → 0.90 | 2.89 → 0.97 | 2.38 |
| elevated | 5.81 → 3.42 | 4.36 → 1.74 | 6.13 → 1.30 | 5.16 |
| far | 3.79 → 2.51 | 2.65 → 1.37 | 3.46 → 1.14 | 2.39 |
| canopy | 3.46 → 2.47 | 1.78 → 0.77 | 3.28 → 0.80 | 3.65 |

Each visible sample of a crown is now shaded once, and the terrain and grass behind the crowns
not at all; the prepass's fragments (an alpha tap each) and the masked draws' second vertex pass
cost far less than the lit shading they save. The meadow frame is cheaper than it was with the
cored crowns before asset-tooling#1015 (5.69 ms above). Shadows are unchanged; CPU time stayed within this
machine's run-to-run spread, which does not resolve recording the masked draws twice. Measured
first and not kept: the masked groups drawn front to back by their nearest instance, instances
sorted too (meadow 6.45 → 5.92 ms, elevated 5.71 → 5.45, close 6.57 → 6.32; 0.03–0.06 ms more on
top of the prepass), and the prepass after the opaque draws (0.15 ms slower on the meadow pose,
0.35 ms elevated: opaque fragments behind crowns were shaded).

The simplified broadleaf crowns (asset-tooling#1020) and the rebuilt conifers (asset-tooling#1016),
re-pinned by #331, against the grown broadleaves and the shelled conifers before them, measured
without the masked depth prepass (every main-pass fragment lit): fragments per pixel, after mode, meadow 6.82 → 5.07, close 6.87 → 5.55, forest_edge 11.96 → 9.87,
woodland 8.99 → 8.17, elevated 6.13 → 4.94, canopy 3.28 → 2.53, below the cored kits' 5.75 on the
meadow. GPU milliseconds were not comparable this time (other sessions' browser runs shared the
GPU; alternated runs swung by up to 60 %); the kits also carry fewer triangles (a spruce 6 197 →
3 866) and download 11.1 MB of pines instead of 14.0.

The crown volume (#342), its shading alone (`--no-proxies`) and with the shadow proxies (the
next level's cards into the third sun cascade, the crown hulls into the last), against the after
frame without either (`--no-crown --no-proxies`), on the kits re-pinned by #351, 2026-12-08
(`--time --stability`, RTX 3060 Ti, 1920×1080). Each side is the fastest of three alternated
rounds under `scripts/gpu-timing.sh ab` (#349): without against crown and proxies ran clean, the
rounds within 0.16 ms; without against the shading alone was reported CONTAMINATED (another
session's mmorpg client on the GPU, single rounds up to 2 ms slower, the fastest within 0.05 ms
of the clean run's). Shadow passes are every sun cascade's:

| Pose | GPU ms without → crown → crown and proxies | shadow passes ms | lit opaque part ms | shimmer |
| --- | --- | --- | --- | --- |
| meadow | 3.78 → 3.84 → 3.64 | 0.75 → 0.76 → 0.54 | 1.90 → 1.97 → 1.97 | 2.58 → 2.58 → 2.58 |
| close | 4.49 → 4.55 → 4.35 | 0.69 → 0.70 → 0.49 | 2.63 → 2.70 → 2.69 | 2.58 → 2.58 → 2.58 |
| forest_edge | 5.65 → 5.74 → 5.62 | 1.09 → 1.10 → 0.86 | 3.20 → 3.30 → 3.30 | 3.79 → 3.79 → 3.79 |
| woodland | 4.89 → 4.97 → 4.47 | 2.14 → 2.15 → 1.58 | 1.65 → 1.75 → 1.75 | 1.83 → 1.82 → 1.81 |
| slope | 2.48 → 2.51 → 2.41 | 0.45 → 0.45 → 0.34 | 1.01 → 1.05 → 1.05 | 1.67 → 1.66 → 1.66 |
| elevated | 3.14 → 3.23 → 3.08 | 0.51 → 0.51 → 0.35 | 1.72 → 1.81 → 1.80 | 2.29 → 2.29 → 2.28 |
| far | 2.57 → 2.66 → 2.59 | 0.42 → 0.42 → 0.35 | 1.40 → 1.48 → 1.47 | 1.56 → 1.55 → 1.56 |
| game | 3.70 → 3.73 → 3.54 | 0.63 → 0.63 → 0.42 | 1.91 → 1.94 → 1.93 | 2.41 → 2.40 → 2.39 |
| canopy | 2.44 → 2.53 → 2.26 | 0.90 → 0.91 → 0.64 | 0.83 → 0.91 → 0.90 | 1.63 → 1.56 → 1.56 |
| backlit | 4.26 → 4.34 → 4.20 | 0.85 → 0.86 → 0.71 | 2.16 → 2.25 → 2.25 | 2.83 → 2.82 → 2.82 |

The crown's shading costs 0.03–0.09 ms (an ellipsoid, a ray through it and one more GGX lobe per
leaf fragment, in the lit pass). The proxies take 0.07–0.56 ms (16–33 %) off the shadow passes:
the leaf cards' alpha-tested casters were most of them. So every frame but the far one (+0.02)
ends cheaper than without either, by up to 0.42 ms (woodland). Hulls in the third cascade too
saved 0.04–0.32 ms more but turned the dappled shadows the game camera looks down on into heavy
blobs, so that cascade casts the next level's cards instead. The shimmer moves by at most 0.07.
It is measured over the whole frame, which grass blades and near cards dominate. The far crowns'
shadows no longer sparkle in coarse texels, but they cover few of a frame's pixels, and they are
solid masses where the cut-out cards let some light through.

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

### Over the blade cap (#365)

The placement appended each list's blades with an atomic counter and dropped those past
`max_blades` in whatever order the threads ran, about nearest square first: a capped frame lost
its farther grass to bare ground, and which blades survived changed from frame to frame.
worldgen#168 asked for 1.5× the cap to keep clear of it, and mmorpg's Eastdown view sat at the
near cap. Now a list over its cap thins evenly, as a lower `density` would (and as WebGL 2's
`GrassWork.thin` does):

- **Which blades.** A blade a list thinned to the share *s* keeps is one whose rank is at most
  *s* times its threshold: the distance's thinning's order, so the list keeps exactly the blades
  `density × s` keeps, the same share in every square, grown in by the same rule, and widened by
  `1/√s` as the density widens them (up to the same 5×). The placement counts each list's
  blades by that ratio into 768 bins, 64 an octave (each about 1 % of the share; a blade under a
  2⁻¹² share counts in the last), after every test that does not depend on the share, so a list
  within its cap is placed exactly as before.
- **Which share.** A one-workgroup `resolve` after the placement sums the bins from the last and
  finds the first bin from which the list fits; the list keeps from two bins past it (about 2 %
  inside the cap, so a moving view seldom outgrows the frame before's share), and a cut that
  still fits stays while it is within four bins, so a still view keeps the same blades even under
  temporal anti-aliasing's jittered frustum. The next frame places at that cut. A list that still
  runs out of room (the first frame of a view, a cut, a quick approach into denser grass) is
  placed again at once at its own frame's cut, through an indirect dispatch that has no
  workgroups otherwise. A list over the cap keeps 95–96 % of it on the poses below.
- **Why this design.** The issue weighed the frame before's counts against a count pass before
  the placement. Both were measured (below): placing again on every frame over the cap, or
  counting before placing, adds a second walk over the candidates, 0.28–0.46 ms on these poses;
  keeping the frame before's share costs nothing over the cap (the placement writes fewer blades)
  and 0.01 ms within it, and placing again only when a list overflows keeps every frame within
  its cap and thinned evenly. A still view settles on its share at its first frame and keeps it.

`tests/grass.rs` gates it ([Checks](#checks)). With `max_blades` a quarter of the larger list,
each quadrant of the tile keeps its list's share within 0.98–1.02 (from above at full density
and from beside at the default thinning), the frame's quadrants keep 0.98–0.99 and 0.93–0.94 of
their uncapped grass pixels, and the frames are byte-identical from the first. `main` at the same
caps kept 0.78–1.27 of the share per quadrant and 0.37–0.81 of the grass pixels, and changed
500–2 700 channels of the 128 × 128 frame every frame (lavapipe).

At `--max-blades 60000`, uncapped (top), `main` (middle: forest edge, bare ground under the
trees; game camera, the far meadow and the right side flattened to the ground's colour) and
thinned (bottom, each list at its share: forest edge 0.36 near and 0.71 far, game camera 0.40
far):

![forest edge at a 60 000-blade cap](vegetation/cap-forest_edge.jpg)

![game camera at a 60 000-blade cap](vegetation/cap-game.jpg)

Cost (RTX 3060 Ti, Vulkan, 1920×1080, 2026-12-09, `--time`, after mode; fastest of three
alternated rounds under the GPU lease, clean, spreads within 0.05 ms; grass: the frame less the
same frame without it; placement: the compute pass). Within the cap (`GrassView::HIGH`, the
same blades, stills equal to `main`'s but for 1–3 pixels that also differ between two runs of
`main`, draw-order ties):

| Pose | frame ms, `main` → #365 | grass ms | placement ms |
| --- | --- | --- | --- |
| meadow | 3.58 → 3.61 | 0.93 → 0.95 | 0.348 → 0.360 |
| close | 4.29 → 4.30 | 1.59 → 1.60 | 0.393 → 0.403 |
| forest_edge | 5.44 → 5.51 | 1.95 → 2.02 | 0.460 → 0.471 |
| game | 3.47 → 3.48 | 1.05 → 1.07 | 0.367 → 0.378 |

Five more alternated rounds on the forest edge: 5.43 → 5.48 ms (spreads 0.06), grass 1.97 →
2.01, placement 0.459 → 0.469; beyond the placement's 0.01 ms the frames differ within their
spread.

Over the cap (`--max-blades 60000`): `main` dropping in append order, #365 (the frame before's
share), and the two designs not taken, placing again every frame (`exact`) and counting before
placing (`count`), which keep the same blades:

| Pose | blades near / far (share) | frame ms: main, #365, exact, count | placement ms: main, #365, exact, count |
| --- | --- | --- | --- |
| meadow | 41 677 / 57 179 (1, 0.434) | 3.42, 3.42, 3.74, 3.70 | 0.347, 0.336, 0.663, 0.617 |
| close | 57 296 / 57 683 (0.439, 0.430) | 3.74, 3.65, 4.04, 3.95 | 0.389, 0.367, 0.757, 0.674 |
| forest_edge | 57 315 / 57 207 (0.361, 0.707) | 4.87, 4.70, 5.14, 5.08 | 0.458, 0.444, 0.901, 0.828 |
| game | 39 685 / 57 643 (1, 0.398) | 3.25, 3.25, 3.60, 3.55 | 0.366, 0.351, 0.697, 0.648 |

The thinned frames cost the same as or less than `main`'s capped ones (fewer blades, and wider
ones covering what the dropped ones left bare; the close and forest-edge grass 0.10–0.17 ms
less). A viewport holds 6 KB more (the bins and the re-place's arguments). So a consumer can
size `max_blades` as a budget: worldgen's view can return to the default cap.

### The same blades in the same order (#413)

The placement appended blades with an atomic counter, so the lists held the same blades in a
different order from placement to placement. Where two blades' depths tie at a sample (the
depth test keeps the one drawn last), the order showed: a still, capped frame changed one pixel
now and then on an RTX 3060 Ti (lavapipe happened to keep the order). Now:

- **Runs.** Each placement workgroup marks its kept blades in a 64-bit mask per list and appends
  them as one run per list (one atomic per workgroup and list instead of one per blade), in the
  order of its candidates, and records where each run went and how many it kept.
- **Order.** Three passes after the re-place (`grass_order.wgsl`): the runs' offsets within
  blocks of 256 workgroups (each slot as placed marked with its run's workgroup), the blocks'
  offsets (one workgroup), and a copy of every placed blade to its place, an invocation per slot.
  The drawn lists are then in the order of the workgroups: the jobs' order, nearest square first.
- **Memory.** The lists as placed are a second copy (32 bytes a blade of each list's capacity,
  4 more for its run, and the previous tilts under temporal anti-aliasing): 28.8 MB more at
  `HIGH`'s 400 000-blade cap. The runs take 24 bytes per placement workgroup.

`tests/grass.rs`' capped still frames now compare the blades in their order, not sorted: `main`
fails that on the first frame on the RTX 3060 Ti; this passes it on the GPU five runs out of five
and on lavapipe.

Cost (RTX 3060 Ti, Vulkan, 1920×1080, 2026-12-21, `grass_field --time --no-scatter`, `main`
against #413 alternated, fastest of three rounds under the GPU lease, spreads within 0.01 ms; the
lease reported an idle text editor and Blender holding GPU contexts; grass: the frame less the
same frame without it; placement: the compute pass, now in `grass_field`'s report):

| Pose, view | blades near / far | grass ms: main, #413 | placement ms: main, #413 |
| --- | --- | --- | --- |
| meadow, high | 173 061 / 209 315 | 2.389, 2.578 | 0.816, 1.003 |
| meadow, medium | 58 944 / 90 159 | 1.058, 1.113 | 0.339, 0.414 |
| meadow, low | 12 938 / 27 749 | 0.468, 0.485 | 0.149, 0.180 |
| close, high | 182 860 / 209 063 | 2.756, 3.074 | 0.536, 0.689 |
| close, medium | 65 585 / 89 430 | 1.359, 1.510 | 0.260, 0.336 |
| close, low | 18 174 / 26 986 | 0.706, 0.733 | 0.116, 0.145 |
| elevated, high | 0 / 146 716 | 0.736, 0.803 | 0.314, 0.383 |
| elevated, medium | 0 / 41 610 | 0.280, 0.302 | 0.110, 0.134 |
| elevated, low | 0 / 5 319 | 0.061, 0.075 | 0.030, 0.043 |

The order costs 0.07–0.19 ms of placement at `HIGH` (about 0.09 ms of it the copy, the rest the
workgroups' masks and barriers in `place`), and up close the blades draw 0.17 ms slower in the
strict order than in the atomics' interleaved one (neighbouring blades drawn back to back cover
the same pixels; interleaving them within a batch was measured and did not clearly help).

### A mown lawn and more than four species (#591)

Gardens, parks and towns (worldgen#255) want mown lawns in the same grass field, not a second
grass renderer. Ghost of Tsushima's grass (Wohllaib, GDC 2021) tells its grass types apart by
parameters over one blade system; a lawn is one more parameter set, `GrassSpecies::LAWN`
(three-lighting's `GrassSpecies.LAWN`), checked against reference photography of mown lawns
(short, even blades, the ground barely showing):

| | `LAWN` | why |
| --- | --- | --- |
| height | 4–8 cm | mown; clumps and patches barely change it (`clumping` 0.1, `variation` 0.15), so the top is even |
| density, width | 1 400 / m², 8 mm | dense enough that the ground barely shows from eye height: a quarter more blades than `SHORT` |
| `cover_clumping` | 0 | partial coverage thins evenly (a worn lawn), never into tufts with bare ground between |
| `curvature`, `lean` | 0.2, 0.18 | cut blades stand straight |
| colours | fresh green, `dryness` 0, `broad_blades` 0 | no dry patches, dry or broad blades; low tone noise (`variation` 0.15) |
| `stiffness` | 2.5 | short blades barely move in the wind |
| `edge_noise` | 0.15 | a lawn's edge is cut, not frayed |

Its `ground_color()` is its green alone (no dry share), so terrain coloured with it hands over
beyond the view's distance as the other species' do.

**More than four species.** worldgen already uses all four slots (plains, forest and alpine
short, dry, bank), so `MAX_GRASS_SPECIES` is now 8 on every port. The coverage stays a byte per
species, in sets of four (`SPECIES_PER_SET`): `GrassTile::coverage` holds species 0 to 3 as
before and `GrassTile::coverage_1` species 4 to 7, a tile carrying the second set only where one
of them grows (empty otherwise). So a world of at most four species, or a tile without the
others, uploads, stores and reads exactly what it did, and the cost of the second set falls only
where it is used; a single `[u8; 8]` per sample would have doubled every tile's coverage for
every world. On the GPU the second set is a run of words after the scatter's in the tile's data
(the header's `scatter.y`, `u32::MAX` without), `tile_coverage` choosing the run once per
lookup; the species rows are a uniform array of 8 (896 bytes). The placed blade's 32 bytes were
full, its traits word holding two species bits: the third rides in a sign bit a blade never sets
(the width's f16 on native and WebGPU, the stored share's f32 on WebGL 2), so species 0 to 3
keep every byte. The mirror sends `coverage1` with the tile. A ninth species has no bit left in
the blade as packed; past eight, the next step is a third set and a wider blade.

The lawn (species 4, in the second set) cut into the meadow of `examples/grass_field -- --lawn`,
`HIGH`, native (left) and WebGL 2 (right); then a detail of its far edge, native:

![lawn and meadow, native and WebGL 2](vegetation/lawn.jpg)
![lawn edge, native and WebGL 2](vegetation/lawn-edge.jpg)
![lawn edge, detail](vegetation/lawn-detail.jpg)

Both lanes draw the same blades: the frames differ by 0.1–0.7 steps on average (0.2–2.2 % of
pixels over 8 steps), as the meadow's do. The lawn's blades cost what their count says: at
`HIGH` the lawn pose's near list holds 265 000 blades natively against the meadow pose's 173 000
(WebGL 2 4.7 ms of grass against 3.8). A lawn as large as a park, under the camera, is the case
for `max_blades` as a budget (#365).

Worlds of at most four species are unchanged. Frames: `grass_field` before and after, natively
7 of 9 frames byte-identical, the other two (`meadow` and `elevated` at `HIGH`) one pixel off by
1–2 steps, as two runs of the same build are (the blades' append order); on WebGL 2 8 of 9, the
ninth one pixel off by 1 step, likewise. Cost (RTX 3060 Ti, under the GPU lease, uncontaminated,
`grass_field --time --no-scatter` alternated, 3 rounds): the grass's GPU time within ±0.3 % at
every pose and view once the first round's warm-up is set aside (`meadow` `HIGH` 2.395 against
2.397 ms, `close` `HIGH` 2.754 against 2.757); on WebGL 2 (`run.mjs` against the same package
before, 2 rounds) within 0.01 ms at every pose and view (`meadow` `HIGH` 3.81 against 3.81 ms),
and the placement's main-thread and worker times as before.

Mowing stripes (alternating sheen by a mowing direction, as on a striped sports pitch) are a
follow-up: a per-species stripe direction and width that bends the blades' lean and sheen
alternately, so the stripes read by the light as real ones do.

### Scatter through the grass (#368)

worldgen#168's review found the fuller sward uniform, "like a lawn": kodiakwhale's and Ghost of
Tsushima's meadows carry flowers, ferns and stones through the grass. The consumers placed small
plants as the meadow kit's card patches on a jittered 1.6 m lattice, with a hard LOD switch at
40 m and a dead stop at 60 m (the before mode). Now the grass field scatters them
([API](consumer-integration.md#scatter-through-the-grass-368)):

- **Placement** (`grass_scatter.wgsl`, CPU reference `grass::scatter`). Each `ScatterSpecies`
  has its own nested lattice of cells `1/√density` on a side, five levels with a rank per
  candidate as the blades have, read in the same compute pass from the same jobs: per visible
  8 m square, species and level, a square evaluating only the levels its nearest point can keep.
  Its coverage is one of four scatter channels of the tiles (`GrassTile::scatter`) times its
  share of it (`coverage`: three flowers sharing a meadow channel each grow in their own). Coverage
  picks drifts, not plants: Voronoi drifts (`drift_size`) with a rank each, grown from their
  centres by #340's `clump_cover`, so a meadow's red flowers come in drifts with plain grass
  between. A species may follow a grass species' lush clumps (`grass`, `lushness`): its plants
  are kept by that grass's kept share there (edge noise, clump cover, tuft) times twice a smooth
  step of its clump's height trait, none in the shortest fifth of clumps, twice the mean in the
  tallest. Nothing depends on tiles.
- **Distance.** Within `near` every plant grows; beyond it the share falls with the distance
  squared, and over the last quarter of `distance` (at most the view's) it goes to nothing. A
  kept plant dithers in over the last tenth of the distance that keeps it (`Appearance::fade`,
  #277), so the thinning does not pop and there is no dead stop; nearer than 0.89 of that
  distance it is whole (the falloff is not capped at 1 within `near` for this, so near plants are
  never dithered). Under temporal anti-aliasing the dither averages to a fade.
- **Placement of each plant.** From its cell's hashes: a turn, the ground's normal by `align`
  (0 upright flowers, 0.9 stones), a lean of up to `tilt`, a scale, a sink along its up axis and a
  tint (brightness per plant, warmth per drift). Its level by distance (`ScatterLevel::distance`),
  cross-fading over the last tenth before a switch: the outgoing level at `v (1 − b)`, the
  incoming at the complementary `−v b`, covering the plant's share of pixels once.
- **Draws.** A kept plant inside the frustum writes an instance row (the lit pass's layout: model
  and normal matrices, tint, the fade's 16 bits, the mesh's tangents) for each part of its level
  (and the next while they cross-fade), and appends its index to that part's list, counting it
  into the list's indexed indirect draw (the part's mesh, first index and base vertex from the
  mesh pool). The main pass draws each list through the lit pipelines of its material, masked (a
  placement may be dithering): its depth into the masked depth prepass (#327) with the scene's,
  its shading with theirs; under temporal anti-aliasing with its motion vectors (#356; a plant
  stands still, its wind moves in the vertex stage). Each list binds a frame group of its own whose
  instances are the scatter's rows and whose visible indices are the list's run, so a list needs
  no `first_instance` and the browsers' WebGPU without `indirect-first-instance` draws it too.
- **Shading.** The kit's materials as they are: the forest-floor and meadow kits' masked atlases
  take the foliage card treatment (translucency, card fade, back faces lit alike) in a grass-like
  `FoliageWind` (the grass's gusts), keeping their cut-out. On the forest-edge pose the scatter
  costs 0.42 ms so; with alpha-to-coverage it cost 0.72 (0.57 without translucency), for edges a
  few pixels long, and with the kit materials untouched 0.34 (fastest of two or three alternated
  rounds under the lease). The river stones stay opaque.
- **Over the cap** (`GrassView::max_scatter`, 32 768 instances at `HIGH`, 16 384 and 8 192 at
  `MEDIUM` and `LOW`): #365's thinning for one list of all the scatter's rows: the placement counts
  each plant's rows by the share that would still keep it, a one-workgroup resolve picks the
  share that fits, the next frame keeps it and a frame that ran out of room is placed again at
  once. Every species keeps the same share.

The benchmark's species (`examples/vegetation/scatter.rs`): the meadow kit's four flower
patches (yellow, white and mixed at 1.6 a square metre on 30 % of the meadow channel each, red at
1.3 on 20 %; 1.0–1.35× scale; following the meadow grass's lush clumps; levels to 22 and 60 m,
full density within 30 m); the forest-floor kit's fern, large fern, bracken, bluebells, wood
anemones, mushrooms and leaf litter on the woodland floor; the river-stones kit's two pebble beds,
a pebble bar and its smallest boulder on stony ground. The coverage comes from worldgen's fields
on the benchmark's side (`valley::scatter_channels`), since worldgen's `grass_species` has no
scatter species yet (worldgen#173): flowers where the meadow grows in the open, the woodland
floor under the crowns' shade, stones on thin soil and within 3.5 m of water.

Without (left) and with the scatter (right), the lower 70 % of each frame at half resolution,
then a quarter of the frame at full resolution:

![meadow](vegetation/scatter-meadow.jpg)
![meadow, detail](vegetation/scatter-meadow-detail.jpg)
![close](vegetation/scatter-close.jpg)
![game camera](vegetation/scatter-game.jpg)
![game camera, detail](vegetation/scatter-game-detail.jpg)
![woodland](vegetation/scatter-woodland.jpg)
![woodland, detail](vegetation/scatter-woodland-detail.jpg)

Cost (RTX 3060 Ti, Vulkan, 1920×1080, `GrassView::HIGH`, 2026-12-09, `--time`; fastest of three
alternated rounds under the GPU lease, both runs clean, spreads within 0.03 ms). The budget is the
meadow-kit card patches the scatter replaces: the before frame against the same frame without its
patches (`--no-patches`), and the after frame against the same frame without the scatter
(`--no-scatter`). Placement: the grass's compute pass, blades and plants. Prepass fragments: the
masked depth prepass's per pixel, without → with the scatter.

| Pose | patches ms (before) | scatter ms (after) | placement ms without → with | instances | prepass fragments/px |
| --- | --- | --- | --- | --- | --- |
| meadow | 2.59 → 3.01 (+0.42) | 3.65 → 3.92 (+0.27) | 0.364 → 0.398 | 934 | 3.36 → 6.14 |
| close | 2.65 → 3.11 (+0.46) | 4.37 → 4.72 (+0.35) | 0.409 → 0.444 | 892 | 3.02 → 9.30 |
| forest_edge | 3.12 → 3.70 (+0.58) | 5.54 → 6.00 (+0.46) | 0.478 → 0.532 | 1 224 | 7.13 → 15.14 |
| woodland | 3.87 → 3.99 (+0.12) | 4.45 → 4.70 (+0.25) | 0.328 → 0.377 | 732 | 8.08 → 9.99 |
| slope | 1.78 → 2.18 (+0.40) | 2.42 → 2.53 (+0.12) | 0.326 → 0.388 | 243 | 2.12 → 2.34 |
| elevated | 2.38 → 2.52 (+0.14) | 3.08 → 3.13 (+0.05) | 0.166 → 0.209 | 48 | 3.76 → 3.78 |
| far | 2.22 → 2.25 (+0.03) | 2.62 → 2.64 (+0.02) | 0.069 → 0.090 | 2 | 2.03 → 2.03 |
| game | 2.48 → 2.87 (+0.39) | 3.55 → 3.93 (+0.38) | 0.384 → 0.432 | 878 | 1.30 → 4.03 |
| canopy | 2.09 → 2.34 (+0.25) | 2.28 → 2.32 (+0.04) | 0.032 → 0.071 | 0 | 2.68 → 2.68 |
| backlit | 2.58 → 2.98 (+0.40) | 4.24 → 4.67 (+0.44) | 0.434 → 0.487 | 1 310 | 4.61 → 9.22 |

The scatter costs less than the patches it replaces on seven poses, the same at mmorpg's game
camera and 0.04 ms more against the low sun. In the woodland it costs 0.13 ms more: there it draws
the forest-floor kit (ferns, bracken, bluebells, litter), which the before mode never drew (its
patches were the meadow kit's grass and flower cards). The placement takes 0.02–0.06 ms of it
(the plants' candidates are under 2 % of the blades'); the rest is drawing, most of it the cut-out
cards' depth prepass (the flower patches and ferns are wide cards, mostly cut away: 3 to 8 more prepass
fragments a pixel near the ground) and their lit fragments. The CPU's `prepare` and `encode` take
0.13–0.18 ms more (listing the scatter's jobs for 15 species). The before frames draw 13 273
patches as listed instances; the scatter places 0–1 310 instances a frame on the GPU.

Memory: a viewport's scatter holds 4.2 MB of instance rows at `HIGH` (32 768 at 128 bytes; 2.1
and 1.0 MB at `MEDIUM` and `LOW`), 128 KB of indices per draw list (here 30 lists: 3.9 MB), and
under temporal anti-aliasing 2.1 MB of previous transforms; the world 2 KB of species.

### Impostors (#388)

`--impostors <m>` draws the tree, pine and bush kits' octahedral impostors from that distance on
in the after mode, in place of the mesh levels that would start there, cross-faded from the level
before; `--impostor-gate <m>` renders the far and elevated poses with every tree from there on at
full detail, as today and as its impostor, and measures FLIP against full detail. The kits switch
at 450 m, beyond the valley; at the benchmark's own 220 m the impostor is nearer full detail than
today's hull. Numbers, stills and cost: [impostors](impostors.md#in-the-vegetation-benchmark).

## Grass that reacts to objects (#590)

Blades bend away from what moves through them, lie flattened behind it and stand back up over a
few seconds, optionally tinted along the trail: a player walking through the meadow, a ball, a
cart. The technique is Jahrmann and Wimmer's, *Responsive Real-Time Grass Rendering for General
3D Scenes* (I3D 2017): a sphere pushes a blade's tip out of it, and a recovery force stands the
blade up again; our blades are already their length-preserving Beziers. Their blades keep their
state from frame to frame; ours are placed again every frame and keep none, so the state lives in
a **trample map**, the top-down render target of interactors faded every frame that Horizon Zero
Dawn's foliage and the many Unity and Unreal "interactive grass" tutorials use, sampled in the
blade's vertex stage. How to drive it: [consumer
integration](consumer-integration.md#grass-that-reacts-to-objects-590).

- **Interactors.** `World::set_grass_interactors(&[GrassInteractor])`, set every frame they move:
  spheres (`GrassInteractor::sphere`) and capsules (`capsule`, an upright body or a lying log) in
  world space. The consumer owns where they are; the engine owns the map and the bend. Each is
  resolved on the CPU against the ground under its lower end (the grass tiles' heights and slope
  there, `GrassStore::ground_at`), so the map holds heights above the ground; those that reach no
  grass (their underside above the tallest blade) or lie outside the window are left out, and a
  frame stamps the 16 nearest the eye (`MAX_GRASS_INTERACTORS`).
- **The map** (`grass/trample.rs`, `renderer/trample.rs`, `grass_trample.wgsl`). A square of
  `GrassView::trample_extent` metres around the eye (64, 48 and 32 m at `HIGH`, `MEDIUM` and
  `LOW`) in `trample_texels` texels a side (256, 160 and 96: 25–33 cm), `Rgba16Float`, on a
  toroidal window: world texel `w` lives in slot `w mod n`, so the window follows the eye without
  moving what it holds, and texels it newly covers start at rest. Per texel: the push's direction
  on the ground (away from the interactor's axis), the crush (how high above the ground its
  underside reached, the deepest of a pass while the texel was touched within a second) and the
  age since the last touch. Each frame a compute pass in the grass's pass (before the placement)
  writes the next map from the last: ages advance by whole 1/32 s steps of the scene's clock
  (exact in half floats, so recovery does not depend on the frame rate; the rest carries over),
  then the deepest interactor over the texel's centre stamps it.
- **The bend** (`grass_trample_draw.wgsl`'s `grass_trample_at`). A blade reads the map at its root (bilinear,
  the sampler repeating as the window wraps) and is laid at `acos(crush / h)` from upright, so its
  tip stays under the interactor's underside, rising with `smoothstep(0, recovery, age)` over its
  species' `GrassSpecies::recovery` (meadow 4 s, short grass 1.5 s, tall dry stalks 9 s); a lean
  of 0.6 rad or more takes the push's direction over from the blade's own lean and wind, a
  lighter one mixes them. Where the pushes cancel (under the axis) a blade lies along its own
  facing. The Bezier keeps its length as for any lean. A laid blade loses its canopy darkening
  (its neighbours lie flat too) and takes `GrassSpecies::trail_tint` by how flat it lies (lighter
  and warmer by default: laid grass shows its undersides and sheen, a lawn's stripes; `Vec3::ONE`
  for none). Temporal anti-aliasing shapes the frame before's blade with the same bend.
- **Nothing tramples, nothing costs.** The map is made with the first interactor over the
  viewport's grass and dropped once nothing has touched it for longer than every species'
  recovery. Only while it exists do the blades draw through their trample variant: a module of
  their own (`renderer/trample.rs`'s `trample_source`, as `taa.rs` builds the motion module)
  with `grass_trample_draw.wgsl` appended and the bend inserted into `grass_vertex`. Without it
  they draw through `grass.wgsl` as it was, so the frame is the frame of before, at its cost (a
  uniform branch in the one shader cost 0.4–2.4 % of the grass at `HIGH`: measured, and left).
  Warm-ups compile both variants. `tests/grass_trample.rs` compares the frames byte for byte;
  `grass_field`'s stills with no interactors are those of `main` (one still differs by the same
  pixel or two between runs of `main` itself: two blades' depths tie, and the atomic appends
  order them differently from run to run, which also made `tests/grass.rs`'s still-frame
  check fail now and then on this GPU; the lists keep one order since #413).
- **WebGL 2.** three-lighting's `GrassField` does the same (`grass-trample.ts`):
  `setInteractors`, then `stamp(renderer, time)` after `update` renders the next map from the last
  into a half-float render target (two, ping-ponged; `EXT_color_buffer_float`, which the lane's
  temporal anti-aliasing needs too), and the blades draw through `GRASS_TRAMPLE` variants of their
  materials that fetch it, while it exists (the plain ones compile to the program of before; the
  trample ones compile on the first contact, a hitch the mirror's warm-up does not cover yet). A
  mirrored world's
  interactors cross when they change (`grassInteractors`) and `WorldMirror.prepare` stamps them
  at the scene's time; the species' `recovery` and `trailTint` and the view's `trampleExtent`
  and `trampleTexels` cross with them. Its contacts, window and stamp are checked against the
  reference's frames (worst texel 1.5·10⁻⁵ off).

`cargo run --release --example grass_field -- --trample [--time]` rolls a ball of 1.2 m across
the meadow at 4 m/s, seen from 4 m up, every frame at 30 Hz, and keeps four stills;
`GRASS_TRAMPLE=1 node examples/grass_web/run.mjs` renders the same sequence on WebGL 2 and
compares the stills (2.1 mean steps, 7 % of pixels over 8: the pose's near blades and wind; the
recovered still differs as much). Native above, WebGL 2 below where both are shown:

| 1.5 s | 3 s (WebGL 2 below) | 5 s (WebGL 2 below) | 9 s |
| --- | --- | --- | --- |
| ![](vegetation/trample.t1.5.native.jpg) | ![](vegetation/trample.t3.0.native.jpg) ![](vegetation/trample.t3.0.web.jpg) | ![](vegetation/trample.t5.0.native.jpg) ![](vegetation/trample.t5.0.web.jpg) | ![](vegetation/trample.t9.0.native.jpg) |

The trail is the ball's width, laid along and away from its path and lighter; at 5 s its far end
is back up and its near end rising; at 9 s the meadow is as it was.

Cost (RTX 3060 Ti, 2026-12-18, 1920×1080, `HIGH`: 177 thousand near and 202 thousand far
blades; the frame with the trail fresh behind the ball against the same frame once the map is
dropped, 7 alternating rounds of 60 frames natively and 30 on WebGL 2, under the GPU lease; only
the desktop's apps beside it):

| | frame, trail fresh: fastest (spread) | frame without a map: fastest (spread) | trample, medians |
| --- | --- | --- | --- |
| native (Vulkan) | 4.251 ms (0.012) | 4.192 ms (0.019) | +0.061 ms; the grass's compute pass 0.547 against 0.544 ms |
| WebGL 2 (Chromium, ANGLE on Vulkan) | 6.253 ms (0.027) | 6.089 ms (0.026) | +0.164 ms |

The stamp itself is a few microseconds (65 536 texels: the grass's compute pass moves by 3 µs);
the rest is each blade vertex's fetch and bend in the trample variant. Without interactors the
grass costs what it did on `main` (`grass_field --time --no-scatter`, `scripts/gpu-timing.sh ab
--rounds 3` against `main`'s build, grass GPU ms, fastest of each side with the spread; clean):

| Pose | View | `main` | this change |
| --- | --- | --- | --- |
| meadow | high | 2.363 (0.040) | 2.391 (0.009) |
| meadow | medium | 1.053 (0.006) | 1.054 (0.004) |
| meadow | low | 0.466 (0.001) | 0.467 (0.001) |
| close | high | 2.749 (0.011) | 2.752 (0.005) |
| close | medium | 1.364 (0.002) | 1.358 (0.002) |
| close | low | 0.705 (0.001) | 0.704 (0.001) |
| elevated | high | 0.733 (0.005) | 0.736 (0.000) |
| elevated | medium | 0.280 (0.000) | 0.280 (0.001) |
| elevated | low | 0.061 (0.002) | 0.062 (0.001) |

Limits: the scatter's flowers and stones (#368) do not react (they stand in the trail; their
instance rows would need the same fetch); the push leads away from the axis, so a trail lies
outwards rather than along the motion (a velocity per interactor would lay it along); at most 16
interactors a frame, within the window; the map's 25 cm texels blur a narrow foot to a soft
patch; the frame before's blade under temporal anti-aliasing is bent by this frame's map, so a
blade crushed this frame has a motion vector of its stand-up, not of its fall (a frame's
ghost at most).

## WebGL 2 (three-lighting, #304)

WebGL 2 has no compute shaders, so three-lighting's `GrassField` splits the placement in two
([API](consumer-integration.md#procedural-grass-298)):

- **On the CPU**, per 8 m square of each tile (the squares `prepare` culls), what does not
  depend on the eye: the same lattice, levels, ranks, coverage, edge noise, clumps, heights,
  facing, lean, tone and dryness as `grass::place`, in f32 where it decides a blade's cell and
  root (`placeGrass` is the reference itself in JavaScript, `grass-place.js`). A square keeps its
  blades in the order of their *share*, rank over cover (the share the coverage keeps there, its
  clumps, #340) × tuft: a blade is kept where the distance's share of blades
  (`grass::distance_density`) is at least its own, so every eye keeps a prefix of that order, and
  thinning with distance is drawing fewer of them. A square draws the
  prefix its nearest point keeps and places more (the blades between what it has and twice what
  it needs, appended in order) only when the camera comes close enough to need them; receding, it
  lets them go, and out of view for `keepFrames` (120) it frees them. A square still being
  placed draws what it has, a coarser thinning of itself.
- **Off the main thread** (#333): the placing runs in a small pool of module workers
  (`grass-worker.js`; `workers`, by default a quarter of the cores, 1 to 4), which keep a copy of
  each tile (sent once, transferred) and the noise and clump lattices of the squares they placed
  last. Every update orders the squares in view nearest first, a square ahead in the camera's
  heading (where it went since the last update, else where it looks) counting as up to 30 %
  nearer, and the workers take the next squares from that queue as each job comes back, between
  updates too, two jobs a worker (one running, one waiting). A job places a band of each of up to
  16 squares' shares, about 8 192 blades in all and at most that many a square, so far squares
  share a message and a near square fills in over a few jobs. The bands come back packed (the
  36-byte blades) in transferred arrays, which the next `update` appends and three.js uploads, so
  the main thread only culls, appends, uploads and draws. A square keeps its blades over a page or
  a few that never grow, each its own mesh, so a blade is uploaded once (a grown array is a new
  buffer three.js uploads whole). Jobs still waiting whose squares all left the view are cancelled
  (a running one finishes, and its blades are kept); bands of a square freed, a tile removed or
  species changed meanwhile are dropped. Where workers are unavailable (`workers: 0`, no
  `Worker`, or one failing to load, say a bundler that left the module out: the field warns
  once), the main thread places within `budgetMs` (4 ms) an update, each square's job resumable
  row by row and no larger than the budget can append.
- **On the GPU**, per blade vertex: the rest of `grass_place.wgsl` (the share against the
  distance's at the blade's own distance, the frustum, growing in, the far fade, the 1.2 px width
  floor, the wind's bend from the gust field, the near-to-far morph, at render-engine's stored
  precision) and all of `grass.wgsl`, lit once per vertex by three-lighting's own lit shading
  (`litLighting` in a vertex stage: sun and moon, point and spot lights, one sun-shadow lookup
  shared by the transmitted lobe, ambient, the environment or the sky's light, then the fog).
  A blade the vertex shader does not keep collapses before any lighting. Each square is one
  instanced draw (36 bytes a blade) of 15-vertex blades within `lodDistance` and 7-vertex ones
  beyond, which fold onto the same shape there. About half of a square's drawn blades are ones
  the shader drops, so the port lets twice `maxBlades` be drawn. Beyond that a list thins evenly
  (#341), as a lower `density` would: every square draws the prefix its nearest point keeps at
  that density and the shader keeps and widens its blades by it (`GrassWork.thin`), so a capped
  field covers the ground as before, only with fewer, wider blades; it used to cut each square's
  count without widening, and capped grass gave way to bare ground (mmorpg's Eastdown sat at the
  near cap).

`cargo run --release --example grass_field -- --time` renders a synthetic meadow (8 × 8 tiles of
32 m; meadow, short and tall dry grass and a clearing; Bevy's atmosphere and `Wind::default()`,
1920×1080) natively from three poses at each view and exports the scene; `node
examples/grass_web/run.mjs` renders the same frames on WebGL 2, compares them with the native
ones and times both. RTX 3060 Ti, 2026-12-08, Vulkan natively and Chromium 159 on ANGLE's Vulkan;
grass GPU ms: the frame with it minus the frame without, medians of 7 alternating rounds of 30
frames (other sessions were building on the machine). Blades: native, those placed (kept);
WebGL 2, those drawn (instances), of which the shader keeps the ones native keeps.

| Pose | View | grass GPU ms native → WebGL 2 | frame native → WebGL 2 | blades native (near / far) | drawn WebGL 2 (near / far) | WebGL 2 against native: mean steps, pixels > 8 steps |
| --- | --- | --- | --- | --- | --- | --- |
| meadow | high | 2.11 → 3.54 | 3.18 → 4.64 | 171 142 / 208 113 | 549 893 / 259 271 | 0.64, 2.2 % |
| meadow | medium | 0.97 → 1.88 | 2.04 → 2.98 | 58 467 / 89 620 | 263 452 / 120 004 | 0.41, 1.3 % |
| meadow | low | 0.45 → 0.88 | 1.52 → 1.98 | 13 165 / 27 337 | 121 908 / 47 552 | 0.22, 0.6 % |
| close | high | 2.47 → 3.97 | 3.48 → 5.01 | 182 416 / 208 328 | 425 163 / 269 699 | 1.41, 4.6 % |
| close | medium | 1.29 → 1.87 | 2.30 → 2.92 | 65 304 / 89 294 | 193 552 / 118 525 | 1.13, 3.5 % |
| close | low | 0.71 → 0.96 | 1.71 → 2.01 | 18 034 / 26 968 | 78 720 / 43 361 | 0.83, 2.4 % |
| elevated | high | 0.65 → 0.85 | 1.89 → 2.13 | 0 / 144 916 | 0 / 240 468 | 0.06, 0.2 % |
| elevated | medium | 0.25 → 0.32 | 1.50 → 1.59 | 0 / 41 216 | 0 / 75 967 | 0.02, 0.1 % |
| elevated | low | 0.05 → 0.04 | 1.30 → 1.32 | 0 / 5 133 | 0 / 13 457 | 0.00, 0.0 % |

On WebGL 2 the grass costs 1.35–2× its native GPU time near the ground (more blades drawn: the
prefix a square keeps at its nearest point, every blade of a square the frustum cuts; and the
lighting through ANGLE) and up to 1.3× from above; the frames are within 0.0–1.4 steps of the
native ones on average, the differences being single near blades, whose sway phases are stored
at 10 and 11 bits. Placed in workers (#333), the frames draw the same blades, with the same
differences against the native ones.

The main thread, steady (nothing to place): `update` 0.0–0.1 ms (the browser's timer resolution),
`update` and the frame's render 0.4–1.8 ms.

Under temporal anti-aliasing (#360, `GRASS_AA=taa`: `Lighting.temporalAntiAliasing`, each shot
settled for 64 still frames) the blades write motion vectors, shaping each vertex a second time
with the frame before's tilt and eye. Against the 4× MSAA frame, one alternated round each under
the GPU timing lease (clean), RTX 3060 Ti, Chromium 159 on ANGLE's Vulkan, grass GPU ms (frame):

| Pose | View | 4× MSAA | TAA |
| --- | --- | --- | --- |
| meadow | high | 3.77 (4.87) | 4.21 (5.17) |
| meadow | medium | 1.95 (3.04) | 1.97 (2.92) |
| meadow | low | 0.89 (1.99) | 0.81 (1.77) |
| close | high | 3.58 (4.62) | 3.97 (4.89) |
| close | medium | 1.89 (2.93) | 1.88 (2.80) |
| close | low | 0.95 (1.99) | 0.80 (1.71) |
| elevated | high | 0.84 (2.12) | 0.76 (1.84) |
| elevated | medium | 0.32 (1.60) | 0.26 (1.34) |
| elevated | low | 0.05 (1.33) | 0.04 (1.13) |

The frame without the grass is 0.1–0.2 ms cheaper under TAA (the single-sampled main pass and the
resolve against the 4× MSAA pass); the densest grass costs 0.4 ms more, its vertices shaped twice.

### Scatter on WebGL 2 (#369)

three-lighting's `GrassField` scatters the same plants as render-engine's compute pass
([API](consumer-integration.md#procedural-grass-298)), split at the eye as the blades are:

- **In the workers**, per 8 m square beside its blades (a second kind of square in the same
  queue, nearest and ahead first, and the same jobs): what does not depend on the eye, the
  candidate's cell on its species' nested lattice and rank, the channel's coverage, the drift
  (`clump_cover` on the drift lattice), the grass species' lushness, the cover, the placement (turn,
  slope `align`, lean, scale, sink) and tint (`scatter-place.js`, in f32 where it decides a
  plant's cell; `placeScatter` is `grass::scatter` itself in JavaScript). A square keeps its
  plants, 96 bytes each on the CPU, in the order of their share (rank over cover): a plant is kept
  where the distance's share of the view (`scatterDensity`, falling with the distance squared
  beyond `near`, faded over the last quarter of the species' reach) is at least its own. It places
  more only as the camera comes closer and lets them go as it recedes, as the blades do.
- **Each update**, on the main thread: every plant of a square in view up to its nearest point's
  share, kept at its own distance (`plantDraws`: the threshold, its dither fade over the last
  tenth, its level and cross-fade), its levels' sphere inside the frustum, writes an instance (its
  model matrix, tint and fade) for each part of its level, and of the next while they cross-fade
  at the complementary fade, into the list of its species and level, shared by an `InstancedMesh`
  per part (three.js uploads only what the frame wrote). A still view writes nothing. Over
  `GrassView.maxScatter` instances the plants thin evenly, as a lower `scatterDensity` would: a
  histogram of the share at which each plant would go picks the largest that fits, every species
  alike (`work.scatter.thin`).
- **Drawing**: the kit's `LitMaterial`s as they are (opaque, masked or alpha-to-coverage, with
  translucency, card fade and wind), made with `instanceFade` so each placement dithers in and out
  (#277), the tint as the instance colour; no shadows, as natively. Under temporal anti-aliasing a
  placement stands still (`userData.stillInstances`: the frame before's matrix is the instance's
  own, though the lists are written again in another order as the eye moves), moving only in the
  wind.

`grass_field` scatters yellow and white flowers (a stem and a head near, one merged mesh beyond
12 m, swaying) through the meadow's channel and stones (two levels) around the clearing. Natively
against WebGL 2 (`node examples/grass_web/run.mjs`), RTX 3060 Ti, 2026-12-09, Vulkan natively and
Chromium 159 on ANGLE's Vulkan, the runs with and without the scatter (`--no-scatter`,
`GRASS_SCATTER=0`) one after the other under one GPU timing lease (clean); pixels the scatter
changes: those more than 8 steps from the frame without it.

| Pose | View | instances native / WebGL 2 | scatter GPU ms native / WebGL 2 | pixels the scatter changes native / WebGL 2 (overlap) | WebGL 2 against native there: mean steps, > 8 steps |
| --- | --- | --- | --- | --- | --- |
| meadow | high | 287 / 287 | +0.05 / +0.02 | 11 270 / 11 267 (97.3 %) | 1.19, 3.8 % |
| meadow | medium | 202 / 202 | +0.04 / +0.03 | 8 701 / 8 684 (98.5 %) | 0.61, 1.7 % |
| meadow | low | 117 / 117 | +0.03 / +0.03 | 5 682 / 5 678 (99.5 %) | 0.18, 0.5 % |
| close | high | 1 213 / 1 213 | +0.09 / +0.03 | 102 639 / 102 704 (96.8 %) | 1.65, 6.8 % |
| close | medium | 853 / 853 | +0.08 / +0.03 | 46 566 / 46 637 (95.1 %) | 2.41, 10.1 % |
| close | low | 541 / 541 | +0.06 / +0.01 | 16 258 / 16 223 (94.1 %) | 3.05, 12.9 % |
| elevated | high | 21 / 21 | +0.02 / +0.01 | 325 / 326 (99.1 %) | 0.14, 0.9 % |
| elevated | medium | 18 / 18 | +0.02 / +0.00 | 269 / 268 (99.6 %) | 0.09, 0.7 % |
| elevated | low | 13 / 13 | +0.02 / +0.01 | 198 / 197 (99.5 %) | 0.08, 0.5 % |

Both draw the same instances in every frame, and the scatter's pixels agree as closely as the
blades around them do (the differences are the blades in front of the plants and their sway
phases, below); the whole frames stay within 0.0–1.9 steps of the native ones, as without the
scatter. Native (left) and WebGL 2 (right), `close`, `HIGH`:

![close, native and WebGL 2](vegetation/scatter-webgl2-close.jpg)

The GPU cost is the medians' difference of two separate runs, so within their noise: a few
hundredths of a millisecond either way. The main thread pays for the instances: steady, `update`
takes 0.1–0.2 ms (0.0–0.1 without); moving, it writes them every frame, the walk's median 0.3 →
1.0 ms at `HIGH`, 0.3 → 0.6 at `MEDIUM`, 0.2 → 0.4 at `LOW` and the flight's 0.5 → 0.9 at
`HIGH` (Bun alone: 0.23 ms a frame writing about 1 000 plants of 3 700 kept, 0.04 culling the
squares). A cold view fills as soon as before (0.62 against 0.59 s at `HIGH`).

### Placing off the main thread (#333)

`run.mjs` then times the placing as a page's frame loop meets it: 60 frames a second of wall time,
the frame rendered every frame and the page yielding between frames, so the workers' answers come
in as they would. Per view, from cold (every square freed): the time until every square in each
pose's view has what its nearest point keeps, the camera still; then a walk (5 m/s) and a flight
(15 m/s, 4 m higher) from the meadow pose for 10 s, counting after the first second the squares
in view still short of blades each frame. Before: three-lighting as on `main` at `2a55ba8`, placing on
the main thread within `budgetMs` (4 ms; `GRASS_PACKAGE`). After: 4 workers (16 cores), before the
squares kept their blades in pages (a third round with the pages, below, is within these). RTX 3060 Ti,
Chromium 159 on ANGLE's Vulkan, 2026-12-08, the machine loaded by other sessions (load 25–45 on 16
cores); two alternating rounds each, both shown.

| View | Pose | new view filled, before → after (s) |
| --- | --- | --- |
| high | meadow | 11.35, 10.44 → 0.84, 0.91 |
| high | close | 7.36, 7.71 → 0.67, 0.71 |
| high | elevated | 2.67, 2.67 → 0.30, 0.24 |
| medium | meadow | 4.42, 4.30 → 0.49, 0.39 |
| medium | close | 3.50, 3.52 → 0.45, 0.35 |
| medium | elevated | 0.97, 0.95 → 0.09, 0.11 |
| low | meadow | 1.70, 1.65 → 0.27, 0.25 |
| low | close | 1.34, 1.37 → 0.14, 0.32 |
| low | elevated | 0.20, 0.22 → 0.04, 0.08 |

| View | Move | squares waiting per frame, median of in view (mean share): before → after | `update` ms median / p95: before → after | frame CPU ms median / p95: before → after | blades kept at the end: before → after |
| --- | --- | --- | --- | --- | --- |
| high | walk | 189, 188 of 191 (99 %) → 4, 4 (2 %) | 4.4 / 6.7, 4.4 / 7.4 → 0.8 / 2.6, 0.9 / 3.7 | 5.6 / 8.7, 5.4 / 9.1 → 3.4 / 8.1, 3.8 / 9.8 | 350 000, 440 000 → 1 240 000, 1 232 000 |
| high | flight | 169, 169 of 170 (100 %) → 8, 8 (6–7 %) | 4.4 / 7.2, 4.4 / 6.9 → 1.4 / 4.2, 1.3 / 3.8 | 5.4 / 9.5, 5.4 / 8.3 → 5.2 / 13.1, 4.6 / 10.9 | 223 000, 221 000 → 1 643 000, 1 645 000 |
| medium | walk | 110, 109 of 114 (94–96 %) → 3, 3 (3 %) | 4.3 / 6.4, 4.4 / 7.6 → 0.5 / 3.1, 0.5 / 2.5 | 5.4 / 7.9, 5.4 / 8.8 → 2.5 / 7.4, 2.2 / 6.0 | 546 000, 588 000 → 657 000, 662 000 |
| medium | flight | 111, 111 of 112 (99 %) → 6, 8 (7 %, 24 %) | 4.3 / 7.7, 4.3 / 6.8 → 0.9 / 3.5, 0.8 / 4.4 | 5.2 / 8.9, 5.3 / 8.1 → 4.3 / 10.4, 2.8 / 12.7 | 237 000, 222 000 → 983 000, 1 009 000 |
| low | walk | 0, 0 of 57 (11–12 %) → 2, 3 (3 %, 11 %) | 4.2 / 6.7, 4.2 / 6.6 → 0.4 / 2.1, 0.3 / 3.9 | 5.1 / 8.6, 5.1 / 8.5 → 2.2 / 6.3, 1.5 / 17.4 | 298 000, 297 000 → 281 000, 288 000 |
| low | flight | 53, 53 of 56 (88–90 %) → 4, 6 (9 %, 18 %) | 4.3 / 6.7, 4.3 / 6.4 → 0.6 / 3.4, 0.4 / 4.8 | 5.3 / 8.1, 5.3 / 7.8 → 2.9 / 7.6, 1.8 / 15.3 | 283 000, 285 000 → 514 000, 516 000 |

A new view fills 6–15× sooner, and in motion the field keeps up: a few squares at the edge of
the view wait (those just come into it or nearer than last frame) instead of nearly all, and the
squares hold 3–7× the blades on the move. The main thread's `update` falls from the 4 ms budget
to under 1.5 ms (median), appending the bands (0.1–0.8 ms) and culling, and the frame's CPU by
1–3 ms. Its p95 rises by up to 4 ms while a view fills: three.js uploads the appended blades
(bufferSubData, and a new page's buffer when a square fills one) at ten times the old rate.
Where a frame budget is tight, `budgetMs` caps the appending per update. Four workers placed the
meadow pose's 1.04 million blades in 0.84–0.91 s and the close pose's 1.28 million in 0.67–0.71 s,
1.1–1.9 million blades a second, about 2–3 µs a blade on each worker of the loaded machine (the
main thread took 1.7–2.4 µs). With the pages, a third round: new views at `HIGH` filled in
1.01 / 0.74 / 0.27 s, 2–8 % of the squares waited in motion, `update` 0.4–1.2 ms (median).

Memory: 36 bytes a kept blade on the GPU and as much in JavaScript (three keeps the arrays to
append to), 45 MB each for the `HIGH` walk's 1.24 million blades, plus the pages' spare room (a
new page has room for what its square should still get, at most 4× what it will have); each worker keeps a copy of
the tiles (here 64 tiles of 33² samples, 0.5 MB) and the lattices of its last 64 squares (up to
about 4 MB).

### Each square's own lattices (#594)

A worker keeps a square's lattices (its noise and clump grids per species) under the square's
key, `partKey(tile, part)` in `grass-place.ts`: the tile's handle times `MAX_TILE_PARTS` (the
8 × 8 parts `tileParts` cuts a tile into at most) plus the part. The field and its workers both
key by it. The key used to be the handle times 16. A tile of 64 m has 64 parts, so a part past
the sixteenth shared its key with a part of the tile handled after it. A worker that placed one
of them placed the other on the wrong square's clumps and noise, with about a third fewer blades
and other clumps there. How many squares were hit depended on which worker got which jobs, so it
changed from run to run and grew as the camera moved and placed new squares. render-engine's
tests used one tile or tiles of 16 parts and never saw it. worldgen's 64 m tiles did. In its
review view (`green hills`, `?view=-60,-176,215,-25`), after the player walked 6 m backwards, the
square under the camera held 24 170 blades placed on the workers, where the main thread places
33 807 for the same threshold. Bare ground showed between the blades, dark in the tree's shade
and pale in the sun, and that read as the WebGL 2 lane shading its grass darker and hiding the
trail. The grass's shading was not at fault. Where the field is placed alike (the player
standing at the view), the near field's mean colour on the two lanes agrees within 3 %, both
drawn unlit and lit as usual.
`grass.test.js`'s "a worker keeps the squares of neighbouring large tiles apart" places two
64 m tiles on one worker and on the main thread, and the two place the same blades. Before the
fix, 3 100 of 28 189 blades differed.

worldgen's review view on both lanes (WebGPU left, WebGL 2 right; worldgen `8f3c419`, this
three-lighting swapped into its `node_modules`, the page built clean; 1280 × 720, Chromium on
ANGLE's Vulkan). The player walked 6 m backwards through the meadow, and the stills are taken
0.2 s and 10 s after it stopped. The noon still is `?hour=12` at the view, the player standing.

| | before | after |
| --- | --- | --- |
| trail, 0.2 s | ![trail at 0.2 s before](vegetation/lanes-594.trail-0.2s.before.jpg) | ![trail at 0.2 s after](vegetation/lanes-594.trail-0.2s.after.jpg) |
| trail, 10 s | ![trail at 10 s before](vegetation/lanes-594.trail-10s.before.jpg) | ![trail at 10 s after](vegetation/lanes-594.trail-10s.after.jpg) |
| noon, sunlit | ![noon before](vegetation/lanes-594.noon.before.jpg) | ![noon after](vegetation/lanes-594.noon.after.jpg) |

The trail at 0.2 s, cropped (before above, after below; WebGPU left). Before the fix, bare ground
shows on WebGL 2 where WebGPU draws a full sward. After it, both lanes draw the same sward and the
same laid trail: ![trail crop](vegetation/lanes-594.trail-crop.jpg)

Cost: the fix changes a key, not the work. At the walked view the WebGL 2 field now draws the
blades the placement keeps there, 319 000–325 000 instead of 307 000–310 000 (3–5 % more). The
frame's wall time (the lane's `measure`: 240 renders of the frame, each read back) was 7.7 ms at
best before and after (two alternating rounds of two each, all under the GPU timing lease;
before 7.7–18.4 ms, after 7.7–19.5 ms). The machine's CPU was loaded (load 6–8). The GPU ran
only the desktop's apps.

### worldgen's river route (#333)

worldgen's flight (`apps/web-three/scripts/river-route.py`, WebGL 2 lane, worldgen `a0951f9`
with this three-lighting's grass files swapped into its `node_modules` for the run, the WebGPU
lane not built), Chromium 159 at 1920×1080, the same machine and load. As the script runs it,
the frame rate uncapped and one route frame a frame, the 30 s route flew at 1.9–2× real time
before and 2.8–3.5× after; with the script's two frame-rate flags dropped, at 60 Hz.

| | uncapped, before (3 runs) → after (3 runs, the last with the pages) | 60 Hz, before → after (with the pages) |
| --- | --- | --- |
| flight CPU ms p50 / p95 | 7.2–7.5 / 9.8–11.0 → 2.7–3.2 / 9.7–10.6 | 7.3 / 10.6 → 5.1 / 11.6 |
| flight's longest frame (ms) | 55–117 → 132 (290–398 before the pages) | 103 → 137 |
| squares in view still short of blades: median (mean share) | 68 of 69 (84 %) → 52–60 of 69 (63–67 %) | 68 of 69 (89 %) → 59 of 69 (67 %) |
| a still's view filled (s): `low`, `downstream`, `water`, `grass`, `rock`, `landscape` | 5.7–5.8, 15.2–16.4, 10.2–12.1, 21.4–25.1, 15.1–20.4, 13.5–17.0 → 0.8–0.9, 2.3–4.7, 1.8–2.9, 4.1–5.9, 3.2–4.5, 3.5–4.1 | 12.0, 30.8, 20.6, 43.2, 36.0, 30.7 → 1.4, 3.1, 2.5, 4.4, 3.8, 3.7 |

A still's view fills 3–10× sooner, and the flight's main-thread CPU falls by 2–5 ms (p50).
In motion the field catches up where the route slows (at its end 0–5 of 40–50 squares wait
after, 24–34 before, at 60 Hz), but over its fast middle the four workers are busy throughout
and most squares still trail what their nearest point keeps, a coarser thinning of itself;
`workers` raises the pool where cores are free. The squares' growing arrays made the flight's
worst frames longer at first (1 581 grown arrays, 1.1 GB of new buffers in 12 s): the pages
bring them back to the before runs' range.

## Against the references

| | kodiakwhale | Ghost of Tsushima | Here |
| --- | --- | --- | --- |
| Blades | modelled tufts | GPU Bezier blades | GPU Bezier blades, tapered and arched |
| Density and LOD | chunks, low-detail swap | 15/7-vertex morph, distance thinning | 15/7-vertex morph, continuous thinning with width compensation, no band |
| Clumping | — | noise clumps (height, colour, facing) | Voronoi clumps (height, tone, outward lean, tufts); low coverage grows whole clumps with bare ground between (#340) |
| Colour | palette over noise | per-type parameters, clump colour, lighter tips | root-to-tip, sunlit tips yellow-green, tone at three scales, dry patches and single dry blades, broad blades |
| Normals | turned up | rounded, blended to the terrain's with distance | rounded, blended to each clump's dome near and the ground's with distance |
| Volume | darker clump interiors | darker depths, lighter tips, translucency, sheen | canopy depth occlusion and sun shade by cover, sunlit tips, Kajiya–Kay sheen, translucency and forward scatter |
| Edge-on blades | — | turned to the camera | turned up to 30° to the camera |
| Wind | scrolling noise bends and tints | scrolled 2-D Perlin + sine bob | advected 2-D gusts + per-blade sway and flick, gust brightening |
| Far distance | lower-detail models | terrain texture | terrain coloured by `ground_color` |
| Trees | clump normals, shadow proxies, edge-on fade, interior shade | — | kit card crowns (grown twig clusters, whorled conifer sprays), three individuals a species; translucency, alpha-to-coverage, edge-on fade, branch and leaf wind (`_WIND`), cross-fades; crown-volume normals by distance, interior shade, the sun through the crown (glowing rim, dark core), leaf sheen, shadow proxies: crown hulls in the last cascade, the next level's cards before it (#342) |

Remaining deficiencies, with their follow-ups:

- **Trees are still where the gap is largest**, though no crown is a blob any more. A species'
  three individuals differ in height, lean and branching and sway branch by branch
  (asset-tooling#987). The broadleaf trees are grown (asset-tooling#1015, simplified by #1020,
  re-pinned by #331): branches by space colonization with bark to their tips, carrying fuller
  twig clusters of true-size leaves in fresher greens, sky through every crown and no opaque
  core. The conifers are rebuilt (asset-tooling#1016, #331): spruces and firs in drooping whorls
  carrying fishbone sprig sprays with gaps between the whorls and the trunk showing through,
  Scots pines grown into needle pads on trunks that are not ruler-straight, their bark grey at
  the foot and orange above; no shells. Both kits carry normal maps (asset-tooling#1023,
  re-pinned by #351): bark relief per bark cell, every painted leaf tilted, folded at its midrib,
  cupped and quilted between its veins, pine needles rolled, on top of the crown-shaped card
  normals; their crowns darker inside with warmer rims, and each piece's crown ellipsoid in its
  descriptor. Main-pass fragments unchanged; the downloads grow to 13.3 MB (trees) and 16.1 MB
  (pines), mostly tangents. Left: the forks are crude; the bushes, old growth and deadwood have no
  normal maps yet (asset-tooling#1023's remainder); the sapling keeps its old cored crown; distant Scots pines read a little
  leafy; the windswept pine's `lod2` hull breaks up (beyond 220 m only); impostors past the last
  LOD are asset-tooling#1013's third slice and #319, baked LOD normals asset-tooling#1024. Cut-out
  crowns no longer shade what stands behind them: the masked depth prepass (#327). The nature kit's bushes have no `_WIND` yet
  and bend whole. Edge-on cards fade out (#299, `CardFade::FOLIAGE`,
  [foliage](foliage.md#edge-on-card-fade-299)). Crowns light as one mass (#342,
  [foliage](foliage.md#crown-volume-342)): a lit and a shaded side, a darker interior, a sheen on
  the sunlit side, a rim that glows against a low sun over a dark core, and cheaper shadows in the
  far cascades. Left there: a crown is an ellipsoid (the kits declare each piece's), which
  suits a broadleaf's dome better than a spruce's cone: its lowest, widest whorls count as under
  the crown. Beyond 61 m the hull shadows let no light through where cut-out cards did (a
  solid blob under a birch seen from 25 m up), and a crown crossing 61 m changes from card to
  hull self-shadowing over the cascades' blend. Measured natively only: three-lighting has the same terms
  (`LitMaterial({ foliageVolume })`, checked by its test), but this benchmark has no WebGL 2 page.
- **Shimmer is higher** than the card grass's at every pose (table): far more blade detail is on
  screen than the cards' sparse tufts, and the after trees' alpha-to-coverage and dither
  cross-fades move under sub-pixel motion too. A blade is never narrower than 1.2 px, so
  distant blades do not alias below a pixel; temporal anti-aliasing (Ghost of Tsushima has it)
  is the usual cure and the engine has none.
- **Grass casts no shadows** (the canopy's occlusion and sun shade stand in, #341, and the
  consumer darkens the ground under dense grass, worldgen#163), is not in the SSAO prepass or the
  water reflections. Its flowers, ferns and stones (#368) cast none either.
  Casting the near blades into the nearest cascade was weighed for #341 and left out: it would
  draw the near list a second time (40–130 thousand blades of 15 vertices at `HIGH`, a third to
  a half of the grass's 0.9–1.5 ms, over the 10 % budget), and the blades, lit once per vertex,
  would sample it only at 8 points along their length, so blade-thin shadows would crawl across
  them as the wind moves the casters; the canopy shade carries the darkening it would give.
- **On WebGL 2 the main thread places the blades** ([below](#webgl-2-three-lighting-304)): a
  field fills in over a few seconds when it first appears or the camera turns to ground it freed,
  and a camera running towards dense grass at `GrassView::HIGH` outpaces the placement (squares
  then draw a coarser thinning of themselves until they catch up). A worker or a
  transform-feedback pass could take it off the main thread; not done.
- **Measured on one GPU** (RTX 3060 Ti). The low and medium views keep the grass at
  0.01–1.06 ms there; the GTX 1660 and 680M targets of the quality profiles are unmeasured.
- The synthetic valley's terrain keeps its fixture's periodic relief (terraces in the far
  views), and the ground is vertex colours with a procedural detail texture, not the game's
  layered ground.

