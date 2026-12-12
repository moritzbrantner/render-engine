# Octahedral impostors (#388)

Slice 1 of #319: render-engine draws the octahedral impostors asset-tooling bakes as the last level
of its tree, pine and bush kits (asset-tooling#1060, its `docs/impostors.md`; Ryan Brucks,
*Octahedral Impostors*, 2018). How a consumer drives it: [consumer
integration](consumer-integration.md#octahedral-impostors-388).

## The atlas

`octahedral-impostor-v1`: `frames × frames` orthographic views of the piece over its bounding
sphere, frame `(col, row)` (row 0 at the top) seen along a direction on the upper hemisphere
(`hemi-octahedral`, trees and bushes) or the whole sphere (`octahedral`), the frame's right
`normalize(+Y × view)` and up `view × right`. Three maps: the albedo with the coverage in alpha
(`baseColorTexture`), the normal in the piece's frame with the depth in alpha (`normalTexture`,
`0.5 + dot(p − centre, view) / (2 · radius)`) and the translucency in red with the roughness in
green (`metallicRoughnessTexture`, half size). The layout is in the material's
`extras.octahedralImpostor` and the descriptor's `impostor`; the kit reader reads either
(`scene::impostor`, `Piece::impostor`; three-lighting's `impostorLayout`, `Kit.impostor`) and
replaces the glTF's four fallback quads by the card (`OctahedralImpostor::card`).

## Drawing it

`src/impostor.rs` is the CPU reference; `lit.wgsl`'s octahedral impostors section and
three-lighting's `impostor.ts` follow it, and `tests/impostor.rs` and
`packages/three-lighting/impostor.test.js` hold the GPU to it.

- **The card.** Per instance, a quad through the sphere's centre facing the camera, as large as
  the sphere's silhouette there (the tangent cone's radius). The card mesh's four corners sit on
  the sphere's box, so culling, the GPU-driven path and the shadow cascades' culling see the whole
  sphere; the vertex shader places them from their UVs. A mirroring instance winds it the other
  way, as its pipelines expect.
- **The frames.** The view from the camera to the sphere's centre, in the instance's frame, has a
  place on the grid (the inverse of the bake's rule; a view from below a hemi-octahedral atlas
  takes its horizon). The three frames of the grid triangle it lies in are blended by their
  barycentric weights (Brucks), so the weights move continuously as the camera moves.
- **Parallax.** Each frame is sampled where the fragment's ray meets the plane through the centre
  across that frame's view, then twice more where it meets the plane its depth there gives. The
  three are blended by their coverage (premultiplied): albedo, normal, translucency, roughness
  and the surface point.
- **Cut-out.** Masked at the material's cutoff or alpha to coverage (opaque and blended impostors
  cut out at 0.5), in the masked depth prepass (#327) and its shading alike; under TAA
  alpha-to-coverage impostors keep a fragment with the probability of its coverage (#356).
- **Shading.** At the surface point the blend found, with the blended normal through the
  instance's normal matrix, through `shade` and `lit_radiance` like any lit material: sun, sky,
  point and spot lights, fog and height fog, cloud shadows (#374), translucency scaled per texel
  by the map's red (#274, bark stays dark), a crown volume (#342) on the surface point, SSAO.
- **Shadows.** In the shadow maps the card faces the light (its viewer recovered from the shadow
  view's projection, a point light's or the sun's direction) and cuts out by the coverage seen
  from there. The lit pass looks the sun's shadow up no deeper than that card: a light-facing
  disc would otherwise shadow the far half of its own crown as no crown with gaps does; other
  casters still shadow it and the crown volume shades its far side.
- **Wind and fades.** The wind's main bend sways the card from the instance's origin and the
  fragments sample the card unbent, so the picture sways with it; the kits' impostors carry no
  branch or leaf motion (`presets::foliage`). `Appearance::fade` dithers it like any level (#277),
  so it cross-fades from the last mesh level.
- **Motion.** Under TAA the card's corner goes through the frame before's model.

Without an impostor the frames are byte-identical: the branches are on the material's flag, in the
lit, masked depth, SSAO prepass and shadow entry points, and `cargo run --release --manifest-path
oracle/Cargo.toml -- --no-timing --no-three` writes every deterministic engine image of the oracle
byte for byte as `main` does (64 of 74; the 10 particle captures differ run to run on `main` too).

An odd grid has a centre frame looking straight up. Its right axis is +X and its up axis
is −Z, following the baker. The colour and shadow passes use that basis. Tests compare
both silhouettes with the original ellipsoid and check off-centre UVs against the bake.

The Rust and JavaScript parallax references prepare the frame once per ray and read depth
once per refinement. The `impostor-parallax-native` and `impostor-parallax-js` work checks count both across 4, 15 and
32 frames per side and 0, 2, 16 and 32 refinements. Run
`cargo run --release --example impostor_rays` and, after `bun run build`,
`node scripts/bench-impostor-rays.mjs` to time the two references on 4,096 rays.
To time a lit card and its shadow on the GPU, build the release impostor test first, then run
`bash scripts/gpu-timing.sh run -- cargo test --release --test impostor time_impostor_frame -- --ignored --nocapture`.

## How close to full detail

### At the kits' switch (`kit_review`)

`cargo run --release --example kit_review -- target/kits/<kit> --level impostor [--coverage]
[--supersample 2]` draws each piece's impostor where the high and low tiers switch to it (450 m for
the trees and pines, 240 m for the bushes, 1080p and 720p at the descriptor's 60°, 15° up, three
sides) and a quarter of that (`x4`), against full detail drawn by the engine, beside the `lod2` hull
it replaces at the same views. FLIP mean over the pieces (range), the hull's, and how many pieces
the impostor is the nearer:

| Kit | Pieces | Materials | Switch high: impostor (range) | `lod2` | Impostor nearer | Switch low: impostor / `lod2` | `x4`: impostor / `lod2` (nearer) | Blender gate |
| --- | ---: | --- | --- | ---: | ---: | --- | --- | ---: |
| `greyhaven-trees` | 24 | as shipped | 0.0356 (0.0116–0.0600) | 0.0433 | 16 | 0.0415 / 0.0510 | 0.0701 / 0.0929 (24) | 0.037 |
| | | alpha to coverage | 0.0345 (0.0096–0.0605) | 0.0409 | 16 | 0.0419 / 0.0493 | 0.0728 / 0.0924 (23) | |
| `greyhaven-pines` | 30 | as shipped | 0.0635 (0.0069–0.1028) | 0.0684 | 15 | 0.0634 / 0.0702 | 0.0638 / 0.0811 (25) | 0.026 |
| | | alpha to coverage | 0.0630 (0.0061–0.1015) | 0.0653 | 16 | 0.0616 / 0.0656 | 0.0632 / 0.0795 (26) | |
| `woodland-bushes` | 12 | as shipped | 0.0245 (0.0168–0.0316) | 0.0447 | 12 | 0.0265 / 0.0558 | 0.0339 / 0.1086 (12) | 0.032 |
| | | alpha to coverage | 0.0265 (0.0156–0.0332) | 0.0425 | 12 | 0.0278 / 0.0517 | 0.0361 / 0.1038 (12) | |


The trees and bushes land on asset-tooling's Blender gate (trees 0.037, pines 0.026, bushes 0.032
mean). The pines do not, and neither does the hull: at 450 m the engine's full detail loses most
of its needle cards to the 4× MSAA cut-out (sub-pixel sprigs cover no sample), where Cycles
averages them into a soft crown, so the impostor, which keeps the crown, is compared with a
thinner tree than the bake's reference. Rendered 2× larger each way and box-filtered down
(`--supersample 2`, 16 coverage samples a pixel), full detail keeps more of its sprigs: on six
conifers (spruce, spruce giant, silver fir giant, Scots pine, pole spruce, young spruce; alpha to
coverage) the impostor's FLIP at the high switch falls from 0.083 to 0.051 (the hull's from 0.090
to 0.062, the silhouettes' overlap from 0.05 to 0.24), and at `x4` from 0.078 to 0.074. The rest
of the gap to Blender's 0.026 is the engine's own shading of full detail (translucent, self-shadowed
sprigs) against the impostor's baked normals; Blender scores both with one flat shading.

![The oak, the spruce and the hazel at the switch](impostors/switch.jpg)

*Full detail, the impostor and the `lod2` hull at the high tier's switch, three sides, pixel for
pixel enlarged (`kit_review --level impostor --coverage`).*

### In the vegetation benchmark

The benchmark's valley ends 330 m from its far pose, short of the kits' 450 m. `vegetation
--impostor-gate 220` draws every tree from 220 m on (where the benchmark switches to `lod2`) at
full detail, as today and as its impostor, and measures FLIP against full detail over the pixels
those trees cover:

| Pose | Trees from 220 m | Pixels | Today (`lod2`) | Impostor |
| --- | ---: | ---: | ---: | ---: |
| far | 232 | 102 791 | 0.288 | 0.239 |
| elevated | 34 | 5 582 | 0.374 | 0.320 |

Over the whole frame: far 0.0224 → 0.0170, elevated 0.0033 → 0.0022. At 220 m a 20 m tree is
about 100 px high at the benchmark's 50° on 1080p, three times its 32 px frames, so the impostor is
magnified and its crowns read as soft masses without the leaf clumps of full detail; the conifers
keep their tiers. Nearer than the kits' switch the impostor is still closer to full detail than the
hull (the `x4` row above).

![Far pose from 220 m: full detail, today's hull, the impostor](impostors/far.jpg)

### Cost

`bash scripts/gpu-timing.sh ab --rounds 3` of `vegetation --mode after --time --pose <pose>` without
and with `--impostors 220` (RTX 3060 Ti, 1080p, 4× MSAA; GPU ms, fastest of each side and the
spread over the rounds):

| Pose | Trees from 220 m | Frame: `lod2` → impostor | Shadows | Lit opaque part | Fragments per pixel |
| --- | ---: | --- | --- | --- | --- |
| woodland | none in view | 4.850 (±0.03) → 4.852 (±0.03) | 1.616 → 1.619 | 2.123 → 2.124 | 1.22 → 1.22 |
| far | 232 | 2.701 (±0.011) → 2.877 (±0.007) | 0.381 → 0.454 | 1.550 → 1.648 | 1.08 → 0.94 |

The woodland run was clean; the far one CONTAMINATED (another agent's app on the GPU), its
rounds within 0.011 ms. An impostor pixel costs more than a hull pixel (three frames, two parallax
steps, 15 texture reads) but the impostors cover fewer pixels than the hulls (fragments per pixel
1.08 → 0.94) and draw 2 triangles where a hull draws 300 to 600. The first build sampled the
blend in the shadow maps too (far +0.34 ms, shadows +0.24 ms); a shadow needs neither blend nor
parallax, so the shadow cut-out now reads the frame nearest the light's view once (shadows
+0.07 ms).

The runtime work check runs the WGSL frame selection and projection with counted atlas
reads. On both atlas layouts, with directional and perspective views, each fragment used
15 reads for full shading, nine for coverage and one for the shadow at 4, 15 and 32 frames
per side. A UV-dependent atlas checks the projected hit and blended coverage against the
Rust reference. The image tests exercise the actual sampled textures and render passes.
[Work check](../tests/work/impostor.rs)

`cargo run --release --example impostor_rays` also times the complete CPU projections
from 4,096 view and ray pairs. On a Ryzen 7 5700X, medians of 15 batches ranged from
262 to 271 ns per ray for the three blended frames with two depth refinements and 65 to
68 ns for the nearest-frame shadow across the same layouts and sizes.

The impostor code is a branch of the lit shader, not a pipeline variant: no new pipelines, but
every lit, masked, prepass and shadow pipeline carries it. On lavapipe a pipeline's compiled code
grew with it (`tests/warm_up.rs` under TAA: 3.6 → 4.5 GB resident for the same pipelines). The
warm-up tests used to compile `Warmup::ALL`, every variant crossed with every other, which took
lavapipe past 5 GB a test on `main` already; they now warm up several kinds of draw crossed
(1.0–1.7 GB a test, the whole binary 6.4 GB at two threads). If the compile cost shows on real
drivers (startup, #371), the impostor could move to pipelines of its own.


## Not yet

- `greyhaven-nature` and `greyhaven-old-growth` still ship the crossed planes; their bake swaps
  to `buildKitImpostor` now that the engine draws impostors (asset-tooling).
- No pixel depth offset: the card writes the depth of its plane through the centre, so a crown
  can cut into terrain rising behind it. #382's depth offset would carry over.
- The vegetation benchmark switches to impostors only under `--impostors <m>`; the kits' own
  switch (450 m) lies beyond its valley.
