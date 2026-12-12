# Foliage

Rendering features for grass, bushes and tree canopies, part of the owner's render plan for
mmorpg's Greyhaven (testbed: mmorpg's forest ruins showcase, mmorpg#1693; budget: the whole frame
within 16.7 ms at 1080p on an RTX 3060 Ti on the high profile, medium and low at their 60/30 fps
targets). Each one is opt-in per material; off, frames are unchanged.

## Back-face normals (#278)

A double-sided material's back faces shade with `StandardMaterial::back_face_normals`:

| Mode | Back face | Bevy |
| --- | --- | --- |
| `Flip` (default) | vertex normal negated, or with a normal map its tangent-space normal | `double_sided: true` |
| `Keep` | the authored normal and normal map as on the front | `double_sided: false`, `cull_mode: None` |
| `Mirror` | the vertex normal reflected through the face's plane (geometric normal from screen derivatives); a normal map applies unchanged around it | none |

Grass and leaf cards from asset kits point their normals up or out of the plant so they shade
like the ground or a rounded canopy. Flipped, those normals point down or inwards on half the
faces, which then render nearly black (worldgen#125 drew both windings with single-sided
materials to avoid it). `Keep` shades both faces alike; `Mirror` keeps a bent normal's lean but
turns its part across the card towards each face's viewer, for cards with normals partly along
the face. Front faces and single-sided materials are never changed. Water materials ignore it.

Parity: the oracle's `foliage_cards_keep` and `foliage_cards_flip` (backlit grass tufts with
upward normals) against Bevy and three-lighting (`LitMaterial({ doubleSided: true,
backFaceNormals: 'keep' })`); `Mirror` has no Bevy counterpart and is checked in
`tests/back_face_normals.rs` and `packages/three-lighting/back-face.test.js`.

Cost: none measurable. `Keep` removes a branch; `Mirror` adds two derivatives, a cross and a dot
per fragment on double-sided materials only. Every quality profile shades it the same.

## Wind (#273)

Grass, bushes and canopies move in the wind in every pass that draws them: the lit pass, the
shadow maps (sun cascades, spot and point lights), the SSAO depth and normal prepass and the water
reflections, so shadows and contact occlusion move with the leaves.

- The viewport's wind: `Viewport::set_wind(Some(Wind { direction, strength, gust_strength,
  gust_spacing, gust_speed }))` (direction on the ground plane; strength 0 calm, 1 a fresh breeze;
  gusts: local patches about `gust_spacing` metres across, two octaves of value noise drifting
  downwind at `gust_speed` and changing shape as they go, #298; `wind::gust` is their reference).
  `None`, the default, draws every material still. The clock is `Scene::time`; keep it running
  rather than wrapping it.
- A material's response: `StandardMaterial::wind = Some(FoliageWind { sway, height, branch,
  flutter, weights })`, amplitudes in metres at strength 1. The main bend leans the plant from its
  instance's origin downwind by `sway × (height over the origin / height)²` and keeps each
  vertex's distance from the origin (it bends, never stretches); a slow sway and each plant's own
  phase (from its origin) keep a field from moving in lockstep. Branches bob at a mid frequency
  (`branch`), leaves flutter along their normal (`flutter`).
- Weights: `WindWeights::Height` (default) takes the branch and leaf weights from the height too,
  for grass and cards without authoring. Trees carry the asset-side hierarchy (trunk weight 0,
  branch tips 1) per vertex: `WindWeights::Attribute` (#312) reads it from its own attribute,
  `MeshData::wind`, and leaves `COLOR_0` a tint; `WindWeights::VertexColor` reads it from
  `COLOR_0`, which is then data and no longer tints the base colour (its alpha still does).
  `FoliageWind::grass(h)` and `FoliageWind::tree(h)` (attribute weights) are starting points.
- The attribute's contract: glTF `_WIND`, VEC4 of UNSIGNED_BYTE, normalized, one per vertex:
  the branch weight, the leaf flutter weight, a phase offset (0 to 1, desynchronising branches)
  and a spare byte, as asset-tooling's tree kits write it (asset-tooling#987). On the GPU it is
  four more bytes in the surface vertex stream (location 7, `Unorm8x4`); a mesh without it reads
  zeros and moves on the main bend alone, and compact meshes have none (`add_compact_mesh`
  refuses a mesh with it). The kit reader, `render-engine-kits` (#347), reads it into
  `MeshData::wind`.

`wind::displace` is the CPU reference of `lit.wgsl`'s `wind_displace` and three-lighting's
`windDisplace` (`tests/wind.rs` and `wind.test.js` check both against the same vectors). Normals
are not bent. Culling bounds are not grown: keep the displacement within the mesh's bounds'
margin, or the plant may be culled a little early at the frustum's edge.

An opaque material in the wind casts its shadow through the material-reading caster pipeline a
masked one uses (the opaque one reads positions only, #174). Compact (quantized) meshes take
their row's origin, not the mesh's: wind is meant for plain and skinned meshes.

three-lighting: `lighting.wind = { direction: [x, z], strength, gustStrength, gustSpacing,
gustSpeed }` with `lighting.time`, and `new LitMaterial({ wind: { sway, height, branch, flutter,
weights: 'height' | 'vertexColor' | 'attribute' } })` (`grassWind(h)`, `treeWind(h)`); the main
pass and the cascade, spot and point shadows move alike. `'attribute'` reads the geometry's
`_wind` attribute (GLTFLoader's name for `_WIND`; normalized `Uint8Array`, 4 a vertex), zero where
it has none. Its unsupported SSAO has nothing to move.

No Bevy counterpart: the oracle's scenarios still pass unchanged (frames without wind are
byte-identical), and `tests/wind.rs` checks that still air changes nothing, that wind moves the
lit pass and a shadow whose caster is out of view, and that the SSAO prepass moves along; and,
for `Attribute`, that a card moves in all three exactly as the same card with those weights in
its colour under `VertexColor` while keeping its tint, and stays on the main bend without the
attribute. `wind.test.js` checks the same on WebGL 2.

A partial three-lighting wind takes the default breeze strength of 0.5. Set `gustStrength: 0`
(`Wind::gust_strength` in Rust) for a steady breeze. The foliage still bends and flutters
while its vertex shader skips both gust-noise octaves. The separate gust field remains
available to consumers such as procedural grass.

On Bun 1.4.5, the steady-wind CPU reference went from 2.17–2.27 to 0.64–0.69 µs per
vertex across five alternating runs of `scripts/bench-foliage-wind.ts`. Gusting wind went
from 2.15–2.22 to 1.65–1.71 µs. Both produced identical displacement sums before and
after. The low-profile GPU meadow also produced byte-identical images in both modes.
Three steady-wind runs took 0.798–0.801 ms before and 0.794–0.799 ms after on the
RTX 3060 Ti. The ranges overlap and GNOME Control Center shared the GPU.

Cost, `cargo run --release --example foliage -- --wind` (30 000 grass tufts and 60 trees with
9 600 leaf cards at 1920×1080, RTX 3060 Ti, median GPU ms over 300 frames):

| Profile | Still | Wind | Shadow passes still → wind |
| --- | --- | --- | --- |
| low | 0.755 | 0.757 | 0.046 → 0.044 |
| medium | 1.056 | 1.057 | 0.223 → 0.222 |
| high | 1.224 | 1.264 | 0.373 → 0.410 |

The vertex term is a few dozen ALU operations; on high the opaque grass's shadows taking the
material-reading caster pipeline add about 0.04 ms.

## Translucency (#274)

Under a low sun, backlit leaves read as dark cut-outs. `StandardMaterial::translucency =
Some(Translucency { diffuse_transmission, thickness, forward_scatter, forward_scatter_exponent })`
gives a material Bevy's diffuse transmission: the front's diffuse colour keeps
`1 − diffuse_transmission`, and a second Lambertian lobe facing away from the surface, `thickness`
behind it, takes the base colour times `diffuse_transmission`. That lobe is lit by every light
(sun, moon, point and spot lights, through both light assignments), the ambient and the
environment's diffuse light, and shadowed from where it lies (Bevy's `TransmittedShadowReceiver`):
leaves behind a wall or deeper in a crown stay dark through their backs too. The forward scatter
(not Bevy's; 0 keeps its lobe) multiplies the sun's transmitted light by
`1 + forward_scatter · max(−V·L, 0)^exponent`, the glow of leaves seen against the sun.
`Translucency::default()` is leaf-like (0.4 through 5 mm), `Translucency::FOLIAGE` adds a forward
scatter of 2 at exponent 8. Without it, or at zero transmission, frames are byte-identical.

Parity: the oracle's `foliage_translucency` (a backlit hedge, part of it shaded by a wall, with a
point light) against Bevy (FLIP 0.0000 / p99 0.0004) and three-lighting
(`LitMaterial({ translucency: true | { diffuseTransmission, thickness, forwardScatter,
forwardScatterExponent } })`, 0.0000 / 0.0009); `tests/translucency.rs` checks the forward
scatter and that both light assignments transmit alike.

Cost, `cargo run --release --example translucency` (24 000 leaf cards in 300 bushes, four point
lights, 1920×1080, RTX 3060 Ti, median GPU ms; none / transmission / foliage): low 0.425 / 0.454 /
0.455, medium 0.531 / 0.585 / 0.586, high 0.605 / 0.660 / 0.662. The lobe costs a second shadow
lookup per light on translucent fragments only.

## Edge-on card fade (#299)

Leaf and grass cards turned edge-on to the camera show as hard slivers and lines.
`StandardMaterial::card_fade = Some(CardFade { start, end })` fades an alpha-masked or
alpha-to-coverage card out as it turns away (kodiakwhale's view-angle fade): it keeps all of its
coverage while the |cos| between its face and the view is above `start` and none below `end`,
`smoothstep` between. The face is the triangle's own, from the position's screen derivatives, not
the authored normal, which foliage kits bend out of the crown. Masked cards erode (alpha times the
fade before the cut-off), alpha-to-coverage cards drop samples, the SSAO prepass cuts out alike.
Shadows are seen from the light and keep the whole card. Opaque, blended and water materials
ignore it; without it frames are byte-identical. `CardFade::FOLIAGE` (the default) keeps a card
whole down to about 70° from facing the camera and drops it at about 84°.

No Bevy counterpart: `tests/card_fade.rs` checks that a card facing the camera or at 60° draws
exactly as without the fade, that one at 87° is gone and one at 78.5° covers less (masked and
alpha-to-coverage), and that the edge-on card keeps its shadow; three-lighting
(`LitMaterial({ cardFade: true | { start, end } })`, `cardFadeCoverage`) is checked the same way in
headless Chromium (`card-fade.test.js`).

The vegetation benchmark's trees use it (`examples/vegetation.rs`, `docs/vegetation.md`): it changes
0.1–0.9 % of each pose's pixels (the thin needle and leaf streaks along the crowns) for 0.04–0.05 ms
of GPU time on the woodland and forest-edge poses (7.90 → 7.94 and 9.49 → 9.54 ms, RTX 3060 Ti,
1080p).

## Crown volume (#342)

A crown of leaf cards lights as many separate sheets: every card by its own normal, the inner ones
as bright as the outer ones under the sky, each glowing alike against a low sun. Asset kits bake
some of the crown into the cards (normals bent out of the crown, `COLOR_0` occlusion); the engine
adds the rest at runtime. `StandardMaterial::foliage_volume = Some(FoliageVolume { centre, radii,
.. })` gives a material the ellipsoid its leaves fill, in the mesh's own frame (it moves, turns and
scales with each instance), and four terms from it:

- **Crown normals.** The shading normal leans towards the ellipsoid's normal at the fragment, by a
  share from `near_share` at the camera to `far_share` at `far` metres (smoothly): near leaves keep
  their own lean, far crowns light as one mass with a lit and a shaded side. A normal map's slopes
  off the vertex normal stay on top as detail (asset-tooling#1023's leaf normals), and the detail
  normals of #314 go on after. Back faces take the same crown normal, whichever face is seen.
  Beyond the shell the share fades out (from 1.2 to 1.8 radii), so a trunk under a crown keeps
  its own normals.
- **Interior shade.** The indirect light (the sky's environment light, the ambient light, in front
  and through the leaves) falls off with the depth into the ellipsoid, to `1 − interior_shade` at
  its centre, on top of any occlusion the kit bakes.
- **The sun through the crown.** The sun's way through the ellipsoid to the fragment, in radii,
  sets an optical depth `density × path`. The leaves' transmitted light (`Translucency`, #274)
  falls off by it: against a low sun the rim, a short way from the sunward shell, glows, and the
  core does not. The sunlit front takes `self_shadow` of it, softening the sun deep in the crown and
  on its far side on top of the shadow maps.
- **Leaf sheen.** A broad GGX lobe of the sun on the crown's normal (`sheen`, a linear RGB
  reflectance, at `sheen_roughness`, tinted by the leaf's hue: its base colour over its largest
  channel): a crown's sunlit side takes the soft highlight of many waxy leaves facing about the
  same way, green-gold where an untinted lobe turned the tops grey.

Only the sun goes through the crown and gives a sheen; point, spot and moon light reach the leaves
as without. The SSAO prepass writes the crown-leaned normal. `FoliageVolume::crown(centre, radii)`
carries the vegetation benchmark's tuning and `FoliageVolume::from_bounds(min, max)` fits the
ellipsoid inscribed in a box: a kit piece's leaves' bounds,
where its kit declares no `crown` (asset-tooling#1023 declares one per tree and pine piece:
`center` and `radii` in the piece's frame, the benchmark reads them).
`FoliageVolume::{gradient, depth, share, light_path}` are the CPU reference. Like the wind, it is
meant for plain meshes: a compact mesh's rows carry a quantized frame. Water and unlit materials
ignore it; without it frames are byte-identical.

Shadow proxies for crowns use what the engine has (`ShadowCasting`, #185). The benchmark's leaf
cards cast into the three nearest sun cascades only (`sun_cascades: 3`), and the trunk casts the
kit's coarsest level, its crown hull (`lod2`), into the last (`proxies`, 61 to 150 m with the
default four): crowns that far shade the ground and themselves as one solid mass, cheaply and
without the sparkle of cut-out cards in coarse texels. Into the cascade before it (25 to 61 m)
the full detail casts the next level's cards and bark (`lod1`), about a third of the triangles,
so the dappled shadows the game camera looks down on stay; hulls there turned them into heavy
blobs.

Cost, the vegetation benchmark's ten poses at 1920×1080 on an RTX 3060 Ti, fastest of three
alternated rounds under the timing lease ([vegetation](vegetation.md#cost)): the crown's shading
adds 0.03–0.09 ms to the lit pass, and the proxies take 0.07–0.56 ms (16–33 %) off the shadow
passes. So the frames end up to 0.42 ms cheaper than without either (0.02 ms dearer on the far
pose). Every quality profile shades it the same.

No Bevy counterpart: `tests/foliage_volume.rs` checks the reference geometry and, on the GPU, that
crown normals give a crown a lit and a shaded side, that its core is darker under indirect light
while its shell is not, that against the sun its rim keeps more of its glow than its core, that the
sheen brightens the sunlit side and that the crown turns, moves and scales with the instance;
three-lighting (`LitMaterial({ foliageVolume: { centre, radii, ... } })`, `crownFromBounds`,
`CROWN_DEFAULTS`) is checked the same way in headless Chromium (`foliage-volume.test.js`).
