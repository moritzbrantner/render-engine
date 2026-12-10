# Layered rock and ground (#393)

asset-tooling builds scatter-scale natural stone two ways (its `docs/limestone-rocks.md`, "Layered
surface trial"). A **baked** kit ships each piece with its own texture atlas. A **layered** kit
ships the same meshes without UVs or tangents, with per-vertex masks, over one shared library of
tiling materials, and leaves the blend to the game. The owner chose layered for rocks, scree,
cliffs and river stones (asset-tooling#567, its `docs/kit-standard.md#baked-or-layered-surfaces`):
ten baked stone kits take about 120 MB of texture memory, ten layered ones the library's 5.3 MB
once, and weathering costs no extra textures. The layered kit's own doc says it waits for a
game's blend shader. This is that shader: `StandardMaterial::layered`, its CPU reference, the
kit reader's support and the three-lighting port. #319's slice 3.

```rust
use render_engine::{layered::*, material::*};

let limestone = SurfaceLayer {
    normal: Some(limestone_normal),               // tangent-space, Rgba8Unorm, repeating
    ..SurfaceLayer::new(limestone_color, 2.7)     // sRGB, repeating; metres per repeat
};
let moss = SurfaceLayer::new(moss_color, 1.6);
let soil = SurfaceLayer::new(soil_color, 2.0);
world.add_material(&StandardMaterial {
    layered: Some(LayeredSurface {
        overlays: [
            // Moss by the green mask, through the weathering's threshold.
            Some(Overlay { layer: moss, cover: Cover {
                threshold: Some(Threshold { start: 0.25, width: 0.3 }),
                amount: 0.9,
                ..Cover::mask(Channel::G)
            } }),
            Some(Overlay { layer: soil, cover: Cover::mask(Channel::R) }),
            // Moss on gentle north-facing slopes too, without a mask.
            Some(Overlay { layer: moss, cover: Cover {
                mask: None, threshold: None, amount: 0.6,
                slope: Some(Slope { facing: 0.6, softness: 0.15 }),
                aspect: Some(Aspect { direction: Vec2::new(0.0, -1.0), facing: 0.2, softness: 0.2 }),
            } }),
        ],
        cavity: Some(Cavity { mask: Channel::A, strength: 1.0, color: Vec3::new(0.18, 0.17, 0.16) }),
        ..LayeredSurface::new(limestone)          // the instance's frame, sharpness 4, skip 0.05
    }),
    ..StandardMaterial::default()
});
```

The mesh carries the masks in `MeshData::surface_mask` (glTF `_SURFACE_MASK`, four normalized
bytes a vertex), or the material reads them from its `surface_mask_texture`
(`LayerMasks::Texture`, a terrain's splat map at `surface_mask_channel`). A material without
`layered` draws exactly as before: the oracle's engine images are byte-identical to main's.

## The blend

`LayeredSurface::shares(mask, normal)` is the CPU reference; `lit.wgsl`'s
`sample_material_layered` and three-lighting's `LIT_LAYERED` compute the same.

- **The base layer** lies everywhere.
- **Overlays**, up to three, are laid on in order. Each covers its `Cover::weight` of everything
  below it, so the later one wins where both cover:
  `amount × mask × slope × aspect`, each factor in [0, 1].
  - `mask`: a channel of the masks, as it is or through a `Threshold`
    (`smoothstep(start, start + width, m)`). Weathering is a threshold: asset-tooling's light,
    medium and heavy are moss thresholds of 0.6, 0.25 and 0, which grow and shrink the moss on
    upward faces without new textures.
  - `Slope`: by the world up component of the vertex normal (moss on tops, soil on gentle
    slopes).
  - `Aspect`: by the cosine between the vertex normal and a horizontal compass direction (moss
    on north faces).
- **Shares.** Each layer's share of the colour, roughness and normal is what is left of it after
  the overlays above it. They always sum to 1: an overlay of weight `w` takes `w`, and everything
  below keeps `1 − w` of its share. This is the chain of mixes asset-tooling's reference blend
  writes (`tests/layered_surface.rs` checks the two agree).
- **The cavity** darkens the blended colour towards `Cavity::color` (a multiplier) by
  `strength × mask`, at most fully.

The vertex colour and `base_color` tint the result. `metallic` and `reflectance` stay the
material's, and the layers' `perceptual_roughness` set the roughness.

## Projection and normals

Each layer is read triplanar, by the projections of #263's world mapping, with no UVs and no
tangents:

- **Frame.** `LayerProjection::Object`, the default, uses the instance's frame, so the strata
  move, turn and scale with the rock, as asset-tooling's reference blend does ("triplanar in
  object space"). `World` is continuous across instances, for terrain and walls built of pieces.
- **Weights.** Each projection weighs `|n|^sharpness` of the normal in that frame. Projections
  below `skip_below` are not read.
- **Normals.** A layer's normal map turns along each projection's u and v on the surface, with
  the map's +Y towards decreasing v, glTF's frame (#355). The slopes are blended by the layers'
  shares, and a layer without a map counts as flat. Moss over limestone therefore smooths the
  limestone's relief where it covers.
- **Skipped reads.** Layers with a share below 0.002 are not read. A layer identical to an
  earlier one (the kit's grass overlay is its moss) is read once, with the summed share.

The shading normal is the world-mapped one (`Nw` and `Nt.z`, as #263's), so back faces of
double-sided pieces (the kit's are) flip like any world-mapped material's. Detail normals, moss
and wetness (#314) apply on top. A layered material's detail normal is world-mapped by the base
layer's tile and the layers' sharpness.

## Texture slots

A fragment stage holds at most 16 sampled textures on WebGPU, and the lit pass's are full: the
mist grid, six frame textures (shadow maps, environment cubes, point shadows, the
transmittance LUT, the SSAO), and the material's nine slots. So a layered material takes no new
layout, pipeline or slots. Its layers sit in the material's own slots, and none of the texture
flags is set, so no other path reads them.

| Slot | Usually | Layered |
| --- | --- | --- |
| 0 | base colour | base layer's colour |
| 1 | emissive | overlay 1's colour |
| 2 | metallic-roughness | overlay 1's normal map |
| 3 | occlusion | overlay 2's colour |
| 4 | normal map | base layer's normal map |
| 5 | wear mask | overlay 2's normal map |
| 6 | detail normal | overlay 3's normal map, unless the material has a detail normal |
| 7 | surface mask | the mask texture (`LayerMasks::Texture`), and #314's masks |
| 8 | depth map | overlay 3's colour |

A layered material therefore reads none of its own maps (base colour, emissive,
metallic-roughness, occlusion, normal map, wear, depth map) and no `Sampling`. Layers have a
scalar roughness: per-layer ORM maps would need slots the stage does not have. A detail normal
takes the third overlay's normal map's slot, and that map is then not read.

The masks reach the GPU in the 4 bytes of the surface stream the wind weights use (`_WIND`,
#312), so a mesh has one or the other, never both. Vertex streams, vertex kinds and their
pipelines are unchanged. The lit vertex stage hands them to the fragment in one more
interpolant.

## Other passes

- **Shadows.** Layered stone is opaque, so its shadows are the opaque casters' and read no
  material.
- **SSAO prepass** (#232). Writes the layered normal, without surface detail, as for any
  material.
- **Masked depth prepass** (#327) and **cut-outs**. These read only the alpha, which for a
  layered material is the vertex colour's and `base_color`'s.
- **Water reflections** (#228) and **temporal anti-aliasing** (#356). Both shade through the same
  lit entry points. The motion variant moves the frame before's world position one location up
  (`taa::motion_source`).
- **three-lighting** on WebGL 2. `LitMaterial({ layered })`, the geometry's `_surface_mask`
  attribute (three's GLTFLoader names `_SURFACE_MASK` so) and `surfaceMaskTexture` for texture
  masks; `layerShares` is the same CPU reference.

## asset-tooling's kits

`render-engine-kits` reads `_SURFACE_MASK` into `MeshData::surface_mask`. `Kit::surface_block`
reads the descriptor's `surface` block: the pieces' material, the channels (R soil, G moss,
B grass, A cavity), the library entry, each layer's `tileMetres` and the weathering levels.
`Loader::layered_surface(world, kit, "medium")` uploads the library's textures once (from its
glTF materials `surface.limestone`, `surface.moss`, `surface.soil`) and builds the blend:

- **The base** is the layer no channel names (limestone).
- **Moss** covers by G through the weathering's threshold (ramp 0.3, at most 0.9).
- **Soil** covers by R.
- **The grass layer** covers by B, or moss where the library has no grass, as the reference
  does.
- **The cavities** darken by A × the weathering's strength towards (0.18, 0.17, 0.16).

The blend's order, ramp, cover and cavity colour are prose in the descriptor's `blend` and in
`SURFACE_WEATHERING`'s doc. The reader holds them as constants (`layered::MOSS_WIDTH`,
`MOSS_AMOUNT`, `CAVITY_COLOR`).

```rust
let surface = loader.layered_surface(&mut world, &kit, "medium")?.expect("a layered kit");
let block = kit.surface_block().unwrap();
for level in &mut rock.levels {
    level.set_layered(&mut world, &block.material, surface);
}
```

three-lighting's `kits` has `surfaceBlock(descriptor)` and
`kitLayeredSurface(block, weathering, library)`. Both readers are checked against
`kits/tests/fixtures/layered-kit/`, written by `make-layered-kit.py`.

## Evidence

`examples/layered_rocks` puts the limestone kit, baked and layered, on the Greyhaven-like scatter
of asset-tooling's trial page: the same 258 rocks from the same generator, each at the level its
distance selects. It renders them from the page's cameras: the Greyhaven game camera (12 m,
0.42 rad pitch, 50° FOV) and a 30 m one. Both kits were built locally from asset-tooling `main`
(the layered one is not released):

```sh
# in asset-tooling, with Blender 5.3.0 (its managed release) and the five scans from LFS
ASSET_TOOLING_BLENDER=<blender> bun scripts/build-limestone-rocks.ts --surface layered --out <dir>/layered
ASSET_TOOLING_BLENDER=<blender> bun scripts/build-limestone-rocks.ts --out <dir>/baked
# here
cargo run --release --example layered_rocks -- --baked <dir>/baked/bundle --layered <dir>/layered/bundle
```

Top left baked, top right layered light, bottom left medium, bottom right heavy:

![Game camera](layered-materials/game.jpg)

![30 m camera](layered-materials/mid.jpg)

The layered kit reads as the same stone, with moss on tops and ledges, soil and grass round the
foot, and darker cracks. It loses what asset-tooling's trial found it loses: the sculpt's baked
strata ledges and cracks read flatter, and the per-vertex cavity mask darkens in soft blotches
rather than crisp cracks. Light and heavy differ modestly at the game camera, since the masks
only grow and shrink moss on upward faces. The kit standard's remedy, one small per-piece normal
map, would need a fifth texture in the slots.

**Cost.** `layered_rocks --time` measures at 1920×1080 on an RTX 3060 Ti, with the sun's four
shadow cascades and the sky, RGBA8 textures for both kits, and 300 frames. These are the fastest
of three rounds of `scripts/gpu-timing.sh ab`, which reported no other compute apps (a clean run):

| Camera | Baked frame | Layered frame | Baked main pass | Layered main pass |
| --- | --- | --- | --- | --- |
| Game (12 m) | 1.49 ms | 1.81 ms | 0.86 ms | 1.18 ms |
| 30 m | 1.23 ms | 1.33 ms | 0.63 ms | 0.73 ms |

Each layered fragment reads its base layer's colour and normal map in one to three projections,
plus each overlay that covers it, where the baked kit reads its atlas once at a UV. At the game
camera, rocks fill much of the frame, and the main pass costs about 0.3 ms more. Spread is under
0.01 ms. asset-tooling's WebGL page measured the opposite (0.24 against 0.32 ms), with a blend
that reads only the limestone normal and has no shadows. The weathering levels change only
uniform values; they were not timed one by one.
The layered kit's memory is asset-tooling's own measure: 5.3 MB of library shared by every
layered kit, against 12 MB per baked kit.

## Tests

- **`tests/layered_surface.rs`.** Checks the CPU reference against asset-tooling's chain of
  mixes at every weathering, and writes the committed weights both ports are checked against
  (`tests/fixtures/layered/shares.json`; `LAYERED_FIXTURE=write` after a deliberate change). On
  the GPU, a layered plane draws the colour the reference blends by vertex masks, a mask texture,
  slope and aspect. Its layers stay put on a moved instance in its frame and not in the world's.
  Layer normal maps tilt the surface towards and away from the sun, in both frames, on an
  overlay and on a turned instance. It also draws under SSAO, TAA and with a detail normal.
- **`packages/three-lighting/layered.test.js`.** Runs the same checks on WebGL 2
  (SwiftShader), plus `resolveLayered`'s packing and the kit reading.
- **`kits/tests/layered.rs`.** Covers the fixture kit's masks, block and surface at each
  weathering.

## Not covered

- Hex tiling and macro variation of the layers (#263's `Stochastic`, `MacroVariation`). The
  layers tile plainly; on rocks the triplanar projections break the repeat, but on large
  terrain they would show it.
- Height-based blending between layers, and per-layer ORM maps (no slots left).
- A machine-readable blend in asset-tooling's descriptor: order, ramp width, cover and cavity
  colour are prose there and constants here.
- Adoption in the games (mmorpg#732, worldgen#158) is theirs.
