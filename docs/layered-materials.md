# Layered rock and ground (#393, #549, #550)

asset-tooling builds scatter-scale natural stone two ways (its `docs/limestone-rocks.md`, "Layered
surface trial"). A **baked** kit ships each piece with its own texture atlas. A **layered** kit
ships the same meshes without UVs or tangents, with per-vertex masks, over one shared library of
tiling materials, and leaves the blend to the game. The owner chose layered for rocks, scree,
cliffs and river stones (asset-tooling#567, its `docs/kit-standard.md#baked-or-layered-surfaces`):
ten baked stone kits take about 120 MB of texture memory, ten layered ones the library's 5.3 MB
once, and weathering costs no extra textures. The layered kit's own doc says it waits for a
game's blend shader. This is that shader: `StandardMaterial::layered`, its CPU reference, the
kit reader's support and the three-lighting port. #319's slice 3. Since #549 a surface blends up
to eight layers from two texture arrays, for ground such as worldgen's (grass, forest litter,
gravel, rock, path, mud, sand), and since #550 each layer may take hex tiling against the repeat
([hex tiling per layer](#hex-tiling-per-layer-550)).

```rust
use render_engine::{layered::*, material::*};

// The library: every layer's colour in one 2D texture array, the normal maps in another.
let library = LayerLibrary {
    colors: world.add_texture_array(&[limestone_color, moss_color, soil_color]), // sRGB, one size
    normals: Some(world.add_texture_array(&[limestone_normal])),               // Rgba8Unorm
};
// A layer names its array layers.
let limestone = SurfaceLayer { normal: Some(0), ..SurfaceLayer::new(0, 2.7) }; // metres per repeat
let moss = SurfaceLayer::new(1, 1.6);
let soil = SurfaceLayer::new(2, 2.0);
let surface = LayeredSurface {
    cavity: Some(Cavity { mask: LayerChannel::A, strength: 1.0, color: Vec3::new(0.18, 0.17, 0.16) }),
    ..LayeredSurface::new(library, limestone)    // the instance's frame, sharpness 4, skip 0.05
}
// Moss by the green mask, through the weathering's threshold.
.with(Overlay { layer: moss, cover: Cover {
    threshold: Some(Threshold { start: 0.25, width: 0.3 }),
    amount: 0.9,
    ..Cover::mask(Channel::G)
} })
.with(Overlay { layer: soil, cover: Cover::mask(Channel::R) })
// Moss on gentle north-facing slopes too, without a mask.
.with(Overlay { layer: moss, cover: Cover {
    mask: None, threshold: None, amount: 0.6,
    slope: Some(Slope { facing: 0.6, softness: 0.15 }),
    aspect: Some(Aspect { direction: Vec2::new(0.0, -1.0), facing: 0.2, softness: 0.2 }),
} });
world.add_material(&StandardMaterial { layered: Some(surface), ..StandardMaterial::default() });
```

The mesh carries the masks in `MeshData::surface_mask` (glTF `_SURFACE_MASK`, four normalized
bytes a vertex, channels R–A) and, for overlays past four channels, `MeshData::surface_mask_1`
(`_SURFACE_MASK_1`, channels R1–A1). Or the material reads them from textures
(`LayerMasks::Texture { second }`: its `surface_mask_texture`, a terrain's splat map, and
`second`). A material without `layered` draws exactly as before.

## Limits

| What | Limit |
| --- | --- |
| Layers | 8: the base and up to 7 overlays (`MAX_LAYERS`, `MAX_OVERLAYS`; `LayeredSurface::with` panics on an eighth overlay) |
| Colour array | One 2D texture array (`World::add_texture_array`): every layer the same size, format, mip count and sampler. Colour formats are sRGB (`Rgba8UnormSrgb`, or a filterable compressed one such as BC7 sRGB), repeating, with their own mip chain (the engine generates none) |
| Normal array | A second array, the same rules, its own size: tangent-space maps in `Rgba8Unorm` (OpenGL convention, +Y up). Optional: `normals: None` draws every layer flat |
| Array layers | At most the device's `max_texture_array_layers` (256 on WebGPU's defaults). A layer may name any array layer, and several layers may share one; a layer outside its array panics when the material is added |
| Masks | Two RGBA8 masks: `_SURFACE_MASK` (R–A, in the 4 bytes the wind weights take, so a mesh has one or the other) and `_SURFACE_MASK_1` (R1–A1, a 4-byte stream of its own). Or two mask textures at the surface mask's UV set: the first reads 1 without one, the second 0 |
| Cost by overlap | Layers whose share is below 0.002 are not read, and a layer equal to an earlier one is read once. A hex-tiled layer reads up to three copies in each projection it reads |

worldgen's ground set (asset-tooling's `greyhaven-terrain`: colour 1024² sRGB with mips, normal
512² per layer) is one colour array of seven 1024² layers (about 39 MB with mips in RGBA8) and
one normal array of seven 512² layers (about 10 MB). Seven layers take six overlays: the first mask's four
channels and two of the second's.

Only meshes that set `surface_mask_1` pay for it: they get vertex kinds of their own, with their
own slabs and lazily compiled pipelines (natively, on WebGPU and in the warm-up's
`Warmup::surface_mask_1`), and 4 bytes a vertex. Other meshes' streams, slabs and pipelines are
unchanged; their vertex stages drop the second mask by a pipeline constant (`SURFACE_MASK_1`).
On a mesh without the stream, the second mask reads zero.

## The blend

`LayeredSurface::shares(masks, normal)` is the CPU reference; `lit.wgsl`'s
`sample_material_layered` and three-lighting's `LIT_LAYERED` compute the same.

- **The base layer** lies everywhere.
- **Overlays**, up to seven, are laid on in order. Each covers its `Cover::weight` of everything
  below it, so the later one wins where both cover:
  `amount × mask × slope × aspect`, each factor in [0, 1].
  - `mask`: a channel of either mask (`LayerChannel`; a `Channel` is the first mask's), as it is
    or through a `Threshold` (`smoothstep(start, start + width, m)`). Weathering is a threshold:
    asset-tooling's light, medium and heavy are moss thresholds of 0.6, 0.25 and 0, which grow
    and shrink the moss on upward faces without new textures.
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

## Hex tiling per layer (#550)

Layers repeat strictly on their tile, 2 to 3 m for asset-tooling's terrain set, which shows on
wide ground seen from above. `SurfaceLayer::stochastic` gives a layer #263's hex tiling
([non-repetitive sampling](non-repetitive-sampling.md)), with the same `HexTiling` a sampled
material takes:

```rust
let hex = |seed| Stochastic::Hex(HexTiling { seed, ..HexTiling::default() });
let grass = SurfaceLayer { normal: Some(0), stochastic: hex(1), ..SurfaceLayer::new(0, 2.0) };
let gravel = SurfaceLayer { normal: Some(2), stochastic: hex(3), ..SurfaceLayer::new(2, 1.5) };
let cobbles = SurfaceLayer { normal: Some(5), ..SurfaceLayer::new(5, 2.0) }; // structured: none
```

- **Per layer.** Stochastic layers (grass, forest litter, gravel, rock, sand) take it; structured
  ones (cobbles, planks) keep `Stochastic::None`, whose hex tiling would cut their stones and
  boards. The rotation, lattice scale, weights, exponent, contrast, skip and seed are the layer's
  own. Layers with the same seed and tile share the lattice: give them seeds of their own.
- **The same hex path.** `lit.wgsl`'s `layer_hex` reads each projection the layer reads through
  the lattice `Sampling` uses (`hex_cell`, `hex_turn`, the `pcg3d` hash): the copies of the three
  vertices of the triangle lattice cell its (u, v) falls in, each offset and rotated by the hash
  of its vertex, its projection and the layer's seed, read with `textureSampleGrad` at the turned
  derivatives. Each copy's colour and normal map are weighted by the sharpened barycentric weight
  and by the copy's luminance or height (`HexWeight::HeightAlpha`, the colour array's alpha in
  asset-tooling's encoding), its normal turned back by its angle, and the copies blended to sum
  to 1 before the projections are. A hex-tiled layer therefore draws what a material sampled with
  the same hex tiling and mapping draws from the same texture (`tests/layered_surface/hex.rs`
  and three-lighting's `layered.test.js` check it frame against frame).
- **Hashed in the projection space.** The lattice is keyed by the cell in the layer's projection
  frame, in repeats. A `LayerProjection::World` layer is continuous across instances and terrain
  chunks; an `Object` one moves with its instance, as its plain reads do.
- **Cost.** Each read of a hex-tiled layer becomes up to three (copies whose share is below the
  skip are not read: most pixels read one or two), in every projection the layer reads; layers
  below the 0.002 share are still not read at all. A layer equal to an earlier one, hex tiling
  included, is still read once.
- **Without it.** A layer without hex tiling keeps its frames byte for byte (15 engine frames of
  plain layered surfaces and hex-sampled materials, and the same on WebGL 2, matched `main`
  before this change). Its reads cost a little more, below, and every lit pipeline compiles the
  hex read, though since #563 only once ([compile time](#compile-time-563)).

The uniform carries the hex bits (`layered_hex_mode`: a bit per layer, its height weight and its
rotation), and per layer the lattice scale, exponent, contrast and skip (`layered_hex`) and the
seed (`layered_seed`). three-lighting declares them, and the hash, only for surfaces with a
hex-tiled layer (`LIT_LAYERED_HEX`).

## Texture slots

A fragment stage holds at most 16 sampled textures on WebGPU, and the lit pass's are full: the
mist grid, six frame textures (shadow maps, environment cubes, point shadows, the
transmittance LUT, the SSAO), and the material's nine slots. So the arrays take slots rather
than add bindings, and a layered material takes no new layout or pipeline:

| Slot | Usually | Layered |
| --- | --- | --- |
| 0 | base colour | (white) |
| 1 | emissive | the colour array |
| 2 | metallic-roughness | (white) |
| 3 | occlusion | the second mask texture |
| 4 | normal map | (white) |
| 5 | wear mask | (white) |
| 6 | detail normal | detail normal |
| 7 | surface mask | the mask texture (`LayerMasks::Texture`), and #314's masks |
| 8 | depth map | the normal array |

Slots 1 and 8 are 2D array bindings for every material: an ordinary emissive texture or depth
map binds as an array of one layer and is read at layer 0, the same texels and filtering. A
texture array bound where a material takes a plain texture reads its first layer. None of the
texture flags is set for a layered material, so it reads none of its own maps (base colour,
emissive, metallic-roughness, occlusion, normal map, wear, depth map) and no `Sampling`. Layers
have a scalar roughness: per-layer ORM maps would need a third array. The detail normal keeps
its own slot beside the layers' normal maps.

The first mask reaches the GPU in the 4 bytes of the surface stream the wind weights use
(`_WIND`, #312). The second has a stream of its own; a layered surface reads no tangents, so the
vertex stage hands it to the fragment in the tangent's interpolant, and no material gains an
interpolant.

## Other passes

- **Shadows.** Layered stone is opaque, so its shadows are the opaque casters' and read no
  material. Shadow pipelines never read the second mask: meshes with one cast with those of
  meshes without.
- **SSAO prepass** (#232). Writes the layered normal, without surface detail, as for any
  material.
- **Masked depth prepass** (#327) and **cut-outs**. These read only the alpha, which for a
  layered material is the vertex colour's and `base_color`'s.
- **Water reflections** (#228) and **temporal anti-aliasing** (#356). Both shade through the same
  lit entry points. The motion variant moves the frame before's world position one location up
  (`taa::motion_source`).

## three-lighting

On WebGL 2, `LitMaterial({ layered })` takes the same surface with `sampler2DArray`s:

```js
import { layerArray, LitMaterial } from '@moritzbrantner/three-lighting';

const library = {
  colors: layerArray([grass, forest, gravel, rock], { srgb: true }), // DataArrayTexture, the largest size
  normals: layerArray([grassN, forestN, gravelN, rockN]),
};
const material = new LitMaterial({
  layered: {
    library,
    base: { color: 0, normal: 0, metresPerTile: 2 },
    overlays: [
      { layer: { color: 1, normal: 1, metresPerTile: 2, hex: { seed: 1 } }, cover: { mask: 'r' } }, // hex tiled (#550)
      { layer: { color: 4, normal: 4, metresPerTile: 3 }, cover: { mask: 'r1' } }, // the second mask
    ],
    projection: 'world',
  },
});
```

- **Hex tiling** (#550). A layer's `hex` takes the fields of a sampling's `hex` (`scale`,
  `rotation`, `weight`, `exponent`, `contrast`, `skipBelow`, `seed`; each defaults to
  `HEX_DEFAULTS`), the WebGL 2 port of the native read; `WorldMirror` carries it.
- **Library.** Any 2D array texture works; `layerArray(textures, { srgb, size })` builds one
  (RGBA8, repeating, mipmapped): image textures drawn through a canvas at one size, data
  textures copied (they must match it).
- **Masks.** The geometry's `_surface_mask` and `_surface_mask_1` attributes (three's
  GLTFLoader names `_SURFACE_MASK` and `_SURFACE_MASK_1` so; zero where absent), or
  `masks: 'texture'` with the material's `surfaceMaskTexture` and the surface's `secondMask`.
- **CPU reference.** `layerShares(surface, mask, normal)` takes up to eight mask values (the
  first mask's RGBA, then the second's) and returns eight shares.

## asset-tooling's kits

`render-engine-kits` reads `_SURFACE_MASK` into `MeshData::surface_mask` and `_SURFACE_MASK_1`
into `surface_mask_1`. `Kit::surface_block` reads the descriptor's `surface` block: the pieces'
material, the channels (R soil, G moss, B grass, A cavity), the library entry, each layer's
`tileMetres` and the weathering levels. `Loader::layered_surface(world, kit, "medium")` uploads
the library once (from its glTF materials `surface.limestone`, `surface.moss`, `surface.soil`):
every layer's colour, in name order, in one array, and the normal maps in another (smaller PNG
layers resized to the largest; compressed ones must match). Then it builds the blend:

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

three-lighting's `kits` has `surfaceBlock(descriptor)`, `kitLayerLibrary(block, library)` (the
arrays, once) and `kitLayeredSurface(block, weathering, kitLibrary)`. Both readers are checked
against `kits/tests/fixtures/layered-kit/`, written by `make-layered-kit.py`.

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
map, could take a slot the arrays freed (#549); it is not wired.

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

**Four against eight layers (#549).** `time_layered_shader_frames` draws a lit 768 × 768 plane
filling the frame, every layer covering about half of what is below it and reading its colour and
a normal map, so each fragment reads every layer (none falls below the skip):

| Projections read | Base alone | Four layers | Four, one repeated | Four, mesh with a second stream | Eight layers, both masks |
| --- | --- | --- | --- | --- | --- |
| 1 (`main` before #549) | 0.139 ms | 0.187 ms | 0.178 ms | | |
| 1 | 0.143 ms | 0.194 ms | 0.189 ms | 0.194 ms | 0.263 ms |
| 3 (`main` before #549) | 0.140 ms | 0.217 ms | 0.195 ms | | |
| 3 | 0.144 ms | 0.234 ms | 0.215 ms | 0.235 ms | 0.356 ms |

RTX 3060 Ti, median of 100 frames, fastest of three alternated rounds of
`scripts/gpu-timing.sh ab` against `main`'s same test, which reported no other compute apps
(spread at most 0.001 ms). Eight layers cost about 0.12 ms more than four here, each extra layer
reading its colour and normal map in every projection; on real ground most fragments are covered
by two or three layers, and the skip leaves the rest unread. A second mask stream on the mesh
costs nothing measurable. Four layers cost 0.007–0.017 ms (4–8 %) more than before #549 in this
worst case of every fragment reading every layer: the texture-array reads and the eight-layer
blend's bookkeeping. Their frames are byte-identical to `main`'s, as are those of materials with
an emissive texture or a depth map, which now read a one-layer array.

**Hex tiling off and on (#550).** The same test and plane, four layers each covering about half
of what is below it, every layer read: of the solid layers above, and of a ground library the
size of worldgen's (1024² colour and 512² normal noise per layer, mipmapped), each with hex tiling
off and on (`HexTiling::default()` on every layer):

| Projections read | Base alone (`main` / #550) | Four layers (`main` / #550) | Four, hex | Ground, four | Ground, four, hex | Eight (`main` / #550) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.143 / 0.146 ms | 0.195 / 0.202 ms | 0.312 ms | 0.307 ms | 0.410 ms | 0.264 / 0.275 ms |
| 3 | 0.145 / 0.147 ms | 0.236 / 0.239 ms | 0.523 ms | 0.372 ms | 0.642 ms | 0.358 / 0.368 ms |

RTX 3060 Ti, median of 100 frames, fastest of three alternated rounds of
`scripts/gpu-timing.sh ab` against `main`'s same test (spread at most 0.003 ms). The lease
reported the run CONTAMINATED: an idle Blender held a GPU context throughout, on both sides
alike. Hex tiling costs the four-layer ground 0.10 ms (1.34×) on flat ground and 0.27 ms (1.73×)
where three projections are read: each read becomes up to three, the skip leaves most pixels at
one or two copies. On real ground most fragments read two or three layers and one projection.
Layers without hex tiling draw the same frames but cost 0.002–0.011 ms (1–4 %) more in this
worst case: with the hex read compiled out they were within 0.002 ms of `main`, so most of it is
the hex path's presence in the one lit shader (registers are allocated for its heaviest path).
A pipeline constant for surfaces with a hex-tiled layer, as `SURFACE_MASK_1` is for meshes, would
take it back at the price of more pipelines; it is not done (#563 measured it again, below).

## Compile time (#563)

Every lit pipeline's fragment stage carries the whole layered blend, hex read included, branched
on the material's uniform: a layered material takes no pipeline of its own, so every scene pays
for it, layered or not. Drivers inline each call whole. #550 read each layer by a call of its own,
eight calls each inlining the plain read and the hex read's copies, and NVIDIA compiled each lit
pipeline 40–50 % longer than before #550 (worldgen's warm-up went from 4.6 to 10 s, its WebGPU
start up to 15 s longer). `sample_material_layered` now reads the layers in one loop, on a bound
the uniform sets (four layers, or eight with an overlay past the third), so each read is compiled
once. The blend went from a third of what `lit_fs` inlines (11 056 of 32 177 naga expressions) to
an eighth (2 987 of 24 108; `renderer::lit_size`). Frames are byte for byte those of before (the
108 frames of `tests/layered_surface.rs`, hex tiled and not, against `main`'s shader).

Each lit pipeline's compile, natively (`first_draws` compiling on first draw, one pipeline at a
time, the thread's CPU time, the driver's disk cache off; the fastest of four alternated runs):

| Pipeline | Before #550 | #550 | #563 | #563 without the hex read |
| --- | --- | --- | --- | --- |
| Opaque (`lit_fs`) | 1.71 s | 2.18 s | 1.49 s | 1.45 s |
| Blended (`lit_fs`) | 1.71 s | 2.17 s | 1.42 s | 1.37 s |
| Masked, over its depth (`lit_masked_fs`) | 3.29 s | 3.70 s | 2.69 s | 2.62 s |
| Alpha to coverage, double-sided, over its depth (`lit_coverage_fs`) | 2.99 s | 3.44 s | 2.58 s | 2.52 s |

The warm-up of `first_draws`' 100 pipelines (`--mode warm-up`, compiled in parallel on the
pipeline workers; `--ground` lays a four-layer layered ground in the world's frame, without or
with hex tiling on every layer, height-weighted with a seed each, as worldgen's), the pipeline
cache off and the driver's disk cache off (`__GL_SHADER_DISK_CACHE=0`): the fastest of five
alternated runs, the slowest in brackets. `main` is the lit shader of #550 (`ef40271`), the rest
of the build the same:

| Build | Plain ground | Layered ground | Hex-tiled ground | Hex tiled against plain |
| --- | --- | --- | --- | --- |
| `main` | 6.82 s (7.75) | 6.87 s (7.94) | 6.86 s (8.45) | +0.6 % |
| #563 | 5.52 s (9.28) | 5.56 s (6.77) | 5.56 s (6.20) | +0.7 % |

On WebGPU (Chromium 159, `web/first-draws/` in warm-up mode through `web/first-draws/run.mjs`, a
fresh profile and an empty driver cache each run, 4× MSAA), the warm-up only queues the 100
pipelines (10 ms); the browser compiles them in its GPU process and the first frame waits for
them. From the start to the GPU finishing the first frame (`firstFrameDoneMs`), the fastest of
five alternated runs, the slowest in brackets:

| Build | Plain ground | Layered ground | Hex-tiled ground | Hex tiled against plain |
| --- | --- | --- | --- | --- |
| `main` | 25.8 s (27.9) | 26.9 s (27.8) | 27.0 s (28.6) | +4.8 % |
| #563 | 20.8 s (27.4) | 20.8 s (24.3) | 18.6 s (21.5) | −10.7 % |

Every lit pipeline compiles the blend, hex read included, whatever its material, so in one build
the ground's material barely changes the warm-up: a hex-tiled ground warms up as a plain one, on
`main` as with #563. What the loop changes is every lit pipeline: the warm-up is 19 % shorter
natively and the first frame on WebGPU 22 % sooner, hex tiled or not. The spread between runs is
the machine's (other agents compiling on the same CPU, load 9). RTX 3060 Ti, NVIDIA 595.112.07,
Ryzen 7 5700X; under the lease, but CONTAMINATED: Brave's GPU process held a context before and
after the runs, and the CPU was shared. Compiles are CPU-bound, so the tables quote the fastest
runs.

**What the loop costs to draw.** The same plane as above (`time_layered_shader_frames`), the
fastest of three alternated rounds against #550:

| Projections read | Base alone | Four layers | Eight | Four, hex | Ground, four | Ground, four, hex |
| --- | --- | --- | --- | --- | --- | --- |
| 1 (#550 / #563) | | 0.201 / 0.203 ms | 0.274 / 0.276 ms | 0.311 / 0.310 ms | 0.307 / 0.310 ms | 0.409 / 0.415 ms |
| 3 (#550 / #563) | 0.147 / 0.154 ms | 0.239 / 0.227 ms | 0.367 / 0.335 ms | 0.522 / 0.515 ms | 0.371 / 0.353 ms | 0.641 / 0.642 ms |

Within 1.5 % where one projection is read, and up to 9 % faster where three are. Compiling the
hex read out of the loop would
save about 3 % of the compile and 2–3 % of a plain layer's draw where one projection is read,
nothing where three are: not worth a second set of lit pipelines for surfaces with a hex-tiled
layer, so there is none.

**WebGL 2.** three-lighting compiles the hex read only into programs of surfaces with a hex-tiled
layer (`LIT_LAYERED_HEX`), and its blend already loops over the layers. On the hardware lane
(`LAYERED_FRAME_BENCH=1`, Chromium's WebGL 2 on ANGLE and Vulkan) a four-layer hex-tiled
surface's program takes 478–547 ms to compile and link, an eight-layer plain one's 494–505 ms. The
same uniform-bound loop there compiled no faster (516–638 ms) and drew plain layers 3–8 % slower,
so three-lighting keeps its loop of eight.


## Tests

- **`tests/layered_surface.rs`.** Checks the CPU reference against asset-tooling's chain of
  mixes at every weathering, and writes the committed weights both ports are checked against
  (`tests/fixtures/layered/shares.json`, with an eight-layer surface over both masks;
  `LAYERED_FIXTURE=write` after a deliberate change). On the GPU, a layered plane draws the
  colour the reference blends by vertex masks, a mask texture, slope and aspect. Eight layers
  match it by both vertex masks and by two mask textures; a mesh without the second stream reads
  it as zero, and a four-layer surface over a mesh with one draws as without. Its layers stay put
  on a moved instance in its frame and not in the world's. Layer normal maps tilt the surface
  towards and away from the sun, in both frames, on an overlay (the second and the seventh) and
  on a turned instance. Four and eight layers draw under SSAO, TAA and with a detail normal.
- **`tests/layered_surface/hex.rs`** (#550). A hex-tiled layer draws the frame of a material
  sampled with the same hex tiling (three tilings: defaults; height weights, flipped copies and
  every copy kept; offsets only on a finer lattice), planar and triplanar, unlit and lit with its
  normal map. In the world's frame it draws the same over four 2 m pieces as over one 4 m plane;
  in the instance's it moves with it. Eight layers, four of them hex tiled, blend as the
  reference does, and a hex-tiled overlay that covers nothing leaves the frame byte for byte.
  `src/layered/work.rs` checks the packing (bits, clamps, seeds, and no alias between a layer
  and its hex-tiled twin).
- **`tests/work/layered.rs`.** Counts the texture reads of the production WGSL blend per layer
  and projection (`tests/fixtures/layered/read-work.json`).
- **`src/renderer/lit_size.rs`** (#563). Parses the lit module as the pipelines compile it and
  counts what each fragment stage inlines, call sites expanded as a driver expands them: the
  layers are read from one site each (plain, hex), and the blend stays under a fifth of each
  main-pass stage.
- **`src/layered/work.rs`.** The packing of seven overlays (mode bits, 4-bit mask codes, array
  layers, aliases) and the CPU work per sample.
- **`packages/three-lighting/layered.test.js`.** Runs the same checks on WebGL 2
  (SwiftShader), eight layers by both mask attributes and by two mask textures among them, the
  hex-tiled checks above (its frames equal the hex-sampled material's exactly there), plus
  `resolveLayered`'s packing (hex tiling against the engine's numbers) and the kit reading.
  `world-mirror.test.js` draws the mirrored World's hex-tiled overlay.
- **`kits/tests/layered.rs`.** Covers the fixture kit's masks, block and surface at each
  weathering, and its library's two arrays.

## Not covered

- Macro variation of the layers (#263's `MacroVariation`).
- Hex tiling from asset-tooling's kits: the kit reader leaves `Stochastic::None` on the layers it
  builds and reads no library `sampling` (the layered kit fixture declares none); consumers set
  it.
- A pipeline variant that drops the hex path for surfaces without it: #563 measured it at about
  3 % of a lit pipeline's compile and 2–3 % of a plain layer's draw on flat ground.
- Height-based blending between layers, and per-layer ORM maps (a third array).
- More than eight layers, or masks beyond two RGBA8 streams.
- A machine-readable blend in asset-tooling's descriptor: order, ramp width, cover and cavity
  colour are prose there and constants here.
- Adoption in the games (mmorpg#732, worldgen#158, worldgen's textured ground) is theirs.
