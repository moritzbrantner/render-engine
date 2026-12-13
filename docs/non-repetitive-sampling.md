# Non-repetitive material sampling (#263)

Ground textures repeat strictly: mmorpg tiles its grass every 3 m, and at a distance the repeat
reads as a lattice. `StandardMaterial::sampling` (three-lighting: `LitMaterial({ sampling })`)
breaks it up per material, following the non-repetitive generation research
([shader-lab#42](https://github.com/moritzbrantner/shader-lab/pull/42),
`docs/experiments/non-repetitive-generation.md`). It is off by default: `None` (and a plain
`Sampling::default()`) draws exactly as before. Evidence, not a gate, as for water and wear: Bevy
has no counterpart.

## What it does

- **Mapping** (`Mapping`): the mesh's `TEXCOORD_0` (`Uv0`, as today), `WorldPlanar { up,
  metres_per_tile }` (world x and z for `Y`, like a ground plane's UVs in metres) or `Triplanar {
  metres_per_tile, sharpness, skip_below }`. World mappings need neither UVs nor tangents: a normal
  map is applied in the frame of the projection's u and v on the surface (their surface gradients'
  directions; the map's +Y towards decreasing v, glTF's frame, #355), and a world-keyed lattice is
  continuous across instances and terrain chunks.
- **Stochastic** (`Stochastic::Hex(HexTiling)`): hex tiling (Mikkelsen 2022). Each read blends the
  copies of its triangle lattice cell's three vertices, offset and rotated by integer-only `pcg3d`
  of the vertex and the seed, weighted by the sharpened barycentric position and by each copy's
  luminance or height. Copies whose share is below `skip_below` are not read: most pixels read one
  or two. Reads use `textureSampleGrad` with the copy's rotated derivatives (mipmaps and
  anisotropic filtering stay right), and each copy's normal is turned back by its angle.
- **Macro** (`MacroVariation::Noise { scale_m, strength }`): four octaves of ALU value noise over
  world x and z scale the base colour by up to 1 ± strength. No texture binding.

Every map follows the same reads and weights, and so do alpha-masked shadows and the ambient
occlusion prepass, except the maps on the second UV set (`UvChannel::Uv1`, #337): baked onto a
mesh's unique UVs, they are read there as they are, so a baked object-space normal map or
occlusion sits beside a world-mapped or hex-tiled colour. No new bindings: hex and macro stay
within the 16 textures per stage.

Defaults (`HexTiling::default`, `MacroVariation::NOISE`): lattice 1 repeat, free rotation,
luminance weight, exponent 7, contrast 0.6, `skip_below` 1e-3, macro 9 m at ±18 %.

## Choosing it per material

asset-tooling declares each kit material's class and sampling
([`docs/material-sampling.md`](https://github.com/moritzbrantner/asset-tooling/blob/main/docs/material-sampling.md),
asset-tooling#951); the consumer maps them:

| Kit field | render-engine | three-lighting |
| --- | --- | --- |
| `sampling.stochastic`: `hex` / `none` | `Stochastic::Hex(..)` / `Stochastic::None` | `hex: {..}` / `hex: null` |
| `sampling.rotation`: `free`, `flip`, `none` | `HexTiling::rotation`: `HexRotation::{Free, Flip, None}` | `hex.rotation` |
| `sampling.latticeScaleRepeats` | `HexTiling::scale` | `hex.scale` |
| `sampling.weight`: `height` / `luminance` | `HexWeight::{HeightAlpha, Luminance}` | `hex.weight`: `height` (or `heightAlpha`) / `luminance` |
| `sampling.macroMetres`, `macroStrength` | `MacroVariation::Noise { scale_m, strength }` | `macro: { scaleM, strength }` |
| `metresPerTile` | `Mapping::{WorldPlanar, Triplanar}::metres_per_tile` | `metresPerTile` |

Height weights read the kits' encoding, alpha = 0.5 + 0.5 h. Stochastic tiling suits stochastic
materials (grass, dirt, gravel, rock, sand) and cuts the stones, boards and yarn of structured
and woven ones, which keep `Stochastic::None` (the cobbles below).

A layered surface reads no `Sampling`; its layers take the same hex tiling one by one
(`SurfaceLayer::stochastic`, #550), through the same lattice and hash (`hex_cell`, `hex_turn`) in
each layer's projection space ([hex tiling per layer](layered-materials.md#hex-tiling-per-layer-550)).

## Evidence

`examples/sampling.rs` renders a 600 m ground of three kit materials (asset-tooling's re-pinned
`greyhaven-terrain` grass, 3 m; `procedural-materials` rock, 3 m, and cobbles, 2 m) from a
standing eye (1.7 m), from 45 m straight down and close up, sampled `plain`, `macro`, `hex`
(world planar, hex at the defaults, height weights), `hex_macro` and `hex_offsets` (`hex_macro`
without rotation), at anisotropy 16. The aerial view sees the ground at a constant ≈ 96 px a
repeat; its 512² centre is measured with the report's metrics: the autocorrelation peak beyond
three correlation lengths, the share of 24 probe patches duplicated elsewhere (NCC > 0.94), and
contrast and histogram W1 against `plain` ([metrics.json](sampling/metrics.json)).

```sh
bash scripts/fetch-kits.sh greyhaven-terrain procedural-materials
cargo run --release --example sampling -- target/sampling
```

RTX 3060 Ti, 2026-12-07:

| Material | Sampling | ACF peak | Duplicate patches | Contrast | Histogram W1 |
| --- | --- | --- | --- | --- | --- |
| grass | plain | 0.994 | 1.00 | 1.00 | 0 |
| grass | macro | 0.918 | 1.00 | 1.10 | 0.171 |
| grass | hex | 0.029 | 0.00 | 1.05 | 0.041 |
| grass | hex_macro | 0.193 | 0.00 | 1.16 | 0.156 |
| rock | plain | 1.003 | 1.00 | 1.00 | 0 |
| rock | macro | 0.972 | 1.00 | 1.04 | 0.103 |
| rock | hex | 0.063 | 0.00 | 0.94 | 0.070 |
| rock | hex_macro | 0.126 | 0.00 | 1.00 | 0.028 |
| cobble | plain | 1.017 | 1.00 | 1.00 | 0 |
| cobble | hex | 0.031 | 0.00 | 0.90 | 0.113 |

As in the report: plain and macro keep the lattice (ACF near 1, every probe duplicated); hex
drops it to 0.03–0.06 with no duplicates while contrast stays within 6 %. Macro noise raises the
ACF peak again a little (its 9 m features are correlated at the lags measured). On cobbles the low
ACF is an identity failure: the stones are cut (below). Before asset-tooling#951 de-biased the
grass scan's normals (7.5° mean tilt), freely rotated copies lit their cells differently: hex
grass then measured contrast 1.50 and W1 0.54.

Grass, plain (left) and hex with macro (right), from 45 m, 1.7 m and close up:

![Grass](sampling/grass.jpg)

Rock from 45 m, plain and hex with macro; cobbles close up, plain and hex (the stones cut):

![Rock and cobbles](sampling/rock-cobble.jpg)

## Cost

`material_bench`'s `field` workload (4096 swatches over 256 m from 2 m towards the horizon, the
`default` variant's BC7 maps; Firefox the `1024` variant, whose `default` runs out of memory
there), sampling on the swatches' UVs, median GPU ms per frame and the `lit opaque` pass in it,
RTX 3060 Ti, 2026-12-07, the machine loaded (load average 12 to 26):

```sh
cargo run --release --example material_bench -- --variant default --encoding bc7 --workload field --anisotropy 1,16 --sampling plain,macro,hex,hex_macro
node web/materials/run.mjs chromium webgpu 300 'variant=default&encoding=bc7&workload=field&anisotropy=1,16&sampling=plain,macro,hex,hex_macro'
node web/materials/run.mjs chromium webgl2 300 'variant=default&workload=field&anisotropy=1,16&sampling=plain,macro,hex,hex_macro'
```

| Sampling | Anisotropy | Native | WebGPU Chromium 159 | WebGPU Firefox 159 (1024) | WebGL 2 Chromium (rgba8, frame) |
| --- | --- | --- | --- | --- | --- |
| plain | 1 | 0.568 (lit 0.102) | 0.599 (0.112) | 0.566 (0.101) | 0.374 |
| macro | 1 | 0.615 (0.155) | 0.639 (0.153) | 0.614 (0.154) | 0.408 |
| hex | 1 | 0.632 (0.171) | 0.658 (0.176) | 0.630 (0.170) | 0.438 |
| hex_macro | 1 | 0.660 (0.200) | 0.681 (0.200) | 0.658 (0.199) | 0.450 |
| plain | 16 | 0.626 (0.164) | 0.658 (0.175) | 0.625 (0.164) | 0.465 |
| macro | 16 | 0.734 (0.272) | 0.754 (0.272) | 0.732 (0.271) | 0.568 |
| hex | 16 | 0.881 (0.420) | 0.906 (0.422) | 0.881 (0.419) | 0.736 |
| hex_macro | 16 | 0.887 (0.425) | 0.910 (0.426) | 0.888 (0.424) | 0.737 |

Hex tiling costs the field's opaque pass 1.7× at anisotropy 1 and 2.6× at 16, against the report's
1.9× and 2.0× on its full-screen plane (shader-lab's `sampling-cost.wgsl`): the reads are texture
bound and anisotropy multiplies each. A first version that stored the reads in arrays before
reading the maps cost 8×: the arrays went to local memory, so each copy now reads every map at
once and adds it up, as the research shader does.

## Frames without it

With no material sampled, the engine frames of 15 oracle scenarios (17 images: shadows, IBL, fog, point and spot lights,
clustered lights, textured props, the procedural materials, anisotropic ground, skinning, sky,
HUD, bloom, ambient occlusion, lit particles) are byte-identical to the build before this change.

## Not done

- Histogram-preserving blending (Heitz and Neyret 2018): luminance and height weights only.
- Structured layouts (cells, bricks, courses): the kit's `layout` is for a later sampler.
- Macro noise runs over world x and z whatever the mapping, so steep faces get it stretched.
- Under `Mapping::Uv0` the hex lattice follows each mesh's UVs; world mappings are needed for a
  lattice continuous across meshes.

### Hex projection work

The `hex-projection-wgsl` and `hex-projection-glsl` checks count calls to the lattice hash
and texture sampler in the production projection. They cover both triangles of the lattice
and negative cell coordinates. Across batches of 1, 8 and 64 points, each retained copy
costs one hash and one base-colour read. Full shading with all five maps bound costs five
reads per copy. At 64 points retaining all three copies, the two backends each recorded
192 hashes, 192 base-only reads and 960 full-shading reads.

Run the CPU reference benchmark with
`cargo test --release --locked --test work sampling::time_hex_projection_reference -- --ignored --nocapture`.
It projects 4,096 UVs and blends colour and rotated normals. The default seventh power
uses four multiplications. Within the rounding tolerance of the cutoff it uses the
general power to preserve which copies survive. Three alternating release runs on a
Ryzen 7 5700X gave these ranges of per-run medians (15 batches per run).

| Cutoff | Mean retained copies | Original ns/point | Optimized ns/point |
| ---: | ---: | ---: | ---: |
| 0 | 2.984 | 225.0–228.0 | 201.4–205.4 |
| 0.001 | 1.653 | 176.8–183.2 | 152.7–154.0 |
| 0.05 | 1.268 | 156.2–159.2 | 132.1–134.9 |

The same seventh-power specialization and a separate experiment precomputing the gain
exponent were also timed in the native shader on the 1024 px material grid and field.
The three alternating RTX 3060 Ti runs shared the GPU, and whole-frame times overlapped
for each experiment. The optimization above applies to the CPU reference.
