# Bricks for `parallax_mapping` and `parallax_occlusion`

[Bricks076C](https://ambientcg.com/view?id=Bricks076C) from ambientCG, released under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Downloaded as `Bricks076C_1K-JPG.zip`
(1024² JPEG) and reduced to 256² PNGs (Lanczos):

- `bricks.baseColor.png`: `Color`, sRGB.
- `bricks.normal.png`: `NormalGL` (OpenGL, +Y up, as glTF), renormalised after the reduction.
- `bricks.orm.png`: as glTF reads it, R = 1, G = `Roughness`, B = 0 (metallic).
- `bricks.depth.png`: `Displacement` inverted (255 − value), greyscale: Bevy's `depth_map`
  convention, white deepest and black the surface.

Used by the oracle's parallax scenarios (#362) and `examples/parallax.rs`; one repeat covers a
metre.
