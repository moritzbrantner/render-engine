# Geometric specular anti-aliasing (#264)

`StandardMaterial::specular_anti_aliasing` (three-lighting: `LitMaterial({ specularAntiAliasing })`)
widens the specular lobe where the shading normal varies within a pixel (Kaplanyan et al. 2016,
"Stable Specular Highlights", as Filament filters normals): from the normal's screen derivatives,
`α² ← α² + min(2 · variance · (|∂N/∂x|² + |∂N/∂y|²), threshold)`. It is opt-in per material and off
by default, so frames are unchanged until a consumer turns it on for natural ground, rock or bark.
A few ALU operations per fragment, no texture reads. No Bevy counterpart: analytic tests and
evidence, as for water and wear.

## Checks

- The roughness never decreases, more normal change never lowers it, and it adds at most the
  threshold (`SpecularAntiAliasing::roughness`, `tests/specular_aa.rs`; three-lighting's
  `specularAntiAliasingRoughness`, `specular-aa.test.js`).
- A constant shading normal (no normal map, or a flat one, on a flat face) draws byte-identical
  frames with and without it, natively and on WebGL 2; a bumpy map changes only the ground.

## Temporal stability

`examples/specular_aa.rs`: a slow pan (a quarter pixel at 10 m a frame, 24 frames, 480 × 270)
over a glossy ground (perceptual roughness 0.1) with asset-tooling's rock normal map every 0.2 m,
anisotropy 16, a low sun ahead whose reflection comes towards the camera; without the filter,
with it, and a 16×-supersampled reference (4 × 4 the size, box-filtered in linear light; every
render with the renderer's 4× MSAA). `scripts/specular-aa.sh` averages the oracle's FLIP of each
frame against the reference and of consecutive frames. RTX 3060 Ti, 2026-12-07:

| Ground | Filter | FLIP vs reference | Frame to frame |
| --- | --- | --- | --- |
| rock every 0.2 m, roughness 0.1 | off | 0.0183 | 0.0061 |
| | on (defaults 0.03, 0.05) | **0.0169** | 0.0071 |
| | on (Filament's 0.15, 0.2) | 0.0278 | 0.0098 |
| | reference | – | 0.0073 |
| rock every 0.6 m, roughness 0.2 | off | 0.0219 | 0.0113 |
| | on (defaults) | **0.0206** | 0.0114 |
| | reference | – | 0.0125 |

What it shows:
- With 4× MSAA, mipmapped normal maps and anisotropic filtering, the unfiltered pan already changes
  less from frame to frame than the reference: there is little shimmer here for the filter to
  remove. The filter brings each frame closer to the reference (by 6–8 %) without changing more
  than the reference does.
- Filament's defaults (variance 0.15, threshold 0.2) widen the lobe on every pixel whose
  neighbours' normals differ, a 2 × 2-quad-noisy estimate, so the near ground speckles and moves
  away from the reference. The defaults here are gentler: 0.03 and 0.05.
- Earlier probes (single frames, four grounds from 0.05 m to 0.6 m and roughness 0.1 to 0.35)
  agreed: the defaults were never further from the reference than no filter.
- A runtime Toksvig term from the filtered normal's shortening (1 − |N̄|) / |N̄| was tried and
  dropped: on this rock (cracks over flat faces, not a Gaussian relief) it set the threshold on
  every distant pixel, FLIP 0.18 against the reference.

```sh
bash scripts/specular-aa.sh                                       # the table's first ground
SAA_VARIANCE=0.15 SAA_THRESHOLD=0.2 bash scripts/specular-aa.sh   # Filament's values
SAA_TILE=0.6 SAA_ROUGHNESS=0.2 bash scripts/specular-aa.sh        # the second ground
```

## Cost

`material_bench`'s `field` (`default` variant, BC7; `--sampling plain,specular_aa`), median GPU ms
per frame and the `lit opaque` pass, RTX 3060 Ti, the machine loaded: within noise everywhere.

| Filter | Anisotropy | Native | WebGPU Chromium 159 | WebGL 2 Chromium (rgba8) |
| --- | --- | --- | --- | --- |
| off | 1 | 0.610 (lit 0.109) | 0.598 (0.114) | 0.374 |
| on | 1 | 0.568 (0.104) | 0.599 (0.114) | 0.380 |
| off | 16 | 0.630 (0.166) | 0.663 (0.177) | 0.465 |
| on | 16 | 0.632 (0.167) | 0.664 (0.178) | 0.465 |

## Not done here

Variance-preserving normal mips (Toksvig 2005, LEAN): the lost variance baked into the ORM mips'
roughness costs nothing at run time and needs no screen derivatives, but it is the asset side's
(asset-tooling's KTX2 mips).
