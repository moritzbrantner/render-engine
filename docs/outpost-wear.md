# Outpost kit wear (#215)

An opt-in material feature that ages a `StandardMaterial` from asset-tooling's Outpost kit wear
masks (asset-tooling `docs/outpost-kit.md#wear-masks`, its `outpost.kit.wear-masks` entry), drawn
exactly as mmorpg's browser client draws them (`web/src/world/outpost-wear.ts`, the reference).
Native wgpu and wasm/WebGPU share `lit.wgsl`; WebGL 2 is three-lighting's `LitMaterial({ wear })`
(`packages/three-lighting/src/wear.ts`). No Bevy counterpart (`StandardMaterial` has no such term),
so it is checked against the reference and on the GPU instead of by the oracle, as water is.

## API

```rust
let material = StandardMaterial {
    wear: Some(Wear { mask, kind: WearKind::Roof, amount: 0.6 }),
    ..kit_material
};
```

- `mask`: the kit's mask for the material's texture, uploaded as data (`Rgba8Unorm`, not sRGB),
  sampled with `TEXCOORD_0` on its own sampler (repeat).
- `kind`: `Plaster` (`outpost-plaster`), `Wood` (`outpost-timber`, `outpost-wood`), `Stone`
  (`outpost-stone`), `Roof` (`outpost-shingle`, `outpost-slate`).
- `amount`: the wear in [0, 1], per draw: instances at another wear take another material.
  `World::set_material` with the same mask only rewrites the material's uniform.
- `wear: None` (the default) and `amount: 0` draw the material exactly as without
  (`tests/wear.rs` checks the frames are byte-identical).

three-lighting: `new LitMaterial({ ..., wear: { mask, kind: 'roof', amount } })`, the wear then in
`material.uniforms.wearAmount.value`; the mask texture's `colorSpace` must be `NoColorSpace`.

## The model

Per fragment, after the material is sampled (`apply_wear` in `lit.wgsl`, `applyWear` in
three-lighting), with the mask's channels sampled filtered:

- **Plaster**: dulled towards ochre by 0.35 × wear, stained by G, and where R is below the wear
  a subdued clay undercoat (tone from B) with a darker rim and rougher surface.
- **Wood**: greyed by 0.55 × wear and darkened by G.
- **Stone and roofs**: darkened by G × wear, then moss (linear `(0.047, 0.073, 0.015)`) from
  `clamp((wear − B) × 3) × wear`, a little rougher.
- **Roofs** lose units. R is the unit id `(k + 0.5) / 64`, read unfiltered (`textureLoad`, level
  0); UASTC's joint errors are voted out (a pixel keeps its id only when a neighbour 2 texels
  away agrees, else takes the id two of them share). Each occurrence is keyed by
  - the unit id,
  - its 1 m tile `floor(uv) + 32768`, with the unit that straddles the row's seam (the one at
    the row's u = 0) keyed by `floor(u + 0.5)` so its two halves drop together; the kit's roofs
    run V on down the slope (asset-tooling#898), so the tiles differ down the slope too,
  - the instance's placement: its origin to the centimetre,
    `(x·73856093) ^ (y·19349663) ^ (z·83492791)` of `floor(origin × 100 + 0.5)`,

  hashed nested with lowbias32: `h = lowbias32(unit ^ lowbias32(tile.x ^ lowbias32(tile.y ^
  lowbias32(placement))))`. The occurrence is gone where `(h >> 8) / 2²⁴ < 0.07 × wear`, so 7 % of
  units are missing at full wear and more wear only adds holes. A gone unit blends towards the
  dark brown recess `(0.044, 0.031, 0.022) × [0.39, 1]` (0.3–0.46 × the shingle colour in sRGB,
  the tone from `lowbias32(h) & 255`) by A: below 0.3 the broken stub that stays, from 0.75 the
  hole, where a smoothstep from 0.65 raises the roughness to 0.95, flattens the normal map and
  keeps only 30 % of the moss.

`material::roof_wear` computes the same drop on the CPU (`placement`, `tile`, `hash`, `gone`,
`recess_tone`), as does three-lighting's `wear.js` (`roofPlacement`, `roofTile`, `roofUnitHash`,
`roofUnitGone`, `recessTone`).

Not covered: the ambient-occlusion prepass writes the normal map's normal in a hole (it does not
flatten it), and the shadow passes ignore wear (holes are not cut out of the geometry).

## Checks

- `tests/wear.rs` and `packages/three-lighting/wear.test.js`: the CPU drop against a table of
  (unit id, uv, seam, origin, wear) inputs computed by mmorpg's `outpost-wear.ts` (bun on that
  file; placement, tile, hash, gone, recess tone).
- The same files render a synthetic 8 × 8 m roof (8 × 8 units per tile, the eighth column the
  first unit again across the seam) at two placements, unlit, at wear 0, 0.5 and 1, natively
  (any wgpu adapter) and in Chromium's WebGL 2 (SwiftShader), and require every unit's centre to
  be missing exactly where the CPU mirror says (0 of 4096 differ on both, about 290 missing at
  full wear). Keying the seam unit by `floor(u)` instead makes 33 units differ.
- `tests/wear.rs` also checks that every kind at wear 0 renders byte-identical to the material
  without wear, and differs at wear 1.

## Evidence

`bash scripts/fetch-kits.sh outpost-kit` then `cargo run --release --example outpost_wear`:
a row of eight `outpost.kit.roof` modules (16 m) with the kit's own textures and wear masks,
shingle and slate, at wear 0 | 0.5 | 1, from a game-like camera and close up
(`target/outpost-wear/<roof>-<view>.png`). `-- --time` times the frame and the main pass.

Cost on an RTX 3060 Ti (Vulkan, 960 × 640, 4× MSAA, sun shadows and sky; 2026-12-06, median of
240 frames): the `lit opaque` pass with the roof's kit materials (shingle or slate, wood and
timber) without wear, with wear at 0 and at 1.

| View | No wear | Wear 0 | Wear 1 |
| --- | --- | --- | --- |
| Game camera (the roof a band across the frame) | 0.061 ms | 0.061–0.062 ms | 0.090 ms |
| Close-up (the roof filling most of the frame) | 0.104 ms | 0.104–0.105 ms | 0.156 ms |

Shingle and slate time the same. Wear 0 costs nothing measurable (a uniform branch); worn roofs
cost 0.03–0.05 ms more here. A roof fragment takes one
filtered mask sample, ten `textureLoad`s (two five-tap votes, the fragment's and its row's seam
unit), one instance read and up to six lowbias32.

Memory:

- every material's uniform grows by 16 bytes (160 → 176) and its bind group by a texture and
  sampler pair (the white fallback without wear); no new GPU objects without wear;
- each mask is the consumer's texture: the kit's 512² masks are 1.33 MiB each as RGBA8 with mips
  (the two roof masks 2.7 MiB, all five 6.7 MiB), a quarter of that as BC7;
- nothing per instance: the placement comes from the instance's model matrix.
