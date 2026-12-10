# Baked occlusion: micro-shadowing and specular occlusion (#373)

Bevy reads a material's occlusion map for its ambient and diffuse environment light only. A crevice
in the map, between cobbles or bricks or in a rock's cracks, still catches the full grazing sun
and the full sky reflection: the stone looks flat and glows at its joints, most of all without
screen-space ambient occlusion ([SSAO](ssao.md)), which in any case sees only the mesh, not the
detail baked into its maps. `StandardMaterial::baked_occlusion` takes two inexpensive terms from
the map the fragment already samples (no textures, passes or rays more), each on its own switch:

```rust
let cobbles = world.add_material(&StandardMaterial {
    base_color_texture: Some(color),
    normal_map_texture: Some(normal),
    occlusion_texture: Some(occlusion),          // baked from the detailed mesh (asset-tooling#1029)
    baked_occlusion: Some(BakedOcclusion::default()), // both terms; None (the default) is Bevy's
    ..StandardMaterial::default()
});
```

- **Micro-shadowing** (`micro_shadowing`; Chan 2018, "Material Advances in Call of Duty: WWII",
  Filament's `computeMicroShadowing`): a texel of occlusion `ao` is read as a cone open to the
  sky with aperture `1 / √(1 − ao)`; direct light (the sun, the moon, point and spot lights, in
  the per-fragment and the clustered light loops alike) at `n·l` outside it is shadowed:
  `saturate(n·l · aperture)²`. Light along the normal is never darkened, a fully occluded texel
  keeps `n·l²`, and a texel of 1 keeps all of it.
- **Specular occlusion** (`specular_occlusion`; Lagarde and de Rousiers 2014, Filament's
  `computeSpecularAO`): the environment's specular light is occluded by the map too, by
  `saturate((n·v + ao)^(2^(−16 α − 1)) − 1 + ao)` against the unmapped normal, Bevy's own term for
  SSAO. With SSAO on it takes the darker of the two (`min(ao, ssao)`), as Bevy's diffuse
  occlusion does: the two never multiply. A map of 1 leaves Bevy's SSAO term exactly as it was.
  The uniform ambient light's specular part is Bevy's (already darkened by the map).

Both are for opaque stone, timber and ground whose occlusion map is cavity occlusion baked from
detailed geometry, not foliage or translucent materials (their maps say something else). They
need an occlusion texture: without one, or where it reads 1, the material shades exactly as
without (`tests/baked_occlusion.rs`). Emissive light, the transmitted lobe, SSAO's multi-bounce
and the shadow maps are untouched. Off (the default), every frame is byte-identical: the flags
are clear, the shader takes a branch on them, and no oracle image changes. Water materials ignore
it. No Bevy counterpart: evidence, not a gate.

three-lighting: `new LitMaterial({ occlusionTexture, bakedOcclusion: true })` (or
`{ microShadowing, specularOcclusion }`), the same terms in GLSL behind `LIT_MICRO_SHADOWING` and
`LIT_BAKED_SPECULAR_OCCLUSION`; `microShadowing` and `bakedSpecularOcclusion` are the CPU
references both ports' tests check (`packages/three-lighting/baked-occlusion.test.js`). WebGL 2
has no SSAO, so there the map alone occludes.

## Evidence

`examples/baked_occlusion` (`cargo run --release --example baked_occlusion`) bakes three
procedural surfaces as a high-to-low bake would: cobbles (16 cm stones, 1.2 cm mortar, up to 3 cm
of relief), rock (ridged noise with cracks) and a ruin's brick wall (22 × 7.5 cm bricks, joints
recessed 1.8 cm), each a 2 m heightfield of 512² texels, into an object-space normal map, an
occlusion map (128 cosine-weighted rays per texel traced over the heightfield) and a base colour.
It draws the detailed geometry (512² vertices, shadowed by 4096² sun cascades, its indirect light
darkened by the same map) as the reference, and a flat quad with the maps as `baseline` (Bevy's
use of the map), `micro`, `specular` and `both`, under a 12° and a 55° sun (40 000 lx) with the
Tiergarten environment, from three cameras along a 50° arc. Columns: reference, baseline, micro,
specular, both, at the middle camera:

![cobbles, rock and bricks under a low sun, cobbles and bricks under a high sun](baked-occlusion/sheet.jpg)

Three measures (`report.json` has each camera's):

- **Shadow share error**: per 16-pixel block (about a stone), how far a variant's darkening of the
  baseline lies from the share of the light the reference's own sun shadows take (the reference
  over the reference without sun shadows). Ratios, so the flat quad's parallax and the slopes the
  camera sees more or less of on the geometry cancel out. The baseline's error is the shadows'
  share itself.
- **Texel truth, direct**: over the heightfield's inner texels, `n·l` times the sun's visibility
  traced along its ray against `n·l` (baseline) and `n·l` times micro-shadowing: relative error,
  and bias (positive: too bright).
- **Texel truth, specular**: the visibility of the specular lobe (32 GGX samples around the
  reflection from the middle camera, traced over the heightfield) against 1 (baseline) and the
  specular occlusion term: mean absolute error. The rasterised reference cannot judge this term:
  its reflections see the sky through its crevices too.

FLIP against the reference (mean over the frame's centre, three cameras) is in the table too, but
it also sees what no shading term fixes (the flat quad's parallax, the geometry's foreshortened
slopes), so it moves little.

| Surface | Sun | FLIP baseline / micro / specular / both | Shadow share error, baseline → micro | Texel direct error, baseline → micro (bias) | Texel specular error, baseline → term |
| --- | --- | --- | --- | --- | --- |
| cobbles | 12° | 0.152 / 0.156 / 0.152 / 0.156 | 0.128 → 0.094 | 0.362 → 0.306 (+0.362 → +0.199) | 0.235 → 0.148 |
| cobbles | 55° | 0.125 / 0.138 / 0.126 / 0.139 | 0.004 → 0.017 | 0.006 → 0.027 (+0.006 → −0.022) | 0.235 → 0.148 |
| rock | 12° | 0.150 / 0.154 / 0.149 / 0.154 | 0.086 → 0.062 | 0.146 → 0.158 (+0.146 → +0.076) | 0.088 → 0.050 |
| rock | 55° | 0.092 / 0.100 / 0.092 / 0.101 | 0.003 → 0.012 | 0.002 → 0.011 (+0.002 → −0.007) | 0.088 → 0.050 |
| bricks | 12° | 0.220 / 0.164 / 0.220 / 0.168 | 0.257 → 0.122 | 0.395 → 0.266 (+0.395 → +0.195) | 0.251 → 0.111 |
| bricks | 55° | 0.118 / 0.112 / 0.117 / 0.113 | 0.014 → 0.033 | 0.010 → 0.035 (+0.010 → −0.027) | 0.251 → 0.111 |

What it says:

- **Specular occlusion helps everywhere it applies**: the occluded share of the reflection is
  37–56 % closer to the traced truth on all three surfaces, and it only darkens cavities (open,
  sun-facing texels read near 1). Visually it is subtle under this environment (the joints'
  reflections dim); it matters more on smoother, wetter stone and under bright skies.
- **Micro-shadowing helps under a low sun on surfaces with joints and crevices**: it takes about
  half of the missing shadow on the bricks (shadow share error 0.257 → 0.122, the joints dark as
  the geometry's) and a quarter on the cobbles and the rock, and halves the direct light's
  overshoot in texel space. It is an approximation: on the rock's broad hollows it darkens light
  the geometry does not block, so its texel error rises slightly (0.146 → 0.158) while its bias
  halves.
- **Under a high sun micro-shadowing darkens slightly too much** (where the geometry has almost no
  shadows of its own; 1–3 % of the direct light in texel space): the cost of a term that knows
  only how open a cavity is, not which way it opens. Small, but it is why the two terms are
  separate switches.

Verdict: both stay opt-in. `specular_occlusion` is a safe default for stone, timber and ground
with a baked map. `micro_shadowing` suits jointed and creviced surfaces (masonry, cobbles,
planks, bark) where low suns and torches graze them; leave it off on broadly undulating ground if
a high sun dominates. Neither replaces contact shadows or parallax ([#362](consumer-integration.md#parallax-mapping-362)):
it darkens where light cannot reach, it does not move the relief.

## Cost

`examples/baked_occlusion -- --time <variant>`: the flat cobbles filling a 1920×1080 frame under
the low sun, the environment and 16 point lights (micro-shadowing runs per light), 300 frames per
run, under `scripts/gpu-timing.sh ab --rounds 5` (RTX 3060 Ti, 2026-12-10, clean lease, the
shader as merged):

| Variant | Median GPU ms, fastest / median of 5 rounds (spread) | p95, fastest / median of 5 rounds |
| --- | ---: | ---: |
| baseline | 0.998 / 1.005 (0.998–1.081) | 1.079 / 1.083 |
| both | 1.006 / 1.011 (1.006–1.021) | 1.091 / 1.091 |

About +0.006–0.008 ms (under +1 %) on a frame that is all baked-occlusion material and 16 lights:
a few ALU operations per fragment and light, no texture reads or passes. An earlier, quieter run
of the same scene (with micro-shadowing inside `point_light`) measured 1.001 against 1.014 ms
fastest, +0.012 ms. Materials without it pay only the code's presence (the oracle's GPU-time
gate). The procedural material kit `material_bench` draws has no occlusion (its ORM's red channel
is 1), so it would time only the branch; it was not run.
