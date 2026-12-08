# Detail normals, moss and wetness (#314)

Greyhaven's art direction (mmorpg `docs/ART_DIRECTION.md`, technique #1) wants close-up
believability on bark, stone and ground from the shader, not from extra geometry or
high-frequency albedo noise. Three opt-in `StandardMaterial` fields provide it; each is `None` by
default, and a material without them draws exactly as before (`tests/surface_detail.rs`).

```rust
let detail = world.add_texture(&grit_normals);        // tangent-space, Rgba8Unorm, repeating
let mask = world.add_texture(&moss_and_puddles);      // R moss, G puddles, as data
world.add_material(&StandardMaterial {
    base_color_texture: Some(stone_color),
    normal_map_texture: Some(stone_normal),
    // Repeats 12× per repeat of the stone's own maps; gone beyond 24 m.
    detail_normal: Some(DetailNormal::new(detail, 12.0)),
    moss: Some(Moss { mask: SurfaceMask::Texture(Channel::R), ..Moss::FOREST }),
    wetness: Some(Wetness {
        mask: SurfaceMask::Texture(Channel::G),
        height: Some(WetHeight { level: 0.25, fade: 0.3 }), // a shore line
        ..Wetness::SOAKED
    }),
    surface_mask_texture: Some(mask),
    ..StandardMaterial::default()
});
```

## Detail normals

`DetailNormal { texture, uv_scale, strength, fade_start, fade_end }`: a second, tiling
tangent-space normal map (OpenGL, +Y up) whose slopes are added to the shading normal (the
material's normal map, or the vertex normal): a UDN blend, done in world space so every mapping
shares it. It is read where the material's other maps are:

- at `TEXCOORD_0 × uv_scale` along the mesh's tangents, or on a mesh without tangents along
  Schüler's cotangent frame from the UVs' screen derivatives (so tangent-less ground still gets
  it);
- for a world-mapped `Sampling` (#263), along each planar or triplanar projection × `uv_scale`
  (one read per projection, without hex tiling: the detail is small enough not to show a repeat).

In all three frames the map's +X runs towards increasing u and its +Y towards decreasing v (the
image's up), glTF's and Bevy's frame (#355): the cotangent frame takes the sign of the screen's
handedness about the normal, so it holds on either face and with WebGPU's y-down and WebGL's
y-up screen derivatives alike.

`uv_scale` counts repeats per repeat of the material's own maps. The detail fades out with the
distance from the camera, smoothly from `fade_start` to `fade_end` (defaults 8 and 24 m). Beyond
the fade it is not sampled (the reads use explicit gradients so the branch is allowed), so far
surfaces pay only the branch. Specular anti-aliasing (#264), when on, sees the detailed normal. The
SSAO prepass keeps the normal without the detail.

## Moss

`Moss { color, perceptual_roughness, amount, facing, softness, flatten, mask }`: moss where the
shading normal (after the material's normal map, before the detail) faces world +Y, none below
`facing − softness`, all of `amount` above `facing + softness`, times the mask. Moss replaces
the base colour and roughness, is not metallic, and fills the relief by `flatten`: the normal is
pulled towards the vertex normal and the detail normal scaled down. Presets: `Moss::FOREST`
(default) and `Moss::LICHEN`.

## Wetness

`Wetness { amount, darkening, perceptual_roughness, mask, height }`: `amount × mask` (× the
height term: full at and below `WetHeight::level`, none `fade` metres above) darkens the albedo
by `darkening` and lowers the roughness towards `perceptual_roughness`, never raising it
(Lagarde 2013). Moss is wetted too. A rain raises `amount` through `World::set_material`, which
rewrites the uniform in place. Preset: `Wetness::SOAKED`.

## Masks

`SurfaceMask::{None, Texture(Channel), VertexColor(Channel)}`: moss and wetness each pick a
channel of the material's one `surface_mask_texture` (sampled at `TEXCOORD_0`, as data) or of the
vertex colour (which also tints the base colour; alpha is free on opaque materials). A texture
mask without the texture is no mask.

## Cost and bindings

Two more texture/sampler pairs in a lit material's bind group (`world::MATERIAL_TEXTURES`, 8):
15 sampled textures in the lit fragment stage, within WebGPU's default 16. Water materials keep
a six-slot layout of their own, since the water part's lighting group also binds the scene's
depth, colour and reflections. The flags are uniform, so a material without surface detail
branches past all of it.

`cargo run --release --example surface_detail` renders a close-up ruin corner (the committed
procedural rock and oak bark at their physical repeats, ground and blocks with tangents, a
triplanar boulder, a low sun) at 1920×1080 in four variants and times each over 300 frames:

| Variant (RTX 3060 Ti, median of 300) | Frame | Main pass | Main pass over `off` |
| --- | --- | --- | --- |
| `off` | 0.594 ms | 0.499 ms | |
| `detail` (every material) | 0.719 ms | 0.614 ms | +0.116 ms (+23 %) |
| `moss` (+ moss by mask) | 0.773 ms | 0.671 ms | +0.172 ms (+35 %) |
| `wet` (+ wetness) | 0.783 ms | 0.678 ms | +0.179 ms (+36 %) |

The detail normal costs about 0.12 ms on a 1080p screen of detailed surface (one more texture
read per fragment, up to three on the triplanar boulder: some 0.07 ns a fragment), the mask read
and moss 0.06 ms more and wetness under 0.01 ms, on a scene that is surface detail almost
everywhere. A material without any takes one uniform branch past it (not timed separately).
Main against this branch, `specular_aa`'s 72 frames of normal-mapped ground are byte-identical.
Evidence, not a gate.

| off | detail | + moss | + wetness |
| --- | --- | --- | --- |
| ![off](surface-detail/off.jpg) | ![detail](surface-detail/detail.jpg) | ![moss](surface-detail/moss.jpg) | ![wet](surface-detail/wet.jpg) |

## Browser

The WebGPU adapter runs the same shader. three-lighting ports it to WebGL 2:
`new LitMaterial({ detailNormal: { texture, uvScale }, moss: true | {...}, wetness: true | {...},
surfaceMaskTexture })`, masks as `'texture.r'` … `'vertexColor.a'`, presets `MOSS_FOREST`,
`MOSS_LICHEN`, `WETNESS_SOAKED` (`surface-detail.js`, checked by `surface-detail.test.js`
against the same expectations as the Rust test).
