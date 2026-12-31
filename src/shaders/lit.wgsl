// Forward PBR pass and the shadow-map passes (sun cascades, spot maps, point-light cube faces).
//
// The BRDF follows Bevy 0.20 `bevy_pbr` (itself Filament): Burley diffuse, GGX distribution,
// height-correlated Smith visibility, Schlick Fresnel with the f90 specular-occlusion trick, the
// multiscatter energy compensation, the polynomial F_AB environment approximation for ambient
// light and Bevy's split-sum environment-map light (prefiltered diffuse + specular cube maps with
// multiscattering). Output is exposed linear HDR colour; `tonemap.wgsl` maps it for display.

const PI: f32 = 3.141592653589793;

const MAX_CASCADES: u32 = 4u;

struct Frame {
    clip_from_world: mat4x4<f32>,
    view_from_world: mat4x4<f32>,
    cascade_clip_from_world: array<mat4x4<f32>, MAX_CASCADES>,
    // x: far bound (m), y: texel size (m).
    cascade_params: array<vec4<f32>, MAX_CASCADES>,
    // xyz: camera position.
    eye: vec4<f32>,
    // xyz: unit direction towards the sun.
    direction_to_light: vec4<f32>,
    // rgb: sun colour × illuminance (lux).
    sun_color: vec4<f32>,
    // rgb: ambient colour × brightness (cd/m²).
    ambient_color: vec4<f32>,
    // x: depth bias (m), y: normal bias (texels), z: cascade overlap proportion, w: cascade count.
    shadow: vec4<f32>,
    // x: exposure, y: 1 when the sun casts shadows, z: 1 when there is a sun, w: 1 for the
    // Gaussian shadow filter (else hardware 2×2).
    flags: vec4<f32>,
    // x: environment-map intensity (cd/m²), y: smallest specular mip level, z: 1 when there is an
    // environment map, w: the frame's irradiance volumes (#669).
    environment: vec4<f32>,
    // Distance fog, laid out like Bevy's `Fog`: colour, sun inscattering colour (a = strength),
    // be.xyz + directional-light exponent, bi.xyz + mode (0 off, 1 linear, 2 exponential,
    // 3 exponential squared, 4 atmospheric).
    fog_color: vec4<f32>,
    fog_directional_light_color: vec4<f32>,
    fog_be: vec4<f32>,
    fog_bi: vec4<f32>,
    // x: point lights, y: spot lights (after the point lights in `lights`), z: 1 with screen-space
    // ambient occlusion (#232), 2 with it from the main pass's previous depth (#301).
    light_counts: vec4<u32>,
    // xyz: unit direction towards the moon, w: 1 when there is a moon.
    moon_direction_to_light: vec4<f32>,
    // rgb: moon colour × illuminance (lux).
    moon_color: vec4<f32>,
    // The sky's atmosphere (Bevy `Atmosphere`): world to atmosphere space.
    world_to_atmosphere: mat4x4<f32>,
    // x: planet radius, y: atmosphere radius (m), z: 1 with a sky, w: 1 when the moon is
    // shaded before the sun (Bevy's directional-light order).
    atmosphere: vec4<f32>,
    // x: sun disc, y: moon disc angular size (radians), z: presentation time (s; water ripples),
    // w: the viewport's `WaterEffects` bits (#229).
    disks: vec4<f32>,
    // The water volume (#230, `water_volume.wgsl`): xyz its box's corners; `water_min.w` 1 with a
    // volume, `water_max.w` the camera's near plane (m).
    water_min: vec4<f32>,
    water_max: vec4<f32>,
    // xyz: the volume's absorption (1/m), w: 1 while the frame has an underwater part.
    water_absorption: vec4<f32>,
    // xyz: the volume's scattering albedo.
    water_scattering: vec4<f32>,
    // xyz: the camera's unit forward axis.
    camera_forward: vec4<f32>,
    // Water reflections (#228): x 1 in a reflection pass, y its plane's height (what is below is
    // clipped), z the planes the water reads, w how far (m) a surface may lie from one.
    water_reflection: vec4<f32>,
    // The heights of the planes the water reads.
    water_reflection_heights: vec4<f32>,
    // The wind (#273, `wind::frame_fields`): x, z of its unit direction, strength (0 without),
    // gust strength; gust spacing (m), gust speed (m/s).
    wind: vec4<f32>,
    wind_gust: vec4<f32>,
    // Height fog (#279, `height_fog.rs`): rgb colour, w density (1/m); x base height, y falloff,
    // z sun-glow exponent, w 1 when on; the sun glow (rgb × a); x the mist volumes, three vec4s
    // each (box: min + density, max + 0, falloff + edge; sphere: centre + density, radius + 1).
    height_fog_color: vec4<f32>,
    height_fog: vec4<f32>,
    height_fog_glow: vec4<f32>,
    mist_count: vec4<u32>,
    mist: array<vec4<f32>, 24>,
    // The mist grid (#301, `mist_grid_depth`), while `mist_count.y` is 1: x, y the distances (m)
    // of its first and last slice, zw its tiles across and down.
    mist_grid: vec4<f32>,
    // The light shafts (#279, `light_shafts.wgsl`): the inverse of `clip_from_world`; x steps,
    // y how far (m) they march, z render pixels per marched texel, w 1 while they draw.
    world_from_clip: mat4x4<f32>,
    shafts: vec4<f32>,
    // Screen-space ambient occlusion from the main pass's depth (#301, `light_counts.z` 2): the
    // previous frame's `clip_from_world`, whose pixels the AO texture holds.
    ao_clip_from_world: mat4x4<f32>,
    // Temporal anti-aliasing (#356, `renderer/taa.rs`): `clip_from_world` without its sub-pixel
    // jitter, and the previous frame's (without its jitter), between which motion vectors are
    // measured; x the previous frame's presentation time (s), y the dither patterns' offset this
    // frame (pixels; 0 without), z the material textures' mip bias, w 1 under temporal
    // anti-aliasing; xyz the previous frame's eye.
    unjittered_clip_from_world: mat4x4<f32>,
    previous_clip_from_world: mat4x4<f32>,
    temporal: vec4<f32>,
    previous_eye: vec4<f32>,
    // Cloud shadows (#374, `cloud_shadows.rs`): x the layer's height (m), y 1 / scale, z shade,
    // w 1 when on; x the coverage's bias, y 1 / softness, z coverage; each octave's drift (coarsest-octave
    // cells): octaves 0 and 1, then 2.
    clouds: vec4<f32>,
    cloud_cover: vec4<f32>,
    cloud_drift: array<vec4<f32>, 2>,
    // Irradiance volumes (#669): the first `environment.w`.
    irradiance_volumes: array<IrradianceVolume, MAX_IRRADIANCE_VOLUMES>,
}

// `irradiance_volume::MAX_VIEW_IRRADIANCE_VOLUMES`.
const MAX_IRRADIANCE_VOLUMES: u32 = 8u;

// `irradiance_volume::GpuIrradianceVolume`.
struct IrradianceVolume {
    // The rows of the world's transform into the volume's unit cube (±0.5).
    volume_from_world: array<vec4<f32>, 3>,
    // xyz: per axis, the share of the cube over which its weight rises from 0 at a face to 1;
    // w: intensity.
    falloff: vec4<f32>,
    // xyz: voxels per axis, w: the first of its texels in `irradiance_texels`.
    voxels: vec4<u32>,
}

// A point or spot light, laid out like Bevy's `ClusteredLight`.
struct Light {
    // Point: the cube-face projection's lower-right 2×2 terms. Spot: direction x and z, spot
    // scale, spot offset.
    light_custom_data: vec4<f32>,
    // rgb: colour × intensity / 4π, w: 1 / range².
    color_inverse_square_range: vec4<f32>,
    position_radius: vec4<f32>,
    flags: u32,
    shadow_depth_bias: f32,
    shadow_normal_bias: f32,
    shadow_map_near_z: f32,
    spot_light_tan_angle: f32,
    soft_shadow_size: f32,
    // Point: cube index. Spot: layer of `shadow_maps`.
    shadow_index: u32,
    _pad: u32,
}

const LIGHT_SHADOWS: u32 = 1u;
const LIGHT_SPOT_Y_NEGATIVE: u32 = 2u;

struct Instance {
    world_from_local: mat4x4<f32>,
    // The normal matrix's columns (xyz); their w the instance's tint (#277).
    normal_from_local: array<vec4<f32>, 3>,
    // x: 1 when the mesh has tangents, y: bit 0 set when the model matrix mirrors (negative
    // determinant) and bits 16–31 the fade (#277, `Appearance::fade_bits`), z: the skin's first
    // joint in `joint_matrices`.
    flags: vec4<u32>,
}

fn instance_normal_matrix(index: u32) -> mat3x3<f32> {
    let n = instances[index].normal_from_local;
    return mat3x3(n[0].xyz, n[1].xyz, n[2].xyz);
}

// The instance's tint (#277): white unless its `Appearance` sets one.
fn instance_tint(index: u32) -> vec3<f32> {
    let n = instances[index].normal_from_local;
    return vec3(n[0].w, n[1].w, n[2].w);
}

// The instance's fade (#277, `Appearance::fade_bits`): −32 767..=32 767 for −1..=1.
fn instance_fade_steps(index: u32) -> i32 {
    return i32(instances[index].flags.y >> 16u) - 32768;
}

fn instance_fade(index: u32) -> f32 {
    return f32(instance_fade_steps(index)) / 32767.0;
}

// Whether a fading instance's fragment at `position` (pixels) is dithered away (#277,
// `world::fade_keeps`): interleaved gradient noise (Jimenez 2014) in 32 767 steps against the
// fade's, the complement for a negative one, so `t` and `t − 1` split the pixels exactly. Whole
// instances (fade 1) keep every fragment.
fn faded_out(index: u32, position: vec2<f32>) -> bool {
    let v = instance_fade_steps(index);
    if (v == 32767) {
        return false;
    }
    let noise = fract(52.9829189 * fract(dot(floor(position), vec2(0.06711056, 0.00583715))));
    let n = i32(noise * 32767.0);
    if (v >= 0) {
        return n >= v;
    }
    return n < 32767 + v;
}

// Bevy `StandardMaterial` (the glTF core subset), see `world.rs`.
struct Material {
    base_color: vec4<f32>,
    // rgb: emissive radiance (cd/m²), a: how much exposure applies (1).
    emissive: vec4<f32>,
    metallic: f32,
    perceptual_roughness: f32,
    reflectance: f32,
    alpha_cutoff: f32,
    flags: u32,
    // The texture slots read at TEXCOORD_1 (#337, `uv_of`): bit i for slot i, the first five the
    // texture flags' own, `MATERIAL_UV1_SURFACE_MASK` the surface mask's.
    uv_channels: u32,
    // `MATERIAL_CARD_FADE` (#299): the facing at which a cut-out card starts to fade, and at which
    // it is gone.
    card_fade: vec2<f32>,
    // A water material's parameters (`water.wgsl`; zero for others): xyz absorption (1/m), w
    // ripple strength; rgb scattering albedo, w ripple drift (m/s); xy current (m/s), z ripple
    // scale (m), w 1 when the current follows TEXCOORD_0; x fallback depth (m), y refraction, z bits:
    // 1 when the vertex colour holds the local current and foam (#229), 2 when it holds the
    // liquid's thickness, w foam width (m); x wave
    // slope, y longest wavelength (m), zw wave direction (zero: downstream); x foam, y foam depth
    // (m), z caustics, w caustic cell (m); a film's bubbles, their size (m), marbling and sheen.
    water_absorption: vec4<f32>,
    water_scattering: vec4<f32>,
    water_flow: vec4<f32>,
    water_params: vec4<f32>,
    water_waves: vec4<f32>,
    water_effects: vec4<f32>,
    water_liquid: vec4<f32>,
    // x the wear in [0, 1] when `MATERIAL_WEAR` is set (#215).
    wear: vec4<f32>,
    // `MATERIAL_SAMPLING` (#263, `world.rs` `sampling_uniform`): x the `SAMPLING_*` bits, y the
    // seed; [metres per tile, hex scale, exponent, contrast], [hex skip, triplanar sharpness,
    // triplanar skip, macro scale (m)], [macro strength, specular AA variance and threshold
    // (`MATERIAL_SPECULAR_AA`, #264), 0].
    sampling_mode: vec4<u32>,
    sampling: array<vec4<f32>, 3>,
    // `MATERIAL_WIND` (#273): sway, height, branch, flutter (m).
    wind: vec4<f32>,
    // Foliage translucency (#274): diffuse transmission (0 without), thickness (m), forward
    // scatter, its exponent.
    translucency: vec4<f32>,
    // Surface detail (#314, `surface_detail`): `MATERIAL_DETAIL_NORMAL`'s repeats per base
    // repeat, strength, fade start and end (m); `MATERIAL_MOSS`'s albedo and roughness, then
    // facing, softness, amount, flatten; `MATERIAL_WETNESS`'s amount, darkening, roughness, and
    // `MATERIAL_WET_HEIGHT`'s level and fade (m); the moss's and wetness's mask sources
    // (`surface_mask`).
    detail: vec4<f32>,
    moss_color: vec4<f32>,
    moss: vec4<f32>,
    wetness: vec4<f32>,
    wet_height: vec4<f32>,
    surface_masks: vec4<u32>,
    // `MATERIAL_FOLIAGE_VOLUME` (#342, `foliage_volume`): the crown's centre (mesh frame, m) and
    // near share; its half-axes (m) and far share; the far share's distance (m), the interior
    // shade, the density and the self-shadow share; the sheen (linear RGB) and its roughness.
    volume_centre: vec4<f32>,
    volume_radii: vec4<f32>,
    volume: vec4<f32>,
    volume_sheen: vec4<f32>,
    // `MATERIAL_DEPTH_MAP` (#362, `parallaxed`): the depth scale (UV units), most layers, relief
    // mapping's binary steps and 1 for relief mapping; the fade's start and end (m; zero without).
    parallax: vec4<f32>,
    parallax_fade: vec4<f32>,
    // `MATERIAL_IMPOSTOR` (#388, `impostor_sample`): the sphere's centre (mesh frame, m) and
    // radius; frames per side, 1 for the whole-sphere layout, the depth range (m).
    impostor: vec4<f32>,
    impostor_grid: vec4<f32>,
    // `MATERIAL_LAYERED` (#393, #549, `layered::uniform`, `sample_material_layered`): x the
    // `LAYERED_*` bits, y the mask channels (4 bits per overlay, 0 none, 1–8 R–A1; the cavity's
    // at bit 28), z the overlays' slope, aspect and threshold bits, w the layer each layer is
    // read as (3 bits each); per layer (base first) 1 / metres per tile, roughness and normal
    // strength, and its colour's and normal map's array layers (16 bits each); per overlay its
    // threshold start and width and amount, its slope facing and softness and aspect facing and
    // softness, its aspect direction (world xz); the cavity colour and strength; the triplanar
    // sharpness and skip.
    layered_mode: vec4<u32>,
    layered_layers: array<vec4<f32>, 8>,
    layered_index: array<vec4<u32>, 2>,
    layered_cover: array<vec4<f32>, 7>,
    layered_terms: array<vec4<f32>, 7>,
    layered_aspect: array<vec4<f32>, 7>,
    layered_cavity: vec4<f32>,
    layered_projection: vec4<f32>,
    // The layers' hex tiling (#550, `layer_hex`): x layer k's `LAYERED_HEX` bit and its height
    // weight's, y its rotation (2 bits each); per layer its lattice scale, exponent, contrast and
    // skip; its seed.
    layered_hex_mode: vec4<u32>,
    layered_hex: array<vec4<f32>, 8>,
    layered_seed: array<vec4<u32>, 2>,
}

const MATERIAL_BASE_COLOR_TEXTURE: u32 = 1u;
const MATERIAL_EMISSIVE_TEXTURE: u32 = 2u;
const MATERIAL_METALLIC_ROUGHNESS_TEXTURE: u32 = 4u;
const MATERIAL_OCCLUSION_TEXTURE: u32 = 8u;
const MATERIAL_NORMAL_MAP: u32 = 16u;
const MATERIAL_DOUBLE_SIDED: u32 = 32u;
const MATERIAL_UNLIT: u32 = 64u;
const MATERIAL_ALPHA_BLEND: u32 = 256u;
// A wear mask is bound (#215); bits 10 and 11 hold its kind (`WEAR_*`).
const MATERIAL_WEAR: u32 = 512u;
const MATERIAL_WEAR_KIND_SHIFT: u32 = 10u;
// `AlphaMode::AlphaToCoverage` (#276; with the mask bit).
const MATERIAL_ALPHA_TO_COVERAGE: u32 = 262144u;
// `material::CardFade` (#299): cut-out cards fade as they turn edge-on to the camera.
const MATERIAL_CARD_FADE: u32 = 524288u;
// An object-space normal map (#329, `material::NormalMapSpace::Object`; with the normal map bit).
const MATERIAL_OBJECT_NORMAL_MAP: u32 = 33554432u;
// The texture flags (base colour, emissive, metallic-roughness, occlusion, normal map), which are
// also their slots' bits in `material.uv_channels` (#337).
const MATERIAL_TEXTURE_FLAGS: u32 = 31u;
// The surface mask's bit in `material.uv_channels` (slot 7).
const MATERIAL_UV1_SURFACE_MASK: u32 = 128u;

// The UV a texture reads (#337, `world.rs` `uv_channel_bits`): `uv1` (TEXCOORD_1) when its `slot`
// bit (its texture flag, or `MATERIAL_UV1_SURFACE_MASK`) is set in `material.uv_channels`. A mesh
// without a second UV set reads TEXCOORD_0 as `uv1` (`world::streams`), as Bevy falls back.
fn uv_of(slot: u32, uv: vec2<f32>, uv1: vec2<f32>) -> vec2<f32> {
    return select(uv, uv1, (material.uv_channels & slot) != 0u);
}
// `material::FoliageVolume` (#342): leaves shade as their crown's volume.
const MATERIAL_FOLIAGE_VOLUME: u32 = 67108864u;
// `material::BakedOcclusion` (#373, `baked_occlusion`): micro-shadowing and specular occlusion from
// the occlusion map (with `MATERIAL_OCCLUSION_TEXTURE`).
const MATERIAL_MICRO_SHADOWING: u32 = 268435456u;
const MATERIAL_BAKED_SPECULAR_OCCLUSION: u32 = 536870912u;

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
// Per view, the indices of the instances that survived frustum culling; draws index into it.
@group(0) @binding(2) var<storage, read> visible: array<u32>;
// The joint palettes of the frame's skins; a skinned instance's run starts at `flags.z`.
@group(0) @binding(3) var<storage, read> joint_matrices: array<mat4x4<f32>>;
// The mist grid (#301): per tile, the mist volumes' optical depth at each slice distance, 4
// slices a texel (`mist_grid_texel`), and its linear clamping sampler.
@group(0) @binding(4) var mist_grid_texture: texture_2d<f32>;
@group(0) @binding(5) var mist_grid_sampler: sampler;
// Main pass only.
@group(1) @binding(0) var shadow_maps: texture_depth_2d_array;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(3) var diffuse_environment_map: texture_cube<f32>;
@group(1) @binding(4) var specular_environment_map: texture_cube<f32>;
@group(1) @binding(5) var environment_map_sampler: sampler;
@group(1) @binding(6) var<storage, read> lights: array<Light>;
@group(1) @binding(7) var point_shadow_maps: texture_depth_cube_array;
// Non-comparison sampler for the soft-shadow blocker search.
@group(1) @binding(8) var shadow_linear_sampler: sampler;
// The sky's transmittance LUT (a 1² placeholder without a sky).
@group(1) @binding(9) var atmosphere_transmittance_texture: texture_2d<f32>;
@group(1) @binding(10) var atmosphere_transmittance_sampler: sampler;
// Screen-space ambient occlusion (#232): the visibility per pixel of the scene's targets, read
// only while `frame.light_counts.z` is 1.
@group(1) @binding(13) var ambient_occlusion_texture: texture_2d<f32>;
// The irradiance volumes' voxels (#669), `Rgb9e5Ufloat` in the layout of Bevy's 3D texture; read
// only while `frame.environment.w` is above 0. Fragment stage only.
@group(1) @binding(16) var<storage, read> irradiance_texels: array<u32>;
// Shadow pass only: the cascade being rendered (dynamic offset).
@group(1) @binding(2) var<uniform> cascade_clip_from_world: mat4x4<f32>;
// Both passes: the draw's material. Empty texture slots hold a white texel and are not sampled.
@group(2) @binding(0) var<uniform> material: Material;
@group(2) @binding(1) var base_color_texture: texture_2d<f32>;
@group(2) @binding(2) var base_color_sampler: sampler;
// The emissive's and the depth map's slots are 2D arrays (#549, `world::ARRAY_SLOTS`): a layered
// surface's colours and normal maps, else the material's texture as layer 0.
@group(2) @binding(3) var emissive_texture: texture_2d_array<f32>;
@group(2) @binding(4) var emissive_sampler: sampler;
@group(2) @binding(5) var metallic_roughness_texture: texture_2d<f32>;
@group(2) @binding(6) var metallic_roughness_sampler: sampler;
@group(2) @binding(7) var occlusion_texture: texture_2d<f32>;
@group(2) @binding(8) var occlusion_sampler: sampler;
@group(2) @binding(9) var normal_map_texture: texture_2d<f32>;
@group(2) @binding(10) var normal_map_sampler: sampler;
@group(2) @binding(11) var wear_mask: texture_2d<f32>;
@group(2) @binding(12) var wear_mask_sampler: sampler;
// Lit materials only (#314; a water material's group stops before them).
@group(2) @binding(13) var detail_normal_texture: texture_2d<f32>;
@group(2) @binding(14) var detail_normal_sampler: sampler;
@group(2) @binding(15) var surface_mask_texture: texture_2d<f32>;
@group(2) @binding(16) var surface_mask_sampler: sampler;
// The depth map (#362, `parallaxed`); lit materials only.
@group(2) @binding(17) var depth_map_texture: texture_2d_array<f32>;
@group(2) @binding(18) var depth_map_sampler: sampler;

struct VertexIn {
    @builtin(instance_index) instance: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    // `_WIND` (#312): the wind's weights for `MATERIAL_WIND_ATTRIBUTE`; zero without.
    @location(7) wind: vec4<f32>,
    // TEXCOORD_1 (#337): TEXCOORD_0 on a mesh without a second UV set.
    @location(8) uv1: vec2<f32>,
    // `_SURFACE_MASK_1` (#549): a layered surface's second mask, read where `SURFACE_MASK_1`;
    // the wind weights' bytes on a mesh without one.
    @location(9) surface_mask_1: vec4<f32>,
}

// A skinned mesh's vertex: `VertexIn` plus `JOINTS_0` and `WEIGHTS_0`.
struct SkinnedVertexIn {
    @builtin(instance_index) instance: u32,
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joint_indices: vec4<u32>,
    @location(6) joint_weights: vec4<f32>,
    @location(7) wind: vec4<f32>,
    @location(8) uv1: vec2<f32>,
    @location(9) surface_mask_1: vec4<f32>,
}

// Whether the pipeline draws blended materials (a pipeline constant, `warm_up::Family::Lit`):
// the light scattered in by the water in front of them (#230) is compiled into no other.
override LIT_BLENDED: bool = false;

// Which optional material features the pipeline's fragment stage is compiled with
// (`pipelines::LitKind`): all of them unless the pipeline says otherwise. A driver compiles every
// branch of the ones it has, taken or not, so a material is drawn with only those it asks for
// (`docs/consumer-integration.md`, "What a lit pipeline costs to compile").
// Layered surfaces (#393).
override LIT_LAYERED: bool = true;
// Foliage: translucency (#274), the crown's volume (#342) and the edge-on card fade (#299).
override LIT_FOLIAGE: bool = true;
// Non-repetitive sampling (#263).
override LIT_SAMPLING: bool = true;
// Wear (#215), parallax mapping (#362) and impostors (#388).
override LIT_UNCOMMON: bool = true;

// Whether the material has each of them. Read these, not the flags: a branch on the flag alone is
// compiled into every pipeline.
fn has_layers() -> bool {
    return LIT_LAYERED && (material.flags & MATERIAL_LAYERED) != 0u;
}
fn has_foliage_volume() -> bool {
    return LIT_FOLIAGE && (material.flags & MATERIAL_FOLIAGE_VOLUME) != 0u;
}
fn has_card_fade() -> bool {
    return LIT_FOLIAGE && (material.flags & MATERIAL_CARD_FADE) != 0u;
}
fn has_sampling() -> bool {
    return LIT_SAMPLING && (material.flags & MATERIAL_SAMPLING) != 0u;
}
fn has_wear() -> bool {
    return LIT_UNCOMMON && (material.flags & MATERIAL_WEAR) != 0u;
}
fn has_depth_map() -> bool {
    return LIT_UNCOMMON && (material.flags & MATERIAL_DEPTH_MAP) != 0u;
}
fn is_impostor() -> bool {
    return LIT_UNCOMMON && (material.flags & MATERIAL_IMPOSTOR) != 0u;
}

// Whether the mesh has a second surface mask stream (#549; a pipeline constant per vertex kind,
// `warm_up::lit_vertex_options`).
override SURFACE_MASK_1: bool = false;

fn unskinned(in: SkinnedVertexIn) -> VertexIn {
    return VertexIn(
        in.instance, in.position, in.normal, in.uv, in.tangent, in.color, in.wind, in.uv1,
        in.surface_mask_1,
    );
}

// Bevy `skin_model`. The palette is in the mesh's local space, so the instance's model matrix
// then places the skinned mesh (Bevy's joints are in world space and replace it).
fn skinned_world_from_local(index: u32, joints: vec4<u32>, weights: vec4<f32>) -> mat4x4<f32> {
    let base = instances[index].flags.z;
    let skin = weights.x * joint_matrices[base + joints.x]
        + weights.y * joint_matrices[base + joints.y]
        + weights.z * joint_matrices[base + joints.z]
        + weights.w * joint_matrices[base + joints.w];
    return instances[index].world_from_local * skin;
}

// Bevy `inverse_transpose_3x3m`.
fn inverse_transpose_3x3(m: mat3x3<f32>) -> mat3x3<f32> {
    let x = cross(m[1], m[2]);
    let y = cross(m[2], m[0]);
    let z = cross(m[0], m[1]);
    let det = dot(m[2], z);
    return mat3x3<f32>(x / det, y / det, z / det);
}

fn linear_part(m: mat4x4<f32>) -> mat3x3<f32> {
    return mat3x3(m[0].xyz, m[1].xyz, m[2].xyz);
}

// The material's base colour times its texture (Bevy samples it the same way in the main pass
// and, for alpha-masked casters, the shadow pass).
fn textured_base_color(uv: vec2<f32>) -> vec4<f32> {
    var color = material.base_color;
    if ((material.flags & MATERIAL_BASE_COLOR_TEXTURE) != 0u) {
        color *= textureSample(base_color_texture, base_color_sampler, uv);
    }
    return color;
}

// The base colour the cut-outs of the shadow pass and the prepass test at `uv`, the base colour's
// UV (`uv_of`): as `textured_base_color`, or through the material's sampling (#263), the same taps
// as the main pass. A base colour on TEXCOORD_1 (#337) is read as it is, outside the sampling.
fn coverage_base_color(uv: vec2<f32>, world: vec3<f32>, normal: vec3<f32>) -> vec4<f32> {
    if (has_sampling()
        && (material.uv_channels & MATERIAL_BASE_COLOR_TEXTURE) == 0u) {
        return material.base_color * sampling_maps(world, normal, uv, true).base;
    }
    return textured_base_color(uv);
}

// ---------------------------------------------------------------- foliage wind (#273)

// `wind::displace`, ported term for term (three-lighting's `windDisplace` too): the main bend of
// the plant from its instance's origin, then branch and leaf motion, on the clock of
// `Scene::time`. Without wind or a `FoliageWind` the vertex stays where it is.
const MATERIAL_WIND: u32 = 65536u;
const MATERIAL_WIND_VERTEX_COLOR: u32 = 131072u;
// The weights from their own attribute, `_WIND` (#312); the colour keeps tinting.
const MATERIAL_WIND_ATTRIBUTE: u32 = 1048576u;
const TAU: f32 = 6.283185307179586;

// `color` is the vertex's `COLOR_0`, `wind` its `_WIND`: where `MATERIAL_WIND_VERTEX_COLOR` or
// `MATERIAL_WIND_ATTRIBUTE` read the weights from.
fn wind_displace(
    world: vec3<f32>,
    origin: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    wind: vec4<f32>,
) -> vec3<f32> {
    return wind_displace_at(world, origin, normal, color, wind, frame.disks.z);
}

// `wind_displace` at `time` (s): the frame before's for motion vectors (#356).
fn wind_displace_at(
    world: vec3<f32>,
    origin: vec3<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    wind: vec4<f32>,
    time: f32,
) -> vec3<f32> {
    if ((material.flags & MATERIAL_WIND) == 0u || frame.wind.z <= 0.0) {
        return world;
    }
    let m = material.wind;
    let dir = vec3(frame.wind.x, 0.0, frame.wind.y);
    // Each plant's own phase, from its origin; gusts travel downwind (`wind_gust_at`).
    let phase = fract(origin.x * 0.1031 + origin.z * 0.1137) * TAU;
    var strength = frame.wind.z;
    if (frame.wind.w > 0.0) {
        strength *= 1.0 + frame.wind.w * wind_gust_at(origin.xz, time, frame.wind.xy, frame.wind_gust.x, frame.wind_gust.y);
    }

    let h = min(max(world.y - origin.y, 0.0) / m.y, 1.0);
    var branch_w = h;
    var flutter_w = h;
    var offset = 0.0;
    if ((material.flags & MATERIAL_WIND_VERTEX_COLOR) != 0u) {
        branch_w = color.r;
        flutter_w = color.g;
        offset = color.b * TAU;
    } else if ((material.flags & MATERIAL_WIND_ATTRIBUTE) != 0u) {
        branch_w = wind.x;
        flutter_w = wind.y;
        offset = wind.z * TAU;
    }

    // The main bend: a steady lean plus a slow sway, keeping the distance from the origin.
    let lean = m.x * strength * (0.75 + 0.25 * sin(time * 1.3 + phase)) * h * h;
    let rest = world - origin;
    let bent = rest + dir * lean;
    let bent_length = length(bent);
    var p = world;
    if (bent_length > 0.0) {
        p = origin + bent * (length(rest) / bent_length);
    }
    // Branches bob up and down and along the wind; leaves flutter along their normal.
    let b = phase + offset + (world.x + world.y + world.z) * 0.7;
    p += (dir * 0.5 + vec3(0.0, 1.0, 0.0)) * (m.z * strength * branch_w * sin(time * 3.1 + b));
    p += normal * (m.w * strength * flutter_w * sin(time * 9.7 + 2.3 * b));
    return p;
}

// ---------------------------------------------------------------- shadow pass

// Shadow pancaking, as in Bevy: casters between the sun and the cascade's near plane clamp onto
// it per fragment (reverse Z, orthographic, so w == 1). With `DEPTH_CLIP_CONTROL` the pipeline
// leaves depth unclipped and the rasterizer clamps; otherwise `shadow_emulated_*` clamp in the
// fragment shader. Clamping per vertex instead would bend the depth of large triangles that
// reach past the near plane (a ground plane stretching towards a low sun).
//
// Alpha-masked and blended casters cut their shadows out by the base colour's alpha
// (`shadow_masked_fs`, Bevy `prepass_alpha_discard`).
struct ShadowOut {
    @builtin(position) clip: vec4<f32>,
    // The base colour's UV (`uv_of`, #337).
    @location(0) uv: vec2<f32>,
    @location(1) unclipped_depth: f32,
    // For a world-mapped material's cut-out (#263): the world position and normal.
    @location(2) world: vec3<f32>,
    @location(3) normal: vec3<f32>,
    // For a fading instance's dither (#277).
    @location(4) @interpolate(flat) instance: u32,
}

fn shadow_out(index: u32, world: vec3<f32>, uv: vec2<f32>, normal: vec3<f32>) -> ShadowOut {
    var out: ShadowOut;
    out.clip = cascade_clip_from_world * vec4(world, 1.0);
    out.uv = uv;
    out.world = world;
    out.normal = normal;
    out.unclipped_depth = out.clip.z;
    out.instance = index;
    return out;
}

// A caster that reads its material (masked, blended or in the wind): moved by the wind like the
// lit pass (#273), from the instance's origin `origin_from` places.
fn shadow_vertex(
    index: u32,
    world_from_local: mat4x4<f32>,
    origin_from: mat4x4<f32>,
    position: vec3<f32>,
    uv: vec2<f32>,
    normal: vec3<f32>,
    color: vec4<f32>,
    wind: vec4<f32>,
) -> ShadowOut {
    var world = (world_from_local * vec4(position, 1.0)).xyz;
    if ((material.flags & MATERIAL_WIND) != 0u) {
        // The leaves flutter along the normal the lit pass has.
        var n = normal;
        if (any(normal != vec3(0.0))) {
            n = normalize(inverse_transpose_3x3(linear_part(world_from_local)) * normal);
        }
        world = wind_displace(world, origin_from[3].xyz, n, color, wind);
    }
    return shadow_out(index, world, uv, linear_part(world_from_local) * normal);
}

fn shadow_unskinned(in: VertexIn) -> ShadowOut {
    let index = visible[in.instance];
    if (is_impostor()) {
        // The card faces the light (#388), bent by the wind as the lit pass bends it.
        let corner = impostor_corner(index, in.uv, projection_viewer(cascade_clip_from_world));
        let origin = instances[index].world_from_local[3].xyz;
        let world = wind_displace(corner, origin, vec3(0.0), vec4(1.0), in.wind);
        // The card unbent (`normal`): what the cut-out samples, so the picture sways with it.
        return shadow_out(index, world, in.uv, corner);
    }
    let model = instances[index].world_from_local;
    let uv = uv_of(MATERIAL_BASE_COLOR_TEXTURE, in.uv, in.uv1);
    return shadow_vertex(index, model, model, in.position, uv, in.normal, in.color, in.wind);
}

fn shadow_skinned(in: SkinnedVertexIn) -> ShadowOut {
    let index = visible[in.instance];
    let model = skinned_world_from_local(index, in.joint_indices, in.joint_weights);
    return shadow_vertex(
        index,
        model,
        instances[index].world_from_local,
        in.position,
        uv_of(MATERIAL_BASE_COLOR_TEXTURE, in.uv, in.uv1),
        in.normal,
        in.color,
        in.wind,
    );
}

@vertex
fn shadow_vs(in: VertexIn) -> ShadowOut {
    return shadow_unskinned(in);
}

@vertex
fn shadow_emulated_vs(in: VertexIn) -> ShadowOut {
    var out = shadow_unskinned(in);
    out.clip.z = min(out.clip.z, 1.0);
    return out;
}

@vertex
fn shadow_skinned_vs(in: SkinnedVertexIn) -> ShadowOut {
    return shadow_skinned(in);
}

@vertex
fn shadow_emulated_skinned_vs(in: SkinnedVertexIn) -> ShadowOut {
    var out = shadow_skinned(in);
    out.clip.z = min(out.clip.z, 1.0);
    return out;
}

// An opaque caster's shadow reads neither its UV nor its material, so its pipelines take the
// position stream alone (a skinned one also the joints and weights) and no material group (#174).
struct ShadowVertexIn {
    @builtin(instance_index) instance: u32,
    @location(0) position: vec3<f32>,
}

struct SkinnedShadowVertexIn {
    @builtin(instance_index) instance: u32,
    @location(0) position: vec3<f32>,
    @location(5) joint_indices: vec4<u32>,
    @location(6) joint_weights: vec4<f32>,
}

fn shadow_opaque(in: ShadowVertexIn) -> ShadowOut {
    let index = visible[in.instance];
    let world = instances[index].world_from_local * vec4(in.position, 1.0);
    return shadow_out(index, world.xyz, vec2(0.0), vec3(0.0));
}

fn shadow_opaque_skinned(in: SkinnedShadowVertexIn) -> ShadowOut {
    let index = visible[in.instance];
    let model = skinned_world_from_local(index, in.joint_indices, in.joint_weights);
    return shadow_out(index, (model * vec4(in.position, 1.0)).xyz, vec2(0.0), vec3(0.0));
}

@vertex
fn shadow_opaque_vs(in: ShadowVertexIn) -> ShadowOut {
    return shadow_opaque(in);
}

@vertex
fn shadow_opaque_emulated_vs(in: ShadowVertexIn) -> ShadowOut {
    var out = shadow_opaque(in);
    out.clip.z = min(out.clip.z, 1.0);
    return out;
}

@vertex
fn shadow_opaque_skinned_vs(in: SkinnedShadowVertexIn) -> ShadowOut {
    return shadow_opaque_skinned(in);
}

@vertex
fn shadow_opaque_emulated_skinned_vs(in: SkinnedShadowVertexIn) -> ShadowOut {
    var out = shadow_opaque_skinned(in);
    out.clip.z = min(out.clip.z, 1.0);
    return out;
}

fn shadow_alpha_discard(in: ShadowOut) {
    if (is_impostor()) {
        let a = impostor_shadow_coverage(in.instance, in.normal, projection_viewer(cascade_clip_from_world));
        if (a < prepass_alpha_cutoff() || faded_out(in.instance, in.clip.xy)) {
            discard;
        }
        return;
    }
    if (coverage_base_color(in.uv, in.world, in.normal).a < prepass_alpha_cutoff()
        || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
}

@fragment
fn shadow_masked_fs(in: ShadowOut) {
    shadow_alpha_discard(in);
}

@fragment
fn shadow_emulated_fs(in: ShadowOut) -> @builtin(frag_depth) f32 {
    return min(in.unclipped_depth, 1.0);
}

@fragment
fn shadow_emulated_masked_fs(in: ShadowOut) -> @builtin(frag_depth) f32 {
    shadow_alpha_discard(in);
    return min(in.unclipped_depth, 1.0);
}

// ---------------------------------------------------------------- main pass

struct VertexOut {
    // Invariant: the masked depth prepass and the shading over it (#327) compute the same depth.
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) instance: u32,
    @location(3) uv: vec2<f32>,
    @location(4) tangent: vec4<f32>,
    @location(5) color: vec4<f32>,
    // TEXCOORD_1 (#337).
    @location(6) uv1: vec2<f32>,
    // A layered surface's masks (#393, `_SURFACE_MASK`): the bytes `wind` reads.
    @location(7) surface_mask: vec4<f32>,
}

// Bevy `mesh_normal_local_to_world` and `mesh_tangent_local_to_world`: normalised per vertex
// (MikkTSpace), not again per fragment.
fn lit_vertex(
    in: VertexIn,
    index: u32,
    world_from_local: mat4x4<f32>,
    world_normal: vec3<f32>,
) -> VertexOut {
    let world = vec4(
        wind_displace(
            (world_from_local * vec4(in.position, 1.0)).xyz,
            instances[index].world_from_local[3].xyz,
            world_normal,
            in.color,
            in.wind,
        ),
        1.0,
    );
    var out: VertexOut;
    out.clip = frame.clip_from_world * world;
    out.world = world.xyz;
    out.normal = world_normal;
    out.tangent = in.tangent;
    if (any(in.tangent != vec4(0.0))) {
        let sign = select(1.0, -1.0, (instances[index].flags.y & 1u) != 0u);
        out.tangent = vec4(
            normalize(linear_part(world_from_local) * in.tangent.xyz),
            in.tangent.w * sign,
        );
    }
    out.instance = index;
    out.uv = in.uv;
    out.uv1 = in.uv1;
    out.surface_mask = in.wind;
    if (has_layers()) {
        // A layered surface reads no tangents (#393): its second mask (#549) takes their
        // interpolant, zero on a mesh without one.
        out.tangent = select(vec4(0.0), in.surface_mask_1, SURFACE_MASK_1);
    }
    // The instance's tint (#277) multiplies the vertex colour, as three's `instanceColor`.
    out.color = vec4(in.color.rgb * instance_tint(index), in.color.a);
    if ((material.flags & MATERIAL_WIND_VERTEX_COLOR) != 0u) {
        // The colour carries the wind's weights (#273): only its alpha and the tint stay.
        out.color = vec4(instance_tint(index), in.color.a);
    }
    return out;
}

@vertex
fn lit_vs(in: VertexIn) -> VertexOut {
    let index = visible[in.instance];
    if (is_impostor()) {
        return impostor_vertex(in, index);
    }
    let inst = instances[index];
    var normal = in.normal;
    if (any(in.normal != vec3(0.0))) {
        normal = normalize(instance_normal_matrix(index) * in.normal);
    }
    return lit_vertex(in, index, inst.world_from_local, normal);
}

// Bevy's skinned path: the skinned model matrix replaces the instance's for positions and
// tangents, and normals go through its inverse transpose (`skin_normals`).
@vertex
fn lit_skinned_vs(in: SkinnedVertexIn) -> VertexOut {
    let index = visible[in.instance];
    let model = skinned_world_from_local(index, in.joint_indices, in.joint_weights);
    let normal = normalize(inverse_transpose_3x3(linear_part(model)) * in.normal);
    return lit_vertex(unskinned(in), index, model, normal);
}

fn perceptual_roughness_to_roughness(p: f32) -> f32 {
    let c = clamp(p, 0.089, 1.0);
    return c * c;
}

fn D_GGX(roughness: f32, NdotH: f32) -> f32 {
    let one_minus = 1.0 - NdotH * NdotH;
    let a = NdotH * roughness;
    let k = roughness / (one_minus + a * a);
    return k * k * (1.0 / PI);
}

fn V_SmithGGXCorrelated(roughness: f32, NdotV: f32, NdotL: f32) -> f32 {
    let a2 = roughness * roughness;
    let lambda_v = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    let lambda_l = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);
    return 0.5 / (lambda_v + lambda_l);
}

fn F_Schlick(f0: f32, f90: f32, VdotH: f32) -> f32 {
    return f0 + (f90 - f0) * pow(1.0 - VdotH, 5.0);
}

fn F_Schlick_vec(f0: vec3<f32>, f90: f32, VdotH: f32) -> vec3<f32> {
    return f0 + (f90 - f0) * pow(1.0 - VdotH, 5.0);
}

fn fresnel(f0: vec3<f32>, LdotH: f32) -> vec3<f32> {
    let f90 = saturate(dot(f0, vec3(50.0 * 0.33)));
    return F_Schlick_vec(f0, f90, LdotH);
}

// Polynomial approximation of the split-sum DFG terms (Karis, mobile).
fn F_AB(perceptual_roughness: f32, NdotV: f32) -> vec2<f32> {
    let c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    let r = perceptual_roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return max(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.00005));
}

fn env_brdf_approx(f0: vec3<f32>, f_ab: vec2<f32>) -> vec3<f32> {
    return f0 * f_ab.x + f_ab.y;
}

fn sample_hardware(uv: vec2<f32>, depth: f32, layer: u32) -> f32 {
    return textureSampleCompareLevel(shadow_maps, shadow_sampler, uv, layer, depth);
}

// Bevy `sample_shadow_map_castano_thirteen`: a 13-tap Gaussian from 9 hardware PCF taps.
// https://web.archive.org/web/20230210095515/http://the-witness.net/news/2013/09/shadow-mapping-summary-part-1
fn sample_gaussian(light_local: vec2<f32>, depth: f32, layer: u32) -> f32 {
    let size = vec2<f32>(textureDimensions(shadow_maps));
    let inv = 1.0 / size;
    let uv = light_local * size;
    var base_uv = floor(uv + 0.5);
    let s = uv.x + 0.5 - base_uv.x;
    let t = uv.y + 0.5 - base_uv.y;
    base_uv = (base_uv - 0.5) * inv;

    let uw = vec3(4.0 - 3.0 * s, 7.0, 1.0 + 3.0 * s);
    let u = vec3((3.0 - 2.0 * s) / uw.x - 2.0, (3.0 + s) / uw.y, s / uw.z + 2.0);
    let vw = vec3(4.0 - 3.0 * t, 7.0, 1.0 + 3.0 * t);
    let v = vec3((3.0 - 2.0 * t) / vw.x - 2.0, (3.0 + t) / vw.y, t / vw.z + 2.0);

    var sum = 0.0;
    for (var j = 0u; j < 3u; j++) {
        for (var i = 0u; i < 3u; i++) {
            sum += uw[i] * vw[j] * sample_hardware(base_uv + vec2(u[i], v[j]) * inv, depth, layer);
        }
    }
    return sum * (1.0 / 144.0);
}

// Bevy `sample_directional_cascade`.
fn sample_cascade(cascade: u32, world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let texel_size = frame.cascade_params[cascade].y;
    let offset = world
        + frame.shadow.y * texel_size * normal
        + frame.shadow.x * frame.direction_to_light.xyz;
    let clip = frame.cascade_clip_from_world[cascade] * vec4(offset, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if (any(ndc.xy < vec2(-1.0)) || ndc.z < 0.0 || any(ndc > vec3(1.0))) {
        return 1.0;
    }
    let uv = ndc.xy * vec2(0.5, -0.5) + vec2(0.5);
    if (frame.flags.w > 0.5) {
        return sample_gaussian(uv, ndc.z, cascade);
    }
    return sample_hardware(uv, ndc.z, cascade);
}

// Bevy `fetch_directional_shadow`: pick the cascade by view depth, blend into the next one
// across the overlap.
fn sun_shadow(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let depth = -(frame.view_from_world * vec4(world, 1.0)).z;
    let count = u32(frame.shadow.w);
    var cascade = count;
    for (var i = 0u; i < count; i++) {
        if (depth < frame.cascade_params[i].x) {
            cascade = i;
            break;
        }
    }
    if (cascade >= count) {
        return 1.0;
    }
    var shadow = sample_cascade(cascade, world, normal);
    let next = cascade + 1u;
    if (next < count) {
        let this_far = frame.cascade_params[cascade].x;
        let next_near = (1.0 - frame.shadow.z) * this_far;
        if (depth >= next_near) {
            let next_shadow = sample_cascade(next, world, normal);
            shadow = mix(shadow, next_shadow, (depth - next_near) / (this_far - next_near));
        }
    }
    return shadow;
}

// ---------------------------------------------------------------- point and spot lights

// Bevy's `shadow_sampling.wesl` constants ("determined by trial and error").
const SPOT_SHADOW_TEXEL_SIZE: f32 = 0.0134277345;
const POINT_SHADOW_SCALE: f32 = 0.003;
const POINT_SHADOW_TEMPORAL_OFFSET_SCALE: f32 = 0.5;

// The D3D 8× MSAA sample positions and a unit Gaussian's weights at them.
const D3D_SAMPLE_POINT_POSITIONS: array<vec2<f32>, 8> = array(
    vec2( 0.125, -0.375),
    vec2(-0.125,  0.375),
    vec2( 0.625,  0.125),
    vec2(-0.375, -0.625),
    vec2(-0.625,  0.625),
    vec2(-0.875, -0.125),
    vec2( 0.375,  0.875),
    vec2( 0.875, -0.875),
);
const D3D_SAMPLE_POINT_COEFFS: array<f32, 8> = array(
    0.157112, 0.157112, 0.138651, 0.130251, 0.114946, 0.114946, 0.107982, 0.079001,
);
// Jimenez 2014 spiral (Bevy `utils::SPIRAL_OFFSET_*`).
const SPIRAL_OFFSETS: array<vec2<f32>, 8> = array(
    vec2(-0.7071,  0.7071),
    vec2(-0.0000, -0.8750),
    vec2( 0.5303,  0.5303),
    vec2(-0.6250, -0.0000),
    vec2( 0.3536, -0.3536),
    vec2(-0.0000,  0.3750),
    vec2(-0.1768, -0.1768),
    vec2( 0.1250,  0.0000),
);

// Bevy `maths::orthonormalize`.
fn orthonormalize(z_basis: vec3<f32>) -> mat3x3<f32> {
    let sign = select(-1.0, 1.0, z_basis.z >= 0.0);
    let a = -1.0 / (sign + z_basis.z);
    let b = z_basis.x * z_basis.y * a;
    let x_basis = vec3(1.0 + sign * z_basis.x * z_basis.x * a, sign * b, -sign * z_basis.x);
    let y_basis = vec3(b, sign + z_basis.y * z_basis.y * a, -z_basis.y);
    return mat3x3(x_basis, y_basis, z_basis);
}

// Bevy `interleaved_gradient_noise`.
fn interleaved_gradient_noise(pixel_coordinates: vec2<f32>, frame_index: u32) -> f32 {
    let xy = pixel_coordinates + 5.588238 * f32(frame_index % 64u);
    return fract(52.9829189 * fract(0.06711056 * xy.x + 0.00583715 * xy.y));
}

// Bevy `random_rotation_matrix`, non-temporal (frame 1).
fn random_rotation_matrix(scale: vec2<f32>) -> mat2x2<f32> {
    let random_angle = 2.0 * PI * interleaved_gradient_noise(scale, 1u);
    let m = vec2(sin(random_angle), cos(random_angle));
    return mat2x2(m.y, -m.x, m.x, m.y);
}

// Bevy `getDistanceAttenuation`: inverse square with a smooth window at the light's range.
fn get_distance_attenuation(distance_square: f32, inverse_range_squared: f32) -> f32 {
    let factor = distance_square * inverse_range_squared;
    let smooth_factor = saturate(1.0 - factor * factor);
    return smooth_factor * smooth_factor * 1.0 / max(distance_square, 0.0001);
}

fn specular_fix_remap(a: f32) -> f32 {
    let inv_a_sq = (1.0 - a) * (1.0 - a);
    return 1.0 - inv_a_sq * inv_a_sq;
}

struct Surface {
    P: vec3<f32>,
    N: vec3<f32>,
    V: vec3<f32>,
    R: vec3<f32>,
    NdotV: f32,
    roughness: f32,
    diffuse_color: vec3<f32>,
    F0: vec3<f32>,
    f_ab: vec2<f32>,
    // The cavity's aperture for micro-shadowing (#373, `micro_shadowing`): 0, as zero-initialised,
    // for none.
    micro_aperture: f32,
}

// Bevy `point_light` (no clearcoat, anisotropy or light textures): Karis's representative-point
// sphere light for specular, Burley diffuse towards the centre.
fn point_light(light: Light, s: Surface) -> vec3<f32> {
    let light_to_frag = light.position_radius.xyz - s.P;
    let L = normalize(light_to_frag);
    let distance_square = dot(light_to_frag, light_to_frag);
    let distance = sqrt(distance_square);
    let range_attenuation =
        get_distance_attenuation(distance_square, light.color_inverse_square_range.w);
    let radius = light.position_radius.w;
    let a = s.roughness;

    // `compute_specular_layer_values_for_point_light`.
    let LtFdotR = max(0.0001, dot(light_to_frag, s.R));
    let center_to_ray = LtFdotR * s.R - light_to_frag;
    let closest_point = light_to_frag
        + center_to_ray * saturate(radius * inverseSqrt(dot(center_to_ray, center_to_ray)));
    let L_spec = closest_point * inverseSqrt(dot(closest_point, closest_point));
    let a_prime = saturate(a + radius / (2.0 * distance));

    let H_spec = normalize(L_spec + s.V);
    let NdotL_spec = saturate(dot(s.N, L_spec));
    let NdotH_spec = saturate(dot(s.N, H_spec));
    let LdotH_spec = saturate(dot(L_spec, H_spec));
    let normalization_factor = a / a_prime;
    let specular_intensity = normalization_factor * normalization_factor;
    let brdf_roughness = mix(a, a_prime, specular_fix_remap(a));

    let D = D_GGX(brdf_roughness, NdotH_spec);
    let Vis = V_SmithGGXCorrelated(brdf_roughness, s.NdotV, NdotL_spec);
    let F = fresnel(s.F0, LdotH_spec);
    var specular_light = (specular_intensity * D * Vis) * F;
    specular_light *= 1.0 + s.F0 * (1.0 / (s.f_ab.x + s.f_ab.y) - 1.0);
    // Sphere-light visibility (solid-angle attenuation).
    if (radius > 0.0) {
        let solid_angle = radius * radius / (distance * distance);
        specular_light *= saturate(NdotL_spec / max(NdotL_spec + solid_angle, 1e-4));
    }

    let H = normalize(L + s.V);
    let NdotL = saturate(dot(s.N, L));
    let LdotH = saturate(dot(L, H));
    let f90 = 0.5 + 2.0 * s.roughness * LdotH * LdotH;
    let fd = F_Schlick(1.0, f90, NdotL) * F_Schlick(1.0, f90, s.NdotV) * (1.0 / PI);
    let diffuse = s.diffuse_color * fd;

    let color_times_NdotL = diffuse * NdotL + specular_light * NdotL_spec;
    return color_times_NdotL * light.color_inverse_square_range.rgb * range_attenuation;
}

// Micro-shadowing of a point or spot light (#373, `micro_shadowing`) towards its centre; 1 without
// it. Applied with the light's shadow, outside `point_light`, which stays Bevy's as it was.
fn local_micro_shadowing(light: Light, s: Surface) -> f32 {
    if (s.micro_aperture <= 0.0) {
        return 1.0;
    }
    return micro_shadowing(dot(s.N, normalize(light.position_radius.xyz - s.P)), s.micro_aperture);
}

// The spot axis, rebuilt from x, z and the sign of y like Bevy.
fn spot_direction(light: Light) -> vec3<f32> {
    var spot_dir = vec3(light.light_custom_data.x, 0.0, light.light_custom_data.y);
    spot_dir.y = sqrt(max(0.0, 1.0 - spot_dir.x * spot_dir.x - spot_dir.z * spot_dir.z));
    if ((light.flags & LIGHT_SPOT_Y_NEGATIVE) != 0u) {
        spot_dir.y = -spot_dir.y;
    }
    return spot_dir;
}

// Bevy `spot_light`: the point light times Filament's smooth cone falloff.
fn spot_light(light: Light, s: Surface) -> vec3<f32> {
    let point = point_light(light, s);
    let light_to_frag = light.position_radius.xyz - s.P;
    let cd = dot(-spot_direction(light), normalize(light_to_frag));
    let attenuation = saturate(cd * light.light_custom_data.z + light.light_custom_data.w);
    return point * (attenuation * attenuation);
}

fn sample_cube_hardware(light_local: vec3<f32>, depth: f32, cube: u32) -> f32 {
    return textureSampleCompareLevel(point_shadow_maps, shadow_sampler, light_local, cube, depth);
}

// Bevy `sample_shadow_cubemap_gaussian`: a Gaussian over the D3D pattern on the plane facing the
// light.
fn sample_cube_gaussian(light_local: vec3<f32>, depth: f32, scale: f32, distance_to_light: f32, cube: u32) -> f32 {
    let basis = orthonormalize(normalize(light_local)) * scale * distance_to_light;
    var sum = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let p = D3D_SAMPLE_POINT_POSITIONS[i];
        sum += sample_cube_hardware(light_local + p.x * basis[0] + p.y * basis[1], depth, cube)
            * D3D_SAMPLE_POINT_COEFFS[i];
    }
    return sum;
}

// Bevy `sample_shadow_cubemap_jittered` (non-temporal): the spiral, rotated per pixel.
fn sample_cube_jittered(light_local: vec3<f32>, depth: f32, frag_coord_xy: vec2<f32>, scale: f32, distance_to_light: f32, cube: u32) -> f32 {
    let rotation = random_rotation_matrix(frag_coord_xy);
    let basis = orthonormalize(normalize(light_local)) * scale * distance_to_light;
    var sum = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let p = rotation * SPIRAL_OFFSETS[i] * POINT_SHADOW_TEMPORAL_OFFSET_SCALE;
        sum += sample_cube_hardware(light_local + p.x * basis[0] + p.y * basis[1], depth, cube)
            * 0.125;
    }
    return sum;
}

// Bevy `search_for_blockers_in_shadow_cubemap`: mean depth of the occluding texels.
fn search_cube_blockers(light_local: vec3<f32>, depth: f32, scale: f32, distance_to_light: f32, cube: u32) -> f32 {
    let basis = orthonormalize(normalize(light_local)) * scale * distance_to_light;
    var sum = vec2(0.0);
    for (var i = 0u; i < 8u; i++) {
        let p = D3D_SAMPLE_POINT_POSITIONS[i];
        let sampled_depth = textureSampleLevel(
            point_shadow_maps, shadow_linear_sampler, light_local + p.x * basis[0] + p.y * basis[1], cube, 0);
        sum += select(vec2(0.0), vec2(sampled_depth, 1.0), sampled_depth >= depth);
    }
    if (sum.y == 0.0) {
        return 0.0;
    }
    return sum.x / sum.y;
}

// Bevy `fetch_point_shadow`.
fn fetch_point_shadow(light: Light, P: vec3<f32>, N: vec3<f32>, frag_coord_xy: vec2<f32>) -> f32 {
    let surface_to_light = light.position_radius.xyz - P;
    let surface_to_light_abs = abs(surface_to_light);
    let distance_to_light = max(surface_to_light_abs.x, max(surface_to_light_abs.y, surface_to_light_abs.z));

    // The normal bias is per texel at 1 m; texels grow with the distance to the light.
    let normal_offset = light.shadow_normal_bias * distance_to_light * N;
    let depth_offset = light.shadow_depth_bias * normalize(surface_to_light);
    let offset_position = P + normal_offset + depth_offset;

    let frag_ls = offset_position - light.position_radius.xyz;
    let abs_position_ls = abs(frag_ls);
    let major_axis_magnitude = max(abs_position_ls.x, max(abs_position_ls.y, abs_position_ls.z));
    let zw = -major_axis_magnitude * light.light_custom_data.xy + light.light_custom_data.zw;
    let depth = zw.x / zw.y;

    // Cube maps are left-handed: z is flipped for the lookup.
    let light_local = frag_ls * vec3(1.0, 1.0, -1.0);
    let cube = light.shadow_index;
    if (light.soft_shadow_size > 0.0) {
        let light_size = light.soft_shadow_size;
        let z_blocker = search_cube_blockers(light_local, depth, light_size, distance_to_light, cube);
        let blur_size = max((z_blocker - depth) * light_size / depth, 0.5);
        return sample_cube_jittered(
            light_local, depth, frag_coord_xy, POINT_SHADOW_SCALE * blur_size, distance_to_light, cube);
    }
    if (frame.flags.w > 0.5) {
        return sample_cube_gaussian(light_local, depth, POINT_SHADOW_SCALE, distance_to_light, cube);
    }
    return sample_cube_hardware(light_local, depth, cube);
}

// Bevy `sample_shadow_map_jimenez_fourteen` (non-temporal).
fn sample_jimenez(light_local: vec2<f32>, depth: f32, layer: u32, frag_coord_xy: vec2<f32>, texel_size: f32, blur_size: f32) -> f32 {
    let rotation = random_rotation_matrix(frag_coord_xy);
    let size = vec2<f32>(textureDimensions(shadow_maps));
    // Bevy's fudge factor (`map(0.00390625, 0.022949219, 0.015, 0.035, texel_size)`).
    let f = 0.015 + (texel_size - 0.00390625) * (0.035 - 0.015) / (0.022949219 - 0.00390625);
    let uv_offset_scale = f * blur_size / (texel_size * size);
    var sum = 0.0;
    for (var i = 0u; i < 8u; i++) {
        sum += sample_hardware(light_local + (rotation * SPIRAL_OFFSETS[i]) * uv_offset_scale, depth, layer);
    }
    return sum / 8.0;
}

// Bevy `search_for_blockers_in_shadow_map`.
fn search_blockers(light_local: vec2<f32>, depth: f32, layer: u32, texel_size: f32, search_size: f32) -> f32 {
    let size = vec2<f32>(textureDimensions(shadow_maps));
    let uv_offset_scale = search_size / (texel_size * size);
    var sum = vec2(0.0);
    for (var i = 0u; i < 8u; i++) {
        let sampled_depth = textureSampleLevel(
            shadow_maps, shadow_linear_sampler, light_local + D3D_SAMPLE_POINT_POSITIONS[i] * uv_offset_scale, layer, 0);
        sum += select(vec2(0.0), vec2(sampled_depth, 1.0), sampled_depth >= depth);
    }
    if (sum.y == 0.0) {
        return 0.0;
    }
    return sum.x / sum.y;
}

// Bevy `fetch_spot_shadow`.
fn fetch_spot_shadow(light: Light, P: vec3<f32>, N: vec3<f32>, frag_coord_xy: vec2<f32>) -> f32 {
    let surface_to_light = light.position_radius.xyz - P;
    // The view's z axis is the reverse of the spot direction.
    let fwd = -spot_direction(light);
    let distance_to_light = dot(fwd, surface_to_light);
    let offset_position = -surface_to_light
        + (light.shadow_depth_bias * normalize(surface_to_light))
        + (N * light.shadow_normal_bias) * distance_to_light;
    // A rotation: multiplying from the left by the vector applies its transpose (inverse).
    let projected_position = offset_position * orthonormalize(fwd);
    let f_div_minus_z = 1.0 / (light.spot_light_tan_angle * -projected_position.z);
    let shadow_uv = projected_position.xy * f_div_minus_z * vec2(0.5, -0.5) + vec2(0.5, 0.5);
    let depth = light.shadow_map_near_z / -projected_position.z;

    let layer = light.shadow_index;
    if (light.soft_shadow_size > 0.0) {
        let light_size = light.soft_shadow_size;
        let z_blocker = search_blockers(shadow_uv, depth, layer, SPOT_SHADOW_TEXEL_SIZE, light_size);
        let blur_size = max((z_blocker - depth) * light_size / depth, 0.5);
        return sample_jimenez(shadow_uv, depth, layer, frag_coord_xy, SPOT_SHADOW_TEXEL_SIZE, blur_size);
    }
    if (frame.flags.w > 0.5) {
        return sample_gaussian(shadow_uv, depth, layer);
    }
    return sample_hardware(shadow_uv, depth, layer);
}

// ---------------------------------------------------------------- image-based light

// Bevy `radiance_sample_direction` ("Moving Frostbite to PBR 3.0", listing 22).
fn radiance_sample_direction(N: vec3<f32>, R: vec3<f32>, roughness: f32) -> vec3<f32> {
    let smoothness = saturate(1.0 - roughness);
    let lerp_factor = smoothness * (sqrt(smoothness) + roughness);
    return mix(N, R, lerp_factor);
}

struct Multiscatter {
    FssEss: vec3<f32>,
    FmsEms: vec3<f32>,
    Edss: vec3<f32>,
}

// Bevy `compute_multiscatter` (Fdez-Agüera 2019).
fn compute_multiscatter(F0: vec3<f32>, f_ab: vec2<f32>, Ems: f32, specular_occlusion: f32) -> Multiscatter {
    let FssEss = (F0 * f_ab.x + f_ab.y) * specular_occlusion;
    let Favg = F0 + (1.0 - F0) / 21.0;
    let FmsEms = FssEss * Favg / (1.0 - Ems * Favg) * Ems;
    return Multiscatter(FssEss, FmsEms, 1.0 - (FssEss + FmsEms));
}

struct EnvironmentLight {
    diffuse: vec3<f32>,
    specular: vec3<f32>,
}

// The view environment map's irradiance on a surface facing `N`.
fn environment_irradiance(N: vec3<f32>) -> vec3<f32> {
    // Cube maps are left-handed, so z is negated.
    return textureSampleLevel(diffuse_environment_map, environment_map_sampler,
        vec3(N.xy, -N.z), 0.0).rgb * frame.environment.x;
}

// Whether the frame has irradiance volumes (#669). The grass module, lit in the vertex stage, has
// no binding for them and replaces both functions (`grass.rs` `without_irradiance_volumes`).
fn irradiance_volumes_on() -> bool {
    return frame.environment.w > 0.5;
}

fn irradiance_texel(index: u32) -> u32 {
    return irradiance_texels[index];
}

// An `Rgb9e5Ufloat` texel; its scale's exponent is built in place.
fn unpack_rgb9e5(v: u32) -> vec3<f32> {
    let scale = bitcast<f32>(((v >> 27u) + 103u) << 23u);
    return vec3<f32>(vec3(v, v >> 9u, v >> 18u) & vec3(511u)) * scale;
}

// The irradiance volumes' light on a surface at `P` facing `N` (rgb, weighted; cd/m²) and their
// weight (a, at most 1), which the environment map's light takes the rest of. Bevy
// `irradiance_volume_light`: every volume holding `P`, weighted by its falloff, the ambient cube
// weighted by the normal's squares (Mitchell 2006, slide 28). Bevy divides by the weight however
// small, and lights what no volume holds with nothing.
fn irradiance_volume_light(P: vec3<f32>, N: vec3<f32>) -> vec4<f32> {
    var sum = vec4(0.0);
    let count = u32(frame.environment.w);
    for (var i = 0u; i < count; i++) {
        let rows = frame.irradiance_volumes[i].volume_from_world;
        let falloff = frame.irradiance_volumes[i].falloff;
        let voxels = frame.irradiance_volumes[i].voxels;
        let world = vec4(P, 1.0);
        let p = vec3(dot(rows[0], world), dot(rows[1], world), dot(rows[2], world));
        let ramp = saturate((0.5 - abs(p)) / falloff.xyz);
        let weight = min(min(ramp.x, ramp.y), ramp.z);
        if (weight <= 0.0) {
            continue;
        }
        // Trilinear between voxel centres, clamped at the outermost, as Bevy's sampler filters.
        let size = vec3<f32>(voxels.xyz);
        let at = clamp((p + 0.5) * size, vec3(0.5), size - 0.5) - 0.5;
        let low = vec3<u32>(at);
        let high = min(low + 1u, voxels.xyz - 1u);
        let t = at - vec3<f32>(low);
        // Per axis, the first texel of the side the normal faces.
        let slice = voxels.x * voxels.y;
        let axis = 2u * slice * voxels.z;
        let side = voxels.w + vec3(0u, axis, 2u * axis) + select(vec3(0u), vec3(slice), N < vec3(0.0));
        let facing = N * N;
        var light = vec3(0.0);
        for (var corner = 0u; corner < 8u; corner++) {
            let up = vec3((corner & 1u) != 0u, (corner & 2u) != 0u, (corner & 4u) != 0u);
            let cell = select(low, high, up);
            let share = select(1.0 - t, t, up);
            let texel = side + cell.x + voxels.x * cell.y + 2u * slice * cell.z;
            light += share.x * share.y * share.z
                * (unpack_rgb9e5(irradiance_texel(texel.x)) * facing.x
                    + unpack_rgb9e5(irradiance_texel(texel.y)) * facing.y
                    + unpack_rgb9e5(irradiance_texel(texel.z)) * facing.z);
        }
        sum += vec4(light * falloff.w, 1.0) * weight;
    }
    return sum / max(sum.w, 1.0);
}

// Bevy `environment_map_light` for a view environment map (no light probes, no rotation).
fn environment_map_light(
    N: vec3<f32>,
    V: vec3<f32>,
    perceptual_roughness: f32,
    roughness: f32,
    diffuse_color: vec3<f32>,
    metallic: f32,
    F0_dielectric: vec3<f32>,
    F0_metallic: vec3<f32>,
    f_ab: vec2<f32>,
) -> EnvironmentLight {
    let intensity = frame.environment.x;
    let R = reflect(-V, N);
    let radiance_level = perceptual_roughness * frame.environment.y;
    let irradiance = environment_irradiance(N);
    var radiance_dir = radiance_sample_direction(N, R, roughness);
    radiance_dir.z = -radiance_dir.z;
    let radiance = textureSampleLevel(
        specular_environment_map, environment_map_sampler, radiance_dir, radiance_level).rgb * intensity;

    var out: EnvironmentLight;
    if (all(irradiance == vec3(0.0)) && all(radiance == vec3(0.0))) {
        out.diffuse = vec3(0.0);
        out.specular = vec3(0.0);
        return out;
    }
    let F0_surface = mix(F0_dielectric, F0_metallic, metallic);
    let specular_occlusion = saturate(dot(F0_surface, vec3(50.0 * 0.33)));
    // Dielectric and metallic separately, then mixed: multiscattering is nonlinear in F0.
    let Ems = 1.0 - (f_ab.x + f_ab.y);
    let ms_dielectric = compute_multiscatter(F0_dielectric, f_ab, Ems, specular_occlusion);
    let ms_metallic = compute_multiscatter(F0_metallic, f_ab, Ems, specular_occlusion);
    let FssEss = mix(ms_dielectric.FssEss, ms_metallic.FssEss, metallic);
    let FmsEms = mix(ms_dielectric.FmsEms, ms_metallic.FmsEms, metallic);
    let kD = diffuse_color * ms_dielectric.Edss;
    out.diffuse = (FmsEms + kD) * irradiance;
    out.specular = FssEss * radiance;
    return out;
}

// Every material input of a fragment (Bevy `pbr_input_from_standard_material`). All texture
// sampling happens here, before any alpha discard, in uniform control flow.
struct MaterialSample {
    base_color: vec4<f32>,
    emissive: vec3<f32>,
    metallic: f32,
    perceptual_roughness: f32,
    reflectance: f32,
    diffuse_occlusion: f32,
    // Tangent-space normal in [-1, 1], when the material has a normal map.
    Nt: vec3<f32>,
    // Screen-space ambient occlusion (#232): the visibility at the fragment's pixel, used only
    // when `ssao_applies` (opaque and alpha-masked materials with it on; false when a caller
    // leaves it zero-initialised, as water and lit particles do).
    ssao: f32,
    ssao_applies: bool,
    // A world-mapped normal map (#263, `sampling_normal`): its tangential part in the world, the
    // normal part in `Nt.z`.
    world_mapped: bool,
    Nw: vec3<f32>,
    // Foliage translucency (#274, `material::Translucency`): diffuse transmission, thickness
    // (m), forward scatter and its exponent; zero (none) where a caller leaves it so.
    translucency: vec4<f32>,
    // A sun shadow the caller already has (x), when y is 1: grass blades (#298) sample it per
    // vertex, and their transmitted lobe takes it too. Zero-initialised, `lit_radiance`
    // filters the shadow maps itself.
    sun_shadow: vec2<f32>,
    // The cloud shadows' share of the sun (#374) the caller already has (x), when y is 1: grass
    // blades look it up once per vertex for their sheen too. Zero-initialised, `lit_radiance`
    // looks it up itself.
    clouds: vec2<f32>,
    // A crown's volume (#342, `foliage_volume_light`), when `volume.w` is 1: x the share of the
    // indirect light the crown's interior takes, y the sun's optical depth on the sunlit front, z
    // on the transmitted light; the crown's normal and the leaf sheen (rgb, w perceptual
    // roughness). Zero-initialised: none.
    volume: vec4<f32>,
    volume_normal: vec3<f32>,
    volume_sheen: vec4<f32>,
    // Baked occlusion (#373, `baked_occlusion`): the cavity's aperture for micro-shadowing (0 for
    // none), and whether the occlusion map occludes the environment's specular light too.
    // Zero-initialised: neither.
    micro_aperture: f32,
    baked_specular_occlusion: bool,
}

// How far, relative to its depth, a reprojected fragment may lie from the depth the occlusion was
// computed at (`ssao::MAIN_PASS_DEPTH_TOLERANCE`).
const AO_DEPTH_TOLERANCE: f32 = 0.1;

// The rings searched around a fragment the previous frame did not see, each twice as far out (1 to
// 128 pixels), and the pixels of each.
const AO_FILL_RINGS: u32 = 8u;
const AO_FILL_DIRECTIONS: array<vec2<i32>, 8> = array(
    vec2(1i, 0i), vec2(1i, 1i), vec2(0i, 1i), vec2(-1i, 1i),
    vec2(-1i, 0i), vec2(-1i, -1i), vec2(0i, -1i), vec2(1i, -1i),
);

// The occlusion of the nearest pixels around `pixel` at the fragment's `depth`: the mean of the
// first ring that holds any, or -1. What something moving uncovers is mostly more of the surface
// beside it; without occlusion for a frame it shines out in that thing's shape.
fn occlusion_beside(pixel: vec2<i32>, size: vec2<i32>, depth: f32) -> f32 {
    var directions = AO_FILL_DIRECTIONS;
    for (var ring = 0u; ring < AO_FILL_RINGS; ring++) {
        var sum = vec2(0.0);
        for (var i = 0u; i < 8u; i++) {
            let beside = pixel + directions[i] * (1i << ring);
            if (any(beside < vec2(0i)) || any(beside >= size)) {
                continue;
            }
            let texel = textureLoad(ambient_occlusion_texture, beside, 0i);
            if (abs(texel.g - depth) <= AO_DEPTH_TOLERANCE * depth) {
                sum += vec2(texel.r, 1.0);
            }
        }
        if (sum.y > 0.0) {
            return sum.x / sum.y;
        }
    }
    return -1.0;
}

// The screen-space ambient occlusion at the fragment's pixel, when the viewport has it
// (`light_counts.z` 1). From the main pass's depth (#301, 2) the texture holds the previous
// frame's pixels: the fragment takes the occlusion where it lay then or, where that frame saw
// another surface there or its view ended, that of the nearest pixels at its depth.
fn screen_space_occlusion(m: ptr<function, MaterialSample>, in: VertexOut) {
    if (frame.light_counts.z == 1u) {
        (*m).ssao = textureLoad(ambient_occlusion_texture, vec2<i32>(in.clip.xy), 0i).r;
        (*m).ssao_applies = true;
    } else if (frame.light_counts.z == 2u) {
        let clip = frame.ao_clip_from_world * vec4(in.world, 1.0);
        let size = vec2<i32>(textureDimensions(ambient_occlusion_texture));
        let ndc = clip.xyz / clip.w;
        if (clip.w > 0.0) {
            // Beyond the edge of that frame, its pixel at the edge.
            let at = clamp(vec2(ndc.x, -ndc.y) * 0.5 + 0.5, vec2(0.0), vec2(1.0));
            let pixel = min(vec2<i32>(at * vec2<f32>(size)), size - 1i);
            let texel = textureLoad(ambient_occlusion_texture, pixel, 0i);
            var visibility = texel.r;
            if (abs(texel.g - ndc.z) > AO_DEPTH_TOLERANCE * ndc.z) {
                visibility = occlusion_beside(pixel, size, ndc.z);
            }
            if (visibility >= 0.0) {
                (*m).ssao = visibility;
                (*m).ssao_applies = true;
            }
        }
    }
}

// Baked occlusion (#373, `material::BakedOcclusion`): what the occlusion map does beyond Bevy's.
// Called before `lit_radiance` for lit materials with an occlusion map.
fn baked_occlusion(m: ptr<function, MaterialSample>) {
    let ao = (*m).diffuse_occlusion;
    if ((material.flags & MATERIAL_MICRO_SHADOWING) != 0u && ao < 1.0) {
        (*m).micro_aperture = inverseSqrt(1.0 - max(ao, 0.0));
    }
    (*m).baked_specular_occlusion = (material.flags & MATERIAL_BAKED_SPECULAR_OCCLUSION) != 0u;
}

// Micro-shadowing (#373; Chan 2018, "Material Advances in Call of Duty: WWII", Filament's
// `computeMicroShadowing`): a cavity of the occlusion map is a cone open to the sky with
// `aperture` = 1 / √(1 − occlusion); a direct light at `NdotL` outside it is shadowed. 1 along
// the normal, `NdotL`² in a fully occluded cavity.
fn micro_shadowing(NdotL: f32, aperture: f32) -> f32 {
    let m = saturate(NdotL * aperture);
    return m * m;
}

// Bevy `ssao_multibounce`: single-bounce visibility to multi-bounce occlusion of the base colour
// (Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect Occlusion").
fn ssao_multibounce(visibility: f32, base_color: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * base_color - 0.3324;
    let b = -4.7951 * base_color + 0.6417;
    let c = 2.7552 * base_color + 0.6903;
    let x = vec3<f32>(visibility);
    return max(x, ((x * a + b) * x + c) * x);
}

fn sample_material(in: VertexOut) -> MaterialSample {
    var m: MaterialSample;
    if (has_sampling()) {
        m = sample_material_sampled(in);
    } else if (has_layers()) {
        return sample_material_layered(in);
    } else {
        m = sample_material_plain(in);
    }
    // One site for both, so drivers compile the wear once (`renderer/lit_size.rs`).
    if (has_wear()) {
        apply_wear(&m, in);
    }
    return m;
}

fn sample_material_plain(in: VertexOut) -> MaterialSample {
    var m: MaterialSample;
    // Bevy: vertex colour, times the material colour, times the texture, each texture at its UV
    // set (#337).
    m.base_color = in.color * material.base_color;
    if ((material.flags & MATERIAL_BASE_COLOR_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_BASE_COLOR_TEXTURE, in.uv, in.uv1);
        m.base_color *= textureSample(base_color_texture, base_color_sampler, uv);
    }
    m.emissive = material.emissive.rgb;
    if ((material.flags & MATERIAL_EMISSIVE_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_EMISSIVE_TEXTURE, in.uv, in.uv1);
        m.emissive *= textureSample(emissive_texture, emissive_sampler, uv, 0).rgb;
    }
    m.metallic = material.metallic;
    m.perceptual_roughness = material.perceptual_roughness;
    if ((material.flags & MATERIAL_METALLIC_ROUGHNESS_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_METALLIC_ROUGHNESS_TEXTURE, in.uv, in.uv1);
        let mr = textureSample(metallic_roughness_texture, metallic_roughness_sampler, uv);
        m.perceptual_roughness *= mr.g;
        m.metallic *= mr.b;
    }
    m.reflectance = material.reflectance;
    m.diffuse_occlusion = 1.0;
    if ((material.flags & MATERIAL_OCCLUSION_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_OCCLUSION_TEXTURE, in.uv, in.uv1);
        m.diffuse_occlusion = textureSample(occlusion_texture, occlusion_sampler, uv).r;
    }
    if ((material.flags & MATERIAL_NORMAL_MAP) != 0u) {
        let uv = uv_of(MATERIAL_NORMAL_MAP, in.uv, in.uv1);
        m.Nt = textureSample(normal_map_texture, normal_map_sampler, uv).rgb * 2.0 - 1.0;
    }
    m.translucency = material.translucency;
    return m;
}

// ---------------------------------------------------------------- non-repetitive sampling (#263)

// `material::Sampling` (shader-lab#42's research, `shaders/sampling-cost.wgsl`): where the maps
// are read (the mesh's UVs or a world-space projection), hex tiling's randomly offset and
// rotated copies (Mikkelsen 2022), and ALU macro noise. `world.rs`'s `sampling_uniform` packs the
// modes; `material::sampling` and three-lighting's GLSL compute the same hash and lattice.
const MATERIAL_SAMPLING: u32 = 4096u;
// Geometric specular anti-aliasing (#264, `specular_anti_aliasing_roughness`).
const MATERIAL_SPECULAR_AA: u32 = 8192u;
const SAMPLING_PLANAR: u32 = 1u;
const SAMPLING_TRIPLANAR: u32 = 2u;
const SAMPLING_HEX: u32 = 16u;
const SAMPLING_HEIGHT_ALPHA: u32 = 128u;
const SAMPLING_MACRO: u32 = 256u;

// sampling-hash-begin
// pcg3d, Jarzynski & Olano 2020 (JCGT 9(3)): integer-only, bit-exact on every backend.
fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

// A lattice cell's three uniform numbers in [0, 1) (`material::sampling::hash3`).
fn sampling_hash3(cell: vec2<i32>, salt: u32) -> vec3<f32> {
    let h = pcg3d(vec3<u32>(bitcast<u32>(cell.x), bitcast<u32>(cell.y), salt));
    return vec3<f32>(h >> vec3<u32>(8u)) * (1.0 / 16777216.0);
}
// sampling-hash-end

// wind-gust-begin
// The wind's gusts (#298, `wind::gust`; three-lighting's `windGust`): 0 calm to 1 a full gust
// at `p` (world x, z) at `time` (s). Two octaves of value noise drift downwind, the finer one
// faster and turned across the wind, so gusts are local patches that travel with the wind and
// change shape as they go. Shared with the grass placement (`grass_place.wgsl`).
fn wind_noise(p: vec2<f32>, salt: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = p - floor(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = sampling_hash3(i, salt).x;
    let b = sampling_hash3(i + vec2<i32>(1, 0), salt).x;
    let c = sampling_hash3(i + vec2<i32>(0, 1), salt).x;
    let d = sampling_hash3(i + vec2<i32>(1, 1), salt).x;
    let bottom = a + (b - a) * w.x;
    let top = c + (d - c) * w.x;
    return bottom + (top - bottom) * w.y;
}

fn wind_gust_at(p: vec2<f32>, time: f32, dir: vec2<f32>, spacing: f32, speed: f32) -> f32 {
    let side = vec2(-dir.y, dir.x);
    let travel = speed * time;
    let q = (p - dir * travel) / spacing;
    let r = (p - dir * (1.3 * travel) - side * (0.35 * travel)) / (0.45 * spacing);
    let n = 0.62 * wind_noise(q, 0x68bc21ebu) + 0.38 * wind_noise(r + vec2(31.7, 17.3), 0x02e5be93u);
    return smoothstep(0.42, 0.72, n);
}
// wind-gust-end

// Value noise in [-1, 1] and four octaves of it (the macro variation).
fn sampling_value_noise(p: vec2<f32>, salt: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = sampling_hash3(i, salt).x;
    let b = sampling_hash3(i + vec2<i32>(1, 0), salt).x;
    let c = sampling_hash3(i + vec2<i32>(0, 1), salt).x;
    let d = sampling_hash3(i + vec2<i32>(1, 1), salt).x;
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y) * 2.0 - 1.0;
}

fn sampling_fbm(p0: vec2<f32>, salt: u32) -> f32 {
    var amplitude = 0.5;
    var p = p0;
    var sum = 0.0;
    for (var octave = 0u; octave < 4u; octave++) {
        sum += amplitude * sampling_value_noise(p, salt + octave * 7919u);
        p = mat2x2<f32>(1.6, 1.2, -1.2, 1.6) * p;
        amplitude *= 0.5;
    }
    return sum;
}

// Every map of the material, read through its sampling and blended (`sampling_maps`).
struct SampledMaps {
    // The base colour texture (white without one; alpha 1 when it holds height).
    base: vec4<f32>,
    emissive: vec3<f32>,
    // Green and blue of the metallic-roughness texture (roughness and metallic).
    metallic_roughness: vec2<f32>,
    occlusion: f32,
    // For the mesh's UVs a tangent-space normal; for world mappings `Nt.z`, and in `Nw` the xy
    // parts in the world along each projection's u and v on the surface (their surface
    // gradients' directions), so no tangents are needed.
    Nt: vec3<f32>,
    Nw: vec3<f32>,
}

// A projection's (u, v) from a world position, or a world-space derivative (linear).
fn sampling_project(p: vec3<f32>, projection: u32) -> vec2<f32> {
    switch projection {
        case 0u: {
            return vec2(p.z, -p.y);
        }
        case 2u: {
            return vec2(p.x, -p.y);
        }
        default: {
            return p.xz;
        }
    }
}

// The world directions in which a projection's u and v grow.
fn sampling_axes(projection: u32) -> mat2x3<f32> {
    switch projection {
        case 0u: {
            return mat2x3<f32>(vec3(0.0, 0.0, 1.0), vec3(0.0, -1.0, 0.0));
        }
        case 2u: {
            return mat2x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, -1.0, 0.0));
        }
        default: {
            return mat2x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0));
        }
    }
}

// Mikkelsen's `Gain3` (`material::sampling::gain3`).
fn sampling_gain3(x: vec3<f32>, contrast: f32) -> vec3<f32> {
    let k = log(1.0 - contrast) / log(0.5);
    let s = 2.0 * step(vec3(0.5), x);
    let m = 2.0 * (1.0 - s);
    let r = 0.5 * s + 0.25 * m * pow(max(vec3(0.0), s + x * m), vec3(k));
    return r / (r.x + r.y + r.z);
}

// One copy's reads at `uv` turned by `rot` (cos, sin), weighted by `share` and, under hex
// tiling, by its luminance or height (`material::sampling::blend_weights`), added to `acc`;
// returns the weight it took. Its normal's xy is turned back into the texture's frame.
fn sampling_fetch(
    acc: ptr<function, SampledMaps>,
    uv: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    rot: vec2<f32>,
    share: f32,
    base_only: bool,
) -> f32 {
    // The maps on TEXCOORD_0 only: those on TEXCOORD_1 (#337) are `sampling_uv1_maps`'.
    let flags = material.flags & ~(material.uv_channels & MATERIAL_TEXTURE_FLAGS);
    let bits = material.sampling_mode.x;
    var base = vec4(1.0);
    var w = share;
    if ((flags & MATERIAL_BASE_COLOR_TEXTURE) != 0u) {
        base = textureSampleGrad(base_color_texture, base_color_sampler, uv, dx, dy);
        if ((bits & SAMPLING_HEX) != 0u) {
            // Height in alpha is asset-tooling's encoding: alpha = 0.5 + 0.5 h.
            let height = (bits & SAMPLING_HEIGHT_ALPHA) != 0u;
            let detail = select(dot(base.rgb, vec3(0.299, 0.587, 0.114)), saturate(2.0 * base.a - 1.0), height);
            w *= 0.4 + 0.6 * detail;
            base.a = select(base.a, 1.0, height);
        }
    }
    (*acc).base += w * base;
    if (base_only) {
        return w;
    }
    if ((flags & MATERIAL_EMISSIVE_TEXTURE) != 0u) {
        (*acc).emissive += w * textureSampleGrad(emissive_texture, emissive_sampler, uv, 0, dx, dy).rgb;
    }
    if ((flags & MATERIAL_METALLIC_ROUGHNESS_TEXTURE) != 0u) {
        (*acc).metallic_roughness += w * textureSampleGrad(
            metallic_roughness_texture, metallic_roughness_sampler, uv, dx, dy).gb;
    }
    if ((flags & MATERIAL_OCCLUSION_TEXTURE) != 0u) {
        (*acc).occlusion += w * textureSampleGrad(occlusion_texture, occlusion_sampler, uv, dx, dy).r;
    }
    if ((flags & MATERIAL_NORMAL_MAP) != 0u) {
        let t = textureSampleGrad(normal_map_texture, normal_map_sampler, uv, dx, dy).rgb * 2.0 - 1.0;
        (*acc).Nt += w * vec3(rot.x * t.x + rot.y * t.y, -rot.y * t.x + rot.x * t.y, t.z);
    }
    return w;
}

// A copy's turn (cos, sin) by the hash `h` (its z) under the rotation mode (0 free, 1 flip, 2
// none).
fn hex_turn(h: f32, rotation: u32) -> vec2<f32> {
    var angle = h * 6.2831853;
    if (rotation == 1u) {
        angle = select(0.0, 3.14159265, h >= 0.5);
    } else if (rotation == 2u) {
        angle = 0.0;
    }
    return vec2(cos(angle), sin(angle));
}

// The triangle lattice cell `uv` (in repeats) falls in under a lattice of `scale` repeats
// (`material::sampling::{tri_grid, hex_weights}`): its three vertices and each one's share,
// `gain3(barycentric, contrast)^exponent` normalised, those under `skip` zero. Shared by sampled
// materials (#263) and hex-tiled layers (#550).
struct HexCell {
    share: vec3<f32>,
    a: vec2<i32>,
    b: vec2<i32>,
    c: vec2<i32>,
}

fn hex_cell(uv: vec2<f32>, scale: f32, exponent: f32, contrast: f32, skip: f32) -> HexCell {
    let lattice = uv / scale * 3.4641016;
    let sk = vec2(lattice.x - 0.57735027 * lattice.y, 1.15470054 * lattice.y);
    let b = vec2<i32>(floor(sk));
    let f = fract(sk);
    let z = 1.0 - f.x - f.y;
    let upper = z <= 0.0;
    let bary = select(vec3(z, f.y, f.x), vec3(-z, 1.0 - f.y, 1.0 - f.x), upper);
    var share = pow(sampling_gain3(bary, contrast), vec3(exponent));
    share /= share.x + share.y + share.z;
    var cell: HexCell;
    cell.share = select(vec3(0.0), share, share >= vec3(skip));
    cell.a = select(b, b + vec2(1, 1), upper);
    cell.b = select(b + vec2(0, 1), b + vec2(1, 0), upper);
    cell.c = select(b + vec2(1, 0), b + vec2(0, 1), upper);
    return cell;
}

// One copy of hex tiling: the cell vertex's offset and rotation, hashed.
fn sampling_hex_fetch(
    acc: ptr<function, SampledMaps>,
    uv: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    cell: vec2<i32>,
    salt: u32,
    share: f32,
    base_only: bool,
) -> f32 {
    let h = sampling_hash3(cell, salt);
    let turn = hex_turn(h.z, (material.sampling_mode.x >> 5u) & 3u);
    let r = mat2x2<f32>(turn.x, turn.y, -turn.y, turn.x);
    return sampling_fetch(acc, r * uv + h.xy, r * dx, r * dy, turn, share, base_only);
}

// One projection's reads: one copy, or hex tiling's copies of the three vertices of the
// triangle lattice cell `uv` falls in (`material::sampling::{tri_grid, hex_weights}`) whose share
// is kept. Blended within the projection to sum to 1.
fn sampling_projection(
    uv: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    p: u32,
    base_only: bool,
) -> SampledMaps {
    var acc: SampledMaps;
    var total = 0.0;
    if ((material.sampling_mode.x & SAMPLING_HEX) == 0u) {
        total = sampling_fetch(&acc, uv, dx, dy, vec2(1.0, 0.0), 1.0, base_only);
    } else {
        let params = material.sampling[0];
        let cell = hex_cell(uv, params.y, params.z, params.w, material.sampling[1].x);
        let salt = material.sampling_mode.y + p * 0x9e3779b9u;
        if (cell.share.x > 0.0) {
            total += sampling_hex_fetch(&acc, uv, dx, dy, cell.a, salt, cell.share.x, base_only);
        }
        if (cell.share.y > 0.0) {
            total += sampling_hex_fetch(&acc, uv, dx, dy, cell.b, salt, cell.share.y, base_only);
        }
        if (cell.share.z > 0.0) {
            total += sampling_hex_fetch(&acc, uv, dx, dy, cell.c, salt, cell.share.z, base_only);
        }
    }
    let k = 1.0 / max(total, 1e-20);
    acc.base *= k;
    acc.emissive *= k;
    acc.metallic_roughness *= k;
    acc.occlusion *= k;
    acc.Nt *= k;
    return acc;
}

// A world mapping's weight per projection at the unit vertex normal `n`: a planar mapping's axis,
// or triplanar's three by the normal (those under `skip_below` dropped).
fn sampling_weights(n: vec3<f32>) -> vec3<f32> {
    let bits = material.sampling_mode.x;
    var projections: vec3<f32>;
    if ((bits & 3u) == SAMPLING_PLANAR) {
        let axis = (bits >> 2u) & 3u;
        projections = vec3(f32(axis == 0u), f32(axis == 1u), f32(axis == 2u));
    } else {
        projections = pow(abs(n), vec3(material.sampling[1].y));
        projections /= max(projections.x + projections.y + projections.z, 1e-20);
        projections = select(vec3(0.0), projections, projections >= vec3(material.sampling[1].z));
        projections /= max(projections.x + projections.y + projections.z, 1e-20);
    }
    return projections;
}

// Every map through the material's sampling (only the base colour with `base_only`, for the
// cut-outs). Called in uniform control flow: it takes screen derivatives.
fn sampling_maps(world: vec3<f32>, vertex_normal: vec3<f32>, uv0: vec2<f32>, base_only: bool) -> SampledMaps {
    let bits = material.sampling_mode.x;
    let mapping = bits & 3u;
    let per_metre = 1.0 / material.sampling[0].x;
    let dwx = dpdx(world) * per_metre;
    let dwy = dpdy(world) * per_metre;
    let duvx = dpdx(uv0);
    let duvy = dpdy(uv0);
    if (mapping == 0u) {
        return sampling_projection(uv0, duvx, duvy, 0u, base_only);
    }
    let n = vertex_normal * inverseSqrt(max(dot(vertex_normal, vertex_normal), 1e-20));
    let projections = sampling_weights(n);
    var maps: SampledMaps;
    for (var p = 0u; p < 3u; p++) {
        let weight = projections[p];
        if (weight <= 0.0) {
            continue;
        }
        let one = sampling_projection(
            sampling_project(world, p) * per_metre,
            sampling_project(dwx, p),
            sampling_project(dwy, p),
            p,
            base_only,
        );
        maps.base += weight * one.base;
        maps.emissive += weight * one.emissive;
        maps.metallic_roughness += weight * one.metallic_roughness;
        maps.occlusion += weight * one.occlusion;
        // The projection's u and v on the surface carry the normal's xy into the world.
        let axes = sampling_axes(p);
        let T = axes[0] - n * dot(n, axes[0]);
        let B = axes[1] - n * dot(n, axes[1]);
        // glTF's frame (#355): the map's +Y is the image's up, towards decreasing v.
        maps.Nw += weight * (one.Nt.x * T * inverseSqrt(max(dot(T, T), 1e-12))
            - one.Nt.y * B * inverseSqrt(max(dot(B, B), 1e-12)));
        maps.Nt.z += weight * one.Nt.z;
    }
    return maps;
}

// The maps on TEXCOORD_1 (#337): baked onto a mesh's unique UVs, they are read there as they are,
// outside the material's sampling. A normal map there is the mesh's own (tangent or object space),
// not a projection's (`world_mapped_normal`). Called in uniform control flow.
fn sampling_uv1_maps(maps: ptr<function, SampledMaps>, uv1: vec2<f32>) {
    let on_uv1 = material.flags & material.uv_channels;
    if ((on_uv1 & MATERIAL_BASE_COLOR_TEXTURE) != 0u) {
        (*maps).base = textureSample(base_color_texture, base_color_sampler, uv1);
    }
    if ((on_uv1 & MATERIAL_EMISSIVE_TEXTURE) != 0u) {
        (*maps).emissive = textureSample(emissive_texture, emissive_sampler, uv1, 0).rgb;
    }
    if ((on_uv1 & MATERIAL_METALLIC_ROUGHNESS_TEXTURE) != 0u) {
        (*maps).metallic_roughness =
            textureSample(metallic_roughness_texture, metallic_roughness_sampler, uv1).gb;
    }
    if ((on_uv1 & MATERIAL_OCCLUSION_TEXTURE) != 0u) {
        (*maps).occlusion = textureSample(occlusion_texture, occlusion_sampler, uv1).r;
    }
    if ((on_uv1 & MATERIAL_NORMAL_MAP) != 0u) {
        (*maps).Nt = textureSample(normal_map_texture, normal_map_sampler, uv1).rgb * 2.0 - 1.0;
        (*maps).Nw = vec3(0.0);
    }
}

// Whether a sampled material's normal is world-mapped (#263): a world mapping's normal map, unless
// it is on TEXCOORD_1 (#337). A layered surface's always is: an object-space map on TEXCOORD_1
// under it is its base (#609, `layered_object_base`), not its normal.
fn world_mapped_normal(m: MaterialSample) -> bool {
    return m.world_mapped
        && ((material.uv_channels & MATERIAL_NORMAL_MAP) == 0u || has_layers());
}

// `sample_material` through the material's sampling.
fn sample_material_sampled(in: VertexOut) -> MaterialSample {
    var m: MaterialSample;
    var maps = sampling_maps(in.world, in.normal, in.uv, false);
    sampling_uv1_maps(&maps, in.uv1);
    m.world_mapped = (material.sampling_mode.x & 3u) != 0u;
    m.base_color = in.color * material.base_color * maps.base;
    if ((material.sampling_mode.x & SAMPLING_MACRO) != 0u) {
        let k = material.sampling[1].w;
        let strength = material.sampling[2].x;
        let variation = sampling_fbm(in.world.xz / k, material.sampling_mode.y + 999u);
        m.base_color = vec4(m.base_color.rgb * (1.0 + strength * variation), m.base_color.a);
    }
    m.emissive = material.emissive.rgb;
    if ((material.flags & MATERIAL_EMISSIVE_TEXTURE) != 0u) {
        m.emissive *= maps.emissive;
    }
    m.metallic = material.metallic;
    m.perceptual_roughness = material.perceptual_roughness;
    if ((material.flags & MATERIAL_METALLIC_ROUGHNESS_TEXTURE) != 0u) {
        m.perceptual_roughness *= maps.metallic_roughness.x;
        m.metallic *= maps.metallic_roughness.y;
    }
    m.reflectance = material.reflectance;
    m.diffuse_occlusion = 1.0;
    if ((material.flags & MATERIAL_OCCLUSION_TEXTURE) != 0u) {
        m.diffuse_occlusion = maps.occlusion;
    }
    m.Nt = maps.Nt;
    m.Nw = maps.Nw;
    m.translucency = material.translucency;
    return m;
}

// ---------------------------------------------------------------- layered surfaces (#393, #549)

// `layered::LayeredSurface`: a base layer and up to seven overlays of tiling materials, each laid
// over the ones before it by its cover (a mask channel through a threshold, times slope and aspect
// terms), read triplanar in the instance's frame or the world along the projections of #263's
// world mapping (no UVs, no tangents), then darkened in the cavities. `layered::LayeredSurface::
// shares` is the CPU reference of the weights; three-lighting's `LIT_LAYERED` computes the same.
// The layers' colours and normal maps are layers of two 2D texture arrays, the library, in the
// emissive's and the depth map's slots (`world::ARRAY_SLOTS`), a second mask texture in the
// occlusion's; the detail normal and the surface mask keep theirs. None of the texture flags is
// set, so no other path reads them. A layer may be hex tiled (#550, `layer_hex`): #263's lattice
// and hash in the layer's projection space.
const MATERIAL_LAYERED: u32 = 2147483648u;
// `layered_mode.x` (`layered::bits`).
const LAYERED_WORLD: u32 = 1u;
const LAYERED_MASK_TEXTURE: u32 = 2u;
const LAYERED_SECOND_MASK_TEXTURE: u32 = 4u;
const LAYERED_CAVITY: u32 = 8u;
const LAYERED_SECOND_MASK: u32 = 16u;
const LAYERED_NORMAL: u32 = 256u;
const LAYERED_OVERLAY_SHIFT: u32 = 16u;
// `layered_mode.z`.
const LAYERED_SLOPE: u32 = 1u;
const LAYERED_ASPECT: u32 = 256u;
const LAYERED_THRESHOLD: u32 = 65536u;
// `layered_hex_mode.x` (#550): layer k hex tiled, and weighted by its colour's alpha as height.
const LAYERED_HEX: u32 = 1u;
const LAYERED_HEIGHT_ALPHA: u32 = 256u;
// Layers with a smaller share are not read.
const LAYER_SKIP: f32 = 0.002;
// `layered_mode.w` when every layer is read as itself: k in the 3 bits of each layer k
// (`layered::UNALIASED`, 0o76543210).
const LAYERS_UNALIASED: u32 = 16434824u;

// The two masks at a fragment: the first (`_SURFACE_MASK` or the surface mask texture) and the
// second (`_SURFACE_MASK_1` or the second mask texture).
struct LayerMasks {
    first: vec4<f32>,
    second: vec4<f32>,
}

// A mask channel (`layered_mode.y`'s 4-bit codes): 1 for none, else R–A, R1–A1.
fn layer_channel(masks: LayerMasks, code: u32) -> f32 {
    if (code == 0u) {
        return 1.0;
    }
    let c = code - 1u;
    if (c < 4u) {
        return masks.first[c];
    }
    return masks.second[c & 3u];
}

// Overlay `k`'s cover at the masks and the unit world vertex normal `n`
// (`layered::Cover::weight`).
fn layer_cover(k: u32, masks: LayerMasks, n: vec3<f32>) -> f32 {
    let terms_bits = material.layered_mode.z;
    var w = layer_channel(masks, (material.layered_mode.y >> (4u * k)) & 15u);
    let cover = material.layered_cover[k];
    if ((terms_bits & (LAYERED_THRESHOLD << k)) != 0u) {
        w = smoothstep(cover.x, cover.x + cover.y, w);
    }
    let terms = material.layered_terms[k];
    if ((terms_bits & (LAYERED_SLOPE << k)) != 0u) {
        w *= smoothstep(terms.x - terms.y, terms.x + terms.y, n.y);
    }
    if ((terms_bits & (LAYERED_ASPECT << k)) != 0u) {
        let d = material.layered_aspect[k].xy;
        w *= smoothstep(terms.z - terms.w, terms.z + terms.w, n.x * d.x + n.z * d.y);
    }
    return saturate(w * cover.z);
}

// The eight layers' shares, base first: layers 0–3 in `lo`, 4–7 in `hi`. Two vectors read at
// constant components rather than an array indexed in a loop, which a GPU may keep in memory.
struct LayerShares {
    lo: vec4<f32>,
    hi: vec4<f32>,
}

// Overlay `k` laid on (`layer_shares`): everything below it keeps 1 − w of its share (the layers
// above are still zero), and layer k + 1 takes w.
fn lay_over(s: ptr<function, LayerShares>, k: u32, masks: LayerMasks, n: vec3<f32>) {
    let overlays = material.layered_mode.x >> LAYERED_OVERLAY_SHIFT;
    if ((overlays & (1u << k)) == 0u) {
        return;
    }
    let w = layer_cover(k, masks, n);
    (*s).lo *= 1.0 - w;
    if (overlays >= 8u) {
        (*s).hi *= 1.0 - w;
    }
    switch k {
        case 0u: { (*s).lo.y = w; }
        case 1u: { (*s).lo.z = w; }
        case 2u: { (*s).lo.w = w; }
        case 3u: { (*s).hi.x = w; }
        case 4u: { (*s).hi.y = w; }
        case 5u: { (*s).hi.z = w; }
        default: { (*s).hi.w = w; }
    }
}

// Each layer's share, base first (`layered::LayeredSurface::shares`): an overlay takes its cover
// of everything below it.
fn layer_shares(masks: LayerMasks, n: vec3<f32>) -> LayerShares {
    var s = LayerShares(vec4(1.0, 0.0, 0.0, 0.0), vec4(0.0));
    lay_over(&s, 0u, masks, n);
    lay_over(&s, 1u, masks, n);
    lay_over(&s, 2u, masks, n);
    if ((material.layered_mode.x >> LAYERED_OVERLAY_SHIFT) >= 8u) {
        lay_over(&s, 3u, masks, n);
        lay_over(&s, 4u, masks, n);
        lay_over(&s, 5u, masks, n);
        lay_over(&s, 6u, masks, n);
    }
    return s;
}

// Layer `k`'s share `share` moved to the layer it is read as (`layered_mode.w`, an earlier one),
// when that is not itself.
fn unalias(s: ptr<function, LayerShares>, k: u32, share: f32) {
    let to = (material.layered_mode.w >> (3u * k)) & 7u;
    if (to == k) {
        return;
    }
    let lo = vec4(0u, 1u, 2u, 3u);
    let hi = vec4(4u, 5u, 6u, 7u);
    (*s).lo = select((*s).lo, vec4(0.0), vec4(k) == lo) + select(vec4(0.0), vec4(share), vec4(to) == lo);
    (*s).hi = select((*s).hi, vec4(0.0), vec4(k) == hi) + select(vec4(0.0), vec4(share), vec4(to) == hi);
}

// The layers' colours, normals and shares read so far (`sample_material_layered`).
struct LayerSum {
    color: vec3<f32>,
    normal: vec4<f32>,
    used: f32,
}

// Layer `k` added at `share` unless that is below the skip.
fn add_layer(sum: ptr<function, LayerSum>, k: u32, share: f32, lf: LayerFrame) {
    if (share <= LAYER_SKIP) {
        return;
    }
    let layer = material.layered_layers[k];
    // Its colour's and its normal map's array layers.
    let index = material.layered_index[k / 4u][k % 4u];
    if ((material.layered_hex_mode.x & (LAYERED_HEX << k)) != 0u) {
        let read = layer_hex(
            lf, k, index, layer.x, layer.z, (material.layered_mode.x & (LAYERED_NORMAL << k)) != 0u);
        (*sum).color += share * read.color;
        (*sum).normal += share * read.normal;
    } else {
        (*sum).color += share * layer_color(emissive_texture, emissive_sampler, lf, index & 65535u, layer.x);
        (*sum).normal += share * layer_normal(
            depth_map_texture, depth_map_sampler, lf, index >> 16u, layer.x, layer.z,
            (material.layered_mode.x & (LAYERED_NORMAL << k)) != 0u);
    }
    (*sum).used += share;
}

// Where the layers are projected: the fragment in the projection frame (the instance's, through
// the inverse of its linear part, the normal matrix's transpose; or the world) with its screen
// derivatives, each projection's weight by the normal in that frame, and the world directions in
// which each projection's u and v run along the surface.
struct LayerFrame {
    p: vec3<f32>,
    dx: vec3<f32>,
    dy: vec3<f32>,
    weights: vec3<f32>,
    u: array<vec3<f32>, 3>,
    v: array<vec3<f32>, 3>,
}

// Called in uniform control flow: it takes screen derivatives.
fn layer_frame(in: VertexOut, world_normal: vec3<f32>) -> LayerFrame {
    var f: LayerFrame;
    var linear = mat3x3<f32>(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0));
    var n = world_normal;
    f.p = in.world;
    if ((material.layered_mode.x & LAYERED_WORLD) == 0u) {
        let model = instances[in.instance].world_from_local;
        linear = linear_part(model);
        f.p = transpose(instance_normal_matrix(in.instance)) * (in.world - model[3].xyz);
        n = transpose(linear) * world_normal;
        n *= inverseSqrt(max(dot(n, n), 1e-20));
    }
    f.dx = dpdx(f.p);
    f.dy = dpdy(f.p);
    var w = pow(abs(n), vec3(material.layered_projection.x));
    w /= max(w.x + w.y + w.z, 1e-20);
    w = select(vec3(0.0), w, w >= vec3(material.layered_projection.y));
    f.weights = w / max(w.x + w.y + w.z, 1e-20);
    for (var k = 0u; k < 3u; k++) {
        let axes = sampling_axes(k);
        f.u[k] = surface_tangent(linear * axes[0], world_normal);
        f.v[k] = surface_tangent(linear * axes[1], world_normal);
    }
    return f;
}

// A layer's colour, layer `layer` of the colour array `t`, triplanar at `per_metre` repeats a
// metre.
fn layer_color(
    t: texture_2d_array<f32>,
    s: sampler,
    f: LayerFrame,
    layer: u32,
    per_metre: f32,
) -> vec3<f32> {
    var c = vec3(0.0);
    for (var p = 0u; p < 3u; p++) {
        let w = f.weights[p];
        if (w <= 0.0) {
            continue;
        }
        c += w * textureSampleGrad(
            t,
            s,
            sampling_project(f.p, p) * per_metre,
            layer,
            sampling_project(f.dx, p) * per_metre,
            sampling_project(f.dy, p) * per_metre,
        ).rgb;
    }
    return c;
}

// A layer's normal map, layer `layer` of the normal array `t`, triplanar: xyz its slopes in the
// world along the surface (each projection's u and v; the map's +Y towards decreasing v, glTF's
// frame, #355), w its normal part. Flat (0, 0, 0, 1) without a map.
fn layer_normal(
    t: texture_2d_array<f32>,
    s: sampler,
    f_in: LayerFrame,
    layer: u32,
    per_metre: f32,
    strength: f32,
    mapped: bool,
) -> vec4<f32> {
    if (!mapped) {
        return vec4(0.0, 0.0, 0.0, 1.0);
    }
    var f = f_in;
    var acc = vec4(0.0);
    for (var p = 0u; p < 3u; p++) {
        let w = f.weights[p];
        if (w <= 0.0) {
            continue;
        }
        let n = textureSampleGrad(
            t,
            s,
            sampling_project(f.p, p) * per_metre,
            layer,
            sampling_project(f.dx, p) * per_metre,
            sampling_project(f.dy, p) * per_metre,
        ).rgb * 2.0 - 1.0;
        acc += w * vec4(strength * (n.x * f.u[p] - n.y * f.v[p]), n.z);
    }
    return acc;
}

// A hex-tiled layer's colour and normal map (#550), what `layer_color` and `layer_normal` give a
// plain one.
struct LayerRead {
    color: vec3<f32>,
    normal: vec4<f32>,
}

// One copy of hex tiling in a layer's projection (`sampling_hex_fetch`): its colour and its
// normal map's normal at the cell vertex's hashed offset and rotation (the derivatives turned
// with it, the normal turned back), weighted by `share` and its luminance or height, added to
// `color` and `normal`; returns the weight it took.
fn layer_hex_copy(
    color: ptr<function, vec3<f32>>,
    normal: ptr<function, vec3<f32>>,
    k: u32,
    index: u32,
    mapped: bool,
    uv: vec2<f32>,
    dx: vec2<f32>,
    dy: vec2<f32>,
    cell: vec2<i32>,
    salt: u32,
    share: f32,
) -> f32 {
    let mode = material.layered_hex_mode;
    let h = sampling_hash3(cell, salt);
    let turn = hex_turn(h.z, (mode.y >> (2u * k)) & 3u);
    let r = mat2x2<f32>(turn.x, turn.y, -turn.y, turn.x);
    let at = r * uv + h.xy;
    let c = textureSampleGrad(emissive_texture, emissive_sampler, at, index & 65535u, r * dx, r * dy);
    // Height in alpha is asset-tooling's encoding: alpha = 0.5 + 0.5 h.
    let height = (mode.x & (LAYERED_HEIGHT_ALPHA << k)) != 0u;
    let detail = select(dot(c.rgb, vec3(0.299, 0.587, 0.114)), saturate(2.0 * c.a - 1.0), height);
    let w = share * (0.4 + 0.6 * detail);
    *color += w * c.rgb;
    if (mapped) {
        let t = textureSampleGrad(
            depth_map_texture, depth_map_sampler, at, index >> 16u, r * dx, r * dy).rgb * 2.0 - 1.0;
        *normal += w * vec3(turn.x * t.x + turn.y * t.y, -turn.y * t.x + turn.x * t.y, t.z);
    }
    return w;
}

// Layer `k` hex tiled (#550): each projection reads the copies of the three vertices of the
// triangle lattice cell its (u, v) falls in (`hex_cell`, those whose share is kept), hashed by
// the cell in the layer's projection space and its seed, so a world-projected layer is
// continuous across instances and chunks. Each projection's copies are blended to sum to 1, then
// the projections by their weights, as `layer_color` and `layer_normal` blend them.
fn layer_hex(f: LayerFrame, k: u32, index: u32, per_metre: f32, strength: f32, mapped: bool) -> LayerRead {
    var read = LayerRead(vec3(0.0), vec4(0.0));
    let hex = material.layered_hex[k];
    let seed = material.layered_seed[k / 4u][k % 4u];
    for (var p = 0u; p < 3u; p++) {
        let weight = f.weights[p];
        if (weight <= 0.0) {
            continue;
        }
        let uv = sampling_project(f.p, p) * per_metre;
        let dx = sampling_project(f.dx, p) * per_metre;
        let dy = sampling_project(f.dy, p) * per_metre;
        let cell = hex_cell(uv, hex.x, hex.y, hex.z, hex.w);
        let salt = seed + p * 0x9e3779b9u;
        var color = vec3(0.0);
        var n = vec3(0.0);
        var total = 0.0;
        if (cell.share.x > 0.0) {
            total += layer_hex_copy(&color, &n, k, index, mapped, uv, dx, dy, cell.a, salt, cell.share.x);
        }
        if (cell.share.y > 0.0) {
            total += layer_hex_copy(&color, &n, k, index, mapped, uv, dx, dy, cell.b, salt, cell.share.y);
        }
        if (cell.share.z > 0.0) {
            total += layer_hex_copy(&color, &n, k, index, mapped, uv, dx, dy, cell.c, salt, cell.share.z);
        }
        let to_one = weight / max(total, 1e-20);
        read.color += to_one * color;
        n *= to_one;
        read.normal += vec4(strength * (n.x * f.u[p] - n.y * f.v[p]), n.z);
    }
    if (!mapped) {
        read.normal = vec4(0.0, 0.0, 0.0, 1.0);
    }
    return read;
}

// The masks at the fragment: the mesh's `_SURFACE_MASK` and `_SURFACE_MASK_1`, or the surface mask
// texture and the second mask texture (zero without one).
fn layered_masks(in: VertexOut) -> LayerMasks {
    var m: LayerMasks;
    if ((material.layered_mode.x & LAYERED_MASK_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_UV1_SURFACE_MASK, in.uv, in.uv1);
        m.first = textureSample(surface_mask_texture, surface_mask_sampler, uv);
        let second = LAYERED_SECOND_MASK | LAYERED_SECOND_MASK_TEXTURE;
        if ((material.layered_mode.x & second) == second) {
            m.second = textureSample(occlusion_texture, occlusion_sampler, uv);
        }
        return m;
    }
    m.first = in.surface_mask;
    // The second mask rides in the tangents' interpolant (`lit_vertex`), read only where a cover
    // or the cavity reads it.
    if ((material.layered_mode.x & LAYERED_SECOND_MASK) != 0u) {
        m.second = in.tangent;
    }
    return m;
}

// `sample_material` for a layered surface: the layers' colours, roughness and normals blended by
// their shares, the colour darkened in the cavities, tinted by the vertex colour and the
// material's base colour. Its normal is world-mapped (`world_mapped_normal`): `Nw` the slopes,
// `Nt.z` the normal part. Called in uniform control flow.
fn sample_material_layered(in: VertexOut) -> MaterialSample {
    let bits = material.layered_mode.x;
    let n = in.normal * inverseSqrt(max(dot(in.normal, in.normal), 1e-20));
    let lf = layer_frame(in, n);
    let masks = layered_masks(in);
    var shares = layer_shares(masks, n);
    // A layer the same as an earlier one (the grass overlay that is the moss) is read once:
    // `layered_mode.w` names, in 3 bits per layer, the layer each is read as.
    if (material.layered_mode.w != LAYERS_UNALIASED) {
        unalias(&shares, 1u, shares.lo.y);
        unalias(&shares, 2u, shares.lo.z);
        unalias(&shares, 3u, shares.lo.w);
        unalias(&shares, 4u, shares.hi.x);
        unalias(&shares, 5u, shares.hi.y);
        unalias(&shares, 6u, shares.hi.z);
        unalias(&shares, 7u, shares.hi.w);
    }
    var sum: LayerSum;
    // One loop on a bound the uniform sets (#563), not a call per layer: every lit pipeline
    // carries this blend, and drivers inline each call whole, the hex read's copies with it, so
    // eight calls made NVIDIA compile each lit pipeline 40–50 % longer. It runs to the last
    // overlay: the layers above it have no share.
    let overlays = bits >> LAYERED_OVERLAY_SHIFT;
    let eight = overlays >= 8u;
    let layers = select(1u, firstLeadingBit(overlays) + 2u, overlays != 0u);
    for (var k = 0u; k < layers; k++) {
        add_layer(&sum, k, select(shares.hi, shares.lo, k < 4u)[k & 3u], lf);
    }
    let l = material.layered_layers;
    var roughness = dot(shares.lo, vec4(l[0].y, l[1].y, l[2].y, l[3].y));
    if (eight) {
        roughness += dot(shares.hi, vec4(l[4].y, l[5].y, l[6].y, l[7].y));
    }
    // The skipped layers' shares go to the others.
    let k = 1.0 / max(sum.used, 1e-6);
    var color = sum.color * k;
    let normal = sum.normal * k;
    if ((bits & LAYERED_CAVITY) != 0u) {
        let cavity = saturate(
            material.layered_cavity.w * layer_channel(masks, material.layered_mode.y >> 28u));
        color *= mix(vec3(1.0), material.layered_cavity.rgb, cavity);
    }
    var m: MaterialSample;
    m.base_color = in.color * material.base_color * vec4(color, 1.0);
    m.emissive = material.emissive.rgb;
    m.metallic = material.metallic;
    m.perceptual_roughness = roughness;
    m.reflectance = material.reflectance;
    m.diffuse_occlusion = 1.0;
    m.world_mapped = true;
    m.Nw = normal.xyz;
    m.Nt = vec3(0.0, 0.0, normal.w);
    m.translucency = material.translucency;
    return m;
}

// A layered surface's shading normal (the SSAO prepass's, without surface detail), as `shade`.
fn layered_normal(in: VertexOut, is_front: bool) -> vec3<f32> {
    let m = sample_material_layered(in);
    let facing = facing_normal(in, is_front, true);
    return normalize(m.Nw + m.Nt.z * facing.normal);
}

// A layered surface over an object-space normal map (#609, coarse terrain): the map's normal,
// through the instance's normal matrix, replaces the vertex normal as the base its layers'
// projections, cover terms and normal maps, its facing and its shading build on, as an
// impostor's texel normal does (`impostor_fragment`). Every fragment stage reads its fragment
// through it (`parallax_march`). Called in uniform control flow.
fn layered_object_base(in: VertexOut) -> VertexOut {
    var out = in;
    if (has_layers() && (material.flags & MATERIAL_OBJECT_NORMAL_MAP) != 0u) {
        let uv = uv_of(MATERIAL_NORMAL_MAP, in.uv, in.uv1);
        let Nt = textureSample(normal_map_texture, normal_map_sampler, uv).rgb * 2.0 - 1.0;
        out.normal = normalize(instance_normal_matrix(in.instance) * Nt);
    }
    return out;
}

// ---------------------------------------------------------------- wear (#215)

// asset-tooling's Outpost kit wear masks (its docs/outpost-kit.md#wear-masks), aged as mmorpg's
// browser client ages them (`web/src/world/outpost-wear.ts`, the reference): plaster stains and
// shows a subdued clay undercoat, timber and planks grey, stone and roofs gather moss, and roofs
// lose units to a dark brown recess. `material::roof_wear` computes the roof's drop on the CPU.
const WEAR_PLASTER: u32 = 0u;
const WEAR_WOOD: u32 = 1u;
const WEAR_ROOF: u32 = 3u;
// The share of roof units missing at full wear (asset-tooling's MISSING_SHARE), the ids a mask
// holds, and the A from which a missing unit is a hole rather than the broken piece that stays
// (RECESS_HOLE).
const WEAR_MISSING_SHARE: f32 = 0.07;
const WEAR_UNIT_IDS: f32 = 64.0;
const WEAR_RECESS_HOLE: f32 = 0.75;

// Chris Wellons' lowbias32, an avalanching 32-bit integer hash.
fn lowbias32(x: u32) -> u32 {
    var v = x;
    v ^= v >> 16u;
    v *= 0x7feb352du;
    v ^= v >> 15u;
    v *= 0x846ca68bu;
    v ^= v >> 16u;
    return v;
}

// A roof unit's id (R, unfiltered, from the first level; the mask repeats).
fn roof_unit_id(t: vec2<i32>, size: vec2<i32>) -> u32 {
    // t is at most 2 texels outside the mask.
    return u32(textureLoad(wear_mask, (t + size) % size, 0).r * WEAR_UNIT_IDS);
}

// UASTC blurs R across joints, so a pixel or two there decodes to a foreign id (1-3 % of the
// pixels, which would drop stray specks): a pixel that no neighbour 2 texels away agrees with
// takes the id two of them share.
fn roof_unit_at(t: vec2<i32>, size: vec2<i32>) -> u32 {
    let c = roof_unit_id(t, size);
    let l = roof_unit_id(t - vec2(2, 0), size);
    let r = roof_unit_id(t + vec2(2, 0), size);
    let d = roof_unit_id(t - vec2(0, 2), size);
    let up = roof_unit_id(t + vec2(0, 2), size);
    if (c == l || c == r || c == d || c == up) {
        return c;
    }
    if (l == r || l == d || l == up) {
        return l;
    }
    if (r == d || r == up) {
        return r;
    }
    return select(c, d, d == up);
}

// The instance's origin to the centimetre, mixed: its roof units go missing independently of
// other instances'.
fn wear_placement(index: u32) -> u32 {
    let placed = vec3<u32>(vec3<i32>(floor(instances[index].world_from_local[3].xyz * 100.0 + 0.5)));
    return (placed.x * 73856093u) ^ (placed.y * 19349663u) ^ (placed.z * 83492791u);
}

// Ages a sampled material by `material.wear.x` from its mask: R where plaster reveals its
// undercoat or a roof unit's id, G how much full wear darkens it, B the undercoat tone or the
// wear at which moss settles, and A (roofs) how far a pixel turns to the recess when its unit is
// gone.
fn apply_wear(m: ptr<function, MaterialSample>, in: VertexOut) {
    let wear = material.wear.x;
    if (wear <= 0.0) {
        return;
    }
    let kind = (material.flags >> MATERIAL_WEAR_KIND_SHIFT) & 3u;
    let mask = textureSample(wear_mask, wear_mask_sampler, in.uv);
    var base = (*m).base_color.rgb;
    let lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
    if (kind == WEAR_PLASTER) {
        // Dulled towards ochre with stains and a visible, but not almost black, clay undercoat.
        let reveal = clamp((wear - mask.r) * 20.0, 0.0, 1.0);
        let rim = clamp((wear - mask.r) * 20.0 + 1.5, 0.0, 1.0) - reveal;
        base = mix(base, vec3(1.2, 0.975, 0.655) * lum, 0.35 * wear) * (1.0 - wear * mask.g)
            * (1.0 - 0.25 * rim);
        let daub = mix(vec3(0.22, 0.16, 0.12), vec3(0.36, 0.30, 0.23), mask.b);
        base = mix(base, daub, 0.45 * reveal);
        (*m).perceptual_roughness = mix((*m).perceptual_roughness, 0.95, 0.5 * reveal);
    } else if (kind == WEAR_WOOD) {
        // Greyed and grimy.
        base = mix(base, lum * vec3(1.012, 1.023, 1.056), 0.55 * wear) * (1.0 - wear * mask.g);
    } else {
        // Stone and roofs: grime, then moss from the joints out.
        base *= 1.0 - wear * mask.g;
        var moss = clamp((wear - mask.b) * 3.0, 0.0, 1.0) * wear;
        if (kind == WEAR_ROOF) {
            // Each occurrence of a unit (its id, its 1 m tile, its instance) goes missing at its
            // own random wear, so the holes scatter instead of repeating with the tile, and more
            // wear only adds holes.
            let size = vec2<i32>(textureDimensions(wear_mask, 0));
            let texel = clamp(vec2<i32>(fract(in.uv) * vec2<f32>(size)), vec2(0), size - 1);
            let unit = roof_unit_at(texel, size);
            // The unit at the row's u = 0 straddles the 1 m seam: both its halves are keyed by
            // the seam's tile, or they drop apart. The kit's roofs run V on down the slope
            // (asset-tooling#898), so floor(uv) tells a roof's tiles apart.
            let seam = unit == roof_unit_at(vec2(0, texel.y), size);
            let u = select(floor(in.uv.x), floor(in.uv.x + 0.5), seam);
            let tile = vec2<u32>(vec2(i32(u), i32(floor(in.uv.y))) + 32768);
            // Nested, not XORed products: a linear mix of the keys drops units in lattices.
            let h = lowbias32(
                unit ^ lowbias32(tile.x ^ lowbias32(tile.y ^ lowbias32(wear_placement(in.instance)))),
            );
            if (f32(h >> 8u) / 16777216.0 < WEAR_MISSING_SHARE * wear) {
                // Towards the recess (the shadowed underlayment) by A, filtered so its edges stay
                // soft: 0.3-0.46 × the kit's shingle colour, darker or lighter per occurrence.
                // Up to 0.3 is the broken stub that stays; the hole is flat and rough, with only
                // a trace of moss.
                let tone = mix(0.39, 1.0, f32(lowbias32(h) & 255u) / 255.0);
                base = mix(base, vec3(0.044, 0.031, 0.022) * tone, mask.a);
                let hole = smoothstep(WEAR_RECESS_HOLE - 0.1, WEAR_RECESS_HOLE, mask.a);
                if ((material.flags & MATERIAL_NORMAL_MAP) != 0u) {
                    (*m).Nt = normalize(mix((*m).Nt, vec3(0.0, 0.0, 1.0), hole));
                }
                (*m).perceptual_roughness = mix((*m).perceptual_roughness, 0.95, hole);
                moss *= 1.0 - 0.7 * mask.a;
            }
        }
        base = mix(base, vec3(0.047, 0.073, 0.015), 0.85 * moss);
        (*m).perceptual_roughness = clamp((*m).perceptual_roughness + 0.1 * moss, 0.0, 1.0);
    }
    (*m).base_color = vec4(base, (*m).base_color.a);
}

// ---------------------------------------------------------------- parallax mapping (#362)

// `material::StandardMaterial::depth_map` (Bevy `STANDARD_MATERIAL_FLAGS_DEPTH_MAP_BIT`): the
// fragment's UVs move along the view ray through the depth map (`parallaxed`). `world.rs` fills
// `Material::parallax`; three-lighting's `parallaxedUv` computes the same.
const MATERIAL_DEPTH_MAP: u32 = 134217728u;
// The depth map's bit in `material.uv_channels` (slot 8).
const MATERIAL_UV1_DEPTH_MAP: u32 = 256u;

// Bevy `sample_depth_map`: level 0, so the loops need no gradients.
fn sample_depth_map(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(depth_map_texture, depth_map_sampler, uv, 0, 0.0).r;
}

// Bevy `parallaxed_uv` (`material::parallax_hit` on the CPU): steep parallax
// mapping through `layer_count` layers (from `max_layer_count` edge-on to one head-on), then
// relief mapping's binary search (`parallax.w` 1) or parallax occlusion mapping's interpolation.
// `Vt`: from the camera towards the fragment, in the tangent frame. Beyond Bevy, z is the depth
// the ray met the depth map at (0 the surface, 1 `depth_scale` below it), for the pixel depth
// offset (#382).
// parallax-hit-begin
fn parallaxed_uv(
    depth_scale: f32,
    max_layer_count: f32,
    max_steps: u32,
    original_uv: vec2<f32>,
    Vt: vec3<f32>,
) -> vec3<f32> {
    if (max_layer_count < 1.0) {
        return vec3(original_uv, 0.0);
    }
    // A ray starting on the surface has no preceding layer to refine.
    var texture_depth = sample_depth_map(original_uv);
    if (texture_depth == 0.0) {
        return vec3(original_uv, 0.0);
    }
    var uv = original_uv;
    let view_steepness = abs(Vt.z);
    let layer_count = mix(max_layer_count, 1.0, view_steepness);
    let layer_depth = 1.0 / layer_count;
    var delta_uv = depth_scale * layer_depth * Vt.xy * vec2(1.0, -1.0) / view_steepness;
    var current_layer_depth = 0.0;
    for (var i: i32 = 0; texture_depth > current_layer_depth && i <= i32(layer_count); i++) {
        current_layer_depth += layer_depth;
        uv += delta_uv;
        texture_depth = sample_depth_map(uv);
    }
    if (material.parallax.w > 0.5) {
        delta_uv *= 0.5;
        var delta_depth = 0.5 * layer_depth;
        uv -= delta_uv;
        current_layer_depth -= delta_depth;
        for (var i: u32 = 0u; i < max_steps; i++) {
            texture_depth = sample_depth_map(uv);
            delta_uv *= 0.5;
            delta_depth *= 0.5;
            if (texture_depth > current_layer_depth) {
                uv += delta_uv;
                current_layer_depth += delta_depth;
            } else {
                uv -= delta_uv;
                current_layer_depth -= delta_depth;
            }
        }
        return vec3(uv, current_layer_depth);
    }
    let previous_uv = uv - delta_uv;
    let next_depth = texture_depth - current_layer_depth;
    let previous_depth = sample_depth_map(previous_uv) - current_layer_depth + layer_depth;
    let weight = next_depth / (next_depth - previous_depth);
    return vec3(mix(uv, previous_uv, weight), current_layer_depth - weight * layer_depth);
}

// parallax-hit-end

// The fragment as the material's textures see it: with a depth map (Bevy, where the mesh has
// tangents), its UVs moved where the view ray meets the depth map, in the tangent frame (Bevy
// `calculate_tbn_mikktspace`). The depth map's own set (`MATERIAL_UV1_DEPTH_MAP`) is marched; the
// other set moves by the same shift on the surface, carried over by the two sets' screen-space
// gradients (the same UVs on a mesh without a second set, as Bevy parallaxes both alike). A
// `ParallaxFade` lowers the depth and the layers with the distance and stops past its end. Every
// pass that shades or cuts out a lit material from the camera calls it first, in uniform control
// flow (it takes screen derivatives); shadows keep the mesh's UVs, as Bevy's prepass does.
fn parallaxed(in: VertexOut) -> VertexOut {
    return parallax_march(in).surface;
}

// `parallaxed`'s fragment, and the pixel depth offset's (#382) `shift`: from the mesh's surface to
// where the view ray met the depth map (world, m; zero where it did not march).
struct Parallaxed {
    surface: VertexOut,
    shift: vec3<f32>,
}

// `parallaxed`, with its shift: the depth the ray met the depth map at, in UV units of the marched
// set, into metres through the set's scale on the surface (the screen-space gradients of the
// position and the set: their areas' ratio, exact over a triangle), along the view ray.
fn parallax_march(vertex: VertexOut) -> Parallaxed {
    let in = layered_object_base(vertex);
    var out = Parallaxed(in, vec3(0.0));
    if (!has_depth_map()) {
        return out;
    }
    let duv0 = mat2x2(dpdx(in.uv), dpdy(in.uv));
    let duv1 = mat2x2(dpdx(in.uv1), dpdy(in.uv1));
    let world_area = length(cross(dpdx(in.world), dpdy(in.world)));
    var depth_scale = material.parallax.x;
    var layers = material.parallax.y;
    if (material.parallax_fade.y > 0.0) {
        let share = 1.0 - smoothstep(
            material.parallax_fade.x, material.parallax_fade.y, distance(frame.eye.xyz, in.world));
        if (share <= 0.0) {
            return out;
        }
        depth_scale *= share;
        layers = max(layers * share, 1.0);
    }
    if (instances[in.instance].flags.x == 0u) {
        return out;
    }
    let V = normalize(frame.eye.xyz - in.world);
    let T = in.tangent.xyz;
    let B = in.tangent.w * cross(in.normal, T);
    let Vt = vec3(dot(V, T), dot(V, B), dot(V, in.normal));
    let on_uv1 = (material.uv_channels & MATERIAL_UV1_DEPTH_MAP) != 0u;
    let marched = select(in.uv, in.uv1, on_uv1);
    // Bevy flips Vt to point from the camera towards the surface.
    let hit = parallaxed_uv(depth_scale, layers, u32(material.parallax.z), marched, -Vt);
    let shifted = hit.xy;
    out.surface.uv = shifted;
    out.surface.uv1 = shifted;
    var marched_duv = duv0;
    var other_duv = duv1;
    if (on_uv1) {
        marched_duv = duv1;
        other_duv = duv0;
    }
    let det = determinant(marched_duv);
    if (any(in.uv != in.uv1)) {
        // The shift in screen pixels through the marched set's gradients, then into the other's.
        var other = shifted - marched;
        if (abs(det) > 1e-20) {
            let pixels = mat2x2(
                vec2(marched_duv[1].y, -marched_duv[0].y),
                vec2(-marched_duv[1].x, marched_duv[0].x),
            ) * other / det;
            other = other_duv * pixels;
        }
        if (on_uv1) {
            out.surface.uv = in.uv + other;
        } else {
            out.surface.uv1 = in.uv1 + other;
        }
    }
    if (abs(det) > 1e-20) {
        let metres_per_uv = sqrt(world_area / abs(det));
        out.shift = -V * (hit.z * depth_scale * metres_per_uv / max(abs(Vt.z), 1e-4));
    }
    return out;
}

// ---------------------------------------------------------------- pixel depth offset (#382)

// `material::StandardMaterial::parallax_depth_offset`: the depth a fragment `shift`ed along the
// view ray (`parallax_march`) writes, by the fragment's own depth plus the shift's through the
// camera, so that no shift keeps it exactly; never nearer. Reverse Z: deeper is smaller.
fn offset_depth(in: VertexOut, shift: vec3<f32>) -> f32 {
    let flat = frame.clip_from_world * vec4(in.world, 1.0);
    let moved = frame.clip_from_world * vec4(in.world + shift, 1.0);
    return clamp(in.clip.z + moved.z / moved.w - flat.z / flat.w, 0.0, in.clip.z);
}

// A depth-offset draw's colour (or the SSAO prepass's normal) and depth. Writing the depth turns
// early depth testing off for these pipelines alone (`pipelines.rs`' depth-offset slots).
struct DepthOffsetOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

// ---------------------------------------------------------------- surface detail (#314)

// `material::DetailNormal`, `Moss` and `Wetness`: a tiling detail normal map's slopes added to
// the shading normal (a UDN blend) and fading out with distance, moss where the shading normal
// faces up, and wet darkening and smoothing. `world.rs` fills `Material::detail` to
// `surface_masks`; three-lighting's `surfaceDetail` computes the same.
const MATERIAL_DETAIL_NORMAL: u32 = 2097152u;
const MATERIAL_MOSS: u32 = 4194304u;
const MATERIAL_WETNESS: u32 = 8388608u;
const MATERIAL_WET_HEIGHT: u32 = 16777216u;
// Any of the three.
const MATERIAL_SURFACE_DETAIL: u32 = 14680064u;

// A moss or wetness mask (`material::SurfaceMask`): 1 without one, else a channel of the surface
// mask's texel (sources 1–4) or of the vertex colour (5–8).
fn surface_mask(source: u32, texel: vec4<f32>, color: vec4<f32>) -> f32 {
    if (source == 0u) {
        return 1.0;
    }
    if (source <= 4u) {
        return texel[source - 1u];
    }
    return color[(source - 5u) & 3u];
}

// `v` along the surface at the unit normal `N`, normalised (zero where it has no such part).
fn surface_tangent(v: vec3<f32>, N: vec3<f32>) -> vec3<f32> {
    let t = v - N * dot(N, v);
    return t * inverseSqrt(max(dot(t, t), 1e-12));
}

// The detail normal map's slopes in the world along the surface at `N`, at full strength: at
// TEXCOORD_0 along the mesh's tangents (on a mesh without, Schüler's cotangent frame from the
// UVs' screen derivatives) or, world-mapped, along each projection's u and v like the material's
// own maps. `flip`: a back face whose tangent-space normals flip. Explicit gradients (`dw*`,
// `duv*`, taken by the caller in uniform control flow), so the distance fade may skip the reads.
fn detail_slope(
    in: VertexOut,
    N: vec3<f32>,
    world_normal: vec3<f32>,
    flip: bool,
    world_mapped: bool,
    dwx: vec3<f32>,
    dwy: vec3<f32>,
    duvx: vec2<f32>,
    duvy: vec2<f32>,
) -> vec3<f32> {
    let scale = material.detail.x;
    if (world_mapped) {
        let per = scale / material.sampling[0].x;
        let projections = sampling_weights(in.normal * inverseSqrt(max(dot(in.normal, in.normal), 1e-20)));
        var slope = vec3(0.0);
        for (var p = 0u; p < 3u; p++) {
            let weight = projections[p];
            if (weight <= 0.0) {
                continue;
            }
            let t = textureSampleGrad(
                detail_normal_texture,
                detail_normal_sampler,
                sampling_project(in.world, p) * per,
                sampling_project(dwx, p) * per,
                sampling_project(dwy, p) * per,
            ).xy * 2.0 - 1.0;
            let axes = sampling_axes(p);
            // The map's +Y towards decreasing v, as glTF's frame (#355).
            slope += weight * (t.x * surface_tangent(axes[0], N) - t.y * surface_tangent(axes[1], N));
        }
        return slope;
    }
    var t = textureSampleGrad(
        detail_normal_texture,
        detail_normal_sampler,
        in.uv * scale,
        duvx * scale,
        duvy * scale,
    ).xy * 2.0 - 1.0;
    if (flip) {
        t = -t;
    }
    var T: vec3<f32>;
    var B: vec3<f32>;
    if (instances[in.instance].flags.x != 0u) {
        T = in.tangent.xyz;
        B = in.tangent.w * cross(world_normal, T);
    } else {
        // Around the authored normal: a flipped back face negates `t` instead. Schüler's frame
        // is the UV gradients times the screen's handedness about the normal (negative on a
        // front face with WebGPU's y down, positive on a back face); by its sign, T is towards
        // increasing u on either face and B towards decreasing v, the image's up, as glTF's
        // bitangent (#355).
        let dp2perp = cross(dwy, in.normal);
        let dp1perp = cross(in.normal, dwx);
        let handedness = select(1.0, -1.0, dot(in.normal, cross(dwx, dwy)) < 0.0);
        T = handedness * (dp2perp * duvx.x + dp1perp * duvy.x);
        B = -handedness * (dp2perp * duvx.y + dp1perp * duvy.y);
    }
    return t.x * surface_tangent(T, N) + t.y * surface_tangent(B, N);
}

// Surface detail on a lit fragment's material `m` and shading normal `N_in` (unit), before
// specular anti-aliasing: moss where `N_in` faces up, smoothing the relief under it; the detail
// normal faded by the distance from the camera; then wetness. Returns the shading normal. Called
// in uniform control flow: it takes screen derivatives.
fn surface_detail(
    in: VertexOut,
    m: ptr<function, MaterialSample>,
    N_in: vec3<f32>,
    world_normal: vec3<f32>,
    flip: bool,
) -> vec3<f32> {
    let dwx = dpdx(in.world);
    let dwy = dpdy(in.world);
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
    let masks = material.surface_masks;
    var texel = vec4(1.0);
    if ((masks.x - 1u) < 4u || (masks.y - 1u) < 4u) {
        // On TEXCOORD_1 (#337) with that set's gradients.
        let mask_uv = uv_of(MATERIAL_UV1_SURFACE_MASK, in.uv, in.uv1);
        texel = textureSampleGrad(
            surface_mask_texture,
            surface_mask_sampler,
            mask_uv,
            dpdx(mask_uv),
            dpdy(mask_uv),
        );
    }
    var N = N_in;
    var relief = 1.0;
    if ((material.flags & MATERIAL_MOSS) != 0u) {
        let moss = material.moss;
        let w = smoothstep(moss.x - moss.y, moss.x + moss.y, N.y) * moss.z
            * surface_mask(masks.x, texel, in.color);
        (*m).base_color = vec4(mix((*m).base_color.rgb, material.moss_color.rgb, w), (*m).base_color.a);
        (*m).perceptual_roughness = mix((*m).perceptual_roughness, material.moss_color.w, w);
        (*m).metallic *= 1.0 - w;
        // Moss fills the relief: the normal towards the vertex normal on its side, the detail away.
        relief = 1.0 - w * moss.w;
        let vertex = normalize(world_normal);
        N = normalize(mix(select(-vertex, vertex, dot(N, vertex) >= 0.0), N, relief));
    }
    if ((material.flags & MATERIAL_DETAIL_NORMAL) != 0u) {
        let fade = 1.0 - smoothstep(material.detail.z, material.detail.w, distance(frame.eye.xyz, in.world));
        let strength = material.detail.y * fade * relief;
        if (strength > 0.0) {
            let slope = detail_slope(in, N, world_normal, flip, (*m).world_mapped, dwx, dwy, duvx, duvy);
            N = normalize(N + strength * slope);
        }
    }
    if ((material.flags & MATERIAL_WETNESS) != 0u) {
        var wet = material.wetness.x * surface_mask(masks.y, texel, in.color);
        if ((material.flags & MATERIAL_WET_HEIGHT) != 0u) {
            let level = material.wet_height.x;
            wet *= 1.0 - smoothstep(level, level + material.wet_height.y, in.world.y);
        }
        (*m).base_color = vec4((*m).base_color.rgb * (1.0 - material.wetness.y * wet), (*m).base_color.a);
        let r = (*m).perceptual_roughness;
        (*m).perceptual_roughness = mix(r, min(r, material.wetness.z), wet);
    }
    return N;
}

// ---------------------------------------------------------------- foliage volume (#342)

// `material::FoliageVolume`: the ellipsoid a crown's leaves fill, in the instance's frame (the
// normal matrix's transpose is the inverse of its linear part). `FoliageVolume::{gradient, depth,
// share, light_path}` are the CPU reference; three-lighting's `LIT_FOLIAGE_VOLUME` computes the
// same.
struct CrownPoint {
    // The fragment in the ellipsoid's unit sphere.
    q: vec3<f32>,
    // The crown's outward world normal there (unit; `vertex` at the very centre).
    normal: vec3<f32>,
    // The inverse of the instance's linear part: world directions into the mesh's frame.
    local_from_world: mat3x3<f32>,
}

fn crown_point(in: VertexOut, vertex: vec3<f32>) -> CrownPoint {
    let normal_matrix = instance_normal_matrix(in.instance);
    var out: CrownPoint;
    out.local_from_world = transpose(normal_matrix);
    let local = out.local_from_world * (in.world - instances[in.instance].world_from_local[3].xyz);
    let radii = material.volume_radii.xyz;
    out.q = (local - material.volume_centre.xyz) / radii;
    let gradient = normal_matrix * (out.q / radii);
    let length2 = dot(gradient, gradient);
    out.normal = select(vertex, gradient * inverseSqrt(length2), length2 > 1e-12);
    return out;
}

// The shading normal `N_in` (unit, a normal map's included) leaning towards the crown's normal
// by the share for the fragment's distance; the map's slope off the vertex normal stays on top.
fn foliage_volume_normal(in: VertexOut, crown: CrownPoint, N_in: vec3<f32>, world_normal: vec3<f32>) -> vec3<f32> {
    let vertex = normalize(world_normal);
    let t = smoothstep(0.0, material.volume.x, distance(frame.eye.xyz, in.world));
    // Fading out beyond the shell: a trunk below the crown keeps its own normals.
    let share = mix(material.volume_centre.w, material.volume_radii.w, t)
        * (1.0 - smoothstep(1.2, 1.8, length(crown.q)));
    let N = mix(vertex, crown.normal, share) + (N_in - vertex * dot(N_in, vertex));
    let length2 = dot(N, N);
    return select(crown.normal, N * inverseSqrt(length2), length2 > 1e-12);
}

// How far, in radii, light from `towards_light` (world, unit) crosses the crown before it reaches
// the fragment: from the ellipsoid's shell to the fragment inside, or across it for one outside.
fn foliage_volume_path(crown: CrownPoint, towards_light: vec3<f32>) -> f32 {
    let d = (crown.local_from_world * towards_light) / material.volume_radii.xyz;
    let length2 = dot(d, d);
    if (length2 <= 0.0) {
        return 0.0;
    }
    let dir = d * inverseSqrt(length2);
    let b = dot(crown.q, dir);
    let c = dot(crown.q, crown.q) - 1.0;
    let disc = b * b - c;
    if (disc <= 0.0) {
        return 0.0;
    }
    let root = sqrt(disc);
    return max(-b + root - max(-b - root, 0.0), 0.0);
}

// The crown's volume on a lit fragment: its shading normal (returned) and, for `lit_radiance`,
// the interior's shade, the sun's optical depth through the crown and the sheen.
fn foliage_volume(
    in: VertexOut,
    m: ptr<function, MaterialSample>,
    N_in: vec3<f32>,
    world_normal: vec3<f32>,
) -> vec3<f32> {
    let crown = crown_point(in, normalize(world_normal));
    let depth = saturate(1.0 - length(crown.q));
    var tau = 0.0;
    if (frame.flags.z > 0.5) {
        tau = material.volume.z * foliage_volume_path(crown, frame.direction_to_light.xyz);
    }
    (*m).volume = vec4(material.volume.y * depth, tau * material.volume.w, tau, 1.0);
    (*m).volume_normal = crown.normal;
    (*m).volume_sheen = material.volume_sheen;
    return foliage_volume_normal(in, crown, N_in, world_normal);
}

// The leaf sheen (#342): a GGX lobe of the light on the crown's normal, without Fresnel (a
// reflectance of 1 times the sheen's colour) or multiscatter.
fn leaf_sheen(L: vec3<f32>, light_color: vec3<f32>, disk_size: f32, m: MaterialSample, P: vec3<f32>, V: vec3<f32>) -> vec3<f32> {
    var s: Surface;
    s.P = P;
    s.N = m.volume_normal;
    s.V = V;
    s.R = vec3(0.0);
    s.NdotV = max(dot(m.volume_normal, V), 0.0001);
    s.roughness = perceptual_roughness_to_roughness(m.volume_sheen.w);
    s.diffuse_color = vec3(0.0);
    s.F0 = vec3(1.0);
    s.f_ab = vec2(1.0, 0.0);
    // Tinted by the leaf's hue (its base colour over its largest channel): light scattered just
    // under the waxy surface, not a white glint.
    let b = m.base_color.rgb;
    let hue = b / max(max(b.r, b.g), max(b.b, 1e-4));
    return directional_light(L, light_color, disk_size, s) * (m.volume_sheen.rgb * hue);
}

// ---------------------------------------------------------------- octahedral impostors (#388)

// `impostor::OctahedralImpostor` (the CPU reference; three-lighting's `impostor.ts` computes the
// same): the card mesh's four corners face the viewer over the atlas's bounding sphere, and each
// fragment blends the three frames around the view, each where its ray meets the surface the
// frame's depth gives, then shades at that surface point.
const MATERIAL_IMPOSTOR: u32 = 1073741824u;
// Parallax steps per frame (`impostor::OctahedralImpostor::parallax_uv`).
const IMPOSTOR_STEPS: u32 = 2u;

// The viewer of a projection `m` (clip from world): xyz / w its position, or w 0 and xyz the
// unit direction towards it (an orthographic one, the sun's cascades). The point every clip row
// but depth vanishes at: the null vector of rows 0, 1 and 3.
fn projection_viewer(m: mat4x4<f32>) -> vec4<f32> {
    let a = vec4(m[0].x, m[1].x, m[2].x, m[3].x);
    let b = vec4(m[0].y, m[1].y, m[2].y, m[3].y);
    let c = vec4(m[0].w, m[1].w, m[2].w, m[3].w);
    let x = dot(a.yzw, cross(b.yzw, c.yzw));
    let y = -dot(a.xzw, cross(b.xzw, c.xzw));
    let z = dot(a.xyw, cross(b.xyw, c.xyw));
    let w = -dot(a.xyz, cross(b.xyz, c.xyz));
    let p = vec3(x, y, z);
    if (abs(w) <= 1e-6 * length(p)) {
        // Towards the viewer: where reverse-Z depth grows.
        let depth = vec3(m[0].z, m[1].z, m[2].z);
        return vec4(normalize(p) * select(-1.0, 1.0, dot(depth, p) >= 0.0), 0.0);
    }
    return vec4(p / w, 1.0);
}

// The direction from `point` (world) towards `viewer` (`projection_viewer`'s form).
fn towards_viewer(viewer: vec4<f32>, point: vec3<f32>) -> vec3<f32> {
    if (viewer.w == 0.0) {
        return viewer.xyz;
    }
    return normalize(viewer.xyz - point);
}

// Frame `frame`'s view direction (`OctahedralImpostor::frame_direction`).
fn impostor_frame_direction(frame: vec2<f32>) -> vec3<f32> {
    let n = material.impostor_grid.x;
    let u = 2.0 * (frame.x + 0.5) / n - 1.0;
    let v = 2.0 * (frame.y + 0.5) / n - 1.0;
    var d: vec3<f32>;
    if (material.impostor_grid.y == 0.0) {
        let x = (u + v) * 0.5;
        let z = (u - v) * 0.5;
        d = vec3(x, 1.0 - abs(x) - abs(z), z);
    } else {
        let y = 1.0 - abs(u) - abs(v);
        d = select(vec3(u, y, v), vec3((1.0 - abs(v)) * sign(u), y, (1.0 - abs(u)) * sign(v)), y < 0.0);
    }
    return normalize(d);
}

// The baker fixes the right axis to +X at either pole.
fn impostor_frame_right(view: vec3<f32>) -> vec3<f32> {
    let right = vec3(view.z, 0.0, -view.x);
    if (dot(right, right) < 1e-18) {
        return vec3(1.0, 0.0, 0.0);
    }
    return normalize(right);
}

// Where `view` lies on the grid of frames (`OctahedralImpostor::grid`).
fn impostor_grid(view: vec3<f32>) -> vec2<f32> {
    var d = view;
    if (material.impostor_grid.y == 0.0) {
        d.y = max(d.y, 0.0);
    }
    let p = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-12);
    var uv: vec2<f32>;
    if (material.impostor_grid.y == 0.0) {
        uv = vec2(p.x + p.z, p.x - p.z);
    } else if (p.y < 0.0) {
        uv = vec2(
            (1.0 - abs(p.z)) * select(1.0, -1.0, p.x < 0.0),
            (1.0 - abs(p.x)) * select(1.0, -1.0, p.z < 0.0),
        );
    } else {
        uv = p.xz;
    }
    let n = material.impostor_grid.x;
    return clamp((uv + 1.0) * 0.5 * n - 0.5, vec2(0.0), vec2(n - 1.0));
}

// The three frames a view blends and their weights (`OctahedralImpostor::blend`).
struct ImpostorBlend {
    frames: array<vec2<f32>, 3>,
    weights: vec3<f32>,
}

fn impostor_blend(view: vec3<f32>) -> ImpostorBlend {
    let g = impostor_grid(view);
    let base = min(floor(g), vec2(max(material.impostor_grid.x, 2.0) - 2.0));
    let f = g - base;
    var out: ImpostorBlend;
    out.frames[1] = base + vec2(1.0, 0.0);
    out.frames[2] = base + vec2(0.0, 1.0);
    if (f.x + f.y <= 1.0) {
        out.frames[0] = base;
        out.weights = vec3(1.0 - f.x - f.y, f.x, f.y);
    } else {
        out.frames[0] = base + vec2(1.0);
        out.weights = vec3(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    return out;
}

// The impostor's sphere in the world for instance `index`: centre and radius (its largest
// scale).
fn impostor_sphere(index: u32) -> vec4<f32> {
    let model = instances[index].world_from_local;
    let linear = linear_part(model);
    let scale = max(length(linear[0]), max(length(linear[1]), length(linear[2])));
    return vec4((model * vec4(material.impostor.xyz, 1.0)).xyz, material.impostor.w * scale);
}

// The card's corner `uv` (its TEXCOORD_0) in the world, facing `viewer` over the sphere: as large
// as the sphere's silhouette on the plane through its centre, wound counter-clockwise towards
// the viewer (clockwise for a mirroring instance, as its pipelines expect).
fn impostor_corner(index: u32, uv: vec2<f32>, viewer: vec4<f32>) -> vec3<f32> {
    let sphere = impostor_sphere(index);
    let r = sphere.w;
    var f = viewer.xyz;
    var half = r;
    if (viewer.w != 0.0) {
        let to_viewer = viewer.xyz - sphere.xyz;
        let d = max(length(to_viewer), 1e-4);
        f = to_viewer / d;
        // The tangent cone's radius at the centre, at most four radii close up.
        half = r * min(d * inverseSqrt(max(d * d - r * r, 0.0625 * d * d)), 4.0);
    }
    let up_hint = select(vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0), abs(f.y) > 0.999);
    var right = normalize(cross(up_hint, f));
    let up = cross(f, right);
    if ((instances[index].flags.y & 1u) != 0u) {
        right = -right;
    }
    let corner = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return sphere.xyz + (right * corner.x + up * corner.y) * half;
}

// The card's vertex in the main pass, bent by the wind's main bend from the instance's origin.
fn impostor_vertex(in: VertexIn, index: u32) -> VertexOut {
    let corner = impostor_corner(index, in.uv, vec4(frame.eye.xyz, 1.0));
    let normal = normalize(frame.eye.xyz - corner);
    let origin = instances[index].world_from_local[3].xyz;
    let world = wind_displace(corner, origin, normal, vec4(1.0), in.wind);
    var out: VertexOut;
    out.clip = frame.clip_from_world * vec4(world, 1.0);
    out.world = world;
    out.normal = normal;
    // The card unbent: where the fragments sample the atlas, so the picture sways with the card.
    out.tangent = vec4(corner, 1.0);
    out.instance = index;
    out.uv = in.uv;
    out.uv1 = in.uv;
    out.color = vec4(instance_tint(index), 1.0);
    return out;
}

// Where `q` (from the centre, mesh frame) lies in frame `cell` of the atlas, half a texel (`inset`
// of a frame) inside it (`OctahedralImpostor::frame_uv`).
fn impostor_uv(cell: vec2<f32>, q: vec3<f32>, right: vec3<f32>, up: vec3<f32>, radius: f32, inset: f32) -> vec2<f32> {
    let st = vec2(0.5 + dot(q, right) / (2.0 * radius), 0.5 - dot(q, up) / (2.0 * radius));
    return (cell + clamp(st, vec2(inset), vec2(1.0 - inset))) / material.impostor_grid.x;
}

// The blended frames at a fragment: the albedo times the coverage (rgb) and the coverage (a),
// the normal (mesh frame, not unit), the translucency and roughness, and the surface point
// (mesh frame), each times the coverage.
struct ImpostorSample {
    color: vec4<f32>,
    normal: vec3<f32>,
    data: vec2<f32>,
    point: vec3<f32>,
}

// The fragment at `point` (world) on instance `index`'s card, unbent by the wind, seen from `viewer`;
// `full` samples the normal and data maps too, else only the coverage. Called in uniform control
// flow.
fn impostor_sample(index: u32, point: vec3<f32>, viewer: vec4<f32>, full: bool) -> ImpostorSample {
    let model = instances[index].world_from_local;
    let local_from_world = transpose(instance_normal_matrix(index));
    let origin = local_from_world * (point - model[3].xyz);
    var view: vec3<f32>;
    var ray: vec3<f32>;
    if (viewer.w == 0.0) {
        view = normalize(local_from_world * viewer.xyz);
        ray = -view;
    } else {
        let eye = local_from_world * (viewer.xyz - model[3].xyz);
        view = normalize(eye - material.impostor.xyz);
        ray = normalize(origin - eye);
    }
    let blend = impostor_blend(view);
    let n = material.impostor_grid.x;
    let texels = f32(textureDimensions(base_color_texture).x) / n;
    let inset = 0.5 / max(texels, 1.0);
    let centre = material.impostor.xyz;
    let radius = material.impostor.w;
    let depth_range = material.impostor_grid.zw;
    var out: ImpostorSample;
    for (var k = 0u; k < 3u; k++) {
        let cell = blend.frames[k];
        let f = impostor_frame_direction(cell);
        let right = impostor_frame_right(f);
        let up = cross(f, right);
        var denom = dot(ray, f);
        denom = select(denom, -1e-4, abs(denom) < 1e-4);
        let plane = dot(origin - centre, f);
        var offset = 0.0;
        var point = origin + ray * ((offset - plane) / denom);
        var uv = impostor_uv(cell, point - centre, right, up, radius, inset);
        for (var s = 0u; s < IMPOSTOR_STEPS; s++) {
            let depth = textureSample(normal_map_texture, normal_map_sampler, uv).a;
            offset = depth_range.x + depth * (depth_range.y - depth_range.x);
            point = origin + ray * ((offset - plane) / denom);
            uv = impostor_uv(cell, point - centre, right, up, radius, inset);
        }
        let albedo = textureSample(base_color_texture, base_color_sampler, uv);
        let w = blend.weights[k] * albedo.a;
        out.color += vec4(albedo.rgb * w, w);
        out.point += point * w;
        if (full) {
            let normal = textureSample(normal_map_texture, normal_map_sampler, uv).rgb * 2.0 - 1.0;
            let data = textureSample(metallic_roughness_texture, metallic_roughness_sampler, uv);
            out.normal += normal * w;
            out.data += data.rg * w;
        }
    }
    return out;
}

// The coverage a shadow view sees at `point` on the card (unbent): the frame nearest its view,
// where the ray meets its middle plane, one sample. Cheaper than `impostor_sample`; a shadow's
// shape needs no blend or parallax.
fn impostor_shadow_coverage(index: u32, point: vec3<f32>, viewer: vec4<f32>) -> f32 {
    let model = instances[index].world_from_local;
    let local_from_world = transpose(instance_normal_matrix(index));
    let origin = local_from_world * (point - model[3].xyz);
    var view: vec3<f32>;
    var ray: vec3<f32>;
    if (viewer.w == 0.0) {
        view = normalize(local_from_world * viewer.xyz);
        ray = -view;
    } else {
        let eye = local_from_world * (viewer.xyz - model[3].xyz);
        view = normalize(eye - material.impostor.xyz);
        ray = normalize(origin - eye);
    }
    let cell = round(impostor_grid(view));
    let f = impostor_frame_direction(cell);
    let right = impostor_frame_right(f);
    let up = cross(f, right);
    var denom = dot(ray, f);
    denom = select(denom, -1e-4, abs(denom) < 1e-4);
    let centre = material.impostor.xyz;
    let p = origin + ray * (-dot(origin - centre, f) / denom);
    let inset = 0.5 * material.impostor_grid.x / f32(textureDimensions(base_color_texture).x);
    let uv = impostor_uv(cell, p - centre, right, up, material.impostor.w, inset);
    return textureSample(base_color_texture, base_color_sampler, uv).a;
}

// Whether an impostor's fragment of coverage `alpha` stays (`renderer/taa.rs` cuts out
// alpha-to-coverage ones stochastically).
fn impostor_keeps(alpha: f32, position: vec2<f32>) -> bool {
    return alpha >= material.alpha_cutoff; // impostor-keeps
}

// The fragment the blended frames make, at the surface point they found: its world position and
// normal (`VertexOut`), and the material sample `shade` lights.
// A cut-out draw's fragment that is kept, before its light: every masked entry point shades it
// through `shade_cut_out`, one site for impostors and cards, so drivers compile the lighting once
// per pipeline (`renderer/lit_size.rs`).
struct CutOut {
    in: VertexOut,
    m: MaterialSample,
}

fn shade_cut_out(c: CutOut, is_front: bool) -> vec4<f32> {
    let in = c.in;
    var m = c.m;
    screen_space_occlusion(&m, in);
    // water-reflection-clip (`renderer/reflection.rs` discards what is under a reflection's plane)
    return shade(in, is_front, m);
}

fn impostor_fragment(vertex: VertexOut, s: ImpostorSample) -> CutOut {
    let a = max(s.color.a, 1e-6);
    let model = instances[vertex.instance].world_from_local;
    var out: CutOut;
    out.in = vertex;
    out.in.world = (model * vec4(s.point / a, 1.0)).xyz;
    var m: MaterialSample;
    m.base_color = vec4(vertex.color.rgb * material.base_color.rgb * (s.color.rgb / a), s.color.a);
    m.emissive = material.emissive.rgb;
    m.metallic = 0.0;
    m.perceptual_roughness = material.perceptual_roughness;
    m.reflectance = material.reflectance;
    m.diffuse_occlusion = 1.0;
    m.translucency = material.translucency;
    if ((material.flags & MATERIAL_NORMAL_MAP) != 0u) {
        let local = s.normal / a;
        m.Nt = select(vec3(0.0, 1.0, 0.0), normalize(local), dot(local, local) > 1e-12);
        // The texel's own normal is the one the crown volume (#342) and the facing work from.
        out.in.normal = normalize(instance_normal_matrix(vertex.instance) * m.Nt);
    }
    if ((material.flags & MATERIAL_METALLIC_ROUGHNESS_TEXTURE) != 0u) {
        let data = s.data / a;
        // Translucency in red (0 on bark), roughness in green.
        m.translucency = vec4(m.translucency.x * data.x, m.translucency.y, m.translucency.z * data.x, m.translucency.w);
        m.perceptual_roughness *= data.y;
    }
    out.m = m;
    return out;
}

// An impostor in the main pass: cut out at the material's cutoff (`coverage` false) or by its
// alpha-to-coverage, to be shaded at its surface point.
fn impostor_cut_out(vertex: VertexOut, coverage: bool) -> CutOut {
    let s = impostor_sample(vertex.instance, vertex.tangent.xyz, vec4(frame.eye.xyz, 1.0), true);
    var f = impostor_fragment(vertex, s);
    if (coverage) {
        f.m.base_color.a = coverage_alpha(f.m.base_color.a, 1.0);
        if (f.m.base_color.a <= 0.0 || faded_out(vertex.instance, vertex.clip.xy)) {
            discard;
        }
    } else {
        if (!impostor_keeps(f.m.base_color.a, vertex.clip.xy) || faded_out(vertex.instance, vertex.clip.xy)) {
            discard;
        }
        f.m.base_color.a = 1.0;
    }
    let in = f.in;
    var m = f.m;
    if (frame.flags.y > 0.5 && frame.flags.z > 0.5) {
        // In the shadow maps the card faces the sun through the sphere's centre, so it would
        // shadow every point behind that plane, as no crown with gaps does: the shadow is looked
        // up no deeper than the plane (other casters still shadow the impostor; the crown's
        // volume, #342, shades its far side).
        let sphere = impostor_sphere(in.instance);
        let L = frame.direction_to_light.xyz;
        let behind = dot(in.world - sphere.xyz, L);
        let at = in.world + L * (max(-behind, 0.0) + 0.02 * sphere.w);
        m.sun_shadow = vec2(sun_shadow(at, in.normal), 1.0);
    }
    return CutOut(in, m);
}

// Opaque and blended materials.
@fragment
fn lit_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    return lit_shaded(parallaxed(vertex), is_front);
}

// Opaque materials with a pixel depth offset (#382; blended ones draw with `lit_fs`).
@fragment
fn lit_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {
    let p = parallax_march(vertex);
    return DepthOffsetOut(lit_shaded(p.surface, is_front), offset_depth(vertex, p.shift));
}

fn lit_shaded(in: VertexOut, is_front: bool) -> vec4<f32> {
    var m = sample_material(in);
    if ((material.flags & MATERIAL_ALPHA_BLEND) == 0u) {
        m.base_color.a = 1.0;
        // Blended surfaces are not in the prepass: what is behind them made the occlusion.
        screen_space_occlusion(&m, in);
    } else {
        // A fading blended instance fades its alpha (#277).
        m.base_color.a *= abs(instance_fade(in.instance));
    }
    // water-reflection-clip (`renderer/reflection.rs` discards what is under a reflection's plane)
    return shade(in, is_front, m);
}

// Alpha-to-coverage materials under MSAA (#276, Bevy `ALPHA_TO_COVERAGE`): the alpha sharpened
// around the cutoff by its screen-space derivative (Golus 2017) sets the fragment's coverage
// (the pipeline's `alpha_to_coverage_enabled`); nothing is discarded. Emissive light is scaled by
// the sharpened alpha, as Bevy's.
@fragment
fn lit_coverage_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let impostor = is_impostor();
    var kept: CutOut;
    if (impostor) {
        kept = impostor_cut_out(vertex, true);
    } else {
        kept = coverage_cut_out(parallaxed(vertex));
    }
    return shade_cut_out(kept, impostor || is_front);
}

@fragment
fn lit_coverage_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {
    let p = parallax_march(vertex);
    return DepthOffsetOut(shade_cut_out(coverage_cut_out(p.surface), is_front), offset_depth(vertex, p.shift));
}

fn coverage_cut_out(in: VertexOut) -> CutOut {
    let fade = card_fade(in.world);
    var m = sample_material(in);
    m.base_color.a = coverage_alpha(m.base_color.a, fade);
    // No coverage writes nothing: skip its shading (Bevy shades it, to the same image).
    if (m.base_color.a <= 0.0 || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
    return CutOut(in, m);
}

// The alpha that sets an alpha-to-coverage fragment's coverage: sharpened around the cutoff by
// its screen-space derivative; an edge-on card covers fewer samples (#299). Called in uniform
// control flow.
fn coverage_alpha(alpha: f32, fade: f32) -> f32 {
    var a = (alpha - material.alpha_cutoff) / max(fwidth(alpha), 0.0001) + 0.5;
    if (has_card_fade()) {
        a = min(a, 1.0) * fade;
    }
    return a;
}

// The edge-on card fade (#299, `material::CardFade`): 1 while the card's face (the triangle's own,
// from screen derivatives: foliage kits bend the authored normals out of the crown) turns to the
// camera by more than `card_fade.x`, 0 below `card_fade.y`. Called in uniform control flow.
fn card_fade(world: vec3<f32>) -> f32 {
    let face = cross(dpdx(world), dpdy(world));
    if (!has_card_fade()) {
        return 1.0;
    }
    let facing = abs(dot(normalize(face), normalize(frame.eye.xyz - world)));
    return smoothstep(material.card_fade.y, material.card_fade.x, facing);
}

// The cut-out of an alpha-masked caster or prepass draw: the material's cutoff, Bevy's 0.05 for
// alpha-to-coverage (`PREMULTIPLIED_ALPHA_CUTOFF`, #276).
fn prepass_alpha_cutoff() -> f32 {
    return select(material.alpha_cutoff, 0.05, (material.flags & MATERIAL_ALPHA_TO_COVERAGE) != 0u);
}

// Alpha-masked materials (Bevy `alpha_discard`).
@fragment
fn lit_masked_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let impostor = is_impostor();
    var kept: CutOut;
    if (impostor) {
        kept = impostor_cut_out(vertex, false);
    } else {
        kept = masked_cut_out(parallaxed(vertex));
    }
    return shade_cut_out(kept, impostor || is_front);
}

// With a pixel depth offset (#382): cut out and shaded at once, writing their depth, in the
// masked depth prepass's shading part, never in its depth part (`Renderer::encode`): the
// shading's `Equal` test would compare two computations of the offset.
@fragment
fn lit_masked_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {
    let p = parallax_march(vertex);
    return DepthOffsetOut(shade_cut_out(masked_cut_out(p.surface), is_front), offset_depth(vertex, p.shift));
}

fn masked_cut_out(in: VertexOut) -> CutOut {
    let fade = card_fade(in.world);
    var m = sample_material(in);
    // An edge-on card erodes (#299).
    if (m.base_color.a * fade < material.alpha_cutoff || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
    m.base_color.a = 1.0;
    return CutOut(in, m);
}

// ---------------------------------------------------------------- masked depth prepass (#327)

// Under MSAA the main pass draws its alpha-masked and alpha-to-coverage draws twice
// (`Renderer::encode`): first into the depth alone, cut out as `lit_masked_fs` and
// `lit_coverage_fs` cut out but from the base colour's alpha alone, then through those shaders
// where the depth kept is theirs (`Equal`, no depth writes). Each visible sample is shaded once,
// whichever cards were drawn first; the second draw still cuts out, so of two coplanar surfaces
// (complementary fades, #277) each keeps its own samples.
@fragment
fn masked_depth_fs(vertex: VertexOut) -> @location(0) vec4<f32> {
    if (is_impostor()) {
        let s = impostor_sample(vertex.instance, vertex.tangent.xyz, vec4(frame.eye.xyz, 1.0), false);
        if (!impostor_keeps(s.color.a, vertex.clip.xy) || faded_out(vertex.instance, vertex.clip.xy)) {
            discard;
        }
        return vec4(0.0);
    }
    let in = parallaxed(vertex);
    let fade = card_fade(in.world);
    if (cutout_alpha(in) * fade < material.alpha_cutoff || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
    return vec4(0.0);
}

// Its coverage from the sharpened alpha (the pipeline's `alpha_to_coverage_enabled`); the colour
// is not written.
@fragment
fn coverage_depth_fs(vertex: VertexOut) -> @location(0) vec4<f32> {
    if (is_impostor()) {
        let s = impostor_sample(vertex.instance, vertex.tangent.xyz, vec4(frame.eye.xyz, 1.0), false);
        let alpha = coverage_alpha(s.color.a, 1.0);
        if (alpha <= 0.0 || faded_out(vertex.instance, vertex.clip.xy)) {
            discard;
        }
        return vec4(0.0, 0.0, 0.0, alpha);
    }
    let in = parallaxed(vertex);
    let fade = card_fade(in.world);
    let alpha = coverage_alpha(cutout_alpha(in), fade);
    if (alpha <= 0.0 || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
    return vec4(0.0, 0.0, 0.0, alpha);
}

// The alpha `sample_material` gives the fragment, the same products in the same order, so that
// the prepass and the shading over it cut out the same samples.
fn cutout_alpha(in: VertexOut) -> f32 {
    // A base colour on TEXCOORD_1 (#337) is read as it is, outside the sampling.
    if (has_sampling()
        && (material.uv_channels & MATERIAL_BASE_COLOR_TEXTURE) == 0u) {
        return (in.color * material.base_color * sampling_maps(in.world, in.normal, in.uv, true).base).a;
    }
    var color = in.color * material.base_color;
    if ((material.flags & MATERIAL_BASE_COLOR_TEXTURE) != 0u) {
        let uv = uv_of(MATERIAL_BASE_COLOR_TEXTURE, in.uv, in.uv1);
        color *= textureSample(base_color_texture, base_color_sampler, uv);
    }
    return color.a;
}

// ---------------------------------------------------------------- ambient occlusion prepass

// Bevy `pbr_prepass` with its normal prepass (#232): the world normal the lit pass shades with,
// encoded to [0, 1] (`Rgb10a2Unorm`), into a single-sampled target with its own depth. Lit
// materials flip it on back faces and apply their normal map like `shade`, but do not
// renormalise an unmapped one; unlit ones write the vertex normal.
fn prepass_normal(in: VertexOut, is_front: bool) -> vec4<f32> {
    if (has_layers() && (material.flags & MATERIAL_UNLIT) == 0u) {
        return vec4(layered_normal(in, is_front) * 0.5 + vec3(0.5), 1.0);
    }
    if (has_sampling() && (material.flags & MATERIAL_UNLIT) == 0u) {
        return vec4(sampled_normal(in, is_front) * 0.5 + vec3(0.5), 1.0);
    }
    var Nt = vec3(0.0);
    if ((material.flags & MATERIAL_NORMAL_MAP) != 0u) {
        let uv = uv_of(MATERIAL_NORMAL_MAP, in.uv, in.uv1);
        Nt = textureSample(normal_map_texture, normal_map_sampler, uv).rgb * 2.0 - 1.0;
    }
    if ((material.flags & MATERIAL_UNLIT) != 0u) {
        return vec4(in.normal * 0.5 + vec3(0.5), 1.0);
    }
    let has_tangents = instances[in.instance].flags.x != 0u;
    let facing = facing_normal(in, is_front, !has_tangents && (material.flags & MATERIAL_NORMAL_MAP) == 0u);
    let world_normal = facing.normal;
    var normal = world_normal;
    if ((material.flags & MATERIAL_OBJECT_NORMAL_MAP) != 0u) {
        normal = object_space_normal(in, facing, Nt);
    } else if (has_tangents && (material.flags & MATERIAL_NORMAL_MAP) != 0u) {
        let T = in.tangent.xyz;
        let B = in.tangent.w * cross(world_normal, T);
        if (facing.flip_tangent_space) {
            Nt = -Nt;
        }
        normal = normalize(Nt.x * T + Nt.y * B + Nt.z * world_normal);
    }
    if (has_foliage_volume()) {
        // As `shade` leans it under a crown's volume (#342).
        normal = foliage_volume_normal(in, crown_point(in, normalize(world_normal)), normalize(normal), world_normal);
    }
    return vec4(normal * 0.5 + vec3(0.5), 1.0);
}

// A sampled material's shading normal (#263), as `shade` computes it.
fn sampled_normal(in: VertexOut, is_front: bool) -> vec3<f32> {
    let m = sample_material_sampled(in);
    let has_tangents = instances[in.instance].flags.x != 0u;
    let normal_map = (material.flags & MATERIAL_NORMAL_MAP) != 0u;
    let world_normal_map = world_mapped_normal(m);
    let facing = facing_normal(in, is_front, (!has_tangents && !normal_map) || world_normal_map);
    let world_normal = facing.normal;
    var N = world_normal;
    if (world_normal_map && normal_map) {
        N = normalize(m.Nw + m.Nt.z * world_normal);
    } else if (normal_map && (material.flags & MATERIAL_OBJECT_NORMAL_MAP) != 0u) {
        N = object_space_normal(in, facing, m.Nt);
    } else if (has_tangents && normal_map) {
        let T = in.tangent.xyz;
        let B = in.tangent.w * cross(world_normal, T);
        var Nt = m.Nt;
        if (facing.flip_tangent_space) {
            Nt = -Nt;
        }
        N = normalize(Nt.x * T + Nt.y * B + Nt.z * world_normal);
    }
    if (has_foliage_volume()) {
        // As `shade` leans it under a crown's volume (#342).
        N = foliage_volume_normal(in, crown_point(in, normalize(world_normal)), normalize(N), world_normal);
    }
    return N;
}

@fragment
fn prepass_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let in = parallaxed(vertex);
    return prepass_normal(in, is_front);
}

// Alpha-masked materials cut out like the main pass (vertex colour × material × texture).
@fragment
fn prepass_masked_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    if (is_impostor()) {
        let f = impostor_fragment(vertex, impostor_sample(vertex.instance, vertex.tangent.xyz, vec4(frame.eye.xyz, 1.0), true));
        if (f.m.base_color.a < prepass_alpha_cutoff() || faded_out(vertex.instance, vertex.clip.xy)) {
            discard;
        }
        var N = normalize(f.in.normal);
        if (has_foliage_volume()) {
            // As `shade` leans it under a crown's volume (#342).
            N = foliage_volume_normal(f.in, crown_point(f.in, N), N, N);
        }
        return vec4(N * 0.5 + vec3(0.5), 1.0);
    }
    return prepass_masked(parallaxed(vertex), is_front);
}

// With a pixel depth offset (#382): the main pass's depth.
@fragment
fn prepass_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {
    let p = parallax_march(vertex);
    return DepthOffsetOut(prepass_normal(p.surface, is_front), offset_depth(vertex, p.shift));
}

@fragment
fn prepass_masked_depth_offset_fs(vertex: VertexOut, @builtin(front_facing) is_front: bool) -> DepthOffsetOut {
    let p = parallax_march(vertex);
    return DepthOffsetOut(prepass_masked(p.surface, is_front), offset_depth(vertex, p.shift));
}

fn prepass_masked(in: VertexOut, is_front: bool) -> vec4<f32> {
    let fade = card_fade(in.world);
    let uv = uv_of(MATERIAL_BASE_COLOR_TEXTURE, in.uv, in.uv1);
    let alpha = in.color.a * coverage_base_color(uv, in.world, in.normal).a * fade;
    let normal = prepass_normal(in, is_front);
    if (alpha < prepass_alpha_cutoff() || faded_out(in.instance, in.clip.xy)) {
        discard;
    }
    return normal;
}

// A double-sided material's back-face normal mode (#278, `material::BackFaceNormals`), bits 14
// and 15 of the flags: 0 flips (Bevy), keep, mirror.
const MATERIAL_BACK_FACE_SHIFT: u32 = 14u;
const BACK_FACE_KEEP: u32 = 1u;
const BACK_FACE_MIRROR: u32 = 2u;

// The vertex normal a fragment shades around and whether a normal map's tangent-space normal
// flips. `flip_vertex`: where Bevy flips the vertex normal itself (no tangents and no normal map,
// or a world-mapped material); elsewhere the flipped normal map turns it.
struct FacingNormal {
    normal: vec3<f32>,
    flip_tangent_space: bool,
}

fn facing_normal(in: VertexOut, is_front: bool, flip_vertex: bool) -> FacingNormal {
    var out = FacingNormal(in.normal, false);
    if ((material.flags & MATERIAL_DOUBLE_SIDED) == 0u) {
        return out;
    }
    let mode = (material.flags >> MATERIAL_BACK_FACE_SHIFT) & 3u;
    if (mode == BACK_FACE_MIRROR) {
        // Through the face's plane, its geometric normal from the position's screen derivatives
        // (taken before the facing selects, in uniform control flow).
        let face = cross(dpdx(in.world), dpdy(in.world));
        let length2 = dot(face, face);
        if (!is_front && length2 > 0.0) {
            out.normal = in.normal - (2.0 * dot(in.normal, face) / length2) * face;
        }
        return out;
    }
    if (is_front || mode == BACK_FACE_KEEP) {
        return out;
    }
    if (flip_vertex) {
        out.normal = -in.normal;
    }
    out.flip_tangent_space = true;
    return out;
}

// An object-space normal map's normal (#329) in the world: the map's local normal through the
// instance's normal matrix (inverse transpose, so non-uniform scales and mirrors stay right). A
// flipped back face turns it, as it turns a tangent-space map; a mirrored one (#278) mirrors it
// through the plane the vertex normal was mirrored through, recovered from the two normals.
fn object_space_normal(in: VertexOut, facing: FacingNormal, Nt: vec3<f32>) -> vec3<f32> {
    var N = normalize(instance_normal_matrix(in.instance) * Nt);
    if (facing.flip_tangent_space) {
        return -N;
    }
    let d = in.normal - facing.normal;
    if (dot(d, d) > 1e-8) {
        let f = normalize(d);
        N = N - 2.0 * dot(N, f) * f;
    }
    return N;
}

// Bevy `pbr_fragment` + `apply_pbr_lighting` + `main_pass_post_lighting_processing`. Front faces
// come from the pipeline, which winds mirrored instances clockwise (Bevy's
// `winding_corrected_front_facing`).
fn shade(in: VertexOut, is_front: bool, m: MaterialSample) -> vec4<f32> {
    let has_tangents = instances[in.instance].flags.x != 0u;
    let object_mapped = (material.flags & MATERIAL_OBJECT_NORMAL_MAP) != 0u;
    let normal_mapped = has_tangents && !object_mapped
        && (material.flags & MATERIAL_NORMAL_MAP) != 0u;

    // Bevy `prepare_world_normal`: back faces of double-sided materials flip the normal, unless
    // the mesh has tangents or the material a normal map (then the normal map flips it); a
    // world-mapped one (#263) flips it as well and keeps its tangential part. Kept or mirrored
    // back faces (#278) in `facing_normal`.
    let unmapped = !has_tangents && (material.flags & MATERIAL_NORMAL_MAP) == 0u;
    let facing = facing_normal(in, is_front, unmapped || world_mapped_normal(m));
    let world_normal = facing.normal;

    var color: vec4<f32>;
    if ((material.flags & MATERIAL_UNLIT) != 0u) {
        color = m.base_color;
    } else {
        var N = normalize(world_normal);
        if (world_mapped_normal(m) && ((material.flags & MATERIAL_NORMAL_MAP) != 0u || has_layers())) {
            // A world-mapped normal map (#263) or a layered surface's layers (#393).
            N = normalize(m.Nw + m.Nt.z * world_normal);
        } else if (object_mapped) {
            N = object_space_normal(in, facing, m.Nt);
        } else if (normal_mapped) {
            // Bevy `calculate_tbn_mikktspace` + `apply_normal_mapping`: no renormalisation or
            // Gram-Schmidt before the map is applied.
            let T = in.tangent.xyz;
            let B = in.tangent.w * cross(world_normal, T);
            var Nt = m.Nt;
            if (facing.flip_tangent_space) {
                Nt = -Nt;
            }
            N = normalize(Nt.x * T + Nt.y * B + Nt.z * world_normal);
        }
        var shaded = m;
        // The crown's volume (#342): its normal under the map's detail, and its light.
        if (has_foliage_volume()) {
            N = foliage_volume(in, &shaded, N, world_normal);
        }
        // Detail normals, moss and wetness (#314).
        if ((material.flags & MATERIAL_SURFACE_DETAIL) != 0u) {
            N = surface_detail(in, &shaded, N, world_normal, facing.flip_tangent_space);
        }
        if ((material.flags & MATERIAL_SPECULAR_AA) != 0u) {
            shaded.perceptual_roughness = specular_anti_aliasing_roughness(m.perceptual_roughness, N);
        }
        if ((material.flags & (MATERIAL_MICRO_SHADOWING | MATERIAL_BAKED_SPECULAR_OCCLUSION)) != 0u) {
            baked_occlusion(&shaded);
        }
        // Emissive light is scaled by alpha and exposed like the rest (Bevy, `emissive.a` = 1).
        let emissive = m.emissive * m.base_color.a * mix(1.0, frame.flags.x, material.emissive.a);
        color = vec4(lit_radiance(in, world_normal, N, shaded) + emissive, m.base_color.a);
    }
    // One fog for both ways through the air, so drivers compile it once (`renderer/lit_size.rs`).
    var fog_distance = length(in.world - frame.eye.xyz);
    if (frame.water_min.w > 0.5) {
        let seen = water_volume_shade(in, color);
        color = seen.color;
        fog_distance = max(fog_distance - seen.water_distance, 0.0);
    }
    if (fog_on()) {
        return vec4(apply_fog_over(color.rgb, in.world, fog_distance), color.a);
    }
    return color;
}

// ---------------------------------------------------------------- water volume (#230)

// The water volume's view of a lit fragment: a blended one in or behind the water is attenuated
// by the water along its view ray and loses the Fresnel reflection where the ray crosses the
// surface (the underwater part did the same to the opaque scene behind it); opaque ones seen
// from inside the water are left to the underwater part. Fog covers only the ray's way through
// air, so nothing is fogged twice.
fn water_volume_shade(in: VertexOut, color_in: vec4<f32>) -> WaterVolumeShade {
    var out = WaterVolumeShade(color_in, 0.0);
    let origin = water_view_origin(in.world);
    let sight = water_sight(
        origin, in.world, frame.water_min.xyz, frame.water_max.xyz, frame.water_absorption.xyz);
    if (LIT_BLENDED && (material.flags & MATERIAL_ALPHA_BLEND) != 0u) {
        if (sight.length > 0.0) {
            let at = water_scatter_point(origin, in.world, sight);
            out.color = vec4(
                color_in.rgb * sight.transmittance
                    + water_inscattering(at) * (1.0 - sight.transmittance),
                color_in.a,
            );
        }
        out.color.a *= sight.crossing;
        out.water_distance = sight.length;
    } else if (water_box_contains(origin, frame.water_min.xyz, frame.water_max.xyz)) {
        out.water_distance = sight.length;
    }
    return out;
}

struct WaterVolumeShade {
    color: vec4<f32>,
    // The view ray's way through water (m), which the fog leaves out.
    water_distance: f32,
}

// Where the view ray towards `world` starts (`water_ray_origin`).
fn water_view_origin(world: vec3<f32>) -> vec3<f32> {
    return water_ray_origin(world, frame.eye.xyz, frame.camera_forward.xyz, frame.water_max.w);
}

// Where along a view ray's way through the water its in-scattered light is taken: halfway
// through, at most one mean absorption length in.
fn water_scatter_point(origin: vec3<f32>, end: vec3<f32>, sight: WaterSight) -> vec3<f32> {
    let a = frame.water_absorption.xyz;
    let reach = min(sight.length, 3.0 / max(a.x + a.y + a.z, 1e-3));
    return origin + normalize(end - origin) * (sight.enter + 0.5 * reach);
}

// The exposed radiance deep water tends to at `at` (the water material's scattering term from
// inside): the volume's scattering albedo lit as a diffuse surface facing up by the sun (its
// shadow at `at` and its light refracted into the water and absorbed on the way down), the moon
// and the environment's irradiance from above and the ambient light (absorbed over the depth).
// Local lights do not light the water body. Cheap enough to evaluate per MSAA sample: one
// shadow tap, one environment sample.
fn water_inscattering(at: vec3<f32>) -> vec3<f32> {
    let a = frame.water_absorption.xyz;
    let depth = max(frame.water_max.y - at.y, 0.0);
    let up = vec3(0.0, 1.0, 0.0);
    var s: Surface;
    s.P = at;
    s.N = up;
    s.V = up;
    s.R = up;
    s.NdotV = 1.0;
    s.roughness = 1.0;
    s.diffuse_color = frame.water_scattering.xyz;
    s.F0 = vec3(0.0);
    s.f_ab = F_AB(1.0, 1.0);
    var direct = vec3(0.0);
    let has_moon = frame.moon_direction_to_light.w > 0.5;
    if (frame.flags.z > 0.5) {
        var shadow = 1.0;
        if (frame.flags.y > 0.5) {
            shadow = water_sun_shadow(at);
        }
        if (cloud_shadows_on()) {
            shadow *= cloud_shadow(at);
        }
        direct += directional_light(
            frame.direction_to_light.xyz, frame.sun_color.rgb, frame.disks.x, s)
            * shadow * water_light_down(frame.direction_to_light.xyz, a, depth);
    }
    if (has_moon) {
        direct += directional_light(
            frame.moon_direction_to_light.xyz, frame.moon_color.rgb, frame.disks.y, s)
            * water_light_down(frame.moon_direction_to_light.xyz, a, depth);
    }
    var irradiance = frame.ambient_color.rgb;
    var placed = vec4(0.0);
    if (irradiance_volumes_on()) {
        placed = irradiance_volume_light(at, up);
        irradiance += placed.rgb;
    }
    if (frame.environment.z > 0.5) {
        // Cube maps are left-handed (`environment_map_light`); straight up is unchanged.
        irradiance += textureSampleLevel(
            diffuse_environment_map, environment_map_sampler, up, 0.0).rgb
            * (frame.environment.x * (1.0 - placed.a));
    }
    let indirect = s.diffuse_color * irradiance;
    return frame.flags.x * (direct + indirect * exp(-a * depth));
}

// The sun's shadow at a point in the water body: the nearest cascade that holds it, one
// hardware-filtered tap (the in-scattered light is soft; no cascade blend).
fn water_sun_shadow(at: vec3<f32>) -> f32 {
    let depth = -(frame.view_from_world * vec4(at, 1.0)).z;
    let count = u32(frame.shadow.w);
    for (var i = 0u; i < count; i++) {
        if (depth < frame.cascade_params[i].x) {
            let clip = frame.cascade_clip_from_world[i]
                * vec4(at + frame.shadow.x * frame.direction_to_light.xyz, 1.0);
            let ndc = clip.xyz / clip.w;
            if (clip.w <= 0.0 || any(ndc.xy < vec2(-1.0)) || ndc.z < 0.0 || any(ndc > vec3(1.0))) {
                return 1.0;
            }
            return sample_hardware(ndc.xy * vec2(0.5, -0.5) + vec2(0.5), ndc.z, i);
        }
    }
    return 1.0;
}

// The share of a directional light towards `L` that crosses the surface and reaches `depth`
// metres down, refracted.
fn water_light_down(L: vec3<f32>, a: vec3<f32>, depth: f32) -> vec3<f32> {
    if (L.y <= 0.0) {
        return vec3(0.0);
    }
    let cos_water = sqrt(1.0 - (1.0 - L.y * L.y) / (WATER_VOLUME_IOR * WATER_VOLUME_IOR));
    return (1.0 - water_surface_fresnel(L.y, false)) * exp(-a * depth / cos_water);
}

// Exposed radiance of a lit fragment with shading normal `N`, without its emissive light; shadows
// are looked up with the interpolated vertex normal, as in Bevy. Reads no material or instance
// binding, so lit particles (`particles_shaded.wgsl`) shade with it too.
fn lit_radiance(in: VertexOut, world_normal: vec3<f32>, N: vec3<f32>, m: MaterialSample) -> vec3<f32> {
    let base = m.base_color.rgb;
    let metallic = m.metallic;
    let perceptual_roughness = m.perceptual_roughness;
    let reflectance = m.reflectance;
    let roughness = perceptual_roughness_to_roughness(perceptual_roughness);

    let V = normalize(frame.eye.xyz - in.world);
    let NdotV = max(dot(N, V), 0.0001);
    // In a crown's volume (#342, `foliage_volume`).
    let volume = m.volume.w > 0.5;

    // Bevy `calculate_diffuse_color`: diffuse transmission (#274) takes its share of the diffuse.
    let diffuse_transmission = select(0.0, m.translucency.x, LIT_FOLIAGE);
    let diffuse_color = base * (1.0 - metallic) * (1.0 - diffuse_transmission);
    let f0_dielectric = vec3(0.16 * reflectance * reflectance);
    let F0 = mix(f0_dielectric, base, metallic);
    let f_ab = F_AB(perceptual_roughness, NdotV);

    // Bevy's order: point lights, spot lights, then the sun.
    var direct = vec3(0.0);
    var surface: Surface;
    surface.P = in.world;
    surface.N = N;
    surface.V = V;
    surface.R = reflect(-V, N);
    surface.NdotV = NdotV;
    surface.roughness = roughness;
    surface.diffuse_color = diffuse_color;
    surface.F0 = F0;
    surface.f_ab = f_ab;
    surface.micro_aperture = m.micro_aperture;
    // Bevy's diffuse transmission (#274): a second Lambertian lobe facing away, `thickness`
    // behind the surface, lit by every light (shadowed from there, Bevy's
    // `TransmittedShadowReceiver`), the ambient and the environment light.
    var transmission: Transmission;
    transmission.enabled = diffuse_transmission > 0.0;
    var transmitted = vec3(0.0);
    if (transmission.enabled) {
        transmission.P = in.world - world_normal * m.translucency.y;
        transmission.surface.P = transmission.P;
        transmission.surface.N = -N;
        transmission.surface.V = -V;
        transmission.surface.R = vec3(0.0);
        transmission.surface.NdotV = 1.0;
        transmission.surface.roughness = 1.0;
        transmission.surface.diffuse_color = base * (1.0 - metallic) * diffuse_transmission;
        transmission.surface.F0 = vec3(0.0);
        transmission.surface.f_ab = vec2(0.1);
    }
    // local-light-loop-begin (`LightAssignment::Clustered` swaps this block, `renderer/clustered.rs`)
    let point_count = frame.light_counts.x;
    for (var i = 0u; i < point_count; i++) {
        let light = lights[i];
        var shadow = 1.0;
        if ((light.flags & LIGHT_SHADOWS) != 0u) {
            shadow = fetch_point_shadow(light, in.world, world_normal, in.clip.xy);
        }
        direct += point_light(light, surface) * (shadow * local_micro_shadowing(light, surface));
        if (transmission.enabled) {
            var transmitted_shadow = 1.0;
            if ((light.flags & LIGHT_SHADOWS) != 0u) {
                transmitted_shadow = fetch_point_shadow(light, transmission.P, -world_normal, in.clip.xy);
            }
            transmitted += point_light(light, transmission.surface) * transmitted_shadow;
        }
    }
    for (var i = point_count; i < point_count + frame.light_counts.y; i++) {
        let light = lights[i];
        var shadow = 1.0;
        if ((light.flags & LIGHT_SHADOWS) != 0u) {
            shadow = fetch_spot_shadow(light, in.world, world_normal, in.clip.xy);
        }
        direct += spot_light(light, surface) * (shadow * local_micro_shadowing(light, surface));
        if (transmission.enabled) {
            var transmitted_shadow = 1.0;
            if ((light.flags & LIGHT_SHADOWS) != 0u) {
                transmitted_shadow = fetch_spot_shadow(light, transmission.P, -world_normal, in.clip.xy);
            }
            transmitted += spot_light(light, transmission.surface) * transmitted_shadow;
        }
    }
    // local-light-loop-end
    // Directional lights in Bevy's order: unshadowed first, then by spawn order (sun, moon).
    // Both lights and both lobes take one call of each term, so drivers compile the light and the
    // cascades' filter once per pipeline (`renderer/lit_size.rs`).
    let has_moon = frame.moon_direction_to_light.w > 0.5;
    let moon_first = frame.atmosphere.w > 0.5;
    if (has_moon && moon_first) {
        direct += directional_light(
            frame.moon_direction_to_light.xyz, frame.moon_color.rgb, frame.disks.y, surface);
        if (transmission.enabled) {
            transmitted += directional_light(frame.moon_direction_to_light.xyz,
                frame.moon_color.rgb, frame.disks.y, transmission.surface);
        }
    }
    if (frame.flags.z > 0.5) {
        let given = m.sun_shadow.y > 0.5;
        var shadow = 1.0;
        if (frame.flags.y > 0.5) {
            if (given) {
                shadow = m.sun_shadow.x;
            } else {
                shadow = sun_shadow(in.world, world_normal);
            }
        }
        // Cloud shadows (#374): once, on the direct sun and its transmitted lobe alike.
        var clouds = 1.0;
        if (cloud_shadows_on()) {
            if (m.clouds.y > 0.5) {
                clouds = m.clouds.x;
            } else {
                clouds = cloud_shadow(in.world);
            }
            shadow *= clouds;
        }
        var sun = directional_light(
            frame.direction_to_light.xyz, frame.sun_color.rgb, frame.disks.x, surface);
        if (volume) {
            // In a crown (#342): the sun softened by its way through the crown, and the leaves'
            // sheen on the crown's normal.
            sun = (sun + leaf_sheen(frame.direction_to_light.xyz, frame.sun_color.rgb,
                frame.disks.x, m, in.world, V)) * exp(-m.volume.y);
        }
        direct += sun * shadow;
        if (transmission.enabled) {
            var transmitted_shadow = 1.0;
            if (frame.flags.y > 0.5) {
                if (given) {
                    transmitted_shadow = m.sun_shadow.x;
                } else {
                    transmitted_shadow = sun_shadow(transmission.P, -world_normal);
                }
            }
            if (cloud_shadows_on()) {
                transmitted_shadow *= clouds;
            }
            // The forward scatter (not Bevy's; 0 keeps its lobe): leaves glow towards a sun
            // behind them, `1 + scatter · max(−V·L, 0)^exponent` on the transmitted light.
            let L = frame.direction_to_light.xyz;
            var scatter = 1.0;
            if (m.translucency.z > 0.0) {
                scatter += m.translucency.z * pow(saturate(dot(-V, L)), max(m.translucency.w, 1.0));
            }
            if (volume) {
                // Through the crown (#342): the rim seen against the sun glows, the core does not.
                scatter *= exp(-m.volume.z);
            }
            transmitted += directional_light(L, frame.sun_color.rgb, frame.disks.x,
                transmission.surface) * (transmitted_shadow * scatter);
        }
    }
    if (has_moon && !moon_first) {
        direct += directional_light(
            frame.moon_direction_to_light.xyz, frame.moon_color.rgb, frame.disks.y, surface);
        if (transmission.enabled) {
            transmitted += directional_light(frame.moon_direction_to_light.xyz,
                frame.moon_color.rgb, frame.disks.y, transmission.surface);
        }
    }
    // A crown's interior (#342) takes a share of the indirect light, through the leaves too.
    let interior = 1.0 - m.volume.x;
    if (transmission.enabled) {
        // Bevy `ambient_light` with the lobe's colour, no specular and no occlusion, then the
        // environment's diffuse light through the back (F0 1, `F_ab` 0.1).
        if (volume) {
            transmitted += env_brdf_approx(transmission.surface.diffuse_color, F_AB(1.0, 1.0))
                * frame.ambient_color.rgb * interior;
        } else {
            transmitted += env_brdf_approx(transmission.surface.diffuse_color, F_AB(1.0, 1.0))
                * frame.ambient_color.rgb;
        }
        if (frame.environment.z > 0.5 || irradiance_volumes_on()) {
            // `environment_map_light`'s diffuse term for F0 1 and `F_ab` 0.1, without its
            // specular lookup. An irradiance volume (#669) replaces the environment here too;
            // Bevy lights a leaf's back with the sky even inside one.
            let back = compute_multiscatter(vec3(1.0), vec2(0.1), 1.0 - (0.1 + 0.1), 1.0);
            var behind = vec4(0.0);
            if (irradiance_volumes_on()) {
                behind = irradiance_volume_light(in.world, -N);
            }
            if (frame.environment.z > 0.5) {
                behind += vec4(environment_irradiance(-N) * (1.0 - behind.a), 0.0);
            }
            let env_diffuse = back.FmsEms * behind.rgb;
            if (volume) {
                transmitted += env_diffuse * transmission.surface.diffuse_color * interior;
            } else {
                transmitted += env_diffuse * transmission.surface.diffuse_color;
            }
        }
    }

    let diffuse_ambient = env_brdf_approx(diffuse_color, F_AB(1.0, NdotV));
    let specular_ambient = env_brdf_approx(F0, f_ab);
    let specular_occlusion = saturate(dot(F0, vec3(50.0 * 0.33)));
    // Bevy `pbr_fragment`: screen-space ambient occlusion (#232) as multi-bounce occlusion, the
    // darker of it and the occlusion texture, and specular occlusion from it (Lagarde and
    // Rousiers 2014) against the unmapped normal.
    var diffuse_occlusion = vec3(m.diffuse_occlusion);
    var environment_specular_occlusion = 1.0;
    if (m.ssao_applies && !m.baked_specular_occlusion) {
        diffuse_occlusion = min(diffuse_occlusion, ssao_multibounce(m.ssao, base));
        let geometric_NdotV = max(dot(normalize(world_normal), V), 0.0001);
        environment_specular_occlusion = saturate(
            pow(geometric_NdotV + m.ssao, exp2(-16.0 * roughness - 1.0)) - 1.0 + m.ssao);
    } else if (m.baked_specular_occlusion) {
        // Baked occlusion (#373): the occlusion map occludes the specular environment light too,
        // by the same term; with the screen-space occlusion, the darker of the two, never both.
        var visibility = m.diffuse_occlusion;
        if (m.ssao_applies) {
            diffuse_occlusion = min(diffuse_occlusion, ssao_multibounce(m.ssao, base));
            visibility = min(visibility, m.ssao);
        }
        let geometric_NdotV = max(dot(normalize(world_normal), V), 0.0001);
        environment_specular_occlusion = saturate(
            pow(geometric_NdotV + visibility, exp2(-16.0 * roughness - 1.0)) - 1.0 + visibility);
    }
    // Bevy's order: irradiance volumes, environment diffuse, environment specular, then the uniform
    // ambient light. The occlusion darkens the volumes', the diffuse environment and all of the
    // ambient light, and the screen-space one the specular environment light too.
    var indirect = vec3(0.0);
    // The volumes (#669) take the diffuse environment light's place, by their weight.
    var placed = 0.0;
    if (irradiance_volumes_on()) {
        let volumes = irradiance_volume_light(in.world, N);
        indirect += volumes.rgb * diffuse_color * diffuse_occlusion;
        placed = volumes.a;
    }
    if (frame.environment.z > 0.5) {
        let env = environment_map_light(
            N, V, perceptual_roughness, roughness, diffuse_color, metallic, f0_dielectric, base, f_ab);
        indirect += env.diffuse * (1.0 - placed) * diffuse_occlusion;
        indirect += env.specular * environment_specular_occlusion;
    }
    indirect += (diffuse_ambient + specular_ambient * specular_occlusion) * frame.ambient_color.rgb
        * diffuse_occlusion;
    if (volume) {
        indirect *= interior;
    }

    // Bevy: exposure × (transmitted + direct + indirect).
    return frame.flags.x * (transmitted + direct + indirect);
}

// The diffuse transmission lobe of a translucent material (#274): where it lies and how it shades.
struct Transmission {
    enabled: bool,
    P: vec3<f32>,
    surface: Surface,
}

// ---------------------------------------------------------------- directional lights

// Bevy `directional_light` (without the shadow): Burley diffuse and GGX specular with the
// multiscatter compensation, filtered by the sky's transmittance and the share of the disc
// above the horizon when there is a sky.
fn directional_light(L: vec3<f32>, light_color: vec3<f32>, disk_size: f32, s: Surface) -> vec3<f32> {
    let H = normalize(L + s.V);
    let NdotL = saturate(dot(s.N, L));
    let NdotH = saturate(dot(s.N, H));
    let LdotH = saturate(dot(L, H));

    let f90 = 0.5 + 2.0 * s.roughness * LdotH * LdotH;
    let fd = F_Schlick(1.0, f90, NdotL) * F_Schlick(1.0, f90, s.NdotV) * (1.0 / PI);
    let diffuse = s.diffuse_color * fd;

    let D = D_GGX(s.roughness, NdotH);
    let Vis = V_SmithGGXCorrelated(s.roughness, s.NdotV, NdotL);
    let F = fresnel(s.F0, LdotH);
    var specular = (D * Vis) * F;
    specular *= 1.0 + s.F0 * (1.0 / (s.f_ab.x + s.f_ab.y) - 1.0);

    var color = (diffuse + specular) * NdotL;
    color *= light_color;
    if (frame.atmosphere.z > 0.5) {
        let P_as = (frame.world_to_atmosphere * vec4(s.P, 1.0)).xyz;
        let P_clamped = atmosphere_clamp_to_surface(P_as);
        let r = length(P_clamped);
        let local_up = normalize(P_clamped);
        let mu_light = dot(L, local_up);
        let transmittance = sample_atmosphere_transmittance(r, mu_light);
        let sun_visibility = calculate_visible_sun_ratio(r, mu_light, disk_size);
        color *= transmittance * sun_visibility;
    }
    if (s.micro_aperture > 0.0) {
        color *= micro_shadowing(NdotL, s.micro_aperture);
    }
    return color;
}

// Bevy atmosphere `clamp_to_surface`: at least 1 m above the planet.
fn atmosphere_clamp_to_surface(position: vec3<f32>) -> vec3<f32> {
    let min_radius = frame.atmosphere.x + 1.0;
    let r = length(position);
    if r < min_radius {
        let up = normalize(position);
        return up * min_radius;
    }
    return position;
}

// Bevy `fast_acos_4`.
fn fast_acos_4(x: f32) -> f32 {
    let x1 = abs(x);
    let x2 = x1 * x1;
    let x3 = x2 * x1;
    var s: f32;
    s = -0.2121144 * x1 + 1.5707288;
    s = 0.0742610 * x2 + s;
    s = -0.0187293 * x3 + s;
    s = sqrt(1.0 - x1) * s;
    return select(PI - s, s, x >= 0.0);
}

// Bevy `calculate_visible_sun_ratio`: the share of the light's disc above the horizon.
fn calculate_visible_sun_ratio(r: f32, mu: f32, sun_angular_size: f32) -> f32 {
    let inner_radius = frame.atmosphere.x;
    let horizon_cos = -sqrt(1.0 - (inner_radius * inner_radius) / (r * r));
    let horizon_angle = fast_acos_4(horizon_cos);
    let sun_zenith_angle = fast_acos_4(mu);
    if sun_zenith_angle + sun_angular_size * 0.5 <= horizon_angle {
        return 1.0;
    }
    if sun_zenith_angle - sun_angular_size * 0.5 >= horizon_angle {
        return 0.0;
    }
    let d = (horizon_angle - sun_zenith_angle) / (sun_angular_size * 0.5);
    let visible_ratio = 0.5 + d * 0.5;
    return clamp(visible_ratio, 0.0, 1.0);
}

// Bevy `sample_transmittance_lut` with `transmittance_lut_r_mu_to_uv` (Bruneton).
fn sample_atmosphere_transmittance(r: f32, mu: f32) -> vec3<f32> {
    let inner = frame.atmosphere.x;
    let outer = frame.atmosphere.y;
    let H = sqrt(outer * outer - inner * inner);
    let rho = sqrt(max(r * r - inner * inner, 0.0));
    let positive_discriminant = max(r * r * (mu * mu - 1.0) + outer * outer, 0.0);
    let d = max(-r * mu + sqrt(positive_discriminant), 0.0);
    let d_min = outer - r;
    let d_max = rho + H;
    let uv = vec2((d - d_min) / (d_max - d_min), rho / H);
    return textureSampleLevel(
        atmosphere_transmittance_texture, atmosphere_transmittance_sampler, uv, 0.0).rgb;
}

// ---------------------------------------------------------------- cloud shadows (#374)

// A cloud layer the scene does not draw dims the sun's direct light (`cloud_shadows.rs`, its
// reference `cloud_shadows::visibility`; three-lighting's `cloudShadowVisibility`): three octaves
// of value noise over lattices repeating every `CLOUD_PERIOD` cells, drifting on the frame's
// clock (the drift wrapped into the period on the CPU), looked up where the line towards the sun
// crosses the layer. About 150 ALU per lookup, no texture.
const CLOUD_PERIOD: u32 = 32u;
const CLOUD_MIN_SUN_HEIGHT: f32 = 0.2;
const CLOUD_FADE_BELOW: f32 = 100.0;
const CLOUD_CONTRAST: f32 = 1.8;

fn cloud_shadows_on() -> bool {
    return frame.clouds.w > 0.5;
}

// A lattice cell's number in [0, 1), the lattice repeating every `mask + 1` cells.
fn cloud_hash(c: vec2<i32>, mask: u32, salt: u32) -> f32 {
    let id = (bitcast<u32>(c.y) & mask) * (mask + 1u) + (bitcast<u32>(c.x) & mask);
    return f32(lowbias32(id ^ salt) >> 8u) * (1.0 / 16777216.0);
}

fn cloud_noise(q: vec2<f32>, mask: u32, salt: u32) -> f32 {
    let i = floor(q);
    let c = vec2<i32>(i);
    let f = q - i;
    let w = f * f * (vec2(3.0) - 2.0 * f);
    let a = cloud_hash(c, mask, salt);
    let b = cloud_hash(c + vec2<i32>(1, 0), mask, salt);
    let d0 = cloud_hash(c + vec2<i32>(0, 1), mask, salt);
    let d1 = cloud_hash(c + vec2<i32>(1, 1), mask, salt);
    let bottom = a + (b - a) * w.x;
    let top = d0 + (d1 - d0) * w.x;
    return bottom + (top - bottom) * w.y;
}

// How thick the cloud is over the layer point `q` (coarsest-octave cells), 0 to 1.
fn cloud_cover_at(q: vec2<f32>) -> f32 {
    if frame.cloud_cover.z == 1.0 { return 1.0; }
    var n = 0.55 * cloud_noise(q + frame.cloud_drift[0].xy, CLOUD_PERIOD - 1u, 0x2c1b3c6du);
    n += 0.3 * cloud_noise((q + frame.cloud_drift[0].zw) * 2.0, 2u * CLOUD_PERIOD - 1u, 0x297a2d39u);
    n += 0.15 * cloud_noise((q + frame.cloud_drift[1].xy) * 4.0, 4u * CLOUD_PERIOD - 1u, 0x632be5abu);
    n = saturate(0.5 + CLOUD_CONTRAST * (n - 0.5));
    return smoothstep(0.0, 1.0, (n + frame.cloud_cover.x) * frame.cloud_cover.y);
}

// The share of the sun's direct light reaching `p` through the clouds (while `cloud_shadows_on`):
// the layer point on the line towards the sun, taken no lower than `CLOUD_MIN_SUN_HEIGHT`, and
// none in the last `CLOUD_FADE_BELOW` metres below the layer and above it.
fn cloud_shadow(p: vec3<f32>) -> f32 {
    let L = frame.direction_to_light.xyz;
    let rise = frame.clouds.x - p.y;
    if rise <= 0.0 { return 1.0; }
    let q = (p.xz + L.xz * (rise / max(L.y, CLOUD_MIN_SUN_HEIGHT))) * frame.clouds.y;
    return 1.0 - frame.clouds.z * cloud_cover_at(q) * saturate(rise / CLOUD_FADE_BELOW);
}

// ---------------------------------------------------------------- distance fog

// Whether a fragment takes fog: the distance fog, the height fog (#279) or both.
fn fog_on() -> bool {
    return frame.fog_bi.w > 0.5 || frame.height_fog.w > 0.5;
}

// ---------------------------------------------------------------- height fog (#279)

// `∫ e^(-k·h) dt` over a straight path of `length` metres from height `h0` to `h1` above the base
// (`height_fog.rs`'s `exponential_height_integral`).
fn exponential_height_integral(k: f32, h0: f32, h1: f32, length: f32) -> f32 {
    let x = k * (h1 - h0);
    if (abs(x) < 1e-3) {
        return length * exp(-k * 0.5 * (h0 + h1));
    }
    return length * (exp(-k * h0) - exp(-k * h1)) / x;
}

// The height layer's optical depth over a path from height `y0` to `y1`, `length` metres long.
fn height_layer_depth(y0: f32, y1: f32, length: f32) -> f32 {
    let density = frame.height_fog_color.w;
    let h0 = y0 - frame.height_fog.x;
    let h1 = y1 - frame.height_fog.x;
    if (h0 <= 0.0 && h1 <= 0.0) {
        return density * length;
    }
    var below = 0.0;
    var above = length;
    var lo = h0;
    var hi = h1;
    if (h0 < 0.0) {
        let f = h0 / (h0 - h1);
        below = length * f;
        above = length * (1.0 - f);
        lo = 0.0;
    } else if (h1 < 0.0) {
        let f = h0 / (h0 - h1);
        below = length * (1.0 - f);
        above = length * f;
        hi = 0.0;
    }
    return density * (below + exponential_height_integral(frame.height_fog.y, lo, hi, above));
}

// Where the ray `origin + t · dir` is inside the box, clipped to `[0, length]`; x ≥ y when not.
fn mist_slab(
    origin: vec3<f32>, dir: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>, length: f32,
) -> vec2<f32> {
    let safe = select(dir, vec3(1e-8), abs(dir) < vec3(1e-8));
    let inv = 1.0 / safe;
    let a = (lo - origin) * inv;
    let b = (hi - origin) * inv;
    let near = min(a, b);
    let far = max(a, b);
    return vec2(
        max(max(max(near.x, near.y), near.z), 0.0),
        min(min(min(far.x, far.y), far.z), length),
    );
}

// Mist volume `i`'s optical depth over the first `length` metres of `origin + t · dir`.
fn mist_depth(i: u32, origin: vec3<f32>, dir: vec3<f32>, length: f32) -> f32 {
    let a = frame.mist[3u * i];
    let b = frame.mist[3u * i + 1u];
    if (b.w > 0.5) {
        // A sphere, `density × (1 − r² / radius²)`.
        let radius = b.x;
        let tc = dot(a.xyz - origin, dir);
        let to = a.xyz - origin;
        let b2 = dot(to, to) - tc * tc;
        let w2 = radius * radius - b2;
        if (w2 <= 0.0) {
            return 0.0;
        }
        let w = sqrt(w2);
        let s0 = max(0.0, tc - w) - tc;
        let s1 = min(length, tc + w) - tc;
        if (s1 <= s0) {
            return 0.0;
        }
        let r2 = radius * radius;
        return a.w * ((1.0 - b2 / r2) * (s1 - s0) - (s1 * s1 * s1 - s0 * s0 * s0) / (3.0 * r2));
    }
    // A box falling off with height above its floor, its faces ramped over `edge` metres as the
    // mean of two nested boxes.
    let c = frame.mist[3u * i + 2u];
    let edge = c.y;
    let steps = select(1u, 2u, edge > 0.0);
    var sum = 0.0;
    for (var j = 0u; j < steps; j++) {
        let inset = select(0.0, edge * (f32(j) + 0.5) / f32(steps), edge > 0.0);
        let lo = a.xyz + inset;
        let hi = b.xyz - inset;
        if (any(lo >= hi)) {
            break;
        }
        let t = mist_slab(origin, dir, lo, hi, length);
        if (t.y <= t.x) {
            break;
        }
        let y0 = origin.y + dir.y * t.x - a.y;
        let y1 = origin.y + dir.y * t.y - a.y;
        sum += exponential_height_integral(c.x, y0, y1, t.y - t.x);
    }
    return a.w * sum / f32(steps);
}

// The height fog's optical depth over the `length` metres of the ray `origin + t · dir`
// (`height_fog::optical_depth` from the eye).
fn height_fog_depth_along(origin: vec3<f32>, dir: vec3<f32>, length: f32) -> f32 {
    var depth = height_layer_depth(origin.y, origin.y + dir.y * length, length);
    for (var i = 0u; i < frame.mist_count.x; i++) {
        depth += mist_depth(i, origin, dir, length);
    }
    return depth;
}

// ---------------------------------------------------------------- mist grid (#301)

// Slices per tile (`mist_grid::SLICES`).
const MIST_SLICES: u32 = 64u;

// The grid's tiles across and down: they split the view evenly (`mist_grid::ROWS` down).
fn mist_grid_columns() -> vec2<u32> {
    return vec2<u32>(frame.mist_grid.zw);
}

// Slice `k`'s distance from the eye (m): quadratic from the first to the last, finer near.
fn mist_slice_distance(k: u32) -> f32 {
    let s = f32(k) / f32(MIST_SLICES - 1u);
    return mix(frame.mist_grid.x, frame.mist_grid.y, s * s);
}

// The grid's texel holding slices `4g` to `4g + 3` of `tile`: the slice groups lie side by side,
// 4 across and 4 down, each as large as the tiles.
fn mist_grid_texel(tile: vec2<u32>, g: u32) -> vec2<u32> {
    return vec2(g % 4u, g / 4u) * mist_grid_columns() + tile;
}

// The grid's 4 slices of group `g` at `tile` (tile units, centres at +0.5), filtered between
// the tiles around it but never into the next group.
fn mist_grid_sample(tile: vec2<f32>, g: u32) -> vec4<f32> {
    let columns = vec2<f32>(mist_grid_columns());
    let at = vec2<f32>(f32(g % 4u), f32(g / 4u)) * columns + clamp(tile, vec2(0.5), columns - 0.5);
    return textureSampleLevel(mist_grid_texture, mist_grid_sampler, at / (columns * 4.0), 0.0);
}

// The grid tile coordinate (tile units, centres at +0.5) of the main view's pixel at `world`.
fn mist_grid_tile(world: vec3<f32>) -> vec2<f32> {
    let clip = frame.clip_from_world * vec4(world, 1.0);
    return (vec2(clip.x, -clip.y) / clip.w * 0.5 + 0.5) * frame.mist_grid.zw;
}

// The mist volumes' optical depth over the first `length` metres of the view ray through `tile`,
// interpolated between the tiles and the slices around `length` (none before the first slice,
// all of it beyond the last).
fn mist_grid_depth(tile: vec2<f32>, length: f32) -> f32 {
    let range = max(frame.mist_grid.y - frame.mist_grid.x, 1e-6);
    let k = sqrt(clamp((length - frame.mist_grid.x) / range, 0.0, 1.0)) * f32(MIST_SLICES - 1u);
    let k0 = min(u32(k), MIST_SLICES - 2u);
    let fk = k - f32(k0);
    let c = k0 % 4u;
    let group = mist_grid_sample(tile, k0 / 4u);
    var next: f32;
    if (c < 3u) {
        next = group[c + 1u];
    } else {
        next = mist_grid_sample(tile, k0 / 4u + 1u).x;
    }
    return mix(group[c], next, fk);
}

// The height layer's optical depth over the first `length` metres of the unit `dir` from the eye;
// none without a layer.
fn height_layer_depth_from_eye(dir: vec3<f32>, length: f32) -> f32 {
    if (frame.height_fog_color.w <= 0.0) {
        return 0.0;
    }
    let y = frame.eye.y;
    return height_layer_depth(y, y + dir.y * length, length);
}

// The height fog's sun glow lobe along the unit view direction `dir`.
fn height_fog_lobe(dir: vec3<f32>) -> f32 {
    return pow(max(dot(dir, frame.direction_to_light.xyz), 0.0), frame.height_fog.z);
}

// The sun's shadow at `world` from one hardware 2×2 tap of the cascade that holds it, offset like
// `sample_cascade` but without the Gaussian filter or the blend into the next cascade: the
// height fog's glow (#279).
fn sun_shadow_tap(world: vec3<f32>, normal: vec3<f32>) -> f32 {
    let depth = -(frame.view_from_world * vec4(world, 1.0)).z;
    let count = u32(frame.shadow.w);
    for (var i = 0u; i < count; i++) {
        if (depth < frame.cascade_params[i].x) {
            let offset = world
                + frame.shadow.y * frame.cascade_params[i].y * normal
                + frame.shadow.x * frame.direction_to_light.xyz;
            let clip = frame.cascade_clip_from_world[i] * vec4(offset, 1.0);
            if (clip.w <= 0.0) {
                return 1.0;
            }
            let ndc = clip.xyz / clip.w;
            if (any(ndc.xy < vec2(-1.0)) || ndc.z < 0.0 || any(ndc > vec3(1.0))) {
                return 1.0;
            }
            return sample_hardware(ndc.xy * vec2(0.5, -0.5) + vec2(0.5), ndc.z, i);
        }
    }
    return 1.0;
}

// The height fog's extinction (1/m) at `p` (`height_fog::density`): what the light shafts march.
fn height_fog_density(p: vec3<f32>) -> f32 {
    var d = frame.height_fog_color.w
        * exp(-frame.height_fog.y * max(p.y - frame.height_fog.x, 0.0));
    for (var i = 0u; i < frame.mist_count.x; i++) {
        let a = frame.mist[3u * i];
        let b = frame.mist[3u * i + 1u];
        if (b.w > 0.5) {
            let to = p - a.xyz;
            d += a.w * max(1.0 - dot(to, to) / (b.x * b.x), 0.0);
        } else {
            let c = frame.mist[3u * i + 2u];
            let lo = p - a.xyz;
            let hi = b.xyz - p;
            let inside = min(min(min(lo.x, lo.y), lo.z), min(min(hi.x, hi.y), hi.z));
            if (inside <= 0.0) {
                continue;
            }
            var ramp = 1.0;
            if (c.y > 0.0) {
                ramp = min(inside / c.y, 1.0);
            }
            d += a.w * ramp * exp(-c.x * (p.y - a.y));
        }
    }
    return d;
}

// The height fog over the first `distance` metres of the view ray along `view_to_world`, on the
// exposed colour: the fog's colour, plus its sun glow lit by the sun (`shadow` at the fragment),
// blended in by `1 − e^-depth`. While the light shafts draw (#279), they march the glow over the
// ray's first `shaft_distance` metres through the sun's shadows, so here it takes the rest only.
fn apply_height_fog(
    input: vec3<f32>, view_to_world: vec3<f32>, distance: f32, shadow: f32,
) -> vec3<f32> {
    let full = length(view_to_world);
    if (full <= 0.0) {
        return input;
    }
    let dir = view_to_world / full;
    let reach = min(distance, full);
    // Water reflections (#228) are not marched: they keep the whole glow.
    var near = 0.0;
    if (frame.shafts.w > 0.5 && frame.water_reflection.x < 0.5) {
        near = min(reach, frame.shafts.y);
    }
    let eye = frame.eye.xyz;
    var depth: f32;
    var marched = 1.0;
    if (frame.mist_count.y != 0u && frame.water_reflection.x < 0.5) {
        // The main view with the mist grid (#301): the layer analytically, the mist volumes from
        // the grid. Water reflections, a mirrored view, integrate them below.
        let tile = mist_grid_tile(eye + view_to_world);
        depth = height_layer_depth_from_eye(dir, reach) + mist_grid_depth(tile, reach);
        if (near >= reach) {
            // All of the ray is marched: no glow left here.
            marched = exp(-depth);
        } else if (near > 0.0) {
            marched = exp(-(height_layer_depth_from_eye(dir, near) + mist_grid_depth(tile, near)));
        }
    } else {
        // The marched stretch first, then the rest, or the whole ray at once: one site, so
        // drivers compile the mist volumes once.
        depth = 0.0;
        var begin = 0.0;
        var end = select(reach, near, near > 0.0);
        for (var i = 0u; i < 2u && begin < end; i++) {
            depth += height_fog_depth_along(eye + dir * begin, dir, end - begin);
            if (i == 0u && near > 0.0) {
                marched = exp(-depth);
            }
            begin = end;
            end = reach;
        }
    }
    let transmittance = exp(-depth);
    var color = input * transmittance + frame.height_fog_color.rgb * (1.0 - transmittance);
    let glow = frame.height_fog_glow;
    if (glow.a > 0.0 && frame.flags.z > 0.5) {
        let lobe = height_fog_lobe(dir);
        color += lobe * frame.sun_color.rgb * frame.flags.x * shadow * glow.rgb * glow.a
            * (marched - transmittance);
    }
    return color;
}

// Whether the light shafts march all of the height fog's glow over `distance` metres of the view
// ray along `view_to_world` (#301): then `apply_height_fog` adds none of it, so the fragment needs
// no shadow for it.
fn height_fog_glow_marched(view_to_world: vec3<f32>, distance: f32) -> bool {
    return frame.shafts.w > 0.5 && frame.water_reflection.x < 0.5
        && min(distance, length(view_to_world)) <= frame.shafts.y;
}

// ---------------------------------------------------------------- Bevy distance fog

// Bevy `scattering_adjusted_fog_color`.
fn scattering_adjusted_fog_color(scattering: vec3<f32>) -> vec4<f32> {
    let glow = frame.fog_directional_light_color;
    if (glow.a > 0.0) {
        return vec4(frame.fog_color.rgb + scattering * glow.rgb * glow.a, frame.fog_color.a);
    }
    return frame.fog_color;
}

// Bevy `apply_fog` (one directional light) and the falloffs of `fog.wesl`, on the exposed colour.
fn apply_fog(input: vec3<f32>, world: vec3<f32>) -> vec3<f32> {
    return apply_fog_over(input, world, length(world - frame.eye.xyz));
}

// `apply_fog` over `distance` metres of the view ray to `world` (all of it for `apply_fog`; its
// way through air with a water volume, #230).
fn apply_fog_over(input_color: vec3<f32>, world: vec3<f32>, distance: f32) -> vec3<f32> {
    let view_to_world = world - frame.eye.xyz;

    // The sun's shadow at the fragment, for the sun glows of both fogs: Bevy's filtered lookup
    // with the distance fog's, one hardware tap for the height fog's alone, and none where its
    // lobe is negligible (#279).
    var shadow = 1.0;
    if (frame.flags.z > 0.5 && frame.flags.y > 0.5) {
        // Bevy approximates the surface normal by the direction to the camera here.
        if (frame.fog_directional_light_color.a > 0.0) {
            shadow = sun_shadow(world, normalize(-view_to_world));
        } else if (frame.height_fog_glow.a > 0.0 && frame.height_fog.w > 0.5
            && height_fog_lobe(normalize(view_to_world)) >= 0.002
            && !height_fog_glow_marched(view_to_world, distance)) {
            shadow = sun_shadow_tap(world, normalize(-view_to_world));
        }
    }
    var input = input_color;
    if (frame.height_fog.w > 0.5) {
        input = apply_height_fog(input, view_to_world, distance, shadow);
    }
    if (frame.fog_bi.w < 0.5) {
        return input;
    }

    var scattering = vec3(0.0);
    if (frame.fog_directional_light_color.a > 0.0 && frame.flags.z > 0.5) {
        let contribution = pow(
            max(dot(view_to_world / length(view_to_world), frame.direction_to_light.xyz), 0.0),
            frame.fog_be.w,
        ) * frame.sun_color.rgb * frame.flags.x;
        scattering += contribution * shadow;
    }

    var fog_color = scattering_adjusted_fog_color(scattering);
    let mode = u32(frame.fog_bi.w + 0.5);
    if (mode == 1u) {
        let start = frame.fog_be.x;
        let end = frame.fog_be.y;
        fog_color.a *= 1.0 - clamp((end - distance) / (end - start), 0.0, 1.0);
        return mix(input, fog_color.rgb, fog_color.a);
    } else if (mode == 2u) {
        fog_color.a *= 1.0 - 1.0 / exp(distance * frame.fog_be.x);
        return mix(input, fog_color.rgb, fog_color.a);
    } else if (mode == 3u) {
        let distance_times_density = distance * frame.fog_be.x;
        fog_color.a *= 1.0 - 1.0 / exp(distance_times_density * distance_times_density);
        return mix(input, fog_color.rgb, fog_color.a);
    }
    let extinction_factor = 1.0 - 1.0 / exp(distance * frame.fog_be.xyz);
    let inscattering_factor = 1.0 - 1.0 / exp(distance * frame.fog_bi.xyz);
    return input * (1.0 - extinction_factor * fog_color.a)
        + fog_color.rgb * inscattering_factor * fog_color.a;
}

// ---------------------------------------------------------------- specular anti-aliasing (#264)

// Kaplanyan et al. 2016 as Filament filters normals (`material::SpecularAntiAliasing::roughness`):
// the shading normal's variance across the pixel, from its screen derivatives, widens the GGX
// lobe, α² += min(2 · variance · (|∂N/∂x|² + |∂N/∂y|²), threshold). Never lowers the roughness,
// and leaves it as it is where the normal does not change. In uniform control flow (derivatives).
fn specular_anti_aliasing_roughness(perceptual_roughness: f32, N: vec3<f32>) -> f32 {
    let du = dpdx(N);
    let dv = dpdy(N);
    let variance = material.sampling[2].y * (dot(du, du) + dot(dv, dv));
    let kernel = min(2.0 * variance, material.sampling[2].z);
    let alpha = perceptual_roughness * perceptual_roughness;
    let filtered = max(sqrt(sqrt(min(alpha * alpha + kernel, 1.0))), perceptual_roughness);
    return select(perceptual_roughness, filtered, kernel > 0.0);
}
