// GLSL ES 3.0 ports of render-engine's `src/shaders/lit.wgsl` and `src/shaders/tonemap.wgsl`
// (themselves Bevy 0.20 `bevy_pbr` / `bevy_core_pipeline`, MIT or Apache-2.0). Term for term the
// same maths, so the three.js side passes the same FLIP gate against Bevy.
//
// Conventions: reverse-Z shadow maps (clear 0, GreaterEqual) with depth in [0, 1] like wgpu;
// cube maps are looked up with z negated (Bevy's left-handed cube maps); everything is linear
// exposed HDR until the tone-mapping pass.

import { gradingShading } from './grading.js';
import { samplingShading, samplingShadowVertex } from './sampling.js';
import { wearShading, wearVertexDeclarations, wearVertexMain } from './wear.js';
import { surfaceDetailShading } from './surface-detail.js';
import { parallaxShading } from './parallax.js';
import { foliageVolumeShading, foliageVolumeUniforms, foliageVolumeVertexDeclarations, foliageVolumeVertexMain } from './foliage-volume.js';
import { windVertex } from './wind.js';
import { layeredShading, layeredVertexDeclarations, layeredVertexMain } from './layered.js';
import { cloudShadowShading } from './cloud-shadows.js';
import { impostorShading, impostorShadowFragment, impostorShadowVertex, impostorVertexDeclarations, impostorVertexMain } from './impostor.js';

export const MAX_CASCADES = 4;
/** Shadow-casting point and spot lights per frame (each takes texture units). */
export const MAX_POINT_SHADOWS = 4;
export const MAX_SPOT_SHADOWS = 4;
/** The light-count defines of `litShading` before `Lighting` sets a frame's. */
export const NO_LOCAL_LIGHTS = Object.freeze({ LIT_POINT_LIGHTS: 0, LIT_SPOT_LIGHTS: 0, LIT_VARIABLE_LIGHTS: 0, LIT_POINT_SHADOWS: 0, LIT_SPOT_SHADOWS: 0 });

// Bevy skin_model: four-influence linear blend skinning through three's SkinnedMesh (USE_SKINNING,
// skinIndex/skinWeight, boneTexture = bone.matrixWorld × boneInverse per joint). The blended
// palette replaces the model matrix like render-engine's; three's bind matrices bracket it (the
// identity for a skin detached at the mesh's own space, as render-engine's palettes are).
// An InstancedMesh (USE_INSTANCING) places each instance by its instanceMatrix after the
// object's model matrix, like render-engine's per-instance world_from_local; a BatchedMesh
// (USE_BATCHING) places each of its draws by that draw's instance matrix. A SkinnedInstances
// (both) keeps the row's first joint in its matrix's bottom row (skinning.ts).
const skinnedModel = /* glsl */ `
#include <skinning_pars_vertex>
#include <batching_pars_vertex>
float litFirstJoint() {
#if defined(USE_SKINNING) && defined(USE_INSTANCING)
    return instanceMatrix[0].w;
#else
    return 0.0;
#endif
}
mat4 litInstance(mat4 m) {
#ifdef USE_SKINNING
    m[0].w = 0.0;
#endif
    return m;
}
mat4 litObjectMatrix() {
#if defined(USE_BATCHING)
    return modelMatrix * getBatchingMatrix(getIndirectIndex(gl_DrawID));
#elif defined(USE_INSTANCING)
    return modelMatrix * litInstance(instanceMatrix);
#else
    return modelMatrix;
#endif
}
mat4 litModelMatrix() {
#ifdef USE_SKINNING
    vec4 joint = skinIndex + litFirstJoint();
    mat4 skin = skinWeight.x * getBoneMatrix(joint.x)
        + skinWeight.y * getBoneMatrix(joint.y)
        + skinWeight.z * getBoneMatrix(joint.z)
        + skinWeight.w * getBoneMatrix(joint.w);
    return litObjectMatrix() * bindMatrixInverse * skin * bindMatrix;
#else
    return litObjectMatrix();
#endif
}
`;

// TEXCOORD_1 (render-engine#337), three's `uv1`, where a LitMaterial reads a texture there
// (LIT_UV1; a shadow cut-out's LIT_BASE_COLOR_UV1). A geometry without it reads the material's
// default value (UV1_ABSENT, below any UV) and falls back to TEXCOORD_0, as Bevy does.
const uv1Vertex = /* glsl */ `#if defined(LIT_UV1) || defined(LIT_BASE_COLOR_UV1)
in vec2 uv1;
vec2 litUv1() {
    return uv1.x < -1.0e29 ? uv : uv1;
}
#endif
#ifdef LIT_UV1
out vec2 vUv1;
#endif
`;

// Each texture's UV set (render-engine `UvChannel`, #337): LIT_<TEXTURE>_UV1 reads TEXCOORD_1.
const uv1Fragment = /* glsl */ `#ifdef LIT_UV1
in vec2 vUv1;
#endif
${['BASE_COLOR', 'EMISSIVE', 'METALLIC_ROUGHNESS', 'OCCLUSION', 'NORMAL_MAP', 'SURFACE_MASK']
  .map((t) => `#ifdef LIT_${t}_UV1\n#define LIT_${t}_UV vUv1\n#else\n#define LIT_${t}_UV vUv\n#endif\n`)
  .join('')}`;

// Temporal anti-aliasing (#360, render-engine's `motion.wgsl`): Lighting defines LIT_TAA on its
// LitMaterials while `Lighting.temporalAntiAliasing` is on. Opaque, masked and alpha-to-coverage
// draws (the main pass's opaque part) then write their motion vectors (LIT_MOTION) into its
// second target; every draw samples its material textures at the mip bias and moves its dither
// patterns every frame.
const litMotionDefine = /* glsl */ `#ifdef LIT_TAA
// x the frame before's time (s), y the dither patterns' offset (px), z the mip bias (taa.js).
uniform vec4 taaFrame;
#ifndef LIT_ALPHA_BLEND
#define LIT_MOTION
#endif
#endif
`;

// Where the vertex was the frame before (render-engine's previous_model, previous_skinned_model,
// previous_world): through the object's world matrix then, its instance's or batch draw's matrix
// then where they moved this frame (taaPreviousFlags.x), its skin's palette then, bent by the
// wind at that frame's time from that frame's origin. TemporalPass.motion sets them per draw.
const litMotionVertex = /* glsl */ `#ifdef LIT_MOTION
uniform mat4 taaPreviousModel;
uniform vec4 taaPreviousFlags;
#if defined(USE_INSTANCING) || defined(USE_BATCHING)
uniform highp sampler2D taaPreviousInstances;
#endif
#ifdef USE_SKINNING
uniform highp sampler2D taaPreviousBones;
#endif
out vec3 vPreviousWorld;
// Matrix i of a texture laid out as three's bone and batching textures (four texels a matrix).
mat4 taaMatrixAt(highp sampler2D matrices, int i) {
    int size = textureSize(matrices, 0).x;
    int j = i * 4;
    int x = j % size;
    int y = j / size;
    return mat4(
        texelFetch(matrices, ivec2(x, y), 0),
        texelFetch(matrices, ivec2(x + 1, y), 0),
        texelFetch(matrices, ivec2(x + 2, y), 0),
        texelFetch(matrices, ivec2(x + 3, y), 0));
}
mat4 litPreviousObjectMatrix() {
#if defined(USE_BATCHING)
    float i = getIndirectIndex(gl_DrawID);
    return taaPreviousModel * (taaPreviousFlags.x > 0.5 ? taaMatrixAt(taaPreviousInstances, int(i)) : getBatchingMatrix(i));
#elif defined(USE_INSTANCING)
    return taaPreviousModel * litInstance(taaPreviousFlags.x > 0.5 ? taaMatrixAt(taaPreviousInstances, gl_InstanceID) : instanceMatrix);
#else
    return taaPreviousModel;
#endif
}
mat4 litPreviousModelMatrix() {
#ifdef USE_SKINNING
    vec4 joint = skinIndex + litFirstJoint();
    mat4 skin = skinWeight.x * taaMatrixAt(taaPreviousBones, int(joint.x))
        + skinWeight.y * taaMatrixAt(taaPreviousBones, int(joint.y))
        + skinWeight.z * taaMatrixAt(taaPreviousBones, int(joint.z))
        + skinWeight.w * taaMatrixAt(taaPreviousBones, int(joint.w));
    return litPreviousObjectMatrix() * bindMatrixInverse * skin * bindMatrix;
#else
    return litPreviousObjectMatrix();
#endif
}
#endif
`;

export const litVertex: string = /* glsl */ `
${litMotionDefine}${skinnedModel}${litMotionVertex}
// glTF TANGENT and COLOR_0 (three declares uv, TEXCOORD_0). Declared here rather than by three,
// which only does for its own materials; absent attributes read LitMaterial's
// defaultAttributeValues (no tangent, white).
in vec4 tangent;
in vec4 color;
out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
${uv1Vertex}out vec4 vTangent;
out vec4 vColor;
// 1 when the mesh has tangents (render-engine's per-instance flag).
flat out float vHasTangents;
#if defined(LIT_OBJECT_NORMAL_MAP) || defined(LIT_IMPOSTOR)
// The object's normal matrix, for an object-space normal map (#329).
flat out mat3 vObjectNormal;
#endif
#ifdef LIT_INSTANCE_FADE
// The instance's dither fade (#277): an InstancedBufferAttribute, 1 where the mesh has none.
in float instanceFade;
flat out float vFade;
#endif
${wearVertexDeclarations}
${windVertex}
${foliageVolumeVertexDeclarations}
${impostorVertexDeclarations}
${layeredVertexDeclarations}

// Bevy inverse_transpose_3x3m.
mat3 inverseTranspose3x3(mat3 m) {
    vec3 x = cross(m[1], m[2]);
    vec3 y = cross(m[2], m[0]);
    vec3 z = cross(m[0], m[1]);
    float det = dot(m[2], z);
    return mat3(x / det, y / det, z / det);
}

// Bevy mesh_normal_local_to_world and mesh_tangent_local_to_world: normalised per vertex
// (MikkTSpace), not again per fragment; a mirroring model matrix flips the bitangent sign.
// Skinned: positions and tangents go through the skinned model matrix and normals through its
// inverse transpose (Bevy skin_normals); the sign stays the object's.
void main() {
    mat4 model = litModelMatrix();
    vec4 world = model * vec4(position, 1.0);
    vec3 n = normal;
    if (any(notEqual(n, vec3(0.0)))) {
        n = normalize(inverseTranspose3x3(mat3(model)) * n);
    }
${impostorVertexMain}#ifdef LIT_WIND
    // Foliage wind (#273), from the object's (or instance's) origin; under LIT_WIND_ATTRIBUTE its
    // weights come from _wind (#312) and the colour keeps tinting.
    world.xyz = windDisplace(world.xyz, litObjectMatrix()[3].xyz, n, color);
#endif
    vWorld = world.xyz;
#ifdef LIT_MOTION
#ifdef LIT_IMPOSTOR
    // An impostor's card (#388): its corner in the object's frame, through the frame before's model.
    vec4 previous = litPreviousModelMatrix() * (inverse(model) * vec4(litCard, 1.0));
#else
    vec4 previous = litPreviousModelMatrix() * vec4(position, 1.0);
#endif
#ifdef LIT_WIND
    previous.xyz = windDisplaceAt(previous.xyz, litPreviousObjectMatrix()[3].xyz, n, color, taaFrame.x);
#endif
    vPreviousWorld = previous.xyz;
#endif
${foliageVolumeVertexMain}
    vNormal = n;
    vTangent = tangent;
#if defined(LIT_OBJECT_NORMAL_MAP) || defined(LIT_IMPOSTOR)
    vObjectNormal = inverseTranspose3x3(mat3(model));
#endif
    vHasTangents = 0.0;
    if (any(notEqual(tangent, vec4(0.0)))) {
        float sign = determinant(mat3(litObjectMatrix())) < 0.0 ? -1.0 : 1.0;
        vTangent = vec4(normalize(mat3(model) * tangent.xyz), tangent.w * sign);
        vHasTangents = 1.0;
    }
    vUv = uv;
#ifdef LIT_UV1
    vUv1 = litUv1();
#endif
    vColor = color;
#ifdef LIT_INSTANCE_FADE
    vFade = instanceFade;
#endif
#ifdef LIT_WIND_VERTEX_COLOR
    // The colour carries the wind's weights: only its alpha tints.
    vColor = vec4(1.0, 1.0, 1.0, color.a);
#endif
#ifdef USE_INSTANCING_COLOR
    // InstancedMesh.setColorAt: a linear per-instance colour times the vertex colour.
    vColor.rgb *= instanceColor;
#endif
#ifdef USE_BATCHING_COLOR
    // BatchedMesh.setColorAt: likewise, per instance.
    vColor.rgb *= getBatchingColor(getIndirectIndex(gl_DrawID)).rgb;
#endif
${layeredVertexMain}
${wearVertexMain}
    gl_Position = projectionMatrix * viewMatrix * world;
}
`;

// LitMaterial's fragment stage without its `main`: the material and frame inputs, the lights,
// shadows, environment light and fog (`litRadiance`, `applyFog`). Lit and fogged particles
// append their own `main` (particles.js), as render-engine appends `particles_shaded.wgsl` to
// `lit.wgsl`. Its parts: `litPrelude`, the fragment's inputs, the material's uniforms and
// `litLighting`; the grass blades (grass.js, #304) run the lighting per vertex with inputs of
// their own in place of the fragment's.
export const litPrelude: string = /* glsl */ `
#define PI 3.141592653589793
#define MAX_CASCADES ${MAX_CASCADES}

`;

const litFragmentInputs = /* glsl */ `${litMotionDefine}#ifdef LIT_IMPOSTOR
// An octahedral impostor (#388) shades at the surface its atlas's depth gives
// (impostorMaterial), not at its card: its world position, normal, sun shadow and texel's share of
// the translucency.
vec3 litWorld;
#define vWorld litWorld
vec3 litImpostorNormal;
float litSunShadow;
float litSunClouds;
float litImpostorTranslucency = 1.0;
#else
in vec3 vWorld;
#endif
in vec3 vNormal;
in vec2 vUv;
${uv1Fragment}in vec4 vTangent;
in vec4 vColor;
flat in float vHasTangents;
#if defined(LIT_OBJECT_NORMAL_MAP) || defined(LIT_IMPOSTOR)
flat in mat3 vObjectNormal;
#endif
// The dither patterns' noise (interleaved gradient noise, Jimenez 2014) at a pixel; under temporal
// anti-aliasing moved by the frame's offset (render-engine taa_noise), so the history averages them.
float litDitherNoise(vec2 position) {
#ifdef LIT_TAA
    return fract(52.9829189 * fract(dot(floor(position) + taaFrame.y, vec2(0.06711056, 0.00583715))));
#else
    return fract(52.9829189 * fract(dot(floor(position), vec2(0.06711056, 0.00583715))));
#endif
}
#ifdef LIT_INSTANCE_FADE
// The instance's dither fade (#277, render-engine Appearance::fade).
flat in float vFade;
// render-engine's faded_out: interleaved gradient noise in 32767 steps against the fade's, the
// complement for a negative one, so t and t - 1 split the pixels exactly.
bool fadedOut(float fade) {
    int v = int(floor(clamp(fade, -1.0, 1.0) * 32767.0));
    if (v == 32767) return false;
    float noise = litDitherNoise(gl_FragCoord.xy);
    int n = int(noise * 32767.0);
    return v >= 0 ? n >= v : n < 32767 + v;
}
#endif
layout(location = 0) out highp vec4 fragColor;
#ifdef LIT_MOTION
// The frame before's world position, and this frame's and the frame before's unjittered views.
in vec3 vPreviousWorld;
uniform mat4 taaClipFromWorld;
uniform mat4 taaPreviousClipFromWorld;
// The second target of the main pass's opaque part (render-engine motion_between, Bevy's
// calculate_motion_vector): (clip − previous clip) · (0.5, −0.5), in UV units.
layout(location = 1) out highp vec4 litMotion;
vec2 litMotionBetween(vec3 world, vec3 previousWorld) {
    vec4 clip = taaClipFromWorld * vec4(world, 1.0);
    vec4 previous = taaPreviousClipFromWorld * vec4(previousWorld, 1.0);
    return (clip.xy / clip.w - previous.xy / previous.w) * vec2(0.5, -0.5);
}
vec2 litMotionVector() {
    return litMotionBetween(vWorld, vPreviousWorld);
}
#endif
// The pixel the local lights' soft shadows rotate their taps by.
#define LIT_FRAG_COORD gl_FragCoord.xy

`;

export const litMaterialUniforms: string = /* glsl */ `// Material (Bevy StandardMaterial, the glTF core subset). Each texture multiplies its factor and
// samples TEXCOORD_0 or, with its LIT_*_UV1, TEXCOORD_1 (#337); LIT_* defines say which textures are bound and how alpha and faces are used.
#ifdef LIT_TAA
// The material textures at Bevy's MipBias under temporal anti-aliasing (#360): the jitter's
// average sharpens what a lower level would blur.
#define LIT_SAMPLE(t, uv) texture(t, uv, taaFrame.z)
#else
#define LIT_SAMPLE(t, uv) texture(t, uv)
#endif
uniform vec4 baseColor;
uniform vec3 emissive;
uniform float metallic;
uniform float perceptualRoughness;
uniform float reflectance;
#ifdef LIT_TRANSLUCENCY
// Foliage translucency (#274): diffuse transmission, thickness (m), forward scatter, exponent.
uniform vec4 translucency;
#endif
uniform float alphaCutoff;
#ifdef LIT_CARD_FADE
// The edge-on card fade (#299): the facing at which a cut-out card starts to fade, and at which it is gone.
uniform vec2 cardFade;
#endif
#ifdef LIT_BASE_COLOR_TEXTURE
uniform sampler2D baseColorTexture;
#endif
#ifdef LIT_EMISSIVE_TEXTURE
uniform sampler2D emissiveTexture;
#endif
#ifdef LIT_METALLIC_ROUGHNESS_TEXTURE
uniform sampler2D metallicRoughnessTexture;
#endif
#ifdef LIT_OCCLUSION_TEXTURE
uniform sampler2D occlusionTexture;
#endif
#ifdef LIT_NORMAL_MAP
uniform sampler2D normalMapTexture;
#endif
${foliageVolumeUniforms}
${parallaxShading}
`;

export const litLighting: string = /* glsl */ `// Point lights then spot lights, shadow casters first (Bevy's clustered order), LIGHT_STRIDE
// vec4s each, laid out like render-engine's GpuLight: custom data (point: the cube projection's
// lower-right 2×2 terms; spot: direction x and z, spot scale, spot offset), colour × lm/sr and
// 1/range², position and radius, (depth bias, normal bias, near z, soft shadow size), (tan of the
// outer angle, shadow index, 1 for shadows, 1 when the spot points down).
// (three.js rewrites NUM_POINT_LIGHTS and friends in every shader, hence the LIT_ names.)
#define LIGHT_STRIDE 5
#define LIT_LOCAL_LIGHTS (LIT_POINT_LIGHTS + LIT_SPOT_LIGHTS)

// Frame (shared by every LitMaterial, owned by Lighting): its values in one std140 uniform block,
// written once a frame (three sets a material's plain uniforms again at every material switch,
// #181), its textures as plain uniforms. frame-block.js lays the block out: keep the members,
// their order and their types in step with it. Each vec3 shares 16 bytes with the float after it.
layout(std140) uniform LitFrame {
    mat4 cascadeClipFromWorld[MAX_CASCADES];
    // The sky's atmosphere (Bevy Atmosphere): world to atmosphere space.
    mat4 worldToAtmosphere;
    // x: far bound (m), y: texel size (m).
    vec4 cascadeParams[MAX_CASCADES];
    // x: depth bias (m), y: normal bias (texels, ×√2), z: overlap proportion, w: cascade count.
    vec4 shadowParams;
    // Bevy DistanceFog: colour, sun inscattering colour (a = strength), be.xyz + directional-light
    // exponent, bi.xyz + mode (0 off, 1 linear, 2 exponential, 3 exponential squared, 4 atmospheric).
    vec4 fogColor;
    vec4 fogDirectionalLightColor;
    vec4 fogBe;
    vec4 fogBi;
    // The moon: xyz direction to it, w 1 when there is one.
    vec4 moonDirectionToLight;
    // x planet radius, y atmosphere radius (m), z 1 with a sky, w 1 when the moon is shaded before
    // the sun (Bevy's directional-light order).
    vec4 atmosphere;
    vec3 directionToLight;
    float exposure;
    vec3 sunColor;
    float hasSun;
    vec3 ambientColor;
    float sunShadows;
    // x: intensity (cd/m²), y: largest specular mip level, z: 1 when there is an environment map.
    vec3 environment;
    float gaussianFilter;
    // The moon's colour × illuminance (lux).
    vec3 moonColor;
    float shadowMapSize;
    // The sun and moon disc sizes (radians); the presentation time (s; water ripples); the
    // water effects drawn (Lighting.waterEffects as bits, #229).
    vec2 disks;
    float time;
    float waterEffectBits;
    // Height fog (render-engine height_fog, #279): rgb colour, w density (1/m); x base height,
    // y falloff, z sun-glow exponent, w 1 when on; the sun glow (rgb × a); x the mist volumes,
    // then three vec4s each (box: min + density, max + 0, falloff + edge; sphere: centre +
    // density, radius + 1).
    vec4 heightFogColor;
    vec4 heightFog;
    vec4 heightFogGlow;
    vec4 frameCounts; // mist volumes, point lights, total local lights, unused
    vec4 mist[24];
    // Cloud shadows (render-engine cloud_shadows, #374): x the layer's height, y 1 / scale, z
    // shade, w 1 when on; x the coverage's bias, y 1 / softness; each octave's drift.
    vec4 cloudParams;
    vec4 cloudCover;
    vec4 cloudDrift[2];
#if LIT_LOCAL_LIGHTS > 0
    vec4 localLights[LIT_LOCAL_LIGHTS * LIGHT_STRIDE];
#endif
};
uniform sampler2DShadow shadowMap0;
uniform sampler2DShadow shadowMap1;
uniform sampler2DShadow shadowMap2;
uniform sampler2DShadow shadowMap3;
uniform samplerCube diffuseEnvironmentMap;
uniform samplerCube specularEnvironmentMap;
// The sky's transmittance LUT.
uniform sampler2D atmosphereTransmittance;

#if LIT_POINT_SHADOWS > 0
uniform samplerCubeShadow pointShadowMap0;
#endif
#if LIT_POINT_SHADOWS > 1
uniform samplerCubeShadow pointShadowMap1;
#endif
#if LIT_POINT_SHADOWS > 2
uniform samplerCubeShadow pointShadowMap2;
#endif
#if LIT_POINT_SHADOWS > 3
uniform samplerCubeShadow pointShadowMap3;
#endif
#if LIT_SPOT_SHADOWS > 0
uniform sampler2DShadow spotShadowMap0;
#endif
#if LIT_SPOT_SHADOWS > 1
uniform sampler2DShadow spotShadowMap1;
#endif
#if LIT_SPOT_SHADOWS > 2
uniform sampler2DShadow spotShadowMap2;
#endif
#if LIT_SPOT_SHADOWS > 3
uniform sampler2DShadow spotShadowMap3;
#endif
// Soft shadows search the raw depth with a linear filter. WebGL 2 cannot filter a depth texture
// without comparison, so the local shadow passes also write their depth into an R32F target.
#ifdef LIT_SOFT_SHADOWS
#if LIT_POINT_SHADOWS > 0
uniform samplerCube pointShadowDepth0;
#endif
#if LIT_POINT_SHADOWS > 1
uniform samplerCube pointShadowDepth1;
#endif
#if LIT_POINT_SHADOWS > 2
uniform samplerCube pointShadowDepth2;
#endif
#if LIT_POINT_SHADOWS > 3
uniform samplerCube pointShadowDepth3;
#endif
#if LIT_SPOT_SHADOWS > 0
uniform sampler2D spotShadowDepth0;
#endif
#if LIT_SPOT_SHADOWS > 1
uniform sampler2D spotShadowDepth1;
#endif
#if LIT_SPOT_SHADOWS > 2
uniform sampler2D spotShadowDepth2;
#endif
#if LIT_SPOT_SHADOWS > 3
uniform sampler2D spotShadowDepth3;
#endif
#endif

float perceptualRoughnessToRoughness(float p) {
    float c = clamp(p, 0.089, 1.0);
    return c * c;
}

float D_GGX(float roughness, float NdotH) {
    float oneMinus = 1.0 - NdotH * NdotH;
    float a = NdotH * roughness;
    float k = roughness / (oneMinus + a * a);
    return k * k * (1.0 / PI);
}

float V_SmithGGXCorrelated(float roughness, float NdotV, float NdotL) {
    float a2 = roughness * roughness;
    float lambdaV = NdotL * sqrt((NdotV - a2 * NdotV) * NdotV + a2);
    float lambdaL = NdotV * sqrt((NdotL - a2 * NdotL) * NdotL + a2);
    return 0.5 / (lambdaV + lambdaL);
}

float F_Schlick(float f0, float f90, float VdotH) {
    return f0 + (f90 - f0) * pow(1.0 - VdotH, 5.0);
}

vec3 F_Schlick_vec(vec3 f0, float f90, float VdotH) {
    return f0 + (f90 - f0) * pow(1.0 - VdotH, 5.0);
}

vec3 fresnelTerm(vec3 f0, float LdotH) {
    float f90 = clamp(dot(f0, vec3(50.0 * 0.33)), 0.0, 1.0);
    return F_Schlick_vec(f0, f90, LdotH);
}

// Polynomial approximation of the split-sum DFG terms (Karis, mobile).
vec2 F_AB(float pr, float NdotV) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = pr * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NdotV)) * r.x + r.y;
    return max(vec2(-1.04, 1.04) * a004 + r.zw, vec2(0.00005));
}

vec3 envBrdfApprox(vec3 f0, vec2 fab) {
    return f0 * fab.x + fab.y;
}

// Layers 0-3 are the sun cascades, 4 and up the spot maps (Bevy keeps both in one array).
float sampleHardware(vec2 uv, float depth, int layer) {
    vec3 p = vec3(uv, depth);
#if LIT_SPOT_SHADOWS > 0
    if (layer == 4) return texture(spotShadowMap0, p);
#endif
#if LIT_SPOT_SHADOWS > 1
    if (layer == 5) return texture(spotShadowMap1, p);
#endif
#if LIT_SPOT_SHADOWS > 2
    if (layer == 6) return texture(spotShadowMap2, p);
#endif
#if LIT_SPOT_SHADOWS > 3
    if (layer == 7) return texture(spotShadowMap3, p);
#endif
    if (layer == 0) return texture(shadowMap0, p);
    if (layer == 1) return texture(shadowMap1, p);
    if (layer == 2) return texture(shadowMap2, p);
    return texture(shadowMap3, p);
}

// Bevy sample_shadow_map_castano_thirteen: a 13-tap Gaussian from 9 hardware PCF taps.
float sampleGaussian(vec2 lightLocal, float depth, int layer) {
    vec2 size = vec2(shadowMapSize);
    vec2 inv = 1.0 / size;
    vec2 uv = lightLocal * size;
    vec2 baseUv = floor(uv + 0.5);
    float s = uv.x + 0.5 - baseUv.x;
    float t = uv.y + 0.5 - baseUv.y;
    baseUv = (baseUv - 0.5) * inv;

    vec3 uw = vec3(4.0 - 3.0 * s, 7.0, 1.0 + 3.0 * s);
    vec3 u = vec3((3.0 - 2.0 * s) / uw.x - 2.0, (3.0 + s) / uw.y, s / uw.z + 2.0);
    vec3 vw = vec3(4.0 - 3.0 * t, 7.0, 1.0 + 3.0 * t);
    vec3 v = vec3((3.0 - 2.0 * t) / vw.x - 2.0, (3.0 + t) / vw.y, t / vw.z + 2.0);

    float sum = 0.0;
    for (int j = 0; j < 3; j++) {
        for (int i = 0; i < 3; i++) {
            sum += uw[i] * vw[j] * sampleHardware(baseUv + vec2(u[i], v[j]) * inv, depth, layer);
        }
    }
    return sum * (1.0 / 144.0);
}

// Bevy sample_directional_cascade. GL textures put row 0 at the bottom, so v is not flipped.
float sampleCascade(int cascade, vec3 world, vec3 normal) {
    float texelSize = cascadeParams[cascade].y;
    vec3 offset = world + shadowParams.y * texelSize * normal + shadowParams.x * directionToLight;
    vec4 clip = cascadeClipFromWorld[cascade] * vec4(offset, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }
    vec3 ndc = clip.xyz / clip.w;
    if (any(lessThan(ndc.xy, vec2(-1.0))) || ndc.z < 0.0 || any(greaterThan(ndc, vec3(1.0)))) {
        return 1.0;
    }
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (gaussianFilter > 0.5) {
        return sampleGaussian(uv, ndc.z, cascade);
    }
    return sampleHardware(uv, ndc.z, cascade);
}

// Bevy fetch_directional_shadow: pick the cascade by view depth, blend into the next one across
// the overlap.
float sunShadow(vec3 world, vec3 normal) {
    float depth = -(viewMatrix * vec4(world, 1.0)).z;
    int count = int(shadowParams.w + 0.5);
    int cascade = count;
    for (int i = 0; i < MAX_CASCADES; i++) {
        if (i < count && depth < cascadeParams[i].x) {
            cascade = i;
            break;
        }
    }
    if (cascade >= count) {
        return 1.0;
    }
    float shadow = sampleCascade(cascade, world, normal);
    int next = cascade + 1;
    if (next < count) {
        float thisFar = cascadeParams[cascade].x;
        float nextNear = (1.0 - shadowParams.z) * thisFar;
        if (depth >= nextNear) {
            float nextShadow = sampleCascade(next, world, normal);
            shadow = mix(shadow, nextShadow, (depth - nextNear) / (thisFar - nextNear));
        }
    }
    return shadow;
}

// Cloud shadows (render-engine#374, cloud-shadows.js).
${cloudShadowShading}
// Bevy radiance_sample_direction ("Moving Frostbite to PBR 3.0", listing 22).
vec3 radianceSampleDirection(vec3 N, vec3 R, float roughness) {
    float smoothness = clamp(1.0 - roughness, 0.0, 1.0);
    float lerpFactor = smoothness * (sqrt(smoothness) + roughness);
    return mix(N, R, lerpFactor);
}

// Bevy compute_multiscatter (Fdez-Agüera 2019): FssEss, FmsEms, Edss.
void computeMultiscatter(vec3 F0, vec2 fab, float Ems, float so, out vec3 FssEss, out vec3 FmsEms, out vec3 Edss) {
    FssEss = (F0 * fab.x + fab.y) * so;
    vec3 Favg = F0 + (1.0 - F0) / 21.0;
    FmsEms = FssEss * Favg / (1.0 - Ems * Favg) * Ems;
    Edss = 1.0 - (FssEss + FmsEms);
}

// Bevy environment_map_light for a view environment map (no light probes, no rotation).
void environmentMapLight(vec3 N, vec3 V, float pr, float roughness, vec3 diffuseColor, float metal,
    vec3 F0Dielectric, vec3 F0Metallic, vec2 fab, out vec3 diffuse, out vec3 specular) {
    float intensity = environment.x;
    vec3 R = reflect(-V, N);
    float radianceLevel = pr * environment.y;
    vec3 irradianceDir = N;
    irradianceDir.z = -irradianceDir.z;
    vec3 irradiance = textureLod(diffuseEnvironmentMap, irradianceDir, 0.0).rgb * intensity;
    vec3 radianceDir = radianceSampleDirection(N, R, roughness);
    radianceDir.z = -radianceDir.z;
    vec3 radiance = textureLod(specularEnvironmentMap, radianceDir, radianceLevel).rgb * intensity;
    if (all(equal(irradiance, vec3(0.0))) && all(equal(radiance, vec3(0.0)))) {
        diffuse = vec3(0.0);
        specular = vec3(0.0);
        return;
    }
    vec3 F0Surface = mix(F0Dielectric, F0Metallic, metal);
    float so = clamp(dot(F0Surface, vec3(50.0 * 0.33)), 0.0, 1.0);
    float Ems = 1.0 - (fab.x + fab.y);
    vec3 dFss, dFms, dEdss, mFss, mFms, mEdss;
    computeMultiscatter(F0Dielectric, fab, Ems, so, dFss, dFms, dEdss);
    computeMultiscatter(F0Metallic, fab, Ems, so, mFss, mFms, mEdss);
    vec3 FssEss = mix(dFss, mFss, metal);
    vec3 FmsEms = mix(dFms, mFms, metal);
    vec3 kD = diffuseColor * dEdss;
    diffuse = (FmsEms + kD) * irradiance;
    specular = FssEss * radiance;
}

// Bevy atmosphere clamp_to_surface: at least 1 m above the planet.
vec3 atmosphereClampToSurface(vec3 position) {
    float minRadius = atmosphere.x + 1.0;
    float r = length(position);
    if (r < minRadius) {
        vec3 up = normalize(position);
        return up * minRadius;
    }
    return position;
}

// Bevy fast_acos_4.
float fastAcos4(float x) {
    float x1 = abs(x);
    float x2 = x1 * x1;
    float x3 = x2 * x1;
    float s;
    s = -0.2121144 * x1 + 1.5707288;
    s = 0.0742610 * x2 + s;
    s = -0.0187293 * x3 + s;
    s = sqrt(1.0 - x1) * s;
    return x >= 0.0 ? s : PI - s;
}

// Bevy calculate_visible_sun_ratio: the share of the light's disc above the horizon.
float visibleSunRatio(float r, float mu, float sunAngularSize) {
    float innerRadius = atmosphere.x;
    float horizonCos = -sqrt(1.0 - (innerRadius * innerRadius) / (r * r));
    float horizonAngle = fastAcos4(horizonCos);
    float sunZenithAngle = fastAcos4(mu);
    if (sunZenithAngle + sunAngularSize * 0.5 <= horizonAngle) {
        return 1.0;
    }
    if (sunZenithAngle - sunAngularSize * 0.5 >= horizonAngle) {
        return 0.0;
    }
    float d = (horizonAngle - sunZenithAngle) / (sunAngularSize * 0.5);
    float visibleRatio = 0.5 + d * 0.5;
    return clamp(visibleRatio, 0.0, 1.0);
}

// Bevy sample_transmittance_lut with transmittance_lut_r_mu_to_uv (Bruneton).
vec3 atmosphereTransmittanceAt(float r, float mu) {
    float inner = atmosphere.x;
    float outer = atmosphere.y;
    float H = sqrt(outer * outer - inner * inner);
    float rho = sqrt(max(r * r - inner * inner, 0.0));
    float positiveDiscriminant = max(r * r * (mu * mu - 1.0) + outer * outer, 0.0);
    float d = max(-r * mu + sqrt(positiveDiscriminant), 0.0);
    float dMin = outer - r;
    float dMax = rho + H;
    vec2 uv = vec2((d - dMin) / (dMax - dMin), rho / H);
    return textureLod(atmosphereTransmittance, uv, 0.0).rgb;
}

// Bevy directional_light (without the shadow): Burley diffuse and GGX specular with the
// multiscatter compensation, filtered by the sky's transmittance and the share of the disc
// above the horizon when there is a sky.
vec3 directionalLight(vec3 L, vec3 lightColor, float diskSize, vec3 N, vec3 V, float NdotV, float roughness,
    vec3 diffuseColor, vec3 F0, vec2 fab) {
    vec3 H = normalize(L + V);
    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float LdotH = clamp(dot(L, H), 0.0, 1.0);

    float f90 = 0.5 + 2.0 * roughness * LdotH * LdotH;
    float fd = F_Schlick(1.0, f90, NdotL) * F_Schlick(1.0, f90, NdotV) * (1.0 / PI);
    vec3 diffuse = diffuseColor * fd;

    float D = D_GGX(roughness, NdotH);
    float Vis = V_SmithGGXCorrelated(roughness, NdotV, NdotL);
    vec3 F = fresnelTerm(F0, LdotH);
    vec3 spec = (D * Vis) * F;
    spec *= 1.0 + F0 * (1.0 / (fab.x + fab.y) - 1.0);

    vec3 color = (diffuse + spec) * NdotL;
    color *= lightColor;
    if (atmosphere.z > 0.5) {
        vec3 P = atmosphereClampToSurface((worldToAtmosphere * vec4(vWorld, 1.0)).xyz);
        float r = length(P);
        float muLight = dot(L, normalize(P));
        color *= atmosphereTransmittanceAt(r, muLight) * visibleSunRatio(r, muLight, diskSize);
    }
    return color;
}

// ------------------------------------------------------------ point and spot lights

// Bevy's shadow_sampling.wesl constants ("determined by trial and error").
const float SPOT_SHADOW_TEXEL_SIZE = 0.0134277345;
const float POINT_SHADOW_SCALE = 0.003;
const float POINT_SHADOW_TEMPORAL_OFFSET_SCALE = 0.5;

// The D3D 8× MSAA sample positions and a unit Gaussian's weights at them.
const vec2 D3D_SAMPLE_POINT_POSITIONS[8] = vec2[8](
    vec2( 0.125, -0.375),
    vec2(-0.125,  0.375),
    vec2( 0.625,  0.125),
    vec2(-0.375, -0.625),
    vec2(-0.625,  0.625),
    vec2(-0.875, -0.125),
    vec2( 0.375,  0.875),
    vec2( 0.875, -0.875)
);
const float D3D_SAMPLE_POINT_COEFFS[8] = float[8](
    0.157112, 0.157112, 0.138651, 0.130251, 0.114946, 0.114946, 0.107982, 0.079001
);
// Jimenez 2014 spiral (Bevy utils::SPIRAL_OFFSET_*).
const vec2 SPIRAL_OFFSETS[8] = vec2[8](
    vec2(-0.7071,  0.7071),
    vec2(-0.0000, -0.8750),
    vec2( 0.5303,  0.5303),
    vec2(-0.6250, -0.0000),
    vec2( 0.3536, -0.3536),
    vec2(-0.0000,  0.3750),
    vec2(-0.1768, -0.1768),
    vec2( 0.1250,  0.0000)
);

// Bevy maths::orthonormalize (columns x, y, z).
mat3 orthonormalize(vec3 zBasis) {
    float s = zBasis.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + zBasis.z);
    float b = zBasis.x * zBasis.y * a;
    vec3 xBasis = vec3(1.0 + s * zBasis.x * zBasis.x * a, s * b, -s * zBasis.x);
    vec3 yBasis = vec3(b, s + zBasis.y * zBasis.y * a, -zBasis.y);
    return mat3(xBasis, yBasis, zBasis);
}

// Bevy interleaved_gradient_noise.
float interleavedGradientNoise(vec2 pixelCoordinates, uint frameIndex) {
    vec2 xy = pixelCoordinates + 5.588238 * float(frameIndex % 64u);
    return fract(52.9829189 * fract(0.06711056 * xy.x + 0.00583715 * xy.y));
}

// Bevy random_rotation_matrix, non-temporal (frame 1).
mat2 randomRotationMatrix(vec2 scale) {
    float randomAngle = 2.0 * PI * interleavedGradientNoise(scale, 1u);
    vec2 m = vec2(sin(randomAngle), cos(randomAngle));
    return mat2(m.y, -m.x, m.x, m.y);
}

// Bevy getDistanceAttenuation: inverse square with a smooth window at the light's range.
float getDistanceAttenuation(float distanceSquare, float inverseRangeSquared) {
    float factor = distanceSquare * inverseRangeSquared;
    float smoothFactor = clamp(1.0 - factor * factor, 0.0, 1.0);
    return smoothFactor * smoothFactor * 1.0 / max(distanceSquare, 0.0001);
}

float specularFixRemap(float a) {
    float invASq = (1.0 - a) * (1.0 - a);
    return 1.0 - invASq * invASq;
}

#if LIT_LOCAL_LIGHTS > 0
vec4 lightData(int light, int field) {
    return localLights[light * LIGHT_STRIDE + field];
}

// Bevy point_light (no clearcoat, anisotropy or light textures): Karis's representative-point
// sphere light for specular, Burley diffuse towards the centre.
vec3 pointLight(int light, vec3 P, vec3 N, vec3 V, vec3 R, float NdotV, float roughness,
    vec3 diffuseColor, vec3 F0, vec2 fab) {
    vec4 colorInverseSquareRange = lightData(light, 1);
    vec4 positionRadius = lightData(light, 2);
    vec3 lightToFrag = positionRadius.xyz - P;
    vec3 L = normalize(lightToFrag);
    float distanceSquare = dot(lightToFrag, lightToFrag);
    float distance = sqrt(distanceSquare);
    float rangeAttenuation = getDistanceAttenuation(distanceSquare, colorInverseSquareRange.w);
    float radius = positionRadius.w;
    float a = roughness;

    // compute_specular_layer_values_for_point_light.
    float LtFdotR = max(0.0001, dot(lightToFrag, R));
    vec3 centerToRay = LtFdotR * R - lightToFrag;
    vec3 closestPoint = lightToFrag
        + centerToRay * clamp(radius * inversesqrt(dot(centerToRay, centerToRay)), 0.0, 1.0);
    vec3 LSpec = closestPoint * inversesqrt(dot(closestPoint, closestPoint));
    float aPrime = clamp(a + radius / (2.0 * distance), 0.0, 1.0);

    vec3 HSpec = normalize(LSpec + V);
    float NdotLSpec = clamp(dot(N, LSpec), 0.0, 1.0);
    float NdotHSpec = clamp(dot(N, HSpec), 0.0, 1.0);
    float LdotHSpec = clamp(dot(LSpec, HSpec), 0.0, 1.0);
    float normalizationFactor = a / aPrime;
    float specularIntensity = normalizationFactor * normalizationFactor;
    float brdfRoughness = mix(a, aPrime, specularFixRemap(a));

    float D = D_GGX(brdfRoughness, NdotHSpec);
    float Vis = V_SmithGGXCorrelated(brdfRoughness, NdotV, NdotLSpec);
    vec3 F = fresnelTerm(F0, LdotHSpec);
    vec3 specularLight = (specularIntensity * D * Vis) * F;
    specularLight *= 1.0 + F0 * (1.0 / (fab.x + fab.y) - 1.0);
    // Sphere-light visibility (solid-angle attenuation).
    if (radius > 0.0) {
        float solidAngle = radius * radius / (distance * distance);
        specularLight *= clamp(NdotLSpec / max(NdotLSpec + solidAngle, 1e-4), 0.0, 1.0);
    }

    vec3 H = normalize(L + V);
    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    float LdotH = clamp(dot(L, H), 0.0, 1.0);
    float f90 = 0.5 + 2.0 * roughness * LdotH * LdotH;
    float fd = F_Schlick(1.0, f90, NdotL) * F_Schlick(1.0, f90, NdotV) * (1.0 / PI);
    vec3 diffuse = diffuseColor * fd;

    vec3 colorTimesNdotL = diffuse * NdotL + specularLight * NdotLSpec;
    return colorTimesNdotL * colorInverseSquareRange.rgb * rangeAttenuation;
}

// The spot axis, rebuilt from x, z and the sign of y like Bevy.
vec3 spotDirection(int light) {
    vec4 custom = lightData(light, 0);
    vec3 spotDir = vec3(custom.x, 0.0, custom.y);
    spotDir.y = sqrt(max(0.0, 1.0 - spotDir.x * spotDir.x - spotDir.z * spotDir.z));
    if (lightData(light, 4).w > 0.5) {
        spotDir.y = -spotDir.y;
    }
    return spotDir;
}

// Bevy spot_light: the point light times Filament's smooth cone falloff.
float spotAttenuation(int light, vec3 P) {
    vec4 custom = lightData(light, 0);
    vec3 lightToFrag = lightData(light, 2).xyz - P;
    float cd = dot(-spotDirection(light), normalize(lightToFrag));
    float attenuation = clamp(cd * custom.z + custom.w, 0.0, 1.0);
    return attenuation * attenuation;
}
#endif

#if LIT_POINT_SHADOWS > 0
float sampleCubeHardware(vec3 lightLocal, float depth, int cube) {
    vec4 p = vec4(lightLocal, depth);
#if LIT_POINT_SHADOWS > 1
    if (cube == 1) return texture(pointShadowMap1, p);
#endif
#if LIT_POINT_SHADOWS > 2
    if (cube == 2) return texture(pointShadowMap2, p);
#endif
#if LIT_POINT_SHADOWS > 3
    if (cube == 3) return texture(pointShadowMap3, p);
#endif
    return texture(pointShadowMap0, p);
}

// Bevy sample_shadow_cubemap_gaussian: a Gaussian over the D3D pattern on the plane facing the
// light.
float sampleCubeGaussian(vec3 lightLocal, float depth, float scale, float distanceToLight, int cube) {
    mat3 basis = orthonormalize(normalize(lightLocal)) * scale * distanceToLight;
    float sum = 0.0;
    for (int i = 0; i < 8; i++) {
        vec2 p = D3D_SAMPLE_POINT_POSITIONS[i];
        sum += sampleCubeHardware(lightLocal + p.x * basis[0] + p.y * basis[1], depth, cube)
            * D3D_SAMPLE_POINT_COEFFS[i];
    }
    return sum;
}

#ifdef LIT_SOFT_SHADOWS
float sampleCubeDepth(vec3 lightLocal, int cube) {
#if LIT_POINT_SHADOWS > 1
    if (cube == 1) return textureLod(pointShadowDepth1, lightLocal, 0.0).r;
#endif
#if LIT_POINT_SHADOWS > 2
    if (cube == 2) return textureLod(pointShadowDepth2, lightLocal, 0.0).r;
#endif
#if LIT_POINT_SHADOWS > 3
    if (cube == 3) return textureLod(pointShadowDepth3, lightLocal, 0.0).r;
#endif
    return textureLod(pointShadowDepth0, lightLocal, 0.0).r;
}

// Bevy sample_shadow_cubemap_jittered (non-temporal): the spiral, rotated per pixel.
float sampleCubeJittered(vec3 lightLocal, float depth, vec2 fragCoord, float scale, float distanceToLight, int cube) {
    mat2 rotation = randomRotationMatrix(fragCoord);
    mat3 basis = orthonormalize(normalize(lightLocal)) * scale * distanceToLight;
    float sum = 0.0;
    for (int i = 0; i < 8; i++) {
        vec2 p = rotation * SPIRAL_OFFSETS[i] * POINT_SHADOW_TEMPORAL_OFFSET_SCALE;
        sum += sampleCubeHardware(lightLocal + p.x * basis[0] + p.y * basis[1], depth, cube) * 0.125;
    }
    return sum;
}

// Bevy search_for_blockers_in_shadow_cubemap: mean depth of the occluding texels.
float searchCubeBlockers(vec3 lightLocal, float depth, float scale, float distanceToLight, int cube) {
    mat3 basis = orthonormalize(normalize(lightLocal)) * scale * distanceToLight;
    vec2 sum = vec2(0.0);
    for (int i = 0; i < 8; i++) {
        vec2 p = D3D_SAMPLE_POINT_POSITIONS[i];
        float sampledDepth = sampleCubeDepth(lightLocal + p.x * basis[0] + p.y * basis[1], cube);
        sum += sampledDepth >= depth ? vec2(sampledDepth, 1.0) : vec2(0.0);
    }
    if (sum.y == 0.0) {
        return 0.0;
    }
    return sum.x / sum.y;
}
#endif

// Bevy fetch_point_shadow.
float fetchPointShadow(int light, vec3 P, vec3 N, vec2 fragCoord) {
    vec4 custom = lightData(light, 0);
    vec3 position = lightData(light, 2).xyz;
    vec4 shadow = lightData(light, 3);
    vec3 surfaceToLight = position - P;
    vec3 surfaceToLightAbs = abs(surfaceToLight);
    float distanceToLight = max(surfaceToLightAbs.x, max(surfaceToLightAbs.y, surfaceToLightAbs.z));

    // The normal bias is per texel at 1 m; texels grow with the distance to the light.
    vec3 normalOffset = shadow.y * distanceToLight * N;
    vec3 depthOffset = shadow.x * normalize(surfaceToLight);
    vec3 offsetPosition = P + normalOffset + depthOffset;

    vec3 fragLs = offsetPosition - position;
    vec3 absPositionLs = abs(fragLs);
    float majorAxisMagnitude = max(absPositionLs.x, max(absPositionLs.y, absPositionLs.z));
    vec2 zw = -majorAxisMagnitude * custom.xy + custom.zw;
    float depth = zw.x / zw.y;

    // Cube maps are left-handed: z is flipped for the lookup.
    vec3 lightLocal = fragLs * vec3(1.0, 1.0, -1.0);
    int cube = int(lightData(light, 4).y + 0.5);
#ifdef LIT_SOFT_SHADOWS
    if (shadow.w > 0.0) {
        float lightSize = shadow.w;
        float zBlocker = searchCubeBlockers(lightLocal, depth, lightSize, distanceToLight, cube);
        float blurSize = max((zBlocker - depth) * lightSize / depth, 0.5);
        return sampleCubeJittered(lightLocal, depth, fragCoord, POINT_SHADOW_SCALE * blurSize, distanceToLight, cube);
    }
#endif
    if (gaussianFilter > 0.5) {
        return sampleCubeGaussian(lightLocal, depth, POINT_SHADOW_SCALE, distanceToLight, cube);
    }
    return sampleCubeHardware(lightLocal, depth, cube);
}
#endif

#if LIT_SPOT_SHADOWS > 0
#ifdef LIT_SOFT_SHADOWS
float sampleSpotDepth(vec2 uv, int layer) {
#if LIT_SPOT_SHADOWS > 1
    if (layer == 5) return textureLod(spotShadowDepth1, uv, 0.0).r;
#endif
#if LIT_SPOT_SHADOWS > 2
    if (layer == 6) return textureLod(spotShadowDepth2, uv, 0.0).r;
#endif
#if LIT_SPOT_SHADOWS > 3
    if (layer == 7) return textureLod(spotShadowDepth3, uv, 0.0).r;
#endif
    return textureLod(spotShadowDepth0, uv, 0.0).r;
}

// Bevy sample_shadow_map_jimenez_fourteen (non-temporal).
float sampleJimenez(vec2 lightLocal, float depth, int layer, vec2 fragCoord, float texelSize, float blurSize) {
    mat2 rotation = randomRotationMatrix(fragCoord);
    // Bevy's fudge factor (map(0.00390625, 0.022949219, 0.015, 0.035, texel_size)).
    float f = 0.015 + (texelSize - 0.00390625) * (0.035 - 0.015) / (0.022949219 - 0.00390625);
    float uvOffsetScale = f * blurSize / (texelSize * shadowMapSize);
    float sum = 0.0;
    for (int i = 0; i < 8; i++) {
        sum += sampleHardware(lightLocal + (rotation * SPIRAL_OFFSETS[i]) * uvOffsetScale, depth, layer);
    }
    return sum / 8.0;
}

// Bevy search_for_blockers_in_shadow_map.
float searchBlockers(vec2 lightLocal, float depth, int layer, float texelSize, float searchSize) {
    float uvOffsetScale = searchSize / (texelSize * shadowMapSize);
    vec2 sum = vec2(0.0);
    for (int i = 0; i < 8; i++) {
        float sampledDepth = sampleSpotDepth(lightLocal + D3D_SAMPLE_POINT_POSITIONS[i] * uvOffsetScale, layer);
        sum += sampledDepth >= depth ? vec2(sampledDepth, 1.0) : vec2(0.0);
    }
    if (sum.y == 0.0) {
        return 0.0;
    }
    return sum.x / sum.y;
}
#endif

// Bevy fetch_spot_shadow. GL textures put row 0 at the bottom, so v is not flipped.
float fetchSpotShadow(int light, vec3 P, vec3 N, vec2 fragCoord) {
    vec3 position = lightData(light, 2).xyz;
    vec4 shadow = lightData(light, 3);
    vec4 data = lightData(light, 4);
    vec3 surfaceToLight = position - P;
    // The view's z axis is the reverse of the spot direction.
    vec3 fwd = -spotDirection(light);
    float distanceToLight = dot(fwd, surfaceToLight);
    vec3 offsetPosition = -surfaceToLight
        + (shadow.x * normalize(surfaceToLight))
        + (N * shadow.y) * distanceToLight;
    // A rotation: multiplying from the left by the vector applies its transpose (inverse).
    vec3 projectedPosition = offsetPosition * orthonormalize(fwd);
    float fDivMinusZ = 1.0 / (data.x * -projectedPosition.z);
    vec2 shadowUv = projectedPosition.xy * fDivMinusZ * vec2(0.5, 0.5) + vec2(0.5, 0.5);
    float depth = shadow.z / -projectedPosition.z;

    int layer = int(data.y + 0.5);
#ifdef LIT_SOFT_SHADOWS
    if (shadow.w > 0.0) {
        float lightSize = shadow.w;
        float zBlocker = searchBlockers(shadowUv, depth, layer, SPOT_SHADOW_TEXEL_SIZE, lightSize);
        float blurSize = max((zBlocker - depth) * lightSize / depth, 0.5);
        return sampleJimenez(shadowUv, depth, layer, fragCoord, SPOT_SHADOW_TEXEL_SIZE, blurSize);
    }
#endif
    if (gaussianFilter > 0.5) {
        return sampleGaussian(shadowUv, depth, layer);
    }
    return sampleHardware(shadowUv, depth, layer);
}
#endif

// Every material input of a fragment (Bevy pbr_input_from_standard_material). All texture
// sampling happens here, before any alpha discard, in uniform control flow.
struct MaterialSample {
    vec4 baseColor;
    vec3 emissive;
    float metallic;
    float perceptualRoughness;
    float diffuseOcclusion;
    // Tangent-space normal in [-1, 1], when the material has a normal map.
    vec3 Nt;
    // A world-mapped normal map (render-engine#263): its tangential part in the world, the normal
    // part in Nt.z.
    vec3 Nw;
};

${samplingShading}
${wearShading}
${layeredShading}
MaterialSample sampleMaterial() {
#ifdef LIT_LAYERED
    // A layered surface (#393) reads its layers instead of the material's maps.
    return layeredSample();
#endif
    MaterialSample m;
    m.Nw = vec3(0.0);
#ifdef LIT_SAMPLING
    // render-engine sample_material_sampled (#263).
    SampledMaps maps = samplingMaps(vWorld, vNormal, vUv, false);
    // The maps on TEXCOORD_1 (#337) are baked onto unique UVs: read there as they are, outside
    // the sampling (render-engine sampling_uv1_maps).
#ifdef LIT_BASE_COLOR_UV1
    maps.base = LIT_SAMPLE(baseColorTexture, vUv1);
#endif
#ifdef LIT_EMISSIVE_UV1
    maps.emissive = LIT_SAMPLE(emissiveTexture, vUv1).rgb;
#endif
#ifdef LIT_METALLIC_ROUGHNESS_UV1
    maps.metallicRoughness = LIT_SAMPLE(metallicRoughnessTexture, vUv1).gb;
#endif
#ifdef LIT_OCCLUSION_UV1
    maps.occlusion = LIT_SAMPLE(occlusionTexture, vUv1).r;
#endif
#ifdef LIT_NORMAL_MAP_UV1
    maps.Nt = LIT_SAMPLE(normalMapTexture, vUv1).rgb * 2.0 - 1.0;
    maps.Nw = vec3(0.0);
#endif
    m.baseColor = vColor * baseColor * maps.base;
#ifdef LIT_SAMPLING_MACRO
    m.baseColor.rgb *= 1.0 + samplingParams[2].x * samplingFbm(vWorld.xz / samplingParams[1].w, samplingSeed + 999u);
#endif
    m.emissive = emissive;
#ifdef LIT_EMISSIVE_TEXTURE
    m.emissive *= maps.emissive;
#endif
    m.metallic = metallic;
    m.perceptualRoughness = perceptualRoughness;
#ifdef LIT_METALLIC_ROUGHNESS_TEXTURE
    m.perceptualRoughness *= maps.metallicRoughness.x;
    m.metallic *= maps.metallicRoughness.y;
#endif
    m.diffuseOcclusion = 1.0;
#ifdef LIT_OCCLUSION_TEXTURE
    m.diffuseOcclusion = maps.occlusion;
#endif
    m.Nt = maps.Nt;
    m.Nw = maps.Nw;
#ifndef LIT_NORMAL_MAP
    m.Nt = vec3(0.0, 0.0, 1.0);
#endif
#else
    // Bevy: vertex colour, times the material colour, times the texture.
    m.baseColor = vColor * baseColor;
#ifdef LIT_BASE_COLOR_TEXTURE
    m.baseColor *= LIT_SAMPLE(baseColorTexture, LIT_BASE_COLOR_UV);
#endif
    m.emissive = emissive;
#ifdef LIT_EMISSIVE_TEXTURE
    m.emissive *= LIT_SAMPLE(emissiveTexture, LIT_EMISSIVE_UV).rgb;
#endif
    m.metallic = metallic;
    m.perceptualRoughness = perceptualRoughness;
#ifdef LIT_METALLIC_ROUGHNESS_TEXTURE
    vec4 mr = LIT_SAMPLE(metallicRoughnessTexture, LIT_METALLIC_ROUGHNESS_UV);
    m.perceptualRoughness *= mr.g;
    m.metallic *= mr.b;
#endif
    m.diffuseOcclusion = 1.0;
#ifdef LIT_OCCLUSION_TEXTURE
    m.diffuseOcclusion = LIT_SAMPLE(occlusionTexture, LIT_OCCLUSION_UV).r;
#endif
    m.Nt = vec3(0.0, 0.0, 1.0);
#ifdef LIT_NORMAL_MAP
    m.Nt = LIT_SAMPLE(normalMapTexture, LIT_NORMAL_MAP_UV).rgb * 2.0 - 1.0;
#endif
#endif
#ifdef LIT_WEAR
    applyWear(m);
#endif
    return m;
}

#ifdef LIT_MICRO_SHADOWING
// Micro-shadowing (render-engine BakedOcclusion::micro_shadowing, #373; Chan 2018, Filament's
// computeMicroShadowing): a cavity of the occlusion map is a cone open to the sky with
// aperture = 1 / sqrt(1 - occlusion); a direct light at NdotL outside it is shadowed. 1 along the
// normal and where the map reads 1 (aperture 0).
float microShadowing(float NdotL, float aperture) {
    if (aperture <= 0.0) {
        return 1.0;
    }
    float s = clamp(NdotL * aperture, 0.0, 1.0);
    return s * s;
}
#endif

// Exposed radiance of a lit fragment with shading normal N; shadows are looked up with the
// interpolated vertex normal, as in Bevy.
vec3 litRadiance(vec3 worldNormal, vec3 N, MaterialSample m) {
    vec3 base = m.baseColor.rgb;
    float metal = m.metallic;
    float pr = m.perceptualRoughness;
    float roughness = perceptualRoughnessToRoughness(pr);
    vec3 V = normalize(cameraPosition - vWorld);
    float NdotV = max(dot(N, V), 0.0001);
#ifdef LIT_MICRO_SHADOWING
    float microAperture = m.diffuseOcclusion < 1.0 ? inversesqrt(1.0 - max(m.diffuseOcclusion, 0.0)) : 0.0;
#endif

#ifdef LIT_TRANSLUCENCY
    // Bevy's diffuse transmission (#274): a second Lambertian lobe facing away, thickness behind
    // the surface, lit by every light (shadowed from there), the ambient and the environment.
    float dt = translucency.x;
#ifdef LIT_IMPOSTOR
    // An impostor's texel (#388): the leaves' translucency, none on bark.
    dt *= litImpostorTranslucency;
#endif
    vec3 diffuseColor = base * (1.0 - metal) * (1.0 - dt);
    vec3 tColor = base * (1.0 - metal) * dt;
    vec3 tP = vWorld - worldNormal * translucency.y;
    vec3 transmitted = vec3(0.0);
#else
    vec3 diffuseColor = base * (1.0 - metal);
#endif
    vec3 f0Dielectric = vec3(0.16 * reflectance * reflectance);
    vec3 F0 = mix(f0Dielectric, base, metal);
    vec2 fab = F_AB(pr, NdotV);

    // Bevy's order: point lights, spot lights, then the sun.
    vec3 direct = vec3(0.0);
#if LIT_LOCAL_LIGHTS > 0
    vec3 R = reflect(-V, N);
    // The main pass renders upside down (Lighting.render), so these are wgpu's (y down).
    vec2 fragCoord = LIT_FRAG_COORD;
#endif
#if LIT_VARIABLE_LIGHTS
    int pointEnd = int(frameCounts.y);
    int localEnd = int(frameCounts.z);
#else
    const int pointEnd = LIT_POINT_LIGHTS;
    const int localEnd = LIT_LOCAL_LIGHTS;
#endif
#if LIT_POINT_LIGHTS > 0
    for (int i = 0; i < pointEnd; i++) {
        float shadow = 1.0;
#if LIT_POINT_SHADOWS > 0
        if (lightData(i, 4).z > 0.5) {
            shadow = fetchPointShadow(i, vWorld, worldNormal, fragCoord);
        }
#endif
        float pointShadow = shadow;
#ifdef LIT_MICRO_SHADOWING
        pointShadow *= microShadowing(dot(N, normalize(lightData(i, 2).xyz - vWorld)), microAperture);
#endif
        direct += pointLight(i, vWorld, N, V, R, NdotV, roughness, diffuseColor, F0, fab) * pointShadow;
#ifdef LIT_TRANSLUCENCY
        float tShadow = 1.0;
#if LIT_POINT_SHADOWS > 0
        if (lightData(i, 4).z > 0.5) {
            tShadow = fetchPointShadow(i, tP, -worldNormal, fragCoord);
        }
#endif
        transmitted += pointLight(i, tP, -N, -V, vec3(0.0), 1.0, 1.0, tColor, vec3(0.0), vec2(0.1)) * tShadow;
#endif
    }
#endif
#if LIT_SPOT_LIGHTS > 0
    for (int i = pointEnd; i < localEnd; i++) {
        float shadow = 1.0;
#if LIT_SPOT_SHADOWS > 0
        if (lightData(i, 4).z > 0.5) {
            shadow = fetchSpotShadow(i, vWorld, worldNormal, fragCoord);
        }
#endif
        float spotShadow = shadow;
#ifdef LIT_MICRO_SHADOWING
        spotShadow *= microShadowing(dot(N, normalize(lightData(i, 2).xyz - vWorld)), microAperture);
#endif
        direct += pointLight(i, vWorld, N, V, R, NdotV, roughness, diffuseColor, F0, fab)
            * spotAttenuation(i, vWorld) * spotShadow;
#ifdef LIT_TRANSLUCENCY
        float tShadow = 1.0;
#if LIT_SPOT_SHADOWS > 0
        if (lightData(i, 4).z > 0.5) {
            tShadow = fetchSpotShadow(i, tP, -worldNormal, fragCoord);
        }
#endif
        transmitted += pointLight(i, tP, -N, -V, vec3(0.0), 1.0, 1.0, tColor, vec3(0.0), vec2(0.1))
            * spotAttenuation(i, tP) * tShadow;
#endif
    }
#endif
    // Directional lights in Bevy's order: unshadowed first, then by spawn order (sun, moon).
    bool hasMoon = moonDirectionToLight.w > 0.5;
    bool moonFirst = atmosphere.w > 0.5;
    if (hasMoon && moonFirst) {
        direct += directionalLight(moonDirectionToLight.xyz, moonColor, disks.y, N, V, NdotV, roughness, diffuseColor, F0, fab)
#ifdef LIT_MICRO_SHADOWING
            * microShadowing(dot(N, moonDirectionToLight.xyz), microAperture)
#endif
            ;
#ifdef LIT_TRANSLUCENCY
        transmitted += directionalLight(moonDirectionToLight.xyz, moonColor, disks.y, -N, -V, 1.0, 1.0, tColor, vec3(0.0), vec2(0.1));
#endif
    }
    if (hasSun > 0.5) {
        float shadow = 1.0;
        if (sunShadows > 0.5) {
#ifdef LIT_GIVEN_SUN_SHADOW
            // Looked up once by the caller, shared with the transmitted lobe (grass blades).
            shadow = litSunShadow;
#else
            shadow = sunShadow(vWorld, worldNormal);
#endif
        }
        // Cloud shadows (#374): once, on the direct sun and its transmitted lobe alike.
        float clouds = 1.0;
        if (cloudShadowsOn()) {
#ifdef LIT_GIVEN_SUN_SHADOW
            clouds = litSunClouds;
#else
            clouds = cloudShadow(vWorld);
#endif
            shadow *= clouds;
        }
        vec3 sun = directionalLight(directionToLight, sunColor, disks.x, N, V, NdotV, roughness, diffuseColor, F0, fab);
#ifdef LIT_MICRO_SHADOWING
        sun *= microShadowing(dot(N, directionToLight), microAperture);
#endif
#ifdef LIT_FOLIAGE_VOLUME
        // In a crown (#342): the sun softened by its way through the crown, and the leaves' sheen
        // on the crown's normal (a GGX lobe without Fresnel or multiscatter), tinted by the
        // leaf's hue (its base colour over its largest channel).
        vec3 hue = base / max(max(base.r, base.g), max(base.b, 1e-4));
        sun = (sun + directionalLight(directionToLight, sunColor, disks.x, litVolumeNormal, V,
            max(dot(litVolumeNormal, V), 0.0001), perceptualRoughnessToRoughness(foliageVolume[3].w),
            vec3(0.0), vec3(1.0), vec2(1.0, 0.0)) * (foliageVolume[3].rgb * hue)) * exp(-litVolume.y);
#endif
        direct += sun * shadow;
#ifdef LIT_TRANSLUCENCY
        float tShadow = 1.0;
        if (sunShadows > 0.5) {
#ifdef LIT_GIVEN_SUN_SHADOW
            tShadow = litSunShadow;
#else
            tShadow = sunShadow(tP, -worldNormal);
#endif
        }
        if (cloudShadowsOn()) {
            tShadow *= clouds;
        }
        // The forward scatter (not Bevy's; 0 keeps its lobe).
        float scatter = 1.0;
        if (translucency.z > 0.0) {
            scatter += translucency.z
#ifdef LIT_IMPOSTOR
                * litImpostorTranslucency
#endif
                * pow(clamp(dot(-V, directionToLight), 0.0, 1.0), max(translucency.w, 1.0));
        }
#ifdef LIT_FOLIAGE_VOLUME
        // Through the crown (#342): the rim seen against the sun glows, the core does not.
        scatter *= exp(-litVolume.z);
#endif
        transmitted += directionalLight(directionToLight, sunColor, disks.x, -N, -V, 1.0, 1.0, tColor, vec3(0.0), vec2(0.1)) * (tShadow * scatter);
#endif
    }
    if (hasMoon && !moonFirst) {
        direct += directionalLight(moonDirectionToLight.xyz, moonColor, disks.y, N, V, NdotV, roughness, diffuseColor, F0, fab)
#ifdef LIT_MICRO_SHADOWING
            * microShadowing(dot(N, moonDirectionToLight.xyz), microAperture)
#endif
            ;
#ifdef LIT_TRANSLUCENCY
        transmitted += directionalLight(moonDirectionToLight.xyz, moonColor, disks.y, -N, -V, 1.0, 1.0, tColor, vec3(0.0), vec2(0.1));
#endif
    }
#ifdef LIT_FOLIAGE_VOLUME
    // A crown's interior (#342) takes a share of the indirect light, through the leaves too.
    float interior = 1.0 - litVolume.x;
#endif
#ifdef LIT_TRANSLUCENCY
    // Bevy ambient_light for the lobe (no specular, no occlusion), then the environment's
    // diffuse light through the back (F0 1, F_ab 0.1).
    vec3 tAmbient = envBrdfApprox(tColor, F_AB(1.0, 1.0)) * ambientColor;
#ifdef LIT_FOLIAGE_VOLUME
    tAmbient *= interior;
#endif
    transmitted += tAmbient;
    if (environment.z > 0.5) {
        vec3 tEnvDiffuse, tEnvSpecular;
        environmentMapLight(-N, V, pr, roughness, vec3(1.0), 0.0, vec3(1.0), vec3(0.0), vec2(0.1), tEnvDiffuse, tEnvSpecular);
#ifdef LIT_FOLIAGE_VOLUME
        tEnvDiffuse *= interior;
#endif
        transmitted += tEnvDiffuse * tColor;
    }
#endif

    vec3 diffuseAmbient = envBrdfApprox(diffuseColor, F_AB(1.0, NdotV));
    vec3 specularAmbient = envBrdfApprox(F0, fab);
    float specularOcclusion = clamp(dot(F0, vec3(50.0 * 0.33)), 0.0, 1.0);
    // Bevy's order: environment diffuse, environment specular, then the uniform ambient light.
    // The occlusion texture darkens the diffuse environment light and all of the ambient light.
    vec3 indirect = vec3(0.0);
    if (environment.z > 0.5) {
        vec3 envDiffuse, envSpecular;
        environmentMapLight(N, V, pr, roughness, diffuseColor, metal, f0Dielectric, base, fab, envDiffuse, envSpecular);
        indirect += envDiffuse * m.diffuseOcclusion;
#ifdef LIT_BAKED_SPECULAR_OCCLUSION
        // Baked occlusion (render-engine BakedOcclusion::specular_occlusion, #373): the occlusion
        // map occludes the specular environment light too (Lagarde and de Rousiers 2014, Bevy's
        // term for screen-space occlusion), against the unmapped normal.
        float geometricNdotV = max(dot(normalize(worldNormal), V), 0.0001);
        float visibility = m.diffuseOcclusion;
        envSpecular *= clamp(pow(geometricNdotV + visibility, exp2(-16.0 * roughness - 1.0)) - 1.0 + visibility, 0.0, 1.0);
#endif
        indirect += envSpecular;
    }
    indirect += (diffuseAmbient + specularAmbient * specularOcclusion) * ambientColor * m.diffuseOcclusion;
#ifdef LIT_FOLIAGE_VOLUME
    indirect *= interior;
#endif

#ifdef LIT_TRANSLUCENCY
    direct = transmitted + direct;
#endif
    // Emissive light is scaled by alpha and exposed like the rest (Bevy, emissive.a = 1).
    return exposure * (direct + indirect) + m.emissive * m.baseColor.a * exposure;
}

vec4 scatteringAdjustedFogColor(vec3 scattering) {
    vec4 glow = fogDirectionalLightColor;
    if (glow.a > 0.0) {
        return vec4(fogColor.rgb + scattering * glow.rgb * glow.a, fogColor.a);
    }
    return fogColor;
}

// Whether a fragment takes fog: the distance fog, the height fog (#279) or both.
bool fogOn() {
    return fogBi.w > 0.5 || heightFog.w > 0.5;
}

// render-engine height fog (#279, lit.wgsl's height fog section).
float exponentialHeightIntegral(float k, float h0, float h1, float len) {
    float x = k * (h1 - h0);
    if (abs(x) < 1e-3) {
        return len * exp(-k * 0.5 * (h0 + h1));
    }
    return len * (exp(-k * h0) - exp(-k * h1)) / x;
}

float heightLayerDepth(float y0, float y1, float len) {
    float density = heightFogColor.w;
    float h0 = y0 - heightFog.x;
    float h1 = y1 - heightFog.x;
    if (h0 <= 0.0 && h1 <= 0.0) {
        return density * len;
    }
    float below = 0.0;
    float above = len;
    float lo = h0;
    float hi = h1;
    if (h0 < 0.0) {
        float f = h0 / (h0 - h1);
        below = len * f;
        above = len * (1.0 - f);
        lo = 0.0;
    } else if (h1 < 0.0) {
        float f = h0 / (h0 - h1);
        below = len * (1.0 - f);
        above = len * f;
        hi = 0.0;
    }
    return density * (below + exponentialHeightIntegral(heightFog.y, lo, hi, above));
}

vec2 mistSlab(vec3 origin, vec3 dir, vec3 lo, vec3 hi, float len) {
    vec3 safe = mix(dir, vec3(1e-8), lessThan(abs(dir), vec3(1e-8)));
    vec3 a = (lo - origin) / safe;
    vec3 b = (hi - origin) / safe;
    vec3 near = min(a, b);
    vec3 far = max(a, b);
    return vec2(max(max(max(near.x, near.y), near.z), 0.0), min(min(min(far.x, far.y), far.z), len));
}

float mistDepth(int i, vec3 origin, vec3 dir, float len) {
    vec4 a = mist[3 * i];
    vec4 b = mist[3 * i + 1];
    if (b.w > 0.5) {
        float radius = b.x;
        vec3 to = a.xyz - origin;
        float tc = dot(to, dir);
        float b2 = dot(to, to) - tc * tc;
        float w2 = radius * radius - b2;
        if (w2 <= 0.0) {
            return 0.0;
        }
        float w = sqrt(w2);
        float s0 = max(0.0, tc - w) - tc;
        float s1 = min(len, tc + w) - tc;
        if (s1 <= s0) {
            return 0.0;
        }
        float r2 = radius * radius;
        return a.w * ((1.0 - b2 / r2) * (s1 - s0) - (s1 * s1 * s1 - s0 * s0 * s0) / (3.0 * r2));
    }
    vec4 c = mist[3 * i + 2];
    float edge = c.y;
    int steps = edge > 0.0 ? 2 : 1;
    float sum = 0.0;
    for (int j = 0; j < steps; j++) {
        float inset = edge > 0.0 ? edge * (float(j) + 0.5) / float(steps) : 0.0;
        vec3 lo = a.xyz + inset;
        vec3 hi = b.xyz - inset;
        if (any(greaterThanEqual(lo, hi))) {
            break;
        }
        vec2 t = mistSlab(origin, dir, lo, hi, len);
        if (t.y <= t.x) {
            break;
        }
        float y0 = origin.y + dir.y * t.x - a.y;
        float y1 = origin.y + dir.y * t.y - a.y;
        sum += exponentialHeightIntegral(c.x, y0, y1, t.y - t.x);
    }
    return a.w * sum / float(steps);
}

// render-engine sun_shadow_tap: one hardware tap of the cascade that holds world, offset like
// sampleCascade, without the Gaussian filter or the blend into the next cascade.
float sunShadowTap(vec3 world, vec3 normal) {
    float depth = -(viewMatrix * vec4(world, 1.0)).z;
    int count = int(shadowParams.w + 0.5);
    for (int i = 0; i < MAX_CASCADES; i++) {
        if (i < count && depth < cascadeParams[i].x) {
            vec3 offset = world + shadowParams.y * cascadeParams[i].y * normal + shadowParams.x * directionToLight;
            vec4 clip = cascadeClipFromWorld[i] * vec4(offset, 1.0);
            if (clip.w <= 0.0) {
                return 1.0;
            }
            vec3 ndc = clip.xyz / clip.w;
            if (any(lessThan(ndc.xy, vec2(-1.0))) || ndc.z < 0.0 || any(greaterThan(ndc, vec3(1.0)))) {
                return 1.0;
            }
            return sampleHardware(ndc.xy * 0.5 + 0.5, ndc.z, i);
        }
    }
    return 1.0;
}

vec3 applyHeightFog(vec3 inputColor, vec3 viewToWorld, float shadow) {
    float full = length(viewToWorld);
    if (full <= 0.0) {
        return inputColor;
    }
    vec3 dir = viewToWorld / full;
    float depth = heightLayerDepth(cameraPosition.y, cameraPosition.y + dir.y * full, full);
    int count = int(frameCounts.x + 0.5);
    for (int i = 0; i < count; i++) {
        depth += mistDepth(i, cameraPosition, dir, full);
    }
    float transmittance = exp(-depth);
    vec3 fog = heightFogColor.rgb;
    if (heightFogGlow.a > 0.0 && hasSun > 0.5) {
        float lobe = pow(max(dot(dir, directionToLight), 0.0), heightFog.z);
        fog += lobe * sunColor * exposure * shadow * heightFogGlow.rgb * heightFogGlow.a;
    }
    return inputColor * transmittance + fog * (1.0 - transmittance);
}

// Bevy apply_fog (one directional light) and the falloffs of fog.wesl, on the exposed colour,
// after the height fog (#279).
vec3 applyFog(vec3 fragmentColor, vec3 world) {
    vec3 viewToWorld = world - cameraPosition;
    float distance = length(viewToWorld);

    // Bevy's filtered lookup with the distance fog's glow, one hardware tap for the height fog's
    // alone, none where its lobe is negligible (#279).
    float shadow = 1.0;
    if (hasSun > 0.5 && sunShadows > 0.5) {
        // Bevy approximates the surface normal by the direction to the camera here.
        if (fogDirectionalLightColor.a > 0.0) {
            shadow = sunShadow(world, normalize(-viewToWorld));
        } else if (heightFogGlow.a > 0.0 && heightFog.w > 0.5
            && pow(max(dot(viewToWorld / distance, directionToLight), 0.0), heightFog.z) >= 0.002) {
            shadow = sunShadowTap(world, normalize(-viewToWorld));
        }
    }
    vec3 inputColor = fragmentColor;
    if (heightFog.w > 0.5) {
        inputColor = applyHeightFog(inputColor, viewToWorld, shadow);
    }
    if (fogBi.w < 0.5) {
        return inputColor;
    }

    vec3 scattering = vec3(0.0);
    if (fogDirectionalLightColor.a > 0.0 && hasSun > 0.5) {
        vec3 contribution = pow(max(dot(viewToWorld / distance, directionToLight), 0.0), fogBe.w) * sunColor * exposure;
        scattering += contribution * shadow;
    }

    vec4 color = scatteringAdjustedFogColor(scattering);
    int mode = int(fogBi.w + 0.5);
    if (mode == 1) {
        float start = fogBe.x;
        float end = fogBe.y;
        color.a *= 1.0 - clamp((end - distance) / (end - start), 0.0, 1.0);
        return mix(inputColor, color.rgb, color.a);
    } else if (mode == 2) {
        color.a *= 1.0 - 1.0 / exp(distance * fogBe.x);
        return mix(inputColor, color.rgb, color.a);
    } else if (mode == 3) {
        float dd = distance * fogBe.x;
        color.a *= 1.0 - 1.0 / exp(dd * dd);
        return mix(inputColor, color.rgb, color.a);
    }
    vec3 extinctionFactor = 1.0 - 1.0 / exp(distance * fogBe.xyz);
    vec3 inscatteringFactor = 1.0 - 1.0 / exp(distance * fogBi.xyz);
    return inputColor * (1.0 - extinctionFactor * color.a) + color.rgb * inscatteringFactor * color.a;
}

`;

export const litShading: string = litPrelude + litFragmentInputs + litMaterialUniforms + litLighting;

export const litFragment: string = /* glsl */ `${litShading}
${surfaceDetailShading}
${foliageVolumeShading}
${impostorShading}
#ifdef LIT_SPECULAR_AA
// render-engine specular_anti_aliasing_roughness (#264, Kaplanyan et al. 2016 as Filament filters
// normals): the shading normal's variance across the pixel widens the GGX lobe; never lowers the
// roughness, and leaves it where the normal does not change.
uniform vec2 specularAntiAliasing;
float specularAntiAliasingRoughness(float perceptualRoughness, vec3 N) {
    vec3 du = dFdx(N);
    vec3 dv = dFdy(N);
    float variance = specularAntiAliasing.x * (dot(du, du) + dot(dv, dv));
    float kernel = min(2.0 * variance, specularAntiAliasing.y);
    float alpha = perceptualRoughness * perceptualRoughness;
    float filtered = max(sqrt(sqrt(min(alpha * alpha + kernel, 1.0))), perceptualRoughness);
    return kernel > 0.0 ? filtered : perceptualRoughness;
}
#endif
// Bevy pbr_fragment + apply_pbr_lighting + main_pass_post_lighting_processing, with
// alpha_discard for masked materials. Front faces follow three's winding, which flips for
// mirroring model matrices (Bevy's winding_corrected_front_facing).
void main() {
#ifdef LIT_DEPTH_MAP
    // Parallax mapping (render-engine parallaxed, #362): the UVs every texture below reads.
    litParallax();
#ifdef LIT_PARALLAX_DEPTH_OFFSET
    // Its pixel depth offset (#382): the depth where the view ray met the depth map.
    gl_FragDepth = litOffsetDepth();
#endif
#endif
#ifdef LIT_CARD_FADE
    // The edge-on card fade (#299, render-engine card_fade): 1 while the card's face (the
    // triangle's own, from screen derivatives: foliage kits bend the authored normals out of the
    // crown) turns to the camera by more than cardFade.x, 0 below cardFade.y.
    float fade = smoothstep(cardFade.y, cardFade.x, abs(dot(normalize(cross(dFdx(vWorld), dFdy(vWorld))), normalize(cameraPosition - vWorld))));
#endif
#ifdef LIT_IMPOSTOR
    // An octahedral impostor (#388): its atlas's frames blended at the surface they find.
    MaterialSample m = impostorMaterial();
#else
#ifdef LIT_LAYERED
    litLayeredNormal = layeredBaseNormal();
#endif
    MaterialSample m = sampleMaterial();
#endif
#if defined(LIT_ALPHA_MASK)
#ifdef LIT_CARD_FADE
    // An edge-on card erodes.
    m.baseColor.a *= fade;
#endif
    if (m.baseColor.a < alphaCutoff) {
        discard;
    }
    m.baseColor.a = 1.0;
#elif defined(LIT_ALPHA_TO_COVERAGE)
    // Alpha-to-coverage (#276, Bevy ALPHA_TO_COVERAGE): the alpha sharpened around the cutoff
    // sets the fragment's coverage of the multisampled target; nothing is discarded.
    m.baseColor.a = (m.baseColor.a - alphaCutoff) / max(fwidth(m.baseColor.a), 0.0001) + 0.5;
#ifdef LIT_CARD_FADE
    // An edge-on card covers fewer samples.
    m.baseColor.a = min(m.baseColor.a, 1.0) * fade;
#endif
#ifdef LIT_TAA
    // Under temporal anti-aliasing the main pass is single-sampled (#360): the fragment stays with
    // the probability its coverage would have had, against a noise that moves every frame, so the
    // history averages its edges (render-engine taa_keeps).
    if (!(m.baseColor.a > litDitherNoise(gl_FragCoord.xy))) {
        discard;
    }
    m.baseColor.a = 1.0;
#else
    // No coverage writes nothing: skip its shading.
    if (m.baseColor.a <= 0.0) {
        discard;
    }
#endif
#elif !defined(LIT_ALPHA_BLEND)
    m.baseColor.a = 1.0;
#endif
#if defined(LIT_INSTANCE_FADE) && defined(LIT_ALPHA_BLEND)
    // A fading blended instance fades its alpha (#277).
    m.baseColor.a *= abs(vFade);
#elif defined(LIT_INSTANCE_FADE)
    if (fadedOut(vFade)) {
        discard;
    }
#endif
    bool hasTangents = vHasTangents > 0.5;
    // A layered surface's base (#609, layeredBaseNormal) stands in for the vertex normal.
#ifdef LIT_LAYERED
    vec3 vertexNormal = litLayeredNormal;
#else
    vec3 vertexNormal = vNormal;
#endif
    vec3 worldNormal = vertexNormal;
#ifdef LIT_IMPOSTOR
    worldNormal = litImpostorNormal;
#endif
#if defined(LIT_DOUBLE_SIDED) && defined(LIT_BACK_FACE_MIRROR)
    // Mirrored back faces (#278): the vertex normal reflected through the face's plane, its
    // geometric normal from the position's screen derivatives; a normal map applies unchanged.
    vec3 faceNormal = cross(dFdx(vWorld), dFdy(vWorld));
    float faceLength2 = dot(faceNormal, faceNormal);
    if (!gl_FrontFacing && faceLength2 > 0.0) {
        worldNormal = vertexNormal - (2.0 * dot(vertexNormal, faceNormal) / faceLength2) * faceNormal;
    }
#elif defined(LIT_DOUBLE_SIDED) && defined(LIT_BACK_FACE_KEEP)
    // Kept back faces (#278): the authored normal and normal map as on the front.
#elif defined(LIT_DOUBLE_SIDED) && ((defined(LIT_SAMPLING_WORLD) && !defined(LIT_NORMAL_MAP_UV1)) || defined(LIT_LAYERED))
    // A world-mapped material (#263) or a layered surface (#393) flips it too and keeps its
    // tangential part; not one whose normal map is on TEXCOORD_1 (#337), which is the mesh's own.
    if (!gl_FrontFacing) {
        worldNormal = -worldNormal;
    }
#elif defined(LIT_DOUBLE_SIDED) && !defined(LIT_NORMAL_MAP)
    // Bevy prepare_world_normal: back faces flip the normal, unless the mesh has tangents or the
    // material a normal map (then the normal map flips it).
    if (!gl_FrontFacing && !hasTangents) {
        worldNormal = -worldNormal;
    }
#endif

    vec4 color;
#ifdef LIT_UNLIT
    color = m.baseColor;
#else
    vec3 N = normalize(worldNormal);
#if (defined(LIT_NORMAL_MAP) && defined(LIT_SAMPLING_WORLD) && !defined(LIT_NORMAL_MAP_UV1)) || defined(LIT_LAYERED)
    // A world-mapped normal map (#263) or a layered surface's layers (#393).
    N = normalize(m.Nw + m.Nt.z * worldNormal);
#elif defined(LIT_OBJECT_NORMAL_MAP)
    // An object-space normal map (render-engine object_space_normal, #329): the map's local normal
    // through the object's normal matrix; a flipped back face turns it, a mirrored one mirrors it
    // through the plane the vertex normal was mirrored through.
    N = normalize(vObjectNormal * m.Nt);
#if defined(LIT_DOUBLE_SIDED) && !defined(LIT_BACK_FACE_KEEP) && !defined(LIT_BACK_FACE_MIRROR)
    if (!gl_FrontFacing) {
        N = -N;
    }
#elif defined(LIT_DOUBLE_SIDED) && defined(LIT_BACK_FACE_MIRROR)
    vec3 mirrored = vNormal - worldNormal;
    if (dot(mirrored, mirrored) > 1e-8) {
        vec3 f = normalize(mirrored);
        N -= 2.0 * dot(N, f) * f;
    }
#endif
#elif defined(LIT_NORMAL_MAP)
    if (hasTangents) {
        // Bevy calculate_tbn_mikktspace + apply_normal_mapping: no renormalisation or
        // Gram-Schmidt before the map is applied.
        vec3 T = vTangent.xyz;
        vec3 B = vTangent.w * cross(worldNormal, T);
        vec3 Nt = m.Nt;
#if defined(LIT_DOUBLE_SIDED) && !defined(LIT_BACK_FACE_KEEP) && !defined(LIT_BACK_FACE_MIRROR)
        if (!gl_FrontFacing) {
            Nt = -Nt;
        }
#endif
        N = normalize(Nt.x * T + Nt.y * B + Nt.z * worldNormal);
    }
#endif
#ifdef LIT_FOLIAGE_VOLUME
    // The crown's volume (render-engine foliage_volume, #342): its normal under the map's detail,
    // and its light for litRadiance.
    N = foliageVolumeShade(N, worldNormal);
#endif
#ifdef LIT_SURFACE_DETAIL
    // Detail normals, moss and wetness (render-engine surface_detail, #314); flipTangentSpace: a flipped
    // back face, whose tangent-space normals turn (render-engine's flip_tangent_space).
#if defined(LIT_DOUBLE_SIDED) && !defined(LIT_BACK_FACE_KEEP) && !defined(LIT_BACK_FACE_MIRROR)
    bool flipTangentSpace = !gl_FrontFacing;
#else
    bool flipTangentSpace = false;
#endif
    N = surfaceDetail(m, N, worldNormal, flipTangentSpace);
#endif
#ifdef LIT_SPECULAR_AA
    m.perceptualRoughness = specularAntiAliasingRoughness(m.perceptualRoughness, N);
#endif
    color = vec4(litRadiance(worldNormal, N, m), m.baseColor.a);
#endif
    if (fogOn()) {
        color.rgb = applyFog(color.rgb, vWorld);
    }
    fragColor = color;
#ifdef LIT_MOTION
#ifdef LIT_PARALLAX_DEPTH_OFFSET
    // The relief's point moves with the mesh (render-engine shifted_motion, #382).
    litMotion = vec4(litMotionBetween(vWorld + litParallaxShift, vPreviousWorld + litParallaxShift), 0.0, 0.0);
#else
    litMotion = vec4(litMotionVector(), 0.0, 0.0);
#endif
#endif
}
`;

// WaterMaterial's fragment stage (render-engine `water.wgsl`, #200): a water surface shaded with
// the lit pass's lights, shadows, environment and fog over the opaque scene behind it, which it
// composites itself. Lighting draws it after the opaque draws and the sky, before the blended
// ones, reading their resolved depth (sceneDepth) and colour (sceneColor). Not a Bevy term.
export const waterFragment: string = /* glsl */ `${litShading}
// The opaque scene behind the surface, resolved (Lighting.render; sceneDepth is in the frame's
// textures), and three's depth-to-view-distance terms (the projection's elements 10 and 14).
uniform highp sampler2D sceneDepth;
uniform highp sampler2D sceneColor;
uniform vec2 sceneDepthToDistance;
// xyz absorption (1/m), w ripple strength; rgb scattering albedo, w ripple drift (m/s); xy current
// (m/s), z ripple scale (m), w 1 when the current follows TEXCOORD_0; x fallback depth (m),
// y refraction, z 1 when the vertex colour holds the local current and foam (#229), w foam width
// (m); x wave slope, y longest wavelength (m), zw wave direction (zero: downstream); x foam,
// y foam depth (m), z caustics, w caustic cell (m).
uniform vec4 waterAbsorption;
uniform vec4 waterScattering;
uniform vec4 waterFlow;
uniform vec4 waterParams;
uniform vec4 waterWaves;
uniform vec4 waterEffects;
uniform vec3 waterGlow;
// A film's bubbles, their size (m), marbling and sheen.
uniform vec4 waterLiquid;

#define WATER_F0 0.02
#define WATER_FILM_GAP 0.05
#define WATER_SMALL_SCALE 0.31
// Lighting.waterEffects bits (waterEffects in the frame block).
#define WATER_LOCAL_FLOW 1u
#define WATER_WAVES 2u
#define WATER_FOAM 4u
#define WATER_CAUSTICS 8u
#define WATER_GRAVITY 9.81
#define WATER_TENSION 7.28e-5
#define WATER_IOR 1.333
#define WATER_FOAM_ALBEDO 0.7
#define WATER_FOAM_ROUGHNESS 0.85
#define WATER_CAUSTIC_MEAN 0.163

// A unit gradient per lattice cell (the same integer hash as water.wgsl's).
vec2 waterHash(ivec2 cell) {
    uvec2 c = uvec2(cell & ivec2(255));
    uint n = (c.x * 1597334677u) ^ (c.y * 3812015801u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = n ^ (n >> 13u);
    float angle = float(n >> 8u) * (6.283185307 / 16777216.0);
    return vec2(cos(angle), sin(angle));
}

// 2D gradient noise with a quintic fade: its value (x) and gradient (yz).
vec3 waterNoise(vec2 q) {
    ivec2 i = ivec2(floor(q));
    vec2 f = q - floor(q);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    vec2 ga = waterHash(i);
    vec2 gb = waterHash(i + ivec2(1, 0));
    vec2 gc = waterHash(i + ivec2(0, 1));
    vec2 gd = waterHash(i + ivec2(1, 1));
    float va = dot(ga, f);
    float vb = dot(gb, f - vec2(1.0, 0.0));
    float vc = dot(gc, f - vec2(0.0, 1.0));
    float vd = dot(gd, f - vec2(1.0, 1.0));
    float value = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
    vec2 gradient = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd)
        + du * (u.yx * (va - vb - vc + vd) + vec2(vb, vc) - va);
    return vec3(value, gradient);
}

bool waterEffect(uint bit) {
    return (uint(waterEffectBits + 0.5) & bit) != 0u;
}

// The two ripple scales' height gradient, the larger at x1 and the smaller at x2.
vec2 waterRipplePair(vec2 x1, vec2 x2, vec2 fade) {
    float large = waterFlow.z;
    float small = large * WATER_SMALL_SCALE;
    mat2 turn = mat2(0.8, 0.6, -0.6, 0.8);
    vec2 g1 = waterNoise(x1 / large).yz * (0.6 * fade.x);
    vec2 g2 = transpose(turn) * waterNoise(turn * x2 / small).yz * (0.4 * fade.y);
    return g1 + g2;
}

float waterFlowCycle() {
    return clamp(0.4 * waterFlow.z / max(length(waterFlow.xy), 0.05), 0.25, 8.0);
}

// The ripples' height gradient in the flow plane (xy) and the share filtered out (z); a uniform
// current (speed < 0) translates them, a local one moves them by a flow map (water.wgsl).
vec3 waterRipples(vec2 p, float t, float footprint, float speed) {
    float strength = waterAbsorption.w;
    float drift = waterScattering.w;
    vec2 flow = waterFlow.xy;
    float large = waterFlow.z;
    float small = large * WATER_SMALL_SCALE;
    vec2 d1 = drift * vec2(0.8, 0.6);
    vec2 d2 = drift * vec2(-0.6, 0.8);
    vec2 fade = vec2(
        1.0 - smoothstep(0.12, 0.35, footprint / large),
        1.0 - smoothstep(0.12, 0.35, footprint / small));
    float lost = 0.6 * (1.0 - fade.x) + 0.4 * (1.0 - fade.y);
    vec2 g;
    if (speed < 0.0) {
        g = waterRipplePair(p - (flow + d1) * t, p - (flow * 1.15 + d2) * t, fade);
    } else {
        vec2 v = flow * speed;
        float cycle = waterFlowCycle();
        float phase = t / cycle + 0.7 * waterNoise(p / (3.0 * large)).x;
        float pa = fract(phase);
        float pb = fract(phase + 0.5);
        float wa = 1.0 - abs(2.0 * pa - 1.0);
        float moving = clamp(length(v) / 0.05, 0.0, 1.0);
        vec2 jump = vec2(0.37, 0.61) * large * moving;
        vec2 ja = jump * floor(phase);
        vec2 jb = jump * floor(phase + 0.5) + vec2(0.5, 0.5) * large * moving;
        vec2 ga = waterRipplePair(p - d1 * t - v * (pa * cycle) - ja, p - d2 * t - v * (1.15 * pa * cycle) - ja, fade);
        vec2 gb = waterRipplePair(p - d1 * t - v * (pb * cycle) - jb, p - d2 * t - v * (1.15 * pb * cycle) - jb, fade);
        g = wa * ga + (1.0 - wa) * gb;
    }
    return vec3(g * strength, lost);
}

// Small directional waves: four capillary-gravity wavelets (water.wgsl's water_waves).
vec3 waterWavelets(vec2 p, float t, float footprint) {
    float slope = waterWaves.x;
    float length0 = waterWaves.y;
    vec2 dir = waterWaves.zw;
    if (dot(dir, dir) < 1e-6) {
        vec2 flow = waterFlow.xy;
        dir = dot(flow, flow) > 1e-8 ? normalize(flow) : vec2(1.0, 0.0);
    }
    vec2 side = vec2(-dir.y, dir.x);
    vec2 x = p - waterFlow.xy * t;
    vec3 warp = waterNoise(x / (2.0 * length0));
    vec2 warpGradient = 2.2 * warp.yz / (2.0 * length0);
    float spread[4] = float[4](-0.45, 0.3, -0.15, 0.5);
    float ratio[4] = float[4](1.0, 0.71, 0.53, 0.37);
    float weight[4] = float[4](0.4, 0.3, 0.2, 0.1);
    vec2 g = vec2(0.0);
    float lost = 0.0;
    for (int i = 0; i < 4; i++) {
        float wavelength = length0 * ratio[i];
        float k = 6.283185307 / wavelength;
        float omega = sqrt(WATER_GRAVITY * k + WATER_TENSION * k * k * k);
        vec2 d = dir * cos(spread[i]) + side * sin(spread[i]);
        float phase = k * dot(d, x) - omega * t + 2.2 * warp.x + 1.7 * float(i);
        float fade = 1.0 - smoothstep(0.12, 0.35, footprint / wavelength);
        float amplitude = slope * weight[i] * fade / k;
        g += amplitude * cos(phase) * (k * d + warpGradient);
        lost += weight[i] * (1.0 - fade);
    }
    return vec3(g, lost * slope);
}

// Foam's coverage: a broken band along shores and stones (water.wgsl's water_foam).
float waterFoam(vec2 p, float t, float footprint, float depth, float reach, vec2 v, float allow) {
    float fast = mix(1.0, 1.6, clamp(length(v) / 0.8, 0.0, 1.0));
    float shore = (1.0 - smoothstep(0.0, waterEffects.y * fast, depth))
        * (1.0 - smoothstep(0.0, waterParams.w * fast, reach));
    float cell = 0.6 * waterFlow.z;
    vec2 x = p - (waterFlow.xy + waterScattering.w * vec2(0.8, 0.6)) * t;
    mat2 turn = mat2(0.8, 0.6, -0.6, 0.8);
    float n1 = waterNoise(x / cell).x;
    float n2 = waterNoise(turn * x / (0.3 * cell)).x;
    float breakup = clamp(0.5 + 1.4 * n1 + 0.6 * n2, 0.0, 1.0);
    float near = smoothstep(0.3, 0.75, shore * breakup);
    float far = 0.4 * shore * shore;
    float sharp = 1.0 - smoothstep(0.15, 0.5, footprint / cell);
    return clamp(waterEffects.x * allow * mix(far, near, sharp), 0.0, 1.0);
}

// How far along the surface the water is from where it meets the bed (water_foam_reach).
float waterFoamReach(float depth, float ddx, float ddy, vec3 dpdx, vec3 dpdy) {
    float slope = max(abs(ddx) / max(length(dpdx), 1e-5), abs(ddy) / max(length(dpdy), 1e-5));
    return depth / max(slope, 0.02);
}

// The caustic network (water_caustic_lines): 0 to 1, WATER_CAUSTIC_MEAN on average.
float waterCausticLines(vec2 c, float t, float footprint) {
    float cell = waterEffects.w;
    vec2 flow = waterFlow.xy;
    float wobble = 0.25 * cell;
    mat2 turn = mat2(0.8, 0.6, -0.6, 0.8);
    float a = waterNoise((c - (flow + wobble * vec2(0.8, 0.6)) * t) / cell).x;
    float b = waterNoise(turn * (c - (flow * 1.1 + wobble * vec2(-0.6, 0.8)) * t) / (0.83 * cell)).x;
    float line = 1.0 - smoothstep(0.0, 0.13, abs(a + b));
    float sharp = 1.0 - smoothstep(0.1, 0.4, footprint / cell);
    return mix(WATER_CAUSTIC_MEAN, line, sharp);
}

// ---- thick liquids: a film's bubbles, marbling and sheen (water.wgsl's liquid_*)
vec4 liquidHash(ivec3 cell) {
    uvec3 c = uvec3(cell);
    uint n = (c.x * 1597334677u) ^ (c.y * 3812015801u) ^ (c.z * 2798796415u);
    n = (n ^ (n >> 16u)) * 2246822519u;
    n = n ^ (n >> 13u);
    uint m = n * 3266489917u;
    m = m ^ (m >> 16u);
    return vec4(float(n & 65535u), float(n >> 16u), float(m & 65535u), float(m >> 16u)) / 65535.0;
}

float liquidNoise(vec3 q) {
    ivec3 i = ivec3(floor(q));
    vec3 f = q - floor(q);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float value = 0.0;
    for (int k = 0; k < 8; k++) {
        ivec3 corner = ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        vec3 w = mix(1.0 - u, u, vec3(corner));
        value += w.x * w.y * w.z * liquidHash(i + corner).x;
    }
    return value;
}

float liquidSwirl(vec3 at, float t, float scale) {
    vec3 q = at / scale;
    float slow = 0.05 * t;
    vec3 fold = vec3(
        liquidNoise(0.8 * q + vec3(slow, 3.1, 7.7)),
        liquidNoise(0.8 * q + vec3(11.3, slow, 5.9)),
        liquidNoise(0.8 * q + vec3(19.7, 2.3, -slow)));
    return liquidNoise(q + 3.0 * fold);
}

float liquidMarble(vec3 at, float t, float blur) {
    float scale = waterFlow.z;
    float vein = 1.0 - abs(2.0 * liquidSwirl(at, t, scale) - 1.0);
    float sharp = 1.0 - smoothstep(0.3, 1.0, blur / scale);
    return mix(1.0, 0.3 + 1.5 * smoothstep(0.45, 1.0, vein), waterLiquid.z * sharp);
}

// The bubble at a point: its dome (xyz) in dome, its rim (x) and skin (y) returned.
vec2 liquidBubble(vec3 at, vec3 normal, float t, float size, float share, out vec3 dome) {
    dome = vec3(0.0);
    vec2 shell = vec2(0.0);
    vec3 q = at / size;
    ivec3 base = ivec3(floor(q - 0.5));
    float nearest = 1.0;
    for (int k = 0; k < 8; k++) {
        ivec3 cell = base + ivec3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        vec4 own = liquidHash(cell);
        float life = t * (0.35 + 0.45 * own.x) + 8.0 * own.y;
        vec4 now = liquidHash(cell + ivec3(57, 113, 29) * int(floor(life)));
        if (now.w > share) {
            continue;
        }
        float phase = fract(life);
        vec3 middle = vec3(cell) + 0.5 + 0.45 * (now.xyz - 0.5);
        float radius = max(0.5 * (0.4 + 0.6 * own.z) * sqrt(min(phase / 0.8, 1.0)), 1e-3);
        vec3 off = q - middle;
        float d = length(off) / radius;
        if (d >= nearest) {
            continue;
        }
        nearest = d;
        float whole = 1.0 - smoothstep(0.8, 0.84, phase);
        float left = 1.0 - smoothstep(0.84, 1.0, phase);
        vec3 along = off - normal * dot(off, normal);
        dome = along / radius * d * d * mix(0.4 * left, 1.0, whole) * (1.0 - smoothstep(0.94, 1.0, d));
        shell = vec2(
            smoothstep(0.66, 0.92, d) * (1.0 - smoothstep(0.92, 1.0, d)) * left,
            (1.0 - smoothstep(0.7, 0.95, d)) * whole);
    }
    return shell;
}

vec3 liquidSheen(vec3 at, float t, float NdotV) {
    float scale = 1.4 * waterFlow.z;
    float thick = liquidSwirl(at, 1.6 * t, scale);
    float patches = smoothstep(0.38, 0.75, liquidNoise(at / (2.2 * scale) + vec3(5.3, 0.03 * t, 1.9)));
    float way = (0.2 + 2.6 * thick) * (0.55 + 0.45 * NdotV);
    vec3 bands = 0.5 - 0.5 * cos(6.283185307 * way / vec3(0.65, 0.53, 0.44));
    vec3 hue = bands - min(bands.r, min(bands.g, bands.b));
    return patches * exp(-0.35 * way) * hue * (0.35 + 0.65 * (1.0 - NdotV));
}

// three's depth as view distance (soft particles' formula); the sky (cleared to 1) is infinitely far.
float waterViewDistance(float depth) {
    return sceneDepthToDistance.y / (depth * 2.0 - 1.0 + sceneDepthToDistance.x);
}

void main() {
    // Screen derivatives first, in uniform control flow.
    vec2 p = waterFlow.w > 0.5 ? vUv : vWorld.xz;
    vec3 dpdx = dFdx(vWorld);
    vec3 dpdy = dFdy(vWorld);
    vec2 dqdx = dFdx(p);
    vec2 dqdy = dFdy(p);

    vec3 worldNormal = normalize(vNormal);
#ifdef LIT_DOUBLE_SIDED
    if (!gl_FrontFacing) {
        worldNormal = -worldNormal;
    }
#endif
    // Mikkelsen's surface gradient of the flow coordinates from screen derivatives.
    vec3 r1 = cross(dpdy, worldNormal);
    vec3 r2 = cross(worldNormal, dpdx);
    float det = dot(dpdx, r1);
    float invDet = abs(det) > 1e-12 ? 1.0 / det : 0.0;
    vec3 gradU = (r1 * dqdx.x + r2 * dqdy.x) * invDet;
    vec3 gradV = (r1 * dqdx.y + r2 * dqdy.y) * invDet;
    float footprint = max(length(dqdx), length(dqdy));

    // The per-vertex inputs (vertexInputs): r the local current's factor, g the foam allowed.
    int inputs = int(waterParams.z + 0.5);
    bool vertexInputs = (inputs & 1) != 0;
    // The surface of a moving body of liquid (vertexThickness): b its thickness.
    bool bounded = (inputs & 2) != 0;
    float speed = vertexInputs ? max(vColor.r, 0.0) : 1.0;
    float foamAllowed = vertexInputs ? max(vColor.g, 0.0) : 1.0;
    bool localFlow = vertexInputs && waterEffect(WATER_LOCAL_FLOW);

    vec3 toEye = cameraPosition - vWorld;
    float distance = length(toEye);
    vec3 V = toEye / distance;
    float NdotVGeometric = max(dot(worldNormal, V), 1e-4);

    // The main pass renders upside down (Lighting.render), so gl_FragCoord is wgpu's (y down) and
    // matches the resolved textures' rows.
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    float sceneDepthHere = texelFetch(sceneDepth, pixel, 0).r;
    bool drawnBehind = sceneDepthHere < 1.0;
    // Behind a bounded body the sky is seen through it as anything else is.
    bool hasBed = drawnBehind || bounded;
    // Behind the surface, or (a foreground edge in the resolved depth) touching it.
    float behind = drawnBehind
        ? max(waterViewDistance(sceneDepthHere) / waterViewDistance(gl_FragCoord.z) - 1.0, 0.0)
        : 0.0;
    float thickness = distance * behind;
    bool pastEdge = false;
    if (bounded) {
        float most = max(vColor.b, 0.0) / max(NdotVGeometric, 0.2);
        // A film (alpha 0) lies on what is behind it: past the edge of a step there is none.
        pastEdge = vColor.a < 0.5
            && (!drawnBehind || thickness * NdotVGeometric > vColor.b + WATER_FILM_GAP);
        thickness = drawnBehind ? min(thickness, most) : most;
    }
    float depth = hasBed ? thickness * NdotVGeometric : waterParams.x * vColor.a;
    float depthDx = dFdx(depth);
    float depthDy = dFdy(depth);
    if (pastEdge) {
        discard;
    }

    vec3 ripples = waterRipples(p, time, footprint, localFlow ? speed : -1.0);
    float roughening = ripples.z * waterAbsorption.w;
    if (waterEffect(WATER_WAVES) && waterWaves.x > 0.0) {
        vec3 waves = waterWavelets(p, time, footprint);
        float calm = smoothstep(0.005, 0.06, depth);
        ripples = vec3(ripples.xy + waves.xy * calm, ripples.z);
        roughening += waves.z * calm;
    }
    vec3 N = normalize(worldNormal - (ripples.x * gradU + ripples.y * gradV));
    // What a film of thick liquid does by itself (water.wgsl).
    bool film = bounded && vColor.a < 0.5 && waterEffect(WATER_FOAM);
    float blur = max(length(dpdx), length(dpdy));
    vec2 shell = vec2(0.0);
    float marble = 1.0;
    if (film && waterLiquid.x > 0.0) {
        float size = waterLiquid.y;
        float share = waterLiquid.x * mix(0.35, 1.0, abs(worldNormal.y));
        vec3 dome;
        vec3 smallDome;
        shell = liquidBubble(vWorld, worldNormal, time, size, share, dome);
        vec2 small = liquidBubble(vWorld + 7.3, worldNormal, time, 0.42 * size, share, smallDome);
        if (small.x + small.y > shell.x + shell.y) {
            shell = small;
            dome = smallDome;
        }
        float sharp = 1.0 - smoothstep(0.1, 0.4, blur / size);
        N = normalize(N + 0.9 * sharp * dome);
        shell *= sharp;
    }
    if (film && waterLiquid.z > 0.0) {
        marble = liquidMarble(vWorld, time, blur);
    }
    float NdotV = max(dot(N, V), 1e-4);

    float path;
    vec3 bed = vec3(0.0);
    if (hasBed) {
        path = thickness * (1.0 + NdotVGeometric);
        vec2 size = vec2(textureSize(sceneColor, 0));
        vec2 at = gl_FragCoord.xy;
        // A body in the air is a lens: its own shape bends the view, not its ripples alone.
        vec3 flatNormal = bounded && vColor.a > 0.5 ? vec3(0.0) : worldNormal;
        vec2 bend = (viewMatrix * vec4(N - flatNormal, 0.0)).xy;
        vec2 offset = vec2(bend.x, -bend.y) * waterParams.y * min(thickness, 1.0) * size.y;
        vec2 bent = clamp(gl_FragCoord.xy + offset, vec2(0.5), size - 0.5);
        float bentDepth = texelFetch(sceneDepth, ivec2(bent), 0).r;
        if ((bentDepth < 1.0 || bounded) && bentDepth >= gl_FragCoord.z) {
            at = bent;
        }
        bed = texelFetch(sceneColor, ivec2(at), 0).rgb;

        // Caustics: the sun refracted onto the bed point, moved around by the ripples above it.
        vec3 L = directionToLight;
        if (waterEffect(WATER_CAUSTICS) && waterEffects.z > 0.0 && hasSun > 0.5 && dot(L, worldNormal) > 0.0) {
            vec3 bedPoint = vWorld - V * thickness;
            vec3 down = refract(-L, worldNormal, 1.0 / WATER_IOR);
            vec3 entry = bedPoint - down * (depth / max(-dot(down, worldNormal), 0.05));
            vec3 d = entry - vWorld;
            vec2 c = p + vec2(dot(d, gradU), dot(d, gradV));
            float cell = waterEffects.w;
            float lines = waterCausticLines(c, time, footprint);
            float sun = smoothstep(0.02, 0.3, dot(L, worldNormal));
            if (sunShadows > 0.5) {
                sun *= sunShadow(bedPoint, worldNormal);
            }
            if (cloudShadowsOn()) {
                sun *= cloudShadow(bedPoint);
            }
            float fade = smoothstep(0.01, 0.08, depth) * (1.0 - smoothstep(4.0 * cell, 12.0 * cell, depth));
            bed *= max(1.0 + waterEffects.z * sun * fade * (lines / WATER_CAUSTIC_MEAN - 1.0), 0.0);
        }
    } else {
        path = depth / NdotVGeometric + depth;
    }
    vec3 transmittance = exp(-waterAbsorption.xyz * path);

    float foam = 0.0;
    if (waterEffect(WATER_FOAM) && waterEffects.x > 0.0) {
        float reach = waterFoamReach(depth, depthDx, depthDy, dpdx, dpdy);
        foam = waterFoam(p, time, footprint, depth, reach, waterFlow.xy * speed, foamAllowed);
    }

    MaterialSample m;
    vec3 body = waterScattering.rgb * (1.0 - transmittance) * marble;
    body += 0.8 * shell.x * (waterScattering.rgb + 0.12);
    if (film && waterLiquid.w > 0.0) {
        body += 0.9 * waterLiquid.w * liquidSheen(vWorld, time, NdotV);
    }
    m.baseColor = vec4(mix(body, vec3(WATER_FOAM_ALBEDO), foam), 1.0);
    m.emissive = waterGlow * (1.0 - transmittance) * (1.0 - foam)
        * marble * (1.0 + 0.8 * shell.y + 1.8 * shell.x);
    m.metallic = 0.0;
    m.perceptualRoughness = mix(min(perceptualRoughness + roughening * 1.5, 1.0), WATER_FOAM_ROUGHNESS, foam);
    m.diffuseOcclusion = 1.0;
    m.Nt = vec3(0.0, 0.0, 1.0);
    vec3 surface = litRadiance(worldNormal, N, m);

    float fresnel = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - NdotV, 5.0);
    vec3 through = (1.0 - fresnel) * (1.0 - foam) * (1.0 - 0.6 * shell.x) * transmittance * (hasBed ? 1.0 : 0.0);
    if (fogOn()) {
        vec3 fogAlone = applyFog(vec3(0.0), vWorld);
        fragColor = vec4(applyFog(surface, vWorld) + through * (bed - fogAlone), 1.0);
    } else {
        fragColor = vec4(surface + through * bed, 1.0);
    }
}
`;

// Shadow pass: reverse Z with depth in [0, 1] like wgpu, and Bevy's shadow pancaking (casters
// between the sun and the cascade's near plane clamp onto it). With EXT_clip_control and
// EXT_depth_clamp (nativeDepth) this is Bevy's pipeline: zero-to-one clip space and unclipped,
// rasterizer-clamped depth. Without them, GL clip z = 2·z − w and the clamp happens per fragment.
//
// Alpha-masked and blended casters (LIT_ALPHA_DISCARD) cut their shadows out by the base
// colour's alpha (render-engine shadow_masked_fs, Bevy prepass_alpha_discard); blended ones at
// 0.05, like Bevy.
const shadowAlphaDiscard = /* glsl */ `
#ifdef LIT_ALPHA_DISCARD
in vec2 vUv;
uniform vec4 baseColor;
uniform float alphaCutoff;
#ifdef LIT_BASE_COLOR_TEXTURE
uniform sampler2D baseColorTexture;
#endif
#ifdef LIT_SAMPLING
in vec3 vWorld;
in vec3 vNormal;
${samplingShading}
#endif
${impostorShadowFragment}
void alphaDiscard() {
#ifdef LIT_IMPOSTOR
    // An impostor's coverage seen from the shadow view (#388).
    if (impostorCoverage(LIT_SHADOW_CLIP) < alphaCutoff) {
        discard;
    }
    return;
#endif
    vec4 color = baseColor;
#if defined(LIT_SAMPLING) && !defined(LIT_BASE_COLOR_UV1)
    // Through the material's sampling (#263), as the main pass reads it; at TEXCOORD_1 (#337)
    // as it is.
    color *= samplingCoverage(vWorld, vNormal, vUv);
#elif defined(LIT_BASE_COLOR_TEXTURE)
    color *= texture(baseColorTexture, vUv);
#endif
    if (color.a < alphaCutoff) {
        discard;
    }
}
#else
void alphaDiscard() {}
#endif
`;

const shadowUv = /* glsl */ `
#ifdef LIT_ALPHA_DISCARD
out vec2 vUv;
#ifdef LIT_BASE_COLOR_UV1
// The base colour's UV set (#337).
${uv1Vertex}
#define LIT_PASS_UV vUv = litUv1();
#else
#define LIT_PASS_UV vUv = uv;
#endif
#else
#define LIT_PASS_UV
#endif
`;

// A caster's world position: moved by the wind like the main pass (#273) under LIT_WIND.
const shadowWorld = /* glsl */ `
#ifdef LIT_WIND_VERTEX_COLOR
in vec4 color;
#endif
${windVertex}
vec4 litShadowWorld() {
    mat4 model = litModelMatrix();
    vec4 world = model * vec4(position, 1.0);
#ifdef LIT_WIND
    vec3 n = normal;
    if (any(notEqual(n, vec3(0.0)))) {
        n = normalize(transpose(inverse(mat3(model))) * n);
    }
#ifdef LIT_WIND_VERTEX_COLOR
    vec4 c = color;
#else
    vec4 c = vec4(1.0);
#endif
    world.xyz = windDisplace(world.xyz, litObjectMatrix()[3].xyz, n, c);
#endif
    return world;
}
`;

export const shadowVertex: string = /* glsl */ `
uniform mat4 cascadeClip;
out float vDepth;
${shadowUv}
${skinnedModel}
${shadowWorld}
${impostorShadowVertex}
${samplingShadowVertex}
void main() {
    LIT_PASS_UV
    LIT_PASS_SAMPLING
#ifdef LIT_IMPOSTOR
    // An impostor's card faces the sun (#388).
    vec4 clip = cascadeClip * impostorShadowWorld(litModelMatrix(), cascadeClip);
#else
    vec4 clip = cascadeClip * litShadowWorld();
#endif
    vDepth = clip.z;
#ifdef NATIVE_DEPTH
    gl_Position = clip;
#else
    clip.z = min(clip.z, 1.0);
    gl_Position = vec4(clip.xy, 2.0 * clip.z - clip.w, clip.w);
#endif
}
`;

export const shadowFragment: string = /* glsl */ `
in float vDepth;
layout(location = 0) out highp vec4 fragColor;
#ifdef LIT_IMPOSTOR
uniform mat4 cascadeClip;
#define LIT_SHADOW_CLIP cascadeClip
#endif
${shadowAlphaDiscard}
void main() {
    alphaDiscard();
#ifndef NATIVE_DEPTH
    gl_FragDepth = min(vDepth, 1.0);
#endif
    fragColor = vec4(0.0);
}
`;

// Spot and point-light shadow passes: perspective, reverse Z, depth clipped (not clamped) like
// Bevy's. Cube faces are rendered upside down (flipY = -1, with the winding flipped by the
// caller): GL stores a face's NDC y = −1 in row 0, where wgpu stores y = +1, and both look cube
// maps up the same way. The colour target (R32F) keeps the depth for the soft-shadow blocker
// search.
export const localShadowVertex: string = /* glsl */ `
uniform mat4 lightClip;
uniform float flipY;
${shadowUv}
${skinnedModel}
${shadowWorld}
${impostorShadowVertex}
${samplingShadowVertex}
void main() {
    LIT_PASS_UV
    LIT_PASS_SAMPLING
#ifdef LIT_IMPOSTOR
    vec4 clip = lightClip * impostorShadowWorld(litModelMatrix(), lightClip);
#else
    vec4 clip = lightClip * litShadowWorld();
#endif
    clip.y *= flipY;
#ifdef NATIVE_DEPTH
    gl_Position = clip;
#else
    gl_Position = vec4(clip.xy, 2.0 * clip.z - clip.w, clip.w);
#endif
}
`;

export const localShadowFragment: string = /* glsl */ `
layout(location = 0) out highp vec4 fragColor;
#ifdef LIT_IMPOSTOR
uniform mat4 lightClip;
#define LIT_SHADOW_CLIP lightClip
#endif
${shadowAlphaDiscard}
void main() {
    alphaDiscard();
    fragColor = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0);
}
`;

export const fullscreenVertex: string = /* glsl */ `
void main() {
    gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// Bevy tonemapping.wesl operators. ACES fitted is three.js' own ACESFilmicToneMapping (the same
// Stephen Hill fit), with toneMappingExposure = 0.6 to cancel its built-in 1 / 0.6.
export const tonemapFragment: string = /* glsl */ `
#include <tonemapping_pars_fragment>
uniform sampler2D hdrTexture;
uniform bool opaqueFrame;
uniform highp sampler3D lutTexture;
// 0: ACES fitted, 1: Tony McMapface, 2: AgX.
uniform int method;
layout(location = 0) out highp vec4 fragColor;
${gradingShading}

vec3 sampleLut(vec3 p) {
    return textureLod(lutTexture, p, 0.0).rgb;
}

float bevyLuminance(vec3 v) {
    return dot(v, vec3(0.2126, 0.7152, 0.0722));
}

const float TONY_MC_MAPFACE_LUT_DIMS = 48.0;

vec3 tonyMcMapface(vec3 stimulus) {
    vec3 uv = (stimulus / (stimulus + 1.0)) * ((TONY_MC_MAPFACE_LUT_DIMS - 1.0) / TONY_MC_MAPFACE_LUT_DIMS)
        + 0.5 / TONY_MC_MAPFACE_LUT_DIMS;
    return sampleLut(clamp(uv, 0.0, 1.0));
}

vec3 openDomainToNormalizedLog2(vec3 color, float minimumEv, float maximumEv) {
    float inMidgray = 0.18;
    vec3 c = max(vec3(0.0), color);
    c = mix(c, 0.00001525878 + c, vec3(lessThan(c, vec3(0.00003051757))));
    c = clamp(log2(c / inMidgray), vec3(minimumEv), vec3(maximumEv));
    return (c - minimumEv) / (maximumEv - minimumEv);
}

vec3 agxLog(vec3 image) {
    vec3 c = max(vec3(0.0), image);
    float r = dot(c, vec3(0.84247906, 0.0784336, 0.07922375));
    float g = dot(c, vec3(0.04232824, 0.87846864, 0.07916613));
    float b = dot(c, vec3(0.04237565, 0.0784336, 0.87914297));
    c = openDomainToNormalizedLog2(vec3(r, g, b), -10.0, 6.5);
    return clamp(c, vec3(0.0), vec3(1.0));
}

vec3 agx(vec3 color) {
    float blockSize = 32.0;
    return sampleLut(agxLog(color) * ((blockSize - 1.0) / blockSize) + 0.5 / blockSize);
}

void main() {
    vec4 hdr = texelFetch(hdrTexture, ivec2(gl_FragCoord.xy), 0);
    // MSAA has already resolved RGB against the backdrop. In opaque frames,
    // alpha-to-coverage can leave coverage values in alpha that would uncover
    // the page and brighten the tone mapping at the edge.
    float alpha = opaqueFrame ? 1.0 : clamp(hdr.a, 0.0, 1.0);
    // Transparent frames use premultiplied HDR. The tone mapper takes straight colour.
    vec3 color = alpha > 0.0 ? max(hdr.rgb, vec3(0.0)) / alpha : vec3(0.0);
    // Colour grading (#275) before the operator.
    color = gradeBeforeToneMapping(color);
    vec3 outColor;
    if (method == 0) {
        outColor = ACESFilmicToneMapping(color);
    } else if (method == 2) {
        outColor = agx(color);
    } else {
        outColor = tonyMcMapface(color);
    }
    float luma = bevyLuminance(outColor);
    outColor = mix(vec3(luma), outColor, vec3(gradingPostSaturation));
    outColor = debandDither(outColor, gl_FragCoord.xy);
    fragColor = vec4(outColor, alpha);
}
`;

// Copies the tone-mapped Rgba16Float frame into the 8-bit output with the sRGB transfer function
// (Bevy's blit into an sRGB target).
export const outputFragment: string = /* glsl */ `
uniform sampler2D postTexture;
// 0 for an sRGB target, which encodes on store.
uniform float encodeSrgb;
layout(location = 0) out highp vec4 fragColor;
vec3 srgbEncode(vec3 c) {
    return mix(1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, 12.92 * c, vec3(lessThanEqual(c, vec3(0.0031308))));
}
void main() {
    // The main pass rendered upside down (Lighting.render): flip it back.
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 c = texelFetch(postTexture, ivec2(p.x, textureSize(postTexture, 0).y - 1 - p.y), 0);
    vec3 rgb = clamp(c.rgb, 0.0, 1.0);
    // Straight colour in, premultiplied out: the canvas composites premultiplied alpha.
    float alpha = clamp(c.a, 0.0, 1.0);
    fragColor = vec4((encodeSrgb > 0.5 ? srgbEncode(rgb) : rgb) * alpha, alpha);
}
`;
