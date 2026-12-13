// Non-repetitive material sampling (render-engine `Sampling`, #263): a LitMaterial's maps read
// through a world-space mapping, hex tiling's randomly offset and rotated copies (Mikkelsen 2022)
// and ALU macro noise, as `lit.wgsl`'s `sample_material_sampled` reads them. Off by default: a
// LitMaterial without `sampling` draws as before. The modes are compile-time defines, the
// numbers uniforms. Imports nothing from three.

/** Where a LitMaterial's maps are read from (render-engine `Mapping`). */
export type SamplingMapping = 'uv0' | 'worldPlanar' | 'triplanar';

/** Hex tiling's parameters (render-engine `HexTiling`); each defaults to `HEX_DEFAULTS`. */
export interface HexTiling {
  /** The lattice's size in texture repeats (hexagons ≈ 0.58 of it across). */
  scale?: number;
  /** `free` for isotropic materials, `flip` (0° or 180°) for directional ones, `none` offsets only. */
  rotation?: 'free' | 'flip' | 'none';
  /** What wins at the seams: the base colour's luminance, or its texture's alpha as height (asset-tooling's
   * encoding, h = 2 alpha − 1; `height` as its kits name it). */
  weight?: 'luminance' | 'heightAlpha' | 'height';
  exponent?: number;
  contrast?: number;
  /** Copies whose share is below this are not read. */
  skipBelow?: number;
  seed?: number;
}

/**
 * Non-repetitive sampling (render-engine `Sampling`, #263): a world-space mapping, hex tiling and
 * macro variation. Per material and explicit: stochastic materials only (grass, dirt, gravel, rock,
 * sand), never structured ones (cobbles, planks, weaves). Plain (`uv0`, no hex, no macro) draws as
 * without it.
 */
export interface Sampling {
  mapping?: SamplingMapping;
  /** `worldPlanar`'s projection axis (default `y`: u = x, v = z). */
  up?: 'x' | 'y' | 'z';
  /** World mappings: metres per texture repeat (default 1). */
  metresPerTile?: number;
  /** `triplanar`: the blend's exponent of the normal (default 4). */
  sharpness?: number;
  /** `triplanar`: projections weighing less are not read (default 0). */
  skipBelow?: number;
  hex?: HexTiling | null;
  /** ALU value noise over world x and z: the base colour × up to 1 ± strength, `scaleM` across. */
  macro?: { scaleM?: number; strength?: number } | null;
}

/** A sampling with its defaults filled in (`resolveSampling`). */
export interface ResolvedSampling {
  mapping: SamplingMapping;
  up: 'x' | 'y' | 'z';
  metresPerTile: number;
  sharpness: number;
  skipBelow: number;
  hex: Required<HexTiling> | null;
  macro: { scaleM: number; strength: number } | null;
}

/** `sampling.hex.rotation` → the shader's rotation (render-engine `HexRotation`). */
export const HEX_ROTATIONS: Readonly<Record<'free' | 'flip' | 'none', number>> = Object.freeze({ free: 0, flip: 1, none: 2 });
/** `sampling.mapping` → the shader's mapping (render-engine `Mapping`). */
export const MAPPINGS: Readonly<Record<SamplingMapping, number>> = Object.freeze({ uv0: 0, worldPlanar: 1, triplanar: 2 });
const AXES: Readonly<Record<'x' | 'y' | 'z', number>> = Object.freeze({ x: 0, y: 1, z: 2 });

/** Hex tiling's defaults (render-engine `HexTiling::default`, shader-lab#42). */
export const HEX_DEFAULTS: Readonly<Required<HexTiling>> = Object.freeze({
  scale: 1,
  rotation: 'free',
  weight: 'luminance',
  exponent: 7,
  contrast: 0.6,
  skipBelow: 1e-3,
  seed: 0,
});

/** Macro variation's defaults (render-engine `MacroVariation::NOISE`): 9 m at ±18 %. */
export const MACRO_NOISE = Object.freeze({ scaleM: 9, strength: 0.18 });

/** pcg3d (Jarzynski & Olano 2020), the shader's integer hash: three unsigned 32-bit words. */
export function pcg3d(x: number, y: number, z: number): [number, number, number] {
  const v = [x, y, z].map((a) => (Math.imul(a >>> 0, 1664525) + 1013904223) >>> 0);
  const round = () => {
    v[0] = (v[0] + Math.imul(v[1], v[2])) >>> 0;
    v[1] = (v[1] + Math.imul(v[2], v[0])) >>> 0;
    v[2] = (v[2] + Math.imul(v[0], v[1])) >>> 0;
  };
  round();
  for (let i = 0; i < 3; i++) v[i] = (v[i] ^ (v[i] >>> 16)) >>> 0;
  round();
  return v as [number, number, number];
}

/** A lattice cell's three uniform numbers in [0, 1) (render-engine `sampling::hash3`). */
export function hash3(cx: number, cy: number, salt: number): [number, number, number] {
  return pcg3d(cx | 0, cy | 0, salt).map((h) => (h >>> 8) / 16777216) as [number, number, number];
}

/**
 * The sampling a LitMaterial takes, filled with its defaults and checked:
 * `{ mapping: 'uv0' | 'worldPlanar' | 'triplanar', up: 'x' | 'y' | 'z' (worldPlanar),
 * metresPerTile, sharpness, skipBelow (triplanar), hex: null | { scale, rotation: 'free' | 'flip'
 * | 'none', weight: 'luminance' | 'heightAlpha', exponent, contrast, skipBelow, seed }, macro: null
 * | { scaleM, strength } }`. Null when it samples as without (render-engine `Sampling::is_plain`).
 */
export function resolveSampling(sampling: Sampling | null | undefined): ResolvedSampling | null {
  if (!sampling) return null;
  const mapping = sampling.mapping ?? 'uv0';
  if (!(mapping in MAPPINGS)) throw new Error(`unknown sampling mapping ${mapping}`);
  const up = sampling.up ?? 'y';
  if (!(up in AXES)) throw new Error(`unknown sampling axis ${up}`);
  const hex: Required<HexTiling> | null = sampling.hex ? { ...HEX_DEFAULTS, ...sampling.hex } : null;
  // asset-tooling's kits say `height` (docs/material-sampling.md).
  if (hex?.weight === 'height') hex.weight = 'heightAlpha';
  if (hex && !(hex.rotation in HEX_ROTATIONS)) throw new Error(`unknown hex rotation ${hex.rotation}`);
  if (hex && !['luminance', 'heightAlpha'].includes(hex.weight)) throw new Error(`unknown hex weight ${hex.weight}`);
  const macro = sampling.macro ? { ...MACRO_NOISE, ...sampling.macro } : null;
  if (mapping === 'uv0' && !hex && !macro) return null;
  return {
    mapping,
    up,
    metresPerTile: sampling.metresPerTile ?? 1,
    sharpness: sampling.sharpness ?? 4,
    skipBelow: sampling.skipBelow ?? 0,
    hex,
    macro,
  };
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** The shader defines of a resolved sampling (`LIT_SAMPLING*`). */
export function samplingDefines(s: ResolvedSampling): Record<string, string | number> {
  const d: Record<string, string | number> = { LIT_SAMPLING: '', LIT_SAMPLING_MAPPING: MAPPINGS[s.mapping], LIT_SAMPLING_AXIS: AXES[s.up] };
  if (s.mapping !== 'uv0') d.LIT_SAMPLING_WORLD = '';
  if (s.hex) {
    d.LIT_SAMPLING_HEX = '';
    d.LIT_SAMPLING_ROTATION = HEX_ROTATIONS[s.hex.rotation];
    if (s.hex.weight === 'heightAlpha') d.LIT_SAMPLING_HEIGHT_ALPHA = '';
  }
  if (s.macro) d.LIT_SAMPLING_MACRO = '';
  return d;
}

/**
 * The uniforms of a resolved sampling, packed as render-engine packs them (`sampling_uniform`):
 * `[metres per tile, hex scale, exponent, contrast]`, `[hex skip, triplanar sharpness, triplanar
 * skip, macro scale (m)]`, `[macro strength, 0, 0, 0]`, and the seed.
 */
export function samplingValues(s: ResolvedSampling): { params: number[][]; seed: number } {
  const hex = s.hex ?? { scale: 1, exponent: 7, contrast: 0.6, skipBelow: 0, seed: 0 };
  const triplanar = s.mapping === 'triplanar';
  return {
    params: [
      [Math.max(s.metresPerTile, 1e-4), Math.max(hex.scale, 1e-3), clamp(hex.exponent, 1, 64), clamp(hex.contrast, 0.01, 0.99)],
      [
        s.hex ? clamp(hex.skipBelow, 0, 0.3) : 0,
        triplanar ? clamp(s.sharpness, 1, 64) : 4,
        triplanar ? clamp(s.skipBelow, 0, 0.3) : 0,
        s.macro ? Math.max(s.macro.scaleM, 1e-3) : 1,
      ],
      [s.macro ? clamp(s.macro.strength, 0, 1) : 0, 0, 0, 0],
    ],
    seed: s.hex ? s.hex.seed >>> 0 : 0,
  };
}

// The fragment stage's part (`lit.wgsl`'s non-repetitive sampling section), after
// MaterialSample: `samplingTaps` and the readers `sampleMaterial` calls under LIT_SAMPLING, and
// `samplingCoverage` for the shadow pass's cut-out.
export const samplingShading: string = /* glsl */ `
#if defined(LIT_SAMPLING) || defined(LIT_LAYERED_HEX)
// The hash and the hex lattice, shared with hex-tiled layers (render-engine#550, layered.ts).
uvec3 pcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 samplingHash3(ivec2 c, uint salt) {
    uvec3 h = pcg3d(uvec3(uint(c.x), uint(c.y), salt));
    return vec3(h >> 8u) * (1.0 / 16777216.0);
}

vec3 samplingGain3(vec3 x, float contrast) {
    float k = log(1.0 - contrast) / log(0.5);
    vec3 s = 2.0 * step(vec3(0.5), x);
    vec3 m = 2.0 * (1.0 - s);
    vec3 r = 0.5 * s + 0.25 * m * pow(max(vec3(0.0), s + x * m), vec3(k));
    return r / (r.x + r.y + r.z);
}

// A copy's turn (cos, sin) by the hash h under the rotation mode (0 free, 1 flip, 2 none;
// render-engine hex_turn).
vec2 hexTurn(float h, uint rotation) {
    float angle = rotation == 0u ? h * 6.2831853 : rotation == 1u ? (h >= 0.5 ? 3.14159265 : 0.0) : 0.0;
    return vec2(cos(angle), sin(angle));
}

// The triangle lattice cell uv (in repeats) falls in under a lattice of 'scale' repeats: its three
// vertices and each one's share, those under 'skip' zero (render-engine hex_cell).
struct HexCell {
    vec3 share;
    ivec2 a;
    ivec2 b;
    ivec2 c;
};

HexCell hexCell(vec2 uv, float scale, float exponent, float contrast, float skip) {
    vec2 lattice = uv / scale * 3.4641016;
    vec2 sk = vec2(lattice.x - 0.57735027 * lattice.y, 1.15470054 * lattice.y);
    ivec2 b = ivec2(floor(sk));
    vec2 f = fract(sk);
    float z = 1.0 - f.x - f.y;
    bool upper = z <= 0.0;
    vec3 bary = upper ? vec3(-z, 1.0 - f.y, 1.0 - f.x) : vec3(z, f.y, f.x);
    vec3 share = pow(samplingGain3(bary, contrast), vec3(exponent));
    share /= share.x + share.y + share.z;
    HexCell cell;
    cell.share = mix(vec3(0.0), share, greaterThanEqual(share, vec3(skip)));
    cell.a = upper ? b + ivec2(1, 1) : b;
    cell.b = upper ? b + ivec2(1, 0) : b + ivec2(0, 1);
    cell.c = upper ? b + ivec2(0, 1) : b + ivec2(1, 0);
    return cell;
}
#endif

#ifdef LIT_SAMPLING
uniform vec4 samplingParams[3];
uniform uint samplingSeed;
#define SAMPLING_MAX_TAPS 9

float samplingValueNoise(vec2 p, uint salt) {
    ivec2 i = ivec2(floor(p));
    vec2 f = fract(p);
    vec2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = samplingHash3(i, salt).x;
    float b = samplingHash3(i + ivec2(1, 0), salt).x;
    float c = samplingHash3(i + ivec2(0, 1), salt).x;
    float d = samplingHash3(i + ivec2(1, 1), salt).x;
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y) * 2.0 - 1.0;
}
float samplingFbm(vec2 p, uint salt) {
    float amplitude = 0.5, sum = 0.0;
    for (uint octave = 0u; octave < 4u; octave++) {
        sum += amplitude * samplingValueNoise(p, salt + octave * 7919u);
        p = mat2(1.6, 1.2, -1.2, 1.6) * p;
        amplitude *= 0.5;
    }
    return sum;
}

// Every map of the material read through its sampling and blended (render-engine SampledMaps).
// Each copy reads all maps at once and adds them up, as the research shader does: no stored
// reads, so everything stays in registers.
struct SampledMaps {
    vec4 base;
    vec3 emissive;
    vec2 metallicRoughness;
    float occlusion;
    // The mesh's UVs: a tangent-space normal. World mappings: Nt.z, and in Nw the xy parts in the
    // world along each projection's u and v on the surface.
    vec3 Nt;
    vec3 Nw;
};

SampledMaps samplingZero() {
    return SampledMaps(vec4(0.0), vec3(0.0), vec2(0.0), 0.0, vec3(0.0), vec3(0.0));
}

vec2 samplingProject(vec3 p, int projection) {
    return projection == 0 ? vec2(p.z, -p.y) : projection == 2 ? vec2(p.x, -p.y) : p.xz;
}
vec3 samplingAxisU(int projection) { return projection == 0 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0); }
vec3 samplingAxisV(int projection) { return projection == 1 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, -1.0, 0.0); }

// One copy's reads, weighted by share and, under hex tiling, its luminance or height; returns the
// weight it took. Its normal's xy is turned back by rot (cos, sin).
float samplingFetch(inout SampledMaps acc, vec2 uv, vec2 dx, vec2 dy, vec2 rot, float share, bool baseOnly) {
    vec4 base = vec4(1.0);
    float w = share;
// The textures on TEXCOORD_1 (#337) are read outside the sampling (sampleMaterial).
#if defined(LIT_BASE_COLOR_TEXTURE) && !defined(LIT_BASE_COLOR_UV1)
    base = textureGrad(baseColorTexture, uv, dx, dy);
#ifdef LIT_SAMPLING_HEX
#ifdef LIT_SAMPLING_HEIGHT_ALPHA
    // asset-tooling's encoding: alpha = 0.5 + 0.5 h.
    w *= 0.4 + 0.6 * clamp(2.0 * base.a - 1.0, 0.0, 1.0);
    base.a = 1.0;
#else
    w *= 0.4 + 0.6 * dot(base.rgb, vec3(0.299, 0.587, 0.114));
#endif
#endif
#endif
    acc.base += w * base;
    if (baseOnly) return w;
#if defined(LIT_EMISSIVE_TEXTURE) && !defined(LIT_EMISSIVE_UV1)
    acc.emissive += w * textureGrad(emissiveTexture, uv, dx, dy).rgb;
#endif
#if defined(LIT_METALLIC_ROUGHNESS_TEXTURE) && !defined(LIT_METALLIC_ROUGHNESS_UV1)
    acc.metallicRoughness += w * textureGrad(metallicRoughnessTexture, uv, dx, dy).gb;
#endif
#if defined(LIT_OCCLUSION_TEXTURE) && !defined(LIT_OCCLUSION_UV1)
    acc.occlusion += w * textureGrad(occlusionTexture, uv, dx, dy).r;
#endif
#if defined(LIT_NORMAL_MAP) && !defined(LIT_NORMAL_MAP_UV1)
    vec3 t = textureGrad(normalMapTexture, uv, dx, dy).rgb * 2.0 - 1.0;
    acc.Nt += w * vec3(rot.x * t.x + rot.y * t.y, -rot.y * t.x + rot.x * t.y, t.z);
#endif
    return w;
}

#ifdef LIT_SAMPLING_HEX
float samplingHexFetch(inout SampledMaps acc, vec2 uv, vec2 dx, vec2 dy, ivec2 cell, uint salt, float share, bool baseOnly) {
    vec3 h = samplingHash3(cell, salt);
    vec2 turn = hexTurn(h.z, uint(LIT_SAMPLING_ROTATION));
    mat2 r = mat2(turn.x, turn.y, -turn.y, turn.x);
    return samplingFetch(acc, r * uv + h.xy, r * dx, r * dy, turn, share, baseOnly);
}
#endif

// One projection's reads, blended to sum to 1.
SampledMaps samplingProjection(vec2 uv, vec2 dx, vec2 dy, int projection, bool baseOnly) {
    SampledMaps acc = samplingZero();
#ifndef LIT_SAMPLING_HEX
    float total = samplingFetch(acc, uv, dx, dy, vec2(1.0, 0.0), 1.0, baseOnly);
#else
    vec4 p = samplingParams[0];
    HexCell cell = hexCell(uv, p.y, p.z, p.w, samplingParams[1].x);
    uint salt = samplingSeed + uint(projection) * 0x9e3779b9u;
    float total = 0.0;
    if (cell.share.x > 0.0) total += samplingHexFetch(acc, uv, dx, dy, cell.a, salt, cell.share.x, baseOnly);
    if (cell.share.y > 0.0) total += samplingHexFetch(acc, uv, dx, dy, cell.b, salt, cell.share.y, baseOnly);
    if (cell.share.z > 0.0) total += samplingHexFetch(acc, uv, dx, dy, cell.c, salt, cell.share.z, baseOnly);
#endif
    float k = 1.0 / max(total, 1e-20);
    acc.base *= k;
    acc.emissive *= k;
    acc.metallicRoughness *= k;
    acc.occlusion *= k;
    acc.Nt *= k;
    return acc;
}

// Every map through the material's sampling (the base colour alone with baseOnly). Takes screen
// derivatives: call it in uniform control flow.
SampledMaps samplingMaps(vec3 world, vec3 vertexNormal, vec2 uv0, bool baseOnly) {
    float perMetre = 1.0 / samplingParams[0].x;
    vec3 dwx = dFdx(world) * perMetre;
    vec3 dwy = dFdy(world) * perMetre;
    vec2 duvx = dFdx(uv0);
    vec2 duvy = dFdy(uv0);
#if LIT_SAMPLING_MAPPING == 0
    return samplingProjection(uv0, duvx, duvy, 0, baseOnly);
#else
    vec3 n = vertexNormal * inversesqrt(max(dot(vertexNormal, vertexNormal), 1e-20));
#if LIT_SAMPLING_MAPPING == 1
    vec3 projections = vec3(0.0);
    projections[LIT_SAMPLING_AXIS] = 1.0;
#else
    vec3 projections = pow(abs(n), vec3(samplingParams[1].y));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
    projections = mix(vec3(0.0), projections, greaterThanEqual(projections, vec3(samplingParams[1].z)));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
#endif
    SampledMaps maps = samplingZero();
    for (int projection = 0; projection < 3; projection++) {
        float weight = projections[projection];
        if (weight <= 0.0) continue;
        SampledMaps one = samplingProjection(
            samplingProject(world, projection) * perMetre, samplingProject(dwx, projection), samplingProject(dwy, projection), projection, baseOnly);
        maps.base += weight * one.base;
        maps.emissive += weight * one.emissive;
        maps.metallicRoughness += weight * one.metallicRoughness;
        maps.occlusion += weight * one.occlusion;
        vec3 T = samplingAxisU(projection);
        vec3 B = samplingAxisV(projection);
        T -= n * dot(n, T);
        B -= n * dot(n, B);
        // glTF's frame (render-engine #355): the map's +Y towards decreasing v.
        maps.Nw += weight * (one.Nt.x * T * inversesqrt(max(dot(T, T), 1e-12)) - one.Nt.y * B * inversesqrt(max(dot(B, B), 1e-12)));
        maps.Nt.z += weight * one.Nt.z;
    }
    return maps;
#endif
}

// The base colour the shadow pass's cut-out tests (render-engine coverage_base_color).
vec4 samplingCoverage(vec3 world, vec3 normal, vec2 uv) {
    return samplingMaps(world, normal, uv, true).base;
}
#endif
`;

// The shadow pass's part: a sampled material's cut-out needs the world position and normal.
export const samplingShadowVertex: string = /* glsl */ `
#if defined(LIT_ALPHA_DISCARD) && defined(LIT_SAMPLING)
out vec3 vWorld;
out vec3 vNormal;
#define LIT_PASS_SAMPLING vWorld = (litModelMatrix() * vec4(position, 1.0)).xyz; vNormal = mat3(litModelMatrix()) * normal;
#else
#define LIT_PASS_SAMPLING
#endif
`;
