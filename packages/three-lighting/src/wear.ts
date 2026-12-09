// Outpost kit wear (render-engine `Wear`, #215): a LitMaterial aged from asset-tooling's wear masks
// (its docs/outpost-kit.md#wear-masks) as `lit.wgsl`'s `apply_wear` ages it, which follows mmorpg's
// browser client (`web/src/world/outpost-wear.ts`). Roofs lose units: each occurrence of a unit (its
// id in the mask, its 1 m texture tile, the object's placement) goes missing at its own random wear.

import type { Texture } from 'three';

/** What a wear mask's channels mean, by the Outpost kit material that reads it (render-engine `WearKind`). */
export type WearKind = 'plaster' | 'wood' | 'stone' | 'roof';

/**
 * How a LitMaterial ages from its texture's wear mask (render-engine `Wear`, #215): asset-tooling's
 * Outpost kit wear masks, drawn as mmorpg's browser client draws them. A roof loses units: each
 * occurrence of a unit (its id in R, its 1 m texture tile, the object's placement) goes missing at
 * its own random wear, 7 % of them at full wear.
 */
export interface Wear {
  /** The mask, as data (`NoColorSpace`), sampled with the mesh's `uv`; a roof's ids are read unfiltered from level 0. */
  mask: Texture;
  kind: WearKind;
  /** How worn, in [0, 1] (default 0); the material's `uniforms.wearAmount` afterwards. */
  amount?: number;
}

/** `Wear.kind` → the shader's `LIT_WEAR_KIND` (render-engine `WearKind`). */
export const WEAR_KINDS: Readonly<Record<WearKind, number>> = Object.freeze({ plaster: 0, wood: 1, stone: 2, roof: 3 });

/** The share of a roof's units missing at full wear (asset-tooling's `MISSING_SHARE`). */
export const MISSING_SHARE: number = 0.07;

/** Chris Wellons' lowbias32, an avalanching 32-bit integer hash: the shader's `lowbias32`. */
export function lowbias32(value: number): number {
  let v = value >>> 0;
  v = Math.imul(v ^ (v >>> 16), 0x7feb352d) >>> 0;
  v = Math.imul(v ^ (v >>> 15), 0x846ca68b) >>> 0;
  return (v ^ (v >>> 16)) >>> 0;
}

/** An object's placement key: its origin to the centimetre (in f32, as the shader), mixed. */
export function roofPlacement([x, y, z]: readonly [number, number, number]): number {
  const c = (v: number) => Math.floor(Math.fround(Math.fround(v * 100) + 0.5)) >>> 0;
  return (Math.imul(c(x), 73856093) ^ Math.imul(c(y), 19349663) ^ Math.imul(c(z), 83492791)) >>> 0;
}

/** The tile a unit occurrence is keyed by: `floor(uv)`, `floor(u + 0.5)` for the unit on the row's seam. */
export function roofTile([u, v]: readonly [number, number], straddlesSeam: boolean): [number, number] {
  const tu = straddlesSeam ? Math.floor(Math.fround(u + 0.5)) : Math.floor(u);
  return [(tu + 32768) >>> 0, (Math.floor(v) + 32768) >>> 0];
}

/** The hash of one occurrence of `unit` in `tile` of the object at `placement`, nested. */
export function roofUnitHash(unit: number, [tileX, tileY]: readonly [number, number], placement: number): number {
  return lowbias32(unit ^ lowbias32(tileX ^ lowbias32(tileY ^ lowbias32(placement))));
}

/** Whether the occurrence with hash `h` is missing at `wear` in [0, 1]. */
export function roofUnitGone(h: number, wear: number): boolean {
  return (h >>> 8) / 16777216 < Math.fround(Math.fround(MISSING_SHARE) * Math.fround(wear));
}

/** How light a missing occurrence's recess is, in [0.39, 1] of its darkest. */
export function recessTone(h: number): number {
  return 0.39 + 0.61 * ((lowbias32(h) & 255) / 255);
}

// The vertex stage's part: a roof's placement, from its object matrix.
export const wearVertexDeclarations: string = /* glsl */ `
#if defined(LIT_WEAR) && LIT_WEAR_KIND == 3
flat out uint vWearPlacement;
#endif
`;

export const wearVertexMain: string = /* glsl */ `
#if defined(LIT_WEAR) && LIT_WEAR_KIND == 3
    // The object's origin to the centimetre: its roof units go missing independently of others'.
    uvec3 placed = uvec3(ivec3(floor(litObjectMatrix()[3].xyz * 100.0 + 0.5)));
    vWearPlacement = (placed.x * 73856093u) ^ (placed.y * 19349663u) ^ (placed.z * 83492791u);
#endif
`;

// The fragment stage's part, after MaterialSample: `applyWear(m)` ages a sample by `wearAmount`
// from `wearMask` (R where plaster reveals its undercoat or a roof unit's id, G how much full
// wear darkens it, B the undercoat tone or when moss settles, A how far a roof pixel turns to
// the recess when its unit is gone).
export const wearShading: string = /* glsl */ `
#ifdef LIT_WEAR
uniform sampler2D wearMask;
uniform float wearAmount;
#if LIT_WEAR_KIND == 3
flat in uint vWearPlacement;
#define WEAR_MISSING_SHARE 0.07
#define WEAR_UNIT_IDS 64.0
#define WEAR_RECESS_HOLE 0.75
uint lowbias32(uint v) { v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16; return v; }
// A roof unit's id (R, unfiltered, from the first level; t is at most 2 texels outside the mask).
uint roofUnitId(ivec2 t, ivec2 size) { return uint(texelFetch(wearMask, (t + size) % size, 0).r * WEAR_UNIT_IDS); }
// UASTC blurs R across joints: a pixel that no neighbour 2 texels away agrees with takes the id
// two of them share.
uint roofUnitAt(ivec2 t, ivec2 size) {
    uint c = roofUnitId(t, size), l = roofUnitId(t - ivec2(2, 0), size), r = roofUnitId(t + ivec2(2, 0), size);
    uint d = roofUnitId(t - ivec2(0, 2), size), up = roofUnitId(t + ivec2(0, 2), size);
    if (c == l || c == r || c == d || c == up) return c;
    if (l == r || l == d || l == up) return l;
    if (r == d || r == up) return r;
    return d == up ? d : c;
}
#endif

void applyWear(inout MaterialSample m) {
    float wear = clamp(wearAmount, 0.0, 1.0);
    if (wear <= 0.0) return;
    vec4 mask = LIT_SAMPLE(wearMask, vUv);
    vec3 base = m.baseColor.rgb;
    float lum = dot(base, vec3(0.2126, 0.7152, 0.0722));
#if LIT_WEAR_KIND == 0
    // Plaster: dulled towards ochre with stains and a visible, but not almost black, clay undercoat.
    float reveal = clamp((wear - mask.r) * 20.0, 0.0, 1.0);
    float rim = clamp((wear - mask.r) * 20.0 + 1.5, 0.0, 1.0) - reveal;
    base = mix(base, vec3(1.2, 0.975, 0.655) * lum, 0.35 * wear) * (1.0 - wear * mask.g) * (1.0 - 0.25 * rim);
    vec3 daub = mix(vec3(0.22, 0.16, 0.12), vec3(0.36, 0.30, 0.23), mask.b);
    base = mix(base, daub, 0.45 * reveal);
    m.perceptualRoughness = mix(m.perceptualRoughness, 0.95, 0.5 * reveal);
#elif LIT_WEAR_KIND == 1
    // Timber and planks: greyed and grimy.
    base = mix(base, lum * vec3(1.012, 1.023, 1.056), 0.55 * wear) * (1.0 - wear * mask.g);
#else
    // Stone and roofs: grime, then moss from the joints out.
    base *= 1.0 - wear * mask.g;
    float moss = clamp((wear - mask.b) * 3.0, 0.0, 1.0) * wear;
#if LIT_WEAR_KIND == 3
    // Roofs: each occurrence of a unit goes missing at its own random wear; the unit at the row's
    // u = 0 straddles the 1 m seam and is keyed by the seam's tile, so its halves drop together.
    ivec2 size = textureSize(wearMask, 0);
    ivec2 texel = clamp(ivec2(fract(vUv) * vec2(size)), ivec2(0), size - 1);
    uint unit = roofUnitAt(texel, size);
    float u = unit == roofUnitAt(ivec2(0, texel.y), size) ? floor(vUv.x + 0.5) : floor(vUv.x);
    uvec2 tile = uvec2(ivec2(int(u), int(floor(vUv.y))) + 32768);
    uint h = lowbias32(unit ^ lowbias32(tile.x ^ lowbias32(tile.y ^ lowbias32(vWearPlacement))));
    if (float(h >> 8) / 16777216.0 < WEAR_MISSING_SHARE * wear) {
        // Towards the dark brown recess by A: up to 0.3 the broken stub that stays; the hole is
        // flat and rough, with only a trace of moss.
        vec3 recess = vec3(0.044, 0.031, 0.022) * mix(0.39, 1.0, float(lowbias32(h) & 255u) / 255.0);
        base = mix(base, recess, mask.a);
        float hole = smoothstep(WEAR_RECESS_HOLE - 0.1, WEAR_RECESS_HOLE, mask.a);
        m.Nt = normalize(mix(m.Nt, vec3(0.0, 0.0, 1.0), hole));
        m.perceptualRoughness = mix(m.perceptualRoughness, 0.95, hole);
        moss *= 1.0 - 0.7 * mask.a;
    }
#endif
    base = mix(base, vec3(0.047, 0.073, 0.015), 0.85 * moss);
    m.perceptualRoughness = clamp(m.perceptualRoughness + 0.1 * moss, 0.0, 1.0);
#endif
    m.baseColor.rgb = base;
}
#endif
`;
