// Detail normals and moss and wetness masks (render-engine `DetailNormal`, `Moss`, `Wetness`,
// #314): a tiling detail normal map's slopes added to a LitMaterial's shading normal and fading out
// with distance, moss where that normal faces up, and wet darkening and smoothing, as `lit.wgsl`'s
// `surface_detail` computes them.

import { Vector2, Vector3, Vector4 } from 'three';
import type { Texture } from 'three';

/**
 * Where a moss or wetness mask comes from (render-engine `SurfaceMask`): a channel of the
 * material's `surfaceMaskTexture` (none without it) or of the vertex colour; null for none.
 */
export type SurfaceMask =
  | 'texture.r'
  | 'texture.g'
  | 'texture.b'
  | 'texture.a'
  | 'vertexColor.r'
  | 'vertexColor.g'
  | 'vertexColor.b'
  | 'vertexColor.a'
  | null;

/**
 * A tiling detail normal map (render-engine `DetailNormal`, #314): tangent-space (+Y up, as data),
 * repeating; its slopes are added to the shading normal and fade out with distance. Read at the
 * mesh's `uv` × `uvScale` along its tangents (or the UVs' screen-space frame without), or along a
 * world-mapped `sampling`'s projections.
 */
export interface DetailNormal {
  texture: Texture;
  /** Repeats per repeat of the material's own maps (default 1). */
  uvScale?: number;
  /** 0 none, 1 as authored (default 1). */
  strength?: number;
  /** Metres from the camera where it starts to fade (default 8) and is gone (default 24). */
  fadeStart?: number;
  fadeEnd?: number;
}

/** A detail normal's values without its texture, every one present. */
export type DetailNormalValues = Required<Omit<DetailNormal, 'texture'>>;

/** Moss where the shading normal faces up (render-engine `Moss`, #314). */
export interface Moss {
  /** Linear RGB albedo. */
  color: readonly [number, number, number];
  perceptualRoughness: number;
  /** In [0, 1]. */
  amount: number;
  /** The up component around which moss starts, and half the transition's width. */
  facing: number;
  softness: number;
  /** How much it smooths the relief under it, in [0, 1]. */
  flatten: number;
  mask: SurfaceMask;
}

/** Wetness by height: full at and below `level` (world y, m), none `fade` metres above. */
export interface WetHeight {
  level: number;
  fade: number;
}

/** A wet surface (render-engine `Wetness`, #314): darker albedo, roughness lowered. */
export interface Wetness {
  amount: number;
  darkening: number;
  perceptualRoughness: number;
  mask: SurfaceMask;
  height: WetHeight | null;
}

/** A LitMaterial's surface detail options (`resolveSurfaceDetail`). */
export interface SurfaceDetailOptions {
  detailNormal?: DetailNormal | null;
  moss?: boolean | Partial<Moss> | null;
  wetness?: boolean | Partial<Wetness> | null;
  surfaceMaskTexture?: Texture | null;
}

/** The resolved, clamped surface detail with the defines and uniforms a LitMaterial takes. */
export interface ResolvedSurfaceDetail {
  detailNormal: Readonly<DetailNormalValues> | null;
  moss: Readonly<Moss & { source: number }> | null;
  wetness: Readonly<Wetness & { source: number }> | null;
  defines: Record<string, string | number>;
  uniforms: Record<string, { value: unknown }>;
}

/** A detail normal's defaults (render-engine `DetailNormal::new`): full strength, fading out between 8 and 24 m. */
export const DETAIL_NORMAL_DEFAULTS: Readonly<DetailNormalValues> = Object.freeze({ uvScale: 1, strength: 1, fadeStart: 8, fadeEnd: 24 });

/** Damp forest moss (render-engine `Moss::FOREST`), the default. */
export const MOSS_FOREST: Readonly<Moss> = Object.freeze({
  color: Object.freeze([0.08, 0.12, 0.03] as const),
  perceptualRoughness: 0.9,
  amount: 1,
  facing: 0.65,
  softness: 0.15,
  flatten: 0.6,
  mask: null,
});

/** Dry lichen (render-engine `Moss::LICHEN`). */
export const MOSS_LICHEN: Readonly<Moss> = Object.freeze({
  color: Object.freeze([0.25, 0.27, 0.18] as const),
  perceptualRoughness: 0.85,
  amount: 1,
  facing: 0.5,
  softness: 0.2,
  flatten: 0.3,
  mask: null,
});

/** Rain-soaked stone, bark or ground (render-engine `Wetness::SOAKED`), the default. */
export const WETNESS_SOAKED: Readonly<Wetness> = Object.freeze({ amount: 1, darkening: 0.45, perceptualRoughness: 0.15, mask: null, height: null });

const CHANNELS: Record<string, number> = { r: 0, g: 1, b: 2, a: 3 };

/**
 * A moss or wetness mask as the shader's source (`lit.wgsl`'s `surface_mask`): 0 none, 1–4 the
 * surface mask texture's R–A ('texture.r' … 'texture.a', none without the texture), 5–8 the
 * vertex colour's ('vertexColor.r' … 'vertexColor.a').
 */
export function surfaceMaskSource(mask: SurfaceMask | undefined, hasTexture: boolean): number {
  if (mask == null) return 0;
  const [from, channel] = String(mask).split('.');
  if (!(channel in CHANNELS) || (from !== 'texture' && from !== 'vertexColor')) throw new Error(`unknown surface mask ${mask}`);
  if (from === 'texture') return hasTexture ? 1 + CHANNELS[channel] : 0;
  return 5 + CHANNELS[channel];
}

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);

/**
 * A LitMaterial's surface detail, resolved and clamped as render-engine's `material_uniform`
 * clamps it: `{ detailNormal, moss, wetness }`, each null when off (no texture, zero strength or
 * amount), with the defines and uniforms the shader takes.
 */
export function resolveSurfaceDetail({ detailNormal = null, moss = null, wetness = null, surfaceMaskTexture = null }: SurfaceDetailOptions = {}): ResolvedSurfaceDetail {
  const defines: ResolvedSurfaceDetail['defines'] = {};
  const uniforms: ResolvedSurfaceDetail['uniforms'] = {};
  let detail: ResolvedSurfaceDetail['detailNormal'] = null;
  if (detailNormal) {
    if (!detailNormal.texture) throw new Error('detailNormal needs its texture');
    const d = { ...DETAIL_NORMAL_DEFAULTS, ...detailNormal };
    if (d.strength > 0) {
      const start = Math.max(d.fadeStart, 0);
      detail = Object.freeze({ uvScale: Math.max(d.uvScale, 1e-4), strength: d.strength, fadeStart: start, fadeEnd: Math.max(d.fadeEnd, start + 1e-3) });
      defines.LIT_DETAIL_NORMAL = '';
      uniforms.detailNormalTexture = { value: detailNormal.texture };
      uniforms.detailNormal = { value: new Vector4(detail.uvScale, detail.strength, detail.fadeStart, detail.fadeEnd) };
    }
  }
  const hasMask = Boolean(surfaceMaskTexture);
  let mossy: ResolvedSurfaceDetail['moss'] = null;
  if (moss) {
    const s = { ...MOSS_FOREST, ...(moss === true ? {} : moss) };
    if (s.amount > 0) {
      mossy = Object.freeze({ ...s, source: surfaceMaskSource(s.mask, hasMask) });
      defines.LIT_MOSS = '';
      defines.LIT_MOSS_MASK = mossy.source;
      uniforms.mossColor = { value: new Vector4(...(s.color.map((c) => Math.max(c, 0)) as [number, number, number]), clamp(s.perceptualRoughness, 0, 1)) };
      uniforms.moss = { value: new Vector4(clamp(s.facing, -1, 1), Math.max(s.softness, 1e-3), Math.min(s.amount, 1), clamp(s.flatten, 0, 1)) };
    }
  }
  let wet: ResolvedSurfaceDetail['wetness'] = null;
  if (wetness) {
    const w = { ...WETNESS_SOAKED, ...(wetness === true ? {} : wetness) };
    if (w.amount > 0) {
      wet = Object.freeze({ ...w, source: surfaceMaskSource(w.mask, hasMask) });
      defines.LIT_WETNESS = '';
      defines.LIT_WET_MASK = wet.source;
      uniforms.wetness = { value: new Vector3(Math.min(w.amount, 1), clamp(w.darkening, 0, 1), clamp(w.perceptualRoughness, 0, 1)) };
      if (w.height) {
        defines.LIT_WET_HEIGHT = '';
        uniforms.wetHeight = { value: new Vector2(w.height.level, Math.max(w.height.fade, 1e-3)) };
      }
    }
  }
  const sources = [mossy?.source ?? 0, wet?.source ?? 0];
  if (sources.some((s) => s >= 1 && s <= 4)) {
    defines.LIT_SURFACE_MASK = '';
    uniforms.surfaceMaskTexture = { value: surfaceMaskTexture };
  }
  return { detailNormal: detail, moss: mossy, wetness: wet, defines, uniforms };
}

/** The moss a surface gathers where its shading normal's up component is `up` (WGSL smoothstep). */
export function mossWeight(up: number, moss: Pick<Moss, 'facing' | 'softness' | 'amount'> = MOSS_FOREST, mask = 1): number {
  const softness = Math.max(moss.softness, 1e-3);
  const t = clamp((up - (moss.facing - softness)) / (2 * softness), 0, 1);
  return t * t * (3 - 2 * t) * Math.min(moss.amount, 1) * mask;
}

/** The share of a detail normal left at `distance` metres (1 − WGSL smoothstep). */
export function detailFade(distance: number, detail: Pick<DetailNormalValues, 'fadeStart' | 'fadeEnd'> = DETAIL_NORMAL_DEFAULTS): number {
  const start = Math.max(detail.fadeStart, 0);
  const end = Math.max(detail.fadeEnd, start + 1e-3);
  const t = clamp((distance - start) / (end - start), 0, 1);
  return 1 - t * t * (3 - 2 * t);
}

// The fragment stage's part: uniforms and `surfaceDetail`, after the material and sampling
// chunks (it reads `samplingParams`, `samplingProject` and the axes of a world-mapped material).
export const surfaceDetailShading: string = /* glsl */ `
#if defined(LIT_DETAIL_NORMAL) || defined(LIT_MOSS) || defined(LIT_WETNESS)
#define LIT_SURFACE_DETAIL
#ifdef LIT_DETAIL_NORMAL
uniform sampler2D detailNormalTexture;
// Repeats per base repeat, strength, fade start and end (m).
uniform vec4 detailNormal;
#endif
#ifdef LIT_SURFACE_MASK
uniform sampler2D surfaceMaskTexture;
#endif
#ifdef LIT_MOSS
// Albedo and roughness; facing, softness, amount, flatten.
uniform vec4 mossColor;
uniform vec4 moss;
#endif
#ifdef LIT_WETNESS
// Amount, darkening, roughness; the height's level and fade (m).
uniform vec3 wetness;
#ifdef LIT_WET_HEIGHT
uniform vec2 wetHeight;
#endif
#endif

// render-engine surface_mask: 1 without one, else a channel of the mask's texel or the vertex colour.
float surfaceMask(int source, vec4 texel) {
    if (source == 0) return 1.0;
    if (source <= 4) return texel[source - 1];
    return vColor[(source - 5) & 3];
}

vec3 surfaceTangent(vec3 v, vec3 N) {
    vec3 t = v - N * dot(N, v);
    return t * inversesqrt(max(dot(t, t), 1e-12));
}

#ifdef LIT_DETAIL_NORMAL
// render-engine detail_slope: the detail map's slopes in the world along the surface at N.
vec3 detailSlope(vec3 N, vec3 worldNormal, bool flip, vec3 dwx, vec3 dwy, vec2 duvx, vec2 duvy) {
    float scale = detailNormal.x;
#ifdef LIT_SAMPLING_WORLD
    float per = scale / samplingParams[0].x;
    vec3 n = vNormal * inversesqrt(max(dot(vNormal, vNormal), 1e-20));
#if LIT_SAMPLING_MAPPING == 1
    vec3 projections = vec3(0.0);
    projections[LIT_SAMPLING_AXIS] = 1.0;
#else
    vec3 projections = pow(abs(n), vec3(samplingParams[1].y));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
    projections = mix(vec3(0.0), projections, greaterThanEqual(projections, vec3(samplingParams[1].z)));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
#endif
    vec3 slope = vec3(0.0);
    for (int p = 0; p < 3; p++) {
        float weight = projections[p];
        if (weight <= 0.0) continue;
        vec2 t = textureGrad(detailNormalTexture, samplingProject(vWorld, p) * per, samplingProject(dwx, p) * per, samplingProject(dwy, p) * per).xy * 2.0 - 1.0;
        // The map's +Y towards decreasing v (render-engine #355).
        slope += weight * (t.x * surfaceTangent(samplingAxisU(p), N) - t.y * surfaceTangent(samplingAxisV(p), N));
    }
    return slope;
#elif defined(LIT_LAYERED)
    // A layered surface (#393): world-mapped by the base layer's tile, triplanar as its layers.
    float per = scale * layeredLayers[0].x;
    vec3 n = litLayeredNormal * inversesqrt(max(dot(litLayeredNormal, litLayeredNormal), 1e-20));
    vec3 projections = pow(abs(n), vec3(layeredProjection.x));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
    projections = mix(vec3(0.0), projections, greaterThanEqual(projections, vec3(layeredProjection.y)));
    projections /= max(projections.x + projections.y + projections.z, 1e-20);
    vec3 slope = vec3(0.0);
    for (int p = 0; p < 3; p++) {
        float weight = projections[p];
        if (weight <= 0.0) continue;
        vec2 t = textureGrad(detailNormalTexture, layerProject(vWorld, p) * per, layerProject(dwx, p) * per, layerProject(dwy, p) * per).xy * 2.0 - 1.0;
        slope += weight * (t.x * surfaceTangent(layerAxisU(p), N) - t.y * surfaceTangent(layerAxisV(p), N));
    }
    return slope;
#else
    vec2 t = textureGrad(detailNormalTexture, vUv * scale, duvx * scale, duvy * scale).xy * 2.0 - 1.0;
    if (flip) t = -t;
    vec3 T;
    vec3 B;
    if (vHasTangents > 0.5) {
        T = vTangent.xyz;
        B = vTangent.w * cross(worldNormal, T);
    } else {
        // Schüler's cotangent frame around the authored normal.
        vec3 dp2perp = cross(dwy, vNormal);
        vec3 dp1perp = cross(vNormal, dwx);
        // The UV gradients times the screen's handedness about the normal (positive on a front
        // face with WebGL's y up): by its sign, T towards increasing u on either face and B
        // towards decreasing v, glTF's bitangent (render-engine #355).
        float handedness = dot(vNormal, cross(dwx, dwy)) < 0.0 ? -1.0 : 1.0;
        T = handedness * (dp2perp * duvx.x + dp1perp * duvy.x);
        B = -handedness * (dp2perp * duvx.y + dp1perp * duvy.y);
    }
    return t.x * surfaceTangent(T, N) + t.y * surfaceTangent(B, N);
#endif
}
#endif

// render-engine surface_detail: moss, the faded detail normal, then wetness; returns the normal.
vec3 surfaceDetail(inout MaterialSample m, vec3 N, vec3 worldNormal, bool flip) {
    vec3 dwx = dFdx(vWorld);
    vec3 dwy = dFdy(vWorld);
    vec2 duvx = dFdx(vUv);
    vec2 duvy = dFdy(vUv);
    vec4 texel = vec4(1.0);
#ifdef LIT_SURFACE_MASK
    // At its UV set (#337), with that set's gradients.
    texel = textureGrad(surfaceMaskTexture, LIT_SURFACE_MASK_UV, dFdx(LIT_SURFACE_MASK_UV), dFdy(LIT_SURFACE_MASK_UV));
#endif
    float relief = 1.0;
#ifdef LIT_MOSS
    float w = smoothstep(moss.x - moss.y, moss.x + moss.y, N.y) * moss.z * surfaceMask(LIT_MOSS_MASK, texel);
    m.baseColor.rgb = mix(m.baseColor.rgb, mossColor.rgb, w);
    m.perceptualRoughness = mix(m.perceptualRoughness, mossColor.w, w);
    m.metallic *= 1.0 - w;
    relief = 1.0 - w * moss.w;
    vec3 vertex = normalize(worldNormal);
    N = normalize(mix(dot(N, vertex) >= 0.0 ? vertex : -vertex, N, relief));
#endif
#ifdef LIT_DETAIL_NORMAL
    float strength = detailNormal.y * (1.0 - smoothstep(detailNormal.z, detailNormal.w, distance(cameraPosition, vWorld))) * relief;
    if (strength > 0.0) {
        N = normalize(N + strength * detailSlope(N, worldNormal, flip, dwx, dwy, duvx, duvy));
    }
#endif
#ifdef LIT_WETNESS
    float wet = wetness.x * surfaceMask(LIT_WET_MASK, texel);
#ifdef LIT_WET_HEIGHT
    wet *= 1.0 - smoothstep(wetHeight.x, wetHeight.x + wetHeight.y, vWorld.y);
#endif
    m.baseColor.rgb *= 1.0 - wetness.y * wet;
    m.perceptualRoughness = mix(m.perceptualRoughness, min(m.perceptualRoughness, wetness.z), wet);
#endif
    return N;
}
#endif
`;
