// Layered surfaces (render-engine `layered::LayeredSurface`, #393): rock and ground blended from a
// small library of tiling materials by masks, as asset-tooling's layered kits ship them (pieces
// without UVs or tangents, their masks in `_SURFACE_MASK`: R soil, G moss, B grass, A cavity). A
// base layer and up to three overlays, each laid over the ones before it by its cover (a mask
// channel through a threshold, times slope and aspect terms), read triplanar in the object's frame
// or the world, then darkened in the cavities: what `lit.wgsl`'s `sample_material_layered`
// computes. `layerShares` is the CPU reference of the weights, checked against render-engine's
// (`tests/fixtures/layered/shares.json`).

import { Vector4 } from 'three';
import type { Texture } from 'three';

/** A mask channel. */
export type LayerChannel = 'r' | 'g' | 'b' | 'a';

/**
 * One tiling material of a layer library: an sRGB colour texture and optionally a tangent-space
 * normal map (+Y up, as data), both repeating, read triplanar.
 */
export interface SurfaceLayer {
  color: Texture;
  normal?: Texture | null;
  /** Metres one repeat covers. */
  metresPerTile: number;
  /** Default 0.95. */
  perceptualRoughness?: number;
  /** Scales the normal map's slopes (default 1). */
  normalStrength?: number;
}

/** A mask value's cover: none below `start`, all from `start + width` (a smoothstep). */
export interface Threshold {
  start: number;
  width: number;
}

/** Cover by the vertex normal's world up component: none below `facing - softness`, all above `facing + softness`. */
export interface Slope {
  facing: number;
  softness: number;
}

/** Cover by the cosine between the vertex normal and a world horizontal `direction` ([x, z]). */
export interface Aspect {
  direction: readonly [number, number];
  facing: number;
  softness: number;
}

/** How much of what lies below an overlay covers: `amount` × the mask (through `threshold`) × slope × aspect. */
export interface Cover {
  /** The mask channel (none: 1). */
  mask?: LayerChannel | null;
  threshold?: Threshold | null;
  /** Default 1. */
  amount?: number;
  slope?: Slope | null;
  aspect?: Aspect | null;
}

export interface Overlay {
  layer: SurfaceLayer;
  cover: Cover;
}

/** The cavities darkened towards `color` (a multiplier, linear RGB) by `strength` × the mask channel. */
export interface Cavity {
  mask: LayerChannel;
  strength: number;
  color: readonly [number, number, number];
}

/** A layered surface (render-engine `LayeredSurface`). */
export interface LayeredSurface {
  base: SurfaceLayer;
  /** Up to three overlays in blend order; null entries are skipped. */
  overlays?: readonly (Overlay | null)[];
  /** The geometry's `_surface_mask` attribute (default) or the material's `surfaceMaskTexture`. */
  masks?: 'attribute' | 'texture';
  cavity?: Cavity | null;
  /** The object's frame (default) or the world's. */
  projection?: 'object' | 'world';
  /** The triplanar blend's sharpness (default 4). */
  sharpness?: number;
  /** Projections below this share are not read (default 0.05, at most 0.3). */
  skipBelow?: number;
}

/** The blend's weights at a point (render-engine `LayerShares`): base first, summing to 1, and the cavity's darkening. */
export interface LayerShares {
  shares: [number, number, number, number];
  cavity: number;
}

const CHANNELS: Record<LayerChannel, number> = { r: 0, g: 1, b: 2, a: 3 };

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
/** GLSL's smoothstep. */
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

function channel(name: LayerChannel): number {
  if (!(name in CHANNELS)) throw new Error(`unknown mask channel ${name}`);
  return CHANNELS[name];
}

/** An overlay's cover at the masks `mask` (RGBA in [0, 1]) and the unit world vertex normal `normal` (render-engine `Cover::weight`). */
export function coverWeight(cover: Cover, mask: readonly number[], normal: readonly number[]): number {
  let w = cover.mask ? mask[channel(cover.mask)] : 1;
  if (cover.threshold) w = smoothstep(cover.threshold.start, cover.threshold.start + Math.max(cover.threshold.width, 1e-3), w);
  if (cover.slope) {
    const soft = Math.max(cover.slope.softness, 1e-3);
    w *= smoothstep(cover.slope.facing - soft, cover.slope.facing + soft, normal[1]);
  }
  if (cover.aspect) {
    const soft = Math.max(cover.aspect.softness, 1e-3);
    const [x, z] = cover.aspect.direction;
    const length = Math.hypot(x, z);
    const cos = length > 0 ? (normal[0] * x + normal[2] * z) / length : 0;
    w *= smoothstep(cover.aspect.facing - soft, cover.aspect.facing + soft, cos);
  }
  return clamp(w * clamp(cover.amount ?? 1, 0, 1), 0, 1);
}

/** Each layer's share where the masks are `mask` and the world vertex normal `normal` (render-engine `LayeredSurface::shares`). */
export function layerShares(surface: LayeredSurface, mask: readonly number[], normal: readonly number[]): LayerShares {
  const shares: [number, number, number, number] = [1, 0, 0, 0];
  (surface.overlays ?? []).slice(0, 3).forEach((overlay, k) => {
    if (!overlay) return;
    const w = coverWeight(overlay.cover, mask, normal);
    for (let i = 0; i <= k; i += 1) shares[i] *= 1 - w;
    shares[k + 1] = w;
  });
  const cavity = surface.cavity ? clamp(Math.max(surface.cavity.strength, 0) * mask[channel(surface.cavity.mask)], 0, 1) : 0;
  return { shares, cavity };
}

/** The blended colour of layers whose linear colours are `colors` (base first), darkened in the cavity. */
export function layeredColor(s: LayerShares, colors: readonly (readonly number[])[], cavityColor: readonly number[]): [number, number, number] {
  return [0, 1, 2].map((c) => s.shares.reduce((sum, share, k) => sum + share * (colors[k]?.[c] ?? 0), 0) * (1 + (cavityColor[c] - 1) * s.cavity)) as [number, number, number];
}

/** A layered surface resolved: the defines and uniforms a LitMaterial takes. */
export interface ResolvedLayered {
  surface: Readonly<LayeredSurface>;
  defines: Record<string, string | number>;
  uniforms: Record<string, { value: unknown }>;
}

/** Whether two layers are the same (render-engine `SurfaceLayer`'s equality, after defaults). */
function sameLayer(a: SurfaceLayer, b: SurfaceLayer): boolean {
  return (
    a.color === b.color &&
    (a.normal ?? null) === (b.normal ?? null) &&
    a.metresPerTile === b.metresPerTile &&
    (a.perceptualRoughness ?? 0.95) === (b.perceptualRoughness ?? 0.95) &&
    (a.normalStrength ?? 1) === (b.normalStrength ?? 1)
  );
}

// render-engine `layered::bits`.
const WORLD = 1;
const MASK_TEXTURE = 2;
const OVERLAY = 4;
const NORMAL = 1 << 5;
const SLOPE = 1 << 9;
const ASPECT = 1 << 12;
const THRESHOLD = 1 << 15;
const CAVITY = 1 << 18;

/**
 * A LitMaterial's layered surface, packed as render-engine's `layered::uniform` packs it: the
 * defines (LIT_LAYERED, which layers and normal maps are bound, the projection, the mask source)
 * and uniforms. `surfaceMaskTexture` is the material's mask texture, for `masks: 'texture'`.
 */
export function resolveLayered(surface: LayeredSurface, surfaceMaskTexture: Texture | null = null): ResolvedLayered {
  if (!surface.base?.color) throw new Error('a layered surface needs its base layer');
  const overlays = (surface.overlays ?? []).slice(0, 3);
  const layers = [surface.base, ...[0, 1, 2].map((k) => overlays[k]?.layer ?? null)];
  const defines: ResolvedLayered['defines'] = { LIT_LAYERED: '' };
  const uniforms: ResolvedLayered['uniforms'] = {};
  let mode = 0;
  let masks = 0;
  if (surface.projection === 'world') {
    mode |= WORLD;
    defines.LIT_LAYERED_WORLD = '';
  }
  if (surface.masks === 'texture') {
    if (surfaceMaskTexture) {
      mode |= MASK_TEXTURE;
      defines.LIT_LAYERED_MASK_TEXTURE = '';
      uniforms.layerMaskTexture = { value: surfaceMaskTexture };
    } else {
      // No mask texture: every mask reads 1, as an unbound slot's white texel.
      defines.LIT_LAYERED_MASK_WHITE = '';
    }
  }
  const tiles = [0, 0, 0, 0];
  const roughness = [0, 0, 0, 0];
  const strength = [0, 0, 0, 0];
  layers.forEach((layer, k) => {
    if (!layer) return;
    if (!layer.color) throw new Error(`layer ${k} needs its colour texture`);
    defines[`LIT_LAYER${k}`] = '';
    uniforms[`layerColor${k}`] = { value: layer.color };
    const s = Math.max(layer.normalStrength ?? 1, 0);
    if (layer.normal && s > 0) {
      mode |= NORMAL << k;
      defines[`LIT_LAYER_NORMAL${k}`] = '';
      uniforms[`layerNormal${k}`] = { value: layer.normal };
    }
    tiles[k] = 1 / Math.max(layer.metresPerTile, 1e-4);
    roughness[k] = clamp(layer.perceptualRoughness ?? 0.95, 0, 1);
    strength[k] = s;
  });
  const cover = [0, 1, 2].map(() => new Vector4());
  const terms = [0, 1, 2].map(() => new Vector4());
  const aspect = [0, 1, 2].map(() => new Vector4());
  overlays.forEach((overlay, k) => {
    if (!overlay) return;
    mode |= OVERLAY << k;
    const c = overlay.cover;
    masks |= (c.mask ? 1 + channel(c.mask) : 0) << (3 * k);
    cover[k].set(0, 0, clamp(c.amount ?? 1, 0, 1), 0);
    if (c.threshold) {
      mode |= THRESHOLD << k;
      cover[k].x = c.threshold.start;
      cover[k].y = Math.max(c.threshold.width, 1e-3);
    }
    if (c.slope) {
      mode |= SLOPE << k;
      terms[k].x = c.slope.facing;
      terms[k].y = Math.max(c.slope.softness, 1e-3);
    }
    if (c.aspect) {
      mode |= ASPECT << k;
      terms[k].z = c.aspect.facing;
      terms[k].w = Math.max(c.aspect.softness, 1e-3);
      const [x, z] = c.aspect.direction;
      const length = Math.hypot(x, z);
      aspect[k].set(length > 0 ? x / length : 0, length > 0 ? z / length : 0, 0, 0);
    }
  });
  // A layer the same as an earlier one is read as that one (render-engine `layered::uniform`).
  let alias = 0;
  layers.forEach((layer, k) => {
    const first = layer ? layers.slice(0, k).findIndex((l) => l !== null && sameLayer(l, layer)) : -1;
    alias |= (first < 0 ? k : first) << (2 * k);
  });
  const cavity = new Vector4();
  if (surface.cavity) {
    mode |= CAVITY;
    masks |= (1 + channel(surface.cavity.mask)) << 9;
    const [r, g, b] = surface.cavity.color;
    cavity.set(Math.max(r, 0), Math.max(g, 0), Math.max(b, 0), Math.max(surface.cavity.strength, 0));
  }
  Object.assign(uniforms, {
    layeredMode: { value: [mode >>> 0, masks >>> 0, alias >>> 0] },
    layeredTiles: { value: new Vector4(...tiles) },
    layeredRoughness: { value: new Vector4(...roughness) },
    layeredNormal: { value: new Vector4(...strength) },
    layeredCover: { value: cover },
    layeredTerms: { value: terms },
    layeredAspect: { value: aspect },
    layeredCavity: { value: cavity },
    layeredProjection: { value: new Vector4(clamp(surface.sharpness ?? 4, 1, 64), clamp(surface.skipBelow ?? 0.05, 0, 0.3), 0, 0) },
  });
  return { surface: Object.freeze({ ...surface }), defines, uniforms };
}

// The vertex stage's part: the masks, and the object's frame for its projection.
export const layeredVertexDeclarations: string = /* glsl */ `
#ifdef LIT_LAYERED
// _SURFACE_MASK (render-engine MeshData::surface_mask): zero where the geometry has none.
in vec4 _surface_mask;
out vec4 vSurfaceMask;
#ifndef LIT_LAYERED_WORLD
// The object's (instance's) frame: the position in it and its linear part.
out vec3 vLayerPosition;
flat out mat3 vLayerLinear;
#endif
#endif
`;

export const layeredVertexMain: string = /* glsl */ `
#ifdef LIT_LAYERED
    vSurfaceMask = _surface_mask;
#ifndef LIT_LAYERED_WORLD
    vLayerPosition = position;
    vLayerLinear = mat3(litObjectMatrix());
#endif
#endif
`;

const layerSamplers = [0, 1, 2, 3]
  .map((k) => `#ifdef LIT_LAYER${k}\nuniform sampler2D layerColor${k};\n#endif\n#ifdef LIT_LAYER_NORMAL${k}\nuniform sampler2D layerNormal${k};\n#endif\n`)
  .join('');

const layerReads = ['x', 'y', 'z', 'w']
  .map(
    (c, k) => `#ifdef LIT_LAYER${k}
    if (shares.${c} > LAYER_SKIP) {
        color += shares.${c} * layerColor(layerColor${k}, f, layeredTiles.${c});
#ifdef LIT_LAYER_NORMAL${k}
        normal += shares.${c} * layerNormal(layerNormal${k}, f, layeredTiles.${c}, layeredNormal.${c});
#else
        normal += shares.${c} * vec4(0.0, 0.0, 0.0, 1.0);
#endif
        used += shares.${c};
    }
#endif
`,
  )
  .join('');

// The fragment stage's part, after MaterialSample: `layeredSample`, which `sampleMaterial` returns
// under LIT_LAYERED (render-engine sample_material_layered).
export const layeredShading: string = /* glsl */ `
#ifdef LIT_LAYERED
${layerSamplers}#ifdef LIT_LAYERED_MASK_TEXTURE
uniform sampler2D layerMaskTexture;
#endif
// render-engine layered::uniform: the mode bits and mask channels; per layer 1 / metres per tile,
// roughness, normal strength; per overlay its cover, slope and aspect terms, aspect direction; the
// cavity colour and strength; the triplanar sharpness and skip.
uniform uvec3 layeredMode;
uniform vec4 layeredTiles;
uniform vec4 layeredRoughness;
uniform vec4 layeredNormal;
uniform vec4 layeredCover[3];
uniform vec4 layeredTerms[3];
uniform vec4 layeredAspect[3];
uniform vec4 layeredCavity;
uniform vec4 layeredProjection;
in vec4 vSurfaceMask;
#ifndef LIT_LAYERED_WORLD
in vec3 vLayerPosition;
flat in mat3 vLayerLinear;
#endif
#define LAYER_SKIP 0.002

float layerChannel(vec4 mask, uint code) {
    return code == 0u ? 1.0 : mask[int((code - 1u) & 3u)];
}

// render-engine layer_cover.
float layerCover(int k, vec4 mask, vec3 n) {
    uint bits = layeredMode.x;
    uint shift = uint(k);
    float w = layerChannel(mask, (layeredMode.y >> (3u * shift)) & 7u);
    vec4 cover = layeredCover[k];
    if ((bits & (32768u << shift)) != 0u) w = smoothstep(cover.x, cover.x + cover.y, w);
    vec4 terms = layeredTerms[k];
    if ((bits & (512u << shift)) != 0u) w *= smoothstep(terms.x - terms.y, terms.x + terms.y, n.y);
    if ((bits & (4096u << shift)) != 0u) {
        vec2 d = layeredAspect[k].xy;
        w *= smoothstep(terms.z - terms.w, terms.z + terms.w, n.x * d.x + n.z * d.y);
    }
    return clamp(w * cover.z, 0.0, 1.0);
}

// render-engine layer_shares: an overlay takes its cover of everything below it.
vec4 layerShares(vec4 mask, vec3 n) {
    uint bits = layeredMode.x;
    vec4 shares = vec4(1.0, 0.0, 0.0, 0.0);
    if ((bits & 4u) != 0u) {
        float w = layerCover(0, mask, n);
        shares = vec4(shares.x * (1.0 - w), w, 0.0, 0.0);
    }
    if ((bits & 8u) != 0u) {
        float w = layerCover(1, mask, n);
        shares = vec4(shares.xy * (1.0 - w), w, 0.0);
    }
    if ((bits & 16u) != 0u) {
        float w = layerCover(2, mask, n);
        shares = vec4(shares.xyz * (1.0 - w), w);
    }
    return shares;
}

vec2 layerProject(vec3 p, int k) {
    return k == 0 ? vec2(p.z, -p.y) : k == 2 ? vec2(p.x, -p.y) : p.xz;
}
vec3 layerAxisU(int k) { return k == 0 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0); }
vec3 layerAxisV(int k) { return k == 1 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, -1.0, 0.0); }
vec3 layerTangent(vec3 v, vec3 N) {
    vec3 t = v - N * dot(N, v);
    return t * inversesqrt(max(dot(t, t), 1e-12));
}

// render-engine LayerFrame: the fragment in the projection frame with its screen derivatives, each
// projection's weight, and the world directions of each projection's u and v along the surface.
struct LayerFrame {
    vec3 p;
    vec3 dx;
    vec3 dy;
    vec3 weights;
    vec3 u[3];
    vec3 v[3];
};

LayerFrame layerFrame(vec3 worldNormal) {
    LayerFrame f;
#ifdef LIT_LAYERED_WORLD
    mat3 linear = mat3(1.0);
    vec3 n = worldNormal;
    f.p = vWorld;
#else
    mat3 linear = vLayerLinear;
    vec3 n = transpose(linear) * worldNormal;
    n *= inversesqrt(max(dot(n, n), 1e-20));
    f.p = vLayerPosition;
#endif
    f.dx = dFdx(f.p);
    f.dy = dFdy(f.p);
    vec3 w = pow(abs(n), vec3(layeredProjection.x));
    w /= max(w.x + w.y + w.z, 1e-20);
    w = mix(vec3(0.0), w, greaterThanEqual(w, vec3(layeredProjection.y)));
    f.weights = w / max(w.x + w.y + w.z, 1e-20);
    for (int k = 0; k < 3; k++) {
        f.u[k] = layerTangent(linear * layerAxisU(k), worldNormal);
        f.v[k] = layerTangent(linear * layerAxisV(k), worldNormal);
    }
    return f;
}

vec3 layerColor(sampler2D t, LayerFrame f, float perMetre) {
    vec3 c = vec3(0.0);
    for (int k = 0; k < 3; k++) {
        float w = f.weights[k];
        if (w <= 0.0) continue;
        c += w * textureGrad(t, layerProject(f.p, k) * perMetre, layerProject(f.dx, k) * perMetre, layerProject(f.dy, k) * perMetre).rgb;
    }
    return c;
}

// xyz the map's slopes in the world along the surface (the map's +Y towards decreasing v, glTF's
// frame), w its normal part.
vec4 layerNormal(sampler2D t, LayerFrame f, float perMetre, float strength) {
    vec4 acc = vec4(0.0);
    for (int k = 0; k < 3; k++) {
        float w = f.weights[k];
        if (w <= 0.0) continue;
        vec3 n = textureGrad(t, layerProject(f.p, k) * perMetre, layerProject(f.dx, k) * perMetre, layerProject(f.dy, k) * perMetre).rgb * 2.0 - 1.0;
        acc += w * vec4(strength * (n.x * f.u[k] - n.y * f.v[k]), n.z);
    }
    return acc;
}

MaterialSample layeredSample() {
    vec3 n = vNormal * inversesqrt(max(dot(vNormal, vNormal), 1e-20));
    LayerFrame f = layerFrame(n);
#if defined(LIT_LAYERED_MASK_TEXTURE)
    vec4 mask = texture(layerMaskTexture, LIT_SURFACE_MASK_UV);
#elif defined(LIT_LAYERED_MASK_WHITE)
    vec4 mask = vec4(1.0);
#else
    vec4 mask = vSurfaceMask;
#endif
    vec4 shares = layerShares(mask, n);
    // A layer the same as an earlier one (the grass overlay that is the moss) is read once
    // (render-engine's layered_mode.z: the layer each is read as, 2 bits each).
    if (layeredMode.z != 228u) {
        for (int k = 1; k < 4; k++) {
            int to = int((layeredMode.z >> (2u * uint(k))) & 3u);
            if (to != k) {
                shares[to] += shares[k];
                shares[k] = 0.0;
            }
        }
    }
    vec3 color = vec3(0.0);
    vec4 normal = vec4(0.0);
    float used = 0.0;
${layerReads}    float k = 1.0 / max(used, 1e-6);
    color *= k;
    normal *= k;
    if ((layeredMode.x & ${CAVITY}u) != 0u) {
        float cavity = clamp(layeredCavity.w * layerChannel(mask, (layeredMode.y >> 9u) & 7u), 0.0, 1.0);
        color *= mix(vec3(1.0), layeredCavity.rgb, cavity);
    }
    MaterialSample m;
    m.baseColor = vColor * baseColor * vec4(color, 1.0);
    m.emissive = emissive;
    m.metallic = metallic;
    m.perceptualRoughness = dot(shares, layeredRoughness);
    m.diffuseOcclusion = 1.0;
    m.Nw = normal.xyz;
    m.Nt = vec3(0.0, 0.0, normal.w);
    return m;
}
#endif
`;

// ---------------------------------------------------------------- asset-tooling's layered kits

/** How wide the moss threshold's ramp is and how much moss covers at most (asset-tooling's `SURFACE_WEATHERING`, not in the descriptor). */
export const LAYERED_MOSS_WIDTH = 0.3;
export const LAYERED_MOSS_AMOUNT = 0.9;
/** What the cavities darken towards (the descriptor's `blend`). */
export const LAYERED_CAVITY_COLOR: readonly [number, number, number] = Object.freeze([0.18, 0.17, 0.16] as const);

/** A layered kit's `surface` block (render-engine-kits `SurfaceBlock`). */
export interface SurfaceBlock {
  /** The pieces' one material: the parts the blend replaces. */
  material: string;
  /** What each mask channel holds (`soil`, `moss`, `grass`, `cavity`). */
  channels: Partial<Record<LayerChannel, string>>;
  /** The library's bundle entry. */
  library: string;
  layers: Record<string, { material: string; tileMetres: number }>;
  weathering: Record<string, { moss: number; cavity: number }>;
}

/** A descriptor's layered `surface` block, or null (render-engine-kits `SurfaceBlock::from_descriptor`). */
export function surfaceBlock(descriptor: { surface?: unknown } | null | undefined): SurfaceBlock | null {
  const s = descriptor?.surface as Record<string, any> | undefined;
  if (s?.mode !== 'layered' || typeof s.material !== 'string' || typeof s.library?.key !== 'string') return null;
  const channels: SurfaceBlock['channels'] = {};
  for (const c of ['r', 'g', 'b', 'a'] as const) if (typeof s.channels?.[c] === 'string') channels[c] = s.channels[c];
  const layers: SurfaceBlock['layers'] = {};
  for (const [name, l] of Object.entries((s.library.layers ?? {}) as Record<string, any>)) {
    if (typeof l?.material === 'string') layers[name] = { material: l.material, tileMetres: typeof l.tileMetres === 'number' ? l.tileMetres : 1 };
  }
  const weathering: SurfaceBlock['weathering'] = {};
  for (const [name, w] of Object.entries((s.weathering ?? {}) as Record<string, any>)) {
    weathering[name] = { moss: typeof w?.moss === 'number' ? w.moss : 0.25, cavity: typeof w?.cavity === 'number' ? w.cavity : 1 };
  }
  return { material: s.material, channels, library: s.library.key, layers, weathering };
}

/** The channel that holds `what`, if any. */
function channelOf(block: SurfaceBlock, what: string): LayerChannel | null {
  return (['r', 'g', 'b', 'a'] as const).find((c) => block.channels[c] === what) ?? null;
}

/**
 * The LayeredSurface a layered kit's blend describes at `weathering` (render-engine-kits
 * `Loader::layered_surface`): the base layer the channels do not name (limestone, by name order);
 * over it moss by its channel through the weathering's threshold, soil by its, the grass layer
 * (moss without one) by its; the cavity by its channel. `library(material)` gives a library
 * material's colour and normal textures and roughness (three's GLTFLoader material: `map`,
 * `normalMap`, `roughness`).
 */
export function kitLayeredSurface(
  block: SurfaceBlock,
  weathering: string,
  library: (material: string) => { color: Texture; normal?: Texture | null; perceptualRoughness?: number } | null,
): LayeredSurface {
  const w = block.weathering[weathering];
  if (!w) throw new Error(`no weathering ${weathering}`);
  const layer = (name: string): SurfaceLayer => {
    const l = block.layers[name];
    if (!l) throw new Error(`the library has no layer ${name}`);
    const m = library(l.material);
    if (!m) throw new Error(`the library has no material ${l.material}`);
    return { color: m.color, normal: m.normal ?? null, metresPerTile: l.tileMetres, perceptualRoughness: m.perceptualRoughness ?? 0.95 };
  };
  const base = Object.keys(block.layers).sort().find((name) => !channelOf(block, name));
  if (!base) throw new Error('the library has no base layer');
  const moss = block.layers.moss ? layer('moss') : null;
  const overlays: (Overlay | null)[] = [null, null, null];
  const g = channelOf(block, 'moss');
  if (moss && g) overlays[0] = { layer: moss, cover: { mask: g, threshold: { start: w.moss, width: LAYERED_MOSS_WIDTH }, amount: LAYERED_MOSS_AMOUNT } };
  const r = channelOf(block, 'soil');
  if (block.layers.soil && r) overlays[1] = { layer: layer('soil'), cover: { mask: r } };
  const b = channelOf(block, 'grass');
  const grass = block.layers.grass ? layer('grass') : moss;
  if (grass && b) overlays[2] = { layer: grass, cover: { mask: b } };
  const a = channelOf(block, 'cavity');
  return { base: layer(base), overlays, cavity: a ? { mask: a, strength: w.cavity, color: LAYERED_CAVITY_COLOR } : null };
}
