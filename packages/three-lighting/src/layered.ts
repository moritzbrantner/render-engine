// Layered surfaces (render-engine `layered::LayeredSurface`, #393, #549): rock and ground blended
// from a small library of tiling materials by masks, as asset-tooling's layered kits ship them
// (pieces without UVs or tangents, their masks in `_SURFACE_MASK`: R soil, G moss, B grass, A
// cavity). A base layer and up to seven overlays, each laid over the ones before it by its cover (a
// mask channel through a threshold, times slope and aspect terms), read triplanar in the object's
// frame or the world, then darkened in the cavities: what `lit.wgsl`'s `sample_material_layered`
// computes. The layers' colours are layers of one 2D array texture and their normal maps of
// another (`LayerLibrary`, `layerArray`); the masks come from two RGBA8 attributes
// (`_surface_mask`, `_surface_mask_1`) or two mask textures. `layerShares` is the CPU reference of
// the weights, checked against render-engine's (`tests/fixtures/layered/shares.json`).

import { DataArrayTexture, LinearFilter, LinearMipmapLinearFilter, NoColorSpace, RepeatWrapping, RGBAFormat, SRGBColorSpace, UnsignedByteType, Vector4 } from 'three';
import type { MagnificationTextureFilter, MinificationTextureFilter, Texture } from 'three';
import { HEX_DEFAULTS, HEX_ROTATIONS } from './sampling.js';
import type { HexTiling } from './sampling.js';

/** The most layers a surface blends: a base and `MAX_OVERLAYS` overlays (render-engine `MAX_LAYERS`). */
export const MAX_LAYERS = 8;
/** The most overlays over the base. */
export const MAX_OVERLAYS = MAX_LAYERS - 1;

/** A mask channel: R–A of the first mask, r1–a1 of the second. */
export type LayerChannel = 'r' | 'g' | 'b' | 'a' | 'r1' | 'g1' | 'b1' | 'a1';

/**
 * A layered surface's textures (render-engine `LayerLibrary`): two 2D array textures (a
 * `DataArrayTexture`, `layerArray`), one size and format each. Each `SurfaceLayer` names its colour's
 * and its normal map's layer in them.
 */
export interface LayerLibrary {
  /** The layers' colours: sRGB, repeating. */
  colors: Texture;
  /** Their tangent-space normal maps (+Y up, as data), repeating; none: every layer is flat. */
  normals?: Texture | null;
}

/** One tiling material of a layer library, read triplanar: its colour's and normal map's layers in the library's arrays. */
export interface SurfaceLayer {
  /** Its colour's layer in `LayerLibrary.colors`. */
  color: number;
  /** Its normal map's layer in `LayerLibrary.normals` (none: flat). */
  normal?: number | null;
  /** Metres one repeat covers. */
  metresPerTile: number;
  /** Default 0.95. */
  perceptualRoughness?: number;
  /** Scales the normal map's slopes (default 1). */
  normalStrength?: number;
  /**
   * Hex tiling (render-engine `SurfaceLayer::stochastic`, #550; each field defaults to
   * `HEX_DEFAULTS`): each projection reads three randomly offset and rotated copies of the layer's
   * colour and normal map, hashed in the layer's projection space. For stochastic layers (grass,
   * gravel, rock, sand); none (the default) for structured ones (cobbles, planks).
   */
  hex?: HexTiling | null;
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
  /** The array textures its layers are layers of. */
  library: LayerLibrary;
  base: SurfaceLayer;
  /** Up to seven overlays in blend order; null entries are skipped. */
  overlays?: readonly (Overlay | null)[];
  /**
   * The geometry's `_surface_mask` and `_surface_mask_1` attributes (default; zero where it has
   * none), or the material's `surfaceMaskTexture` (1 without one) and `secondMask` (zero without one).
   */
  masks?: 'attribute' | 'texture';
  /** The second mask's texture, at the `surfaceMaskTexture`'s UV set (with `masks: 'texture'`). */
  secondMask?: Texture | null;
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
  shares: number[];
  cavity: number;
}

const CHANNELS: Record<LayerChannel, number> = { r: 0, g: 1, b: 2, a: 3, r1: 4, g1: 5, b1: 6, a1: 7 };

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

/** The overlays as `MAX_OVERLAYS` entries. */
function overlaysOf(surface: LayeredSurface): (Overlay | null)[] {
  const overlays = surface.overlays ?? [];
  if (overlays.length > MAX_OVERLAYS) throw new Error(`a layered surface has at most ${MAX_OVERLAYS} overlays`);
  return Array.from({ length: MAX_OVERLAYS }, (_, k) => overlays[k] ?? null);
}

/** An overlay's cover at the masks `mask` (first RGBA, then second, in [0, 1]; missing ones 0) and the unit world vertex normal `normal` (render-engine `Cover::weight`). */
export function coverWeight(cover: Cover, mask: readonly number[], normal: readonly number[]): number {
  let w = cover.mask ? (mask[channel(cover.mask)] ?? 0) : 1;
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

/**
 * Each layer's share where the masks are `mask` (the first mask's RGBA, then the second's, in
 * [0, 1]; missing entries 0) and the world vertex normal `normal` (render-engine `LayeredSurface::shares`).
 */
export function layerShares(surface: LayeredSurface, mask: readonly number[], normal: readonly number[]): LayerShares {
  const shares = new Array<number>(MAX_LAYERS).fill(0);
  shares[0] = 1;
  overlaysOf(surface).forEach((overlay, k) => {
    if (!overlay) return;
    const w = coverWeight(overlay.cover, mask, normal);
    for (let i = 0; i <= k; i += 1) shares[i] *= 1 - w;
    shares[k + 1] = w;
  });
  const cavity = surface.cavity ? clamp(Math.max(surface.cavity.strength, 0) * (mask[channel(surface.cavity.mask)] ?? 0), 0, 1) : 0;
  return { shares, cavity };
}

/** The blended colour of layers whose linear colours are `colors` (base first; missing ones black), darkened in the cavity. */
export function layeredColor(s: LayerShares, colors: readonly (readonly number[] | null | undefined)[], cavityColor: readonly number[]): [number, number, number] {
  return [0, 1, 2].map((c) => s.shares.reduce((sum, share, k) => sum + share * (colors[k]?.[c] ?? 0), 0) * (1 + (cavityColor[c] - 1) * s.cavity)) as [number, number, number];
}

/** A layered surface resolved: the defines and uniforms a LitMaterial takes. */
export interface ResolvedLayered {
  surface: Readonly<LayeredSurface>;
  defines: Record<string, string | number>;
  uniforms: Record<string, { value: unknown }>;
}

/** A layer's hex tiling with its defaults filled in and checked (null without). */
function layerHex(layer: SurfaceLayer): Required<HexTiling> | null {
  if (!layer.hex) return null;
  const hex: Required<HexTiling> = { ...HEX_DEFAULTS, ...layer.hex };
  if (hex.weight === 'height') hex.weight = 'heightAlpha';
  if (!(hex.rotation in HEX_ROTATIONS)) throw new Error(`unknown hex rotation ${hex.rotation}`);
  if (!['luminance', 'heightAlpha'].includes(hex.weight)) throw new Error(`unknown hex weight ${hex.weight}`);
  return hex;
}

/** Whether two layers are the same (render-engine `SurfaceLayer`'s equality, after defaults). */
function sameLayer(a: SurfaceLayer, b: SurfaceLayer): boolean {
  const [ha, hb] = [layerHex(a), layerHex(b)];
  return (
    a.color === b.color &&
    (a.normal ?? null) === (b.normal ?? null) &&
    a.metresPerTile === b.metresPerTile &&
    (a.perceptualRoughness ?? 0.95) === (b.perceptualRoughness ?? 0.95) &&
    (a.normalStrength ?? 1) === (b.normalStrength ?? 1) &&
    (ha === null || hb === null ? ha === hb : (Object.keys(HEX_DEFAULTS) as (keyof HexTiling)[]).every((key) => ha[key] === hb[key]))
  );
}

// render-engine `layered::bits`: in `layeredMode.x` …
const WORLD = 1;
const MASK_TEXTURE = 2;
const SECOND_MASK_TEXTURE = 4;
const CAVITY = 8;
const SECOND_MASK = 16;
const NORMAL = 1 << 8;
const OVERLAY = 1 << 16;
// … in `layeredMode.z`.
const SLOPE = 1;
const ASPECT = 1 << 8;
const THRESHOLD = 1 << 16;
const CAVITY_CHANNEL_SHIFT = 28;
// … in `layeredHexMode.x` (#550): layer k hex tiled, and weighted by its colour's alpha as height.
const HEX = 1;
const HEIGHT_ALPHA = 1 << 8;

/** The layers an array texture holds, where three knows it (`image.depth`). */
function layerCount(t: Texture): number | null {
  const depth = (t.image as { depth?: unknown } | null | undefined)?.depth;
  return typeof depth === 'number' ? depth : null;
}

function checkLayer(t: Texture, layer: number, what: string) {
  if (!Number.isInteger(layer) || layer < 0 || layer > 0xffff) throw new Error(`${what} layer ${layer} is not an array layer`);
  const count = layerCount(t);
  if (count !== null && layer >= count) throw new Error(`${what} layer ${layer} is past the array's ${count} layers`);
}

/**
 * A LitMaterial's layered surface, packed as render-engine's `layered::uniform` packs it: the
 * defines (LIT_LAYERED, the projection, the mask sources, whether the library has normal maps) and
 * uniforms. `surfaceMaskTexture` is the material's mask texture, for `masks: 'texture'`.
 */
export function resolveLayered(surface: LayeredSurface, surfaceMaskTexture: Texture | null = null): ResolvedLayered {
  if (!surface.base) throw new Error('a layered surface needs its base layer');
  if (!surface.library?.colors) throw new Error('a layered surface needs its library of colours');
  const { colors, normals = null } = surface.library;
  const overlays = overlaysOf(surface);
  const layers = [surface.base, ...overlays.map((o) => o?.layer ?? null)];
  const defines: ResolvedLayered['defines'] = { LIT_LAYERED: '' };
  const uniforms: ResolvedLayered['uniforms'] = { layerColors: { value: colors } };
  let mode = 0;
  let masks = 0;
  let terms = 0;
  if (surface.projection === 'world') {
    mode |= WORLD;
    defines.LIT_LAYERED_WORLD = '';
  }
  const readsSecond = overlays.some((o) => o?.cover.mask && channel(o.cover.mask) >= 4) || (surface.cavity ? channel(surface.cavity.mask) >= 4 : false);
  if (readsSecond) mode |= SECOND_MASK;
  if (surface.masks === 'texture') {
    mode |= MASK_TEXTURE;
    if (surfaceMaskTexture) {
      defines.LIT_LAYERED_MASK_TEXTURE = '';
      uniforms.layerMaskTexture = { value: surfaceMaskTexture };
    } else {
      // No mask texture: every mask reads 1, as an unbound slot's white texel.
      defines.LIT_LAYERED_MASK_WHITE = '';
    }
    if (surface.secondMask) {
      mode |= SECOND_MASK_TEXTURE;
      if (readsSecond) {
        defines.LIT_LAYERED_SECOND_MASK_TEXTURE = '';
        uniforms.layerSecondMaskTexture = { value: surface.secondMask };
      }
    }
  } else if (surface.masks !== undefined && surface.masks !== 'attribute') {
    throw new Error(`unknown layered masks ${surface.masks}`);
  } else if (readsSecond) {
    // The geometry's `_surface_mask_1`: only surfaces that read it carry its varying.
    defines.LIT_LAYERED_SECOND_MASK = '';
  }
  if (normals) {
    defines.LIT_LAYERED_NORMALS = '';
    uniforms.layerNormals = { value: normals };
  }
  const perLayer = layers.map(() => new Vector4());
  const index = new Uint32Array(MAX_LAYERS);
  // Hex tiling (#550): the bits, per layer its lattice scale, exponent, contrast and skip, and its seed.
  const hexMode = [0, 0, 0, 0];
  const hexParams = layers.map(() => new Vector4(0, 0, 0, 0));
  const seeds = new Uint32Array(MAX_LAYERS);
  layers.forEach((layer, k) => {
    if (!layer) return;
    checkLayer(colors, layer.color, `layer ${k}'s colour`);
    const s = Math.max(layer.normalStrength ?? 1, 0);
    const normal = layer.normal ?? null;
    if (normal !== null && normals) checkLayer(normals, normal, `layer ${k}'s normal map`);
    if (normal !== null && normals && s > 0) mode |= NORMAL << k;
    perLayer[k].set(1 / Math.max(layer.metresPerTile, 1e-4), clamp(layer.perceptualRoughness ?? 0.95, 0, 1), s, 0);
    index[k] = (layer.color | ((normal ?? 0) << 16)) >>> 0;
    const hex = layerHex(layer);
    if (hex) {
      hexMode[0] |= HEX << k;
      if (hex.weight === 'heightAlpha') hexMode[0] |= HEIGHT_ALPHA << k;
      hexMode[1] |= HEX_ROTATIONS[hex.rotation] << (2 * k);
      hexParams[k].set(Math.max(hex.scale, 1e-3), clamp(hex.exponent, 1, 64), clamp(hex.contrast, 0.01, 0.99), clamp(hex.skipBelow, 0, 0.3));
      seeds[k] = hex.seed >>> 0;
    }
  });
  if (hexMode[0] !== 0) {
    // Only surfaces with a hex-tiled layer declare its uniforms and the hash.
    defines.LIT_LAYERED_HEX = '';
    Object.assign(uniforms, {
      layeredHexMode: { value: hexMode.map((v) => v >>> 0) },
      layeredHex: { value: hexParams },
      layeredSeed: { value: seeds },
    });
  }
  const cover = overlays.map(() => new Vector4());
  const coverTerms = overlays.map(() => new Vector4());
  const aspect = overlays.map(() => new Vector4());
  overlays.forEach((overlay, k) => {
    if (!overlay) return;
    mode |= OVERLAY << k;
    const c = overlay.cover;
    masks |= (c.mask ? 1 + channel(c.mask) : 0) << (4 * k);
    cover[k].set(0, 0, clamp(c.amount ?? 1, 0, 1), 0);
    if (c.threshold) {
      terms |= THRESHOLD << k;
      cover[k].x = c.threshold.start;
      cover[k].y = Math.max(c.threshold.width, 1e-3);
    }
    if (c.slope) {
      terms |= SLOPE << k;
      coverTerms[k].x = c.slope.facing;
      coverTerms[k].y = Math.max(c.slope.softness, 1e-3);
    }
    if (c.aspect) {
      terms |= ASPECT << k;
      coverTerms[k].z = c.aspect.facing;
      coverTerms[k].w = Math.max(c.aspect.softness, 1e-3);
      const [x, z] = c.aspect.direction;
      const length = Math.hypot(x, z);
      aspect[k].set(length > 0 ? x / length : 0, length > 0 ? z / length : 0, 0, 0);
    }
  });
  const cavity = new Vector4();
  if (surface.cavity) {
    mode |= CAVITY;
    masks |= (1 + channel(surface.cavity.mask)) << CAVITY_CHANNEL_SHIFT;
    const [r, g, b] = surface.cavity.color;
    cavity.set(Math.max(r, 0), Math.max(g, 0), Math.max(b, 0), Math.max(surface.cavity.strength, 0));
  }
  // A layer the same as an earlier one is read as that one (render-engine `layered::uniform`): 3
  // bits per layer.
  let alias = 0;
  layers.forEach((layer, k) => {
    const first = layer ? layers.slice(0, k).findIndex((l) => l !== null && sameLayer(l, layer)) : -1;
    alias |= (first < 0 ? k : first) << (3 * k);
  });
  Object.assign(uniforms, {
    layeredMode: { value: [mode >>> 0, masks >>> 0, terms >>> 0, alias >>> 0] },
    layeredLayers: { value: perLayer },
    layeredIndex: { value: index },
    layeredCover: { value: cover },
    layeredTerms: { value: coverTerms },
    layeredAspect: { value: aspect },
    layeredCavity: { value: cavity },
    layeredProjection: { value: new Vector4(clamp(surface.sharpness ?? 4, 1, 64), clamp(surface.skipBelow ?? 0.05, 0, 0.3), 0, 0) },
  });
  return { surface: Object.freeze({ ...surface }), defines, uniforms };
}

// ---------------------------------------------------------------- library arrays

/** How `layerArray` builds an array. */
export interface LayerArrayOptions {
  /** Colour (sRGB, the default when the first texture is sRGB) or data (normal maps). */
  srgb?: boolean;
  /** Its size: by default the largest of the textures'. Image textures are drawn at it; data textures must have it. */
  size?: readonly [number, number];
}

type Pixels = { data?: ArrayLike<number> | null; width?: number; height?: number };

/**
 * Every texture of `textures` as one layer of a repeating RGBA8 `DataArrayTexture`, in order: the
 * library array a `LayerLibrary` takes. Image-backed textures (a GLTFLoader's, a TextureLoader's)
 * are drawn through a canvas at the array's size; data textures (`DataTexture`, RGBA8) are copied
 * and must have its size. Rows follow each texture's `flipY`, so a layer reads as the texture
 * did. Its filters and anisotropy are the first texture's; mipmaps are generated where its
 * minification filter uses them.
 */
export function layerArray(textures: readonly Texture[], options: LayerArrayOptions = {}): DataArrayTexture {
  if (textures.length === 0) throw new Error('a layer array needs a texture');
  const dims = textures.map((t) => {
    const image = t.image as Pixels | null;
    const width = image?.width ?? 0;
    const height = image?.height ?? 0;
    if (!(width > 0 && height > 0)) throw new Error('a layer texture without a size (not loaded yet?)');
    return [width, height] as const;
  });
  const [width, height] = options.size ?? [Math.max(...dims.map((d) => d[0])), Math.max(...dims.map((d) => d[1]))];
  const bytes = width * height * 4;
  const data = new Uint8Array(bytes * textures.length);
  let canvas: { getContext(kind: '2d', o?: unknown): unknown } | null = null;
  textures.forEach((t, layer) => {
    const image = t.image as Pixels & CanvasImageSource;
    let texels: Uint8Array | Uint8ClampedArray;
    if (image.data) {
      if (dims[layer][0] !== width || dims[layer][1] !== height) throw new Error(`layer ${layer}'s data texture is ${dims[layer][0]}×${dims[layer][1]}, not the array's ${width}×${height}`);
      if (!(image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray) || image.data.length !== bytes) throw new Error(`layer ${layer}'s data texture is not RGBA8`);
      texels = image.data;
      // A data texture's first row is v = 0 unless it flips.
      if (t.flipY) texels = flipRows(texels, width, height);
    } else {
      canvas ??= typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(width, height) : Object.assign(document.createElement('canvas'), { width, height });
      const context = canvas.getContext('2d', { willReadFrequently: true }) as CanvasRenderingContext2D;
      context.clearRect(0, 0, width, height);
      context.drawImage(image, 0, 0, width, height);
      texels = context.getImageData(0, 0, width, height).data;
      // A canvas's first row is the image's top, which a flipped texture reads at v = 1.
      if (t.flipY) texels = flipRows(texels, width, height);
    }
    data.set(texels, layer * bytes);
  });
  const first = textures[0];
  const array = new DataArrayTexture(data, width, height, textures.length);
  array.format = RGBAFormat;
  array.type = UnsignedByteType;
  array.wrapS = array.wrapT = RepeatWrapping;
  array.colorSpace = options.srgb ?? first.colorSpace === SRGBColorSpace ? SRGBColorSpace : NoColorSpace;
  array.magFilter = (first.magFilter ?? LinearFilter) as MagnificationTextureFilter;
  array.minFilter = (first.minFilter ?? LinearMipmapLinearFilter) as MinificationTextureFilter;
  array.anisotropy = first.anisotropy ?? 1;
  array.generateMipmaps = ![1003, 1006].includes(array.minFilter); // NearestFilter, LinearFilter
  array.needsUpdate = true;
  return array;
}

function flipRows(texels: Uint8Array | Uint8ClampedArray, width: number, height: number): Uint8Array {
  const out = new Uint8Array(texels.length);
  const row = width * 4;
  for (let y = 0; y < height; y++) out.set(texels.subarray((height - 1 - y) * row, (height - y) * row), y * row);
  return out;
}

// ---------------------------------------------------------------- shaders

// The vertex stage's part: the masks, and the object's frame for its projection.
export const layeredVertexDeclarations: string = /* glsl */ `
#ifdef LIT_LAYERED
// _SURFACE_MASK (render-engine MeshData::surface_mask): zero where the geometry has none.
in vec4 _surface_mask;
out vec4 vSurfaceMask;
#ifdef LIT_LAYERED_SECOND_MASK
// _SURFACE_MASK_1 (render-engine MeshData::surface_mask_1): zero where the geometry has none.
in vec4 _surface_mask_1;
out vec4 vSurfaceMask1;
#endif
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
#ifdef LIT_LAYERED_SECOND_MASK
    vSurfaceMask1 = _surface_mask_1;
#endif
#ifndef LIT_LAYERED_WORLD
    vLayerPosition = position;
    vLayerLinear = mat3(litObjectMatrix());
#endif
#endif
`;

// The fragment stage's part, after MaterialSample: `layeredSample`, which `sampleMaterial` returns
// under LIT_LAYERED (render-engine sample_material_layered).
export const layeredShading: string = /* glsl */ `
#ifdef LIT_LAYERED
uniform highp sampler2DArray layerColors;
#ifdef LIT_LAYERED_NORMALS
uniform highp sampler2DArray layerNormals;
#endif
#ifdef LIT_LAYERED_MASK_TEXTURE
uniform sampler2D layerMaskTexture;
#endif
#ifdef LIT_LAYERED_SECOND_MASK_TEXTURE
uniform sampler2D layerSecondMaskTexture;
#endif
// render-engine layered::uniform: the mode bits, mask channels, cover terms and aliases; per layer
// 1 / metres per tile, roughness, normal strength, and its array layers (colour | normal << 16);
// per overlay its cover, slope and aspect terms, aspect direction; the cavity colour and strength;
// the triplanar sharpness and skip.
uniform highp uvec4 layeredMode;
uniform vec4 layeredLayers[8];
uniform highp uvec4 layeredIndex[2];
uniform vec4 layeredCover[7];
uniform vec4 layeredTerms[7];
uniform vec4 layeredAspect[7];
uniform vec4 layeredCavity;
uniform vec4 layeredProjection;
#ifdef LIT_LAYERED_HEX
// The layers' hex tiling (#550): x layer k's hex bit and its height weight's (bit 8 + k), y its
// rotation (2 bits each); per layer its lattice scale, exponent, contrast and skip; its seed.
uniform highp uvec4 layeredHexMode;
uniform vec4 layeredHex[8];
uniform highp uvec4 layeredSeed[2];
#endif
in vec4 vSurfaceMask;
#ifdef LIT_LAYERED_SECOND_MASK
in vec4 vSurfaceMask1;
#endif
#ifndef LIT_LAYERED_WORLD
in vec3 vLayerPosition;
flat in mat3 vLayerLinear;
#endif
#define LAYER_SKIP 0.002

// A mask channel (layeredMode.y's 4-bit codes): 1 for none, else R–A of the first mask, R1–A1 of the second.
float layerChannel(vec4 mask, vec4 mask1, uint code) {
    if (code == 0u) return 1.0;
    uint c = code - 1u;
    return c < 4u ? mask[int(c)] : mask1[int(c & 3u)];
}

// render-engine layer_cover.
float layerCover(int k, vec4 mask, vec4 mask1, vec3 n) {
    uint bits = layeredMode.z;
    uint shift = uint(k);
    float w = layerChannel(mask, mask1, (layeredMode.y >> (4u * shift)) & 15u);
    vec4 cover = layeredCover[k];
    if ((bits & (${THRESHOLD}u << shift)) != 0u) w = smoothstep(cover.x, cover.x + cover.y, w);
    vec4 terms = layeredTerms[k];
    if ((bits & (${SLOPE}u << shift)) != 0u) w *= smoothstep(terms.x - terms.y, terms.x + terms.y, n.y);
    if ((bits & (${ASPECT}u << shift)) != 0u) {
        vec2 d = layeredAspect[k].xy;
        w *= smoothstep(terms.z - terms.w, terms.z + terms.w, n.x * d.x + n.z * d.y);
    }
    return clamp(w * cover.z, 0.0, 1.0);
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

// A layer's colour: array layer 'layer' of layerColors, triplanar at 'perMetre' repeats a metre.
vec3 layerColor(LayerFrame f, uint layer, float perMetre) {
    vec3 c = vec3(0.0);
    for (int k = 0; k < 3; k++) {
        float w = f.weights[k];
        if (w <= 0.0) continue;
        c += w * textureGrad(layerColors, vec3(layerProject(f.p, k) * perMetre, float(layer)), layerProject(f.dx, k) * perMetre, layerProject(f.dy, k) * perMetre).rgb;
    }
    return c;
}

#ifdef LIT_LAYERED_NORMALS
// A layer's normal map (array layer 'layer' of layerNormals): xyz its slopes in the world along the
// surface (the map's +Y towards decreasing v, glTF's frame), w its normal part.
vec4 layerNormal(LayerFrame f, uint layer, float perMetre, float strength) {
    vec4 acc = vec4(0.0);
    for (int k = 0; k < 3; k++) {
        float w = f.weights[k];
        if (w <= 0.0) continue;
        vec3 n = textureGrad(layerNormals, vec3(layerProject(f.p, k) * perMetre, float(layer)), layerProject(f.dx, k) * perMetre, layerProject(f.dy, k) * perMetre).rgb * 2.0 - 1.0;
        acc += w * vec4(strength * (n.x * f.u[k] - n.y * f.v[k]), n.z);
    }
    return acc;
}
#endif

#ifdef LIT_LAYERED_HEX
// One copy of hex tiling in a layer's projection (render-engine layer_hex_copy): its colour and
// normal map's normal at the cell vertex's hashed offset and rotation (the derivatives turned with
// it, the normal turned back), weighted by 'share' and its luminance or height; returns the weight.
float layerHexCopy(inout vec3 color, inout vec3 normal, int k, uint index, bool mapped, vec2 uv, vec2 dx, vec2 dy, ivec2 cell, uint salt, float share) {
    vec3 h = samplingHash3(cell, salt);
    vec2 turn = hexTurn(h.z, (layeredHexMode.y >> (2u * uint(k))) & 3u);
    mat2 r = mat2(turn.x, turn.y, -turn.y, turn.x);
    vec2 at = r * uv + h.xy;
    vec4 c = textureGrad(layerColors, vec3(at, float(index & 65535u)), r * dx, r * dy);
    // Height in alpha is asset-tooling's encoding: alpha = 0.5 + 0.5 h.
    bool height = (layeredHexMode.x & (${HEIGHT_ALPHA}u << uint(k))) != 0u;
    float w = share * (0.4 + 0.6 * (height ? clamp(2.0 * c.a - 1.0, 0.0, 1.0) : dot(c.rgb, vec3(0.299, 0.587, 0.114))));
    color += w * c.rgb;
#ifdef LIT_LAYERED_NORMALS
    if (mapped) {
        vec3 t = textureGrad(layerNormals, vec3(at, float(index >> 16u)), r * dx, r * dy).rgb * 2.0 - 1.0;
        normal += w * vec3(turn.x * t.x + turn.y * t.y, -turn.y * t.x + turn.x * t.y, t.z);
    }
#endif
    return w;
}

// Layer k hex tiled (render-engine layer_hex): each projection's copies of its lattice cell's
// vertices, hashed by the cell in the layer's projection space and its seed, blended to sum to 1;
// the projections by their weights. Its colour, and its normal as layerNormal gives it.
void layerHex(LayerFrame f, int k, uint index, float perMetre, float strength, bool mapped, out vec3 color, out vec4 normal) {
    color = vec3(0.0);
    normal = vec4(0.0);
    vec4 hex = layeredHex[k];
    uint seed = layeredSeed[k / 4][k % 4];
    for (int p = 0; p < 3; p++) {
        float weight = f.weights[p];
        if (weight <= 0.0) continue;
        vec2 uv = layerProject(f.p, p) * perMetre;
        vec2 dx = layerProject(f.dx, p) * perMetre;
        vec2 dy = layerProject(f.dy, p) * perMetre;
        HexCell cell = hexCell(uv, hex.x, hex.y, hex.z, hex.w);
        uint salt = seed + uint(p) * 0x9e3779b9u;
        vec3 c = vec3(0.0);
        vec3 n = vec3(0.0);
        float total = 0.0;
        if (cell.share.x > 0.0) total += layerHexCopy(c, n, k, index, mapped, uv, dx, dy, cell.a, salt, cell.share.x);
        if (cell.share.y > 0.0) total += layerHexCopy(c, n, k, index, mapped, uv, dx, dy, cell.b, salt, cell.share.y);
        if (cell.share.z > 0.0) total += layerHexCopy(c, n, k, index, mapped, uv, dx, dy, cell.c, salt, cell.share.z);
        float toOne = weight / max(total, 1e-20);
        color += toOne * c;
        n *= toOne;
        normal += vec4(strength * (n.x * f.u[p] - n.y * f.v[p]), n.z);
    }
    if (!mapped) normal = vec4(0.0, 0.0, 0.0, 1.0);
}
#endif

// The normal the surface builds on (render-engine layered_object_base, #609): the vertex normal or,
// over an object-space normal map (coarse terrain), the map's normal through the object's normal
// matrix: its layers' projections, cover terms and normals, the detail normal's projections, the
// facing and the shading take it. The fragment's main sets it before it samples the material.
vec3 litLayeredNormal;
vec3 layeredBaseNormal() {
#ifdef LIT_OBJECT_NORMAL_MAP
    return normalize(vObjectNormal * (LIT_SAMPLE(normalMapTexture, LIT_NORMAL_MAP_UV).rgb * 2.0 - 1.0));
#else
    return vNormal;
#endif
}

MaterialSample layeredSample() {
    vec3 n = litLayeredNormal * inversesqrt(max(dot(litLayeredNormal, litLayeredNormal), 1e-20));
    LayerFrame f = layerFrame(n);
#if defined(LIT_LAYERED_MASK_TEXTURE)
    vec4 mask = texture(layerMaskTexture, LIT_SURFACE_MASK_UV);
#elif defined(LIT_LAYERED_MASK_WHITE)
    vec4 mask = vec4(1.0);
#else
    vec4 mask = vSurfaceMask;
#endif
#if defined(LIT_LAYERED_SECOND_MASK_TEXTURE)
    vec4 mask1 = texture(layerSecondMaskTexture, LIT_SURFACE_MASK_UV);
#elif defined(LIT_LAYERED_SECOND_MASK)
    vec4 mask1 = vSurfaceMask1;
#else
    vec4 mask1 = vec4(0.0);
#endif
    // render-engine layer_shares: an overlay takes its cover of everything below it.
    float shares[8] = float[8](1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (int k = 0; k < 7; k++) {
        if ((layeredMode.x & (${OVERLAY}u << uint(k))) == 0u) continue;
        float w = layerCover(k, mask, mask1, n);
        for (int i = 0; i <= k; i++) shares[i] *= 1.0 - w;
        shares[k + 1] = w;
    }
    // A layer the same as an earlier one (the grass overlay that is the moss) is read once
    // (render-engine's layered_mode.w: the layer each is read as, 3 bits each).
    if (layeredMode.w != ${0o76543210}u) {
        for (int k = 1; k < 8; k++) {
            int to = int((layeredMode.w >> (3u * uint(k))) & 7u);
            if (to != k) {
                shares[to] += shares[k];
                shares[k] = 0.0;
            }
        }
    }
    vec3 color = vec3(0.0);
    vec4 normal = vec4(0.0);
    float used = 0.0;
    float roughness = 0.0;
    for (int k = 0; k < 8; k++) {
        float s = shares[k];
        roughness += s * layeredLayers[k].y;
        if (s <= LAYER_SKIP) continue;
        vec4 l = layeredLayers[k];
        uint index = layeredIndex[k / 4][k % 4];
#ifdef LIT_LAYERED_HEX
        if ((layeredHexMode.x & (${HEX}u << uint(k))) != 0u) {
#ifdef LIT_LAYERED_NORMALS
            bool mapped = (layeredMode.x & (${NORMAL}u << uint(k))) != 0u;
#else
            bool mapped = false;
#endif
            vec3 hexColor;
            vec4 hexNormal;
            layerHex(f, k, index, l.x, l.z, mapped, hexColor, hexNormal);
            color += s * hexColor;
            normal += s * hexNormal;
            used += s;
            continue;
        }
#endif
        color += s * layerColor(f, index & 65535u, l.x);
#ifdef LIT_LAYERED_NORMALS
        if ((layeredMode.x & (${NORMAL}u << uint(k))) != 0u) normal += s * layerNormal(f, index >> 16u, l.x, l.z);
        else normal += s * vec4(0.0, 0.0, 0.0, 1.0);
#else
        normal += s * vec4(0.0, 0.0, 0.0, 1.0);
#endif
        used += s;
    }
    float k = 1.0 / max(used, 1e-6);
    color *= k;
    normal *= k;
    if ((layeredMode.x & ${CAVITY}u) != 0u) {
        float cavity = clamp(layeredCavity.w * layerChannel(mask, mask1, layeredMode.y >> ${CAVITY_CHANNEL_SHIFT}u), 0.0, 1.0);
        color *= mix(vec3(1.0), layeredCavity.rgb, cavity);
    }
    MaterialSample m;
    m.baseColor = vColor * baseColor * vec4(color, 1.0);
    m.emissive = emissive;
    m.metallic = metallic;
    m.perceptualRoughness = roughness;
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

/** A first-mask channel, as a kit's descriptor names them. */
type KitChannel = 'r' | 'g' | 'b' | 'a';

/** A layered kit's `surface` block (render-engine-kits `SurfaceBlock`). */
export interface SurfaceBlock {
  /** The pieces' one material: the parts the blend replaces. */
  material: string;
  /** What each mask channel holds (`soil`, `moss`, `grass`, `cavity`). */
  channels: Partial<Record<KitChannel, string>>;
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
function channelOf(block: SurfaceBlock, what: string): KitChannel | null {
  return (['r', 'g', 'b', 'a'] as const).find((c) => block.channels[c] === what) ?? null;
}

/** A layered kit's library on the GPU: its arrays, and each library layer (by name) as a layer of them. */
export interface KitLayerLibrary {
  library: LayerLibrary;
  layers: Record<string, SurfaceLayer>;
}

/**
 * A layered kit's library (render-engine-kits `Loader::layered_surface`'s upload) as a
 * `LayerLibrary`: every layer's colour, by layer name order, one layer of a colour array, and the
 * normal maps of those that have one of a normal array (a texture two layers share is stored
 * once). `library(material)` gives a library material's colour and normal textures and roughness
 * (three's GLTFLoader material: `map`, `normalMap`, `roughness`); `toArray` builds an array
 * (`layerArray` by default). Build it once per kit: every weathering shares it.
 */
export function kitLayerLibrary(
  block: SurfaceBlock,
  library: (material: string) => { color: Texture; normal?: Texture | null; perceptualRoughness?: number } | null,
  toArray: (textures: readonly Texture[], options: LayerArrayOptions) => Texture = layerArray,
): KitLayerLibrary {
  const colors: Texture[] = [];
  const normals: Texture[] = [];
  const indexOf = (list: Texture[], t: Texture) => {
    const i = list.indexOf(t);
    return i >= 0 ? i : list.push(t) - 1;
  };
  const layers: Record<string, SurfaceLayer> = {};
  for (const name of Object.keys(block.layers).sort()) {
    const l = block.layers[name];
    const m = library(l.material);
    if (!m) throw new Error(`the library has no material ${l.material}`);
    layers[name] = {
      color: indexOf(colors, m.color),
      normal: m.normal ? indexOf(normals, m.normal) : null,
      metresPerTile: l.tileMetres,
      perceptualRoughness: m.perceptualRoughness ?? 0.95,
    };
  }
  if (colors.length === 0) throw new Error('the library has no layers');
  return {
    library: { colors: toArray(colors, { srgb: true }), normals: normals.length > 0 ? toArray(normals, { srgb: false }) : null },
    layers,
  };
}

/**
 * The LayeredSurface a layered kit's blend describes at `weathering` (render-engine-kits
 * `Loader::layered_surface`), over its library `kit` (`kitLayerLibrary`): the base layer the
 * channels do not name (limestone, by name order); over it moss by its channel through the
 * weathering's threshold, soil by its, the grass layer (moss without one) by its; the cavity by its
 * channel.
 */
export function kitLayeredSurface(block: SurfaceBlock, weathering: string, kit: KitLayerLibrary): LayeredSurface {
  const w = block.weathering[weathering];
  if (!w) throw new Error(`no weathering ${weathering}`);
  const layer = (name: string): SurfaceLayer => {
    const l = kit.layers[name];
    if (!l) throw new Error(`the library has no layer ${name}`);
    return l;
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
  return { library: kit.library, base: layer(base), overlays, cavity: a ? { mask: a, strength: w.cavity, color: LAYERED_CAVITY_COLOR } : null };
}
