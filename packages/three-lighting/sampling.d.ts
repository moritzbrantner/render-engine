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

export const HEX_ROTATIONS: Readonly<Record<'free' | 'flip' | 'none', number>>;
export const MAPPINGS: Readonly<Record<SamplingMapping, number>>;
export const HEX_DEFAULTS: Readonly<Required<HexTiling>>;
export const MACRO_NOISE: Readonly<{ scaleM: number; strength: number }>;
/** pcg3d (Jarzynski & Olano 2020): the shader's integer hash, three unsigned words. */
export function pcg3d(x: number, y: number, z: number): [number, number, number];
/** A lattice cell's three uniform numbers in [0, 1) (render-engine `sampling::hash3`). */
export function hash3(cx: number, cy: number, salt: number): [number, number, number];
/** The sampling with its defaults, or null when it is plain. Throws on an unknown mode. */
export function resolveSampling(sampling: Sampling | null | undefined): Required<Omit<Sampling, 'hex' | 'macro'>> & {
  hex: Required<HexTiling> | null;
  macro: { scaleM: number; strength: number } | null;
} | null;
/** The `LIT_SAMPLING*` defines of a resolved sampling. */
export function samplingDefines(sampling: NonNullable<ReturnType<typeof resolveSampling>>): Record<string, string | number>;
/** Its uniforms, packed as render-engine packs them. */
export function samplingValues(sampling: NonNullable<ReturnType<typeof resolveSampling>>): { params: number[][]; seed: number };
/** The GLSL of the fragment stage's part. */
export const samplingShading: string;
/** The GLSL of the shadow pass's vertex part. */
export const samplingShadowVertex: string;
