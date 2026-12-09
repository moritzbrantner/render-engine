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
    macro?: {
        scaleM?: number;
        strength?: number;
    } | null;
}
/** A sampling with its defaults filled in (`resolveSampling`). */
export interface ResolvedSampling {
    mapping: SamplingMapping;
    up: 'x' | 'y' | 'z';
    metresPerTile: number;
    sharpness: number;
    skipBelow: number;
    hex: Required<HexTiling> | null;
    macro: {
        scaleM: number;
        strength: number;
    } | null;
}
/** `sampling.hex.rotation` → the shader's rotation (render-engine `HexRotation`). */
export declare const HEX_ROTATIONS: Readonly<Record<'free' | 'flip' | 'none', number>>;
/** `sampling.mapping` → the shader's mapping (render-engine `Mapping`). */
export declare const MAPPINGS: Readonly<Record<SamplingMapping, number>>;
/** Hex tiling's defaults (render-engine `HexTiling::default`, shader-lab#42). */
export declare const HEX_DEFAULTS: Readonly<Required<HexTiling>>;
/** Macro variation's defaults (render-engine `MacroVariation::NOISE`): 9 m at ±18 %. */
export declare const MACRO_NOISE: Readonly<{
    scaleM: 9;
    strength: 0.18;
}>;
/** pcg3d (Jarzynski & Olano 2020), the shader's integer hash: three unsigned 32-bit words. */
export declare function pcg3d(x: number, y: number, z: number): [number, number, number];
/** A lattice cell's three uniform numbers in [0, 1) (render-engine `sampling::hash3`). */
export declare function hash3(cx: number, cy: number, salt: number): [number, number, number];
/**
 * The sampling a LitMaterial takes, filled with its defaults and checked:
 * `{ mapping: 'uv0' | 'worldPlanar' | 'triplanar', up: 'x' | 'y' | 'z' (worldPlanar),
 * metresPerTile, sharpness, skipBelow (triplanar), hex: null | { scale, rotation: 'free' | 'flip'
 * | 'none', weight: 'luminance' | 'heightAlpha', exponent, contrast, skipBelow, seed }, macro: null
 * | { scaleM, strength } }`. Null when it samples as without (render-engine `Sampling::is_plain`).
 */
export declare function resolveSampling(sampling: Sampling | null | undefined): ResolvedSampling | null;
/** The shader defines of a resolved sampling (`LIT_SAMPLING*`). */
export declare function samplingDefines(s: ResolvedSampling): Record<string, string | number>;
/**
 * The uniforms of a resolved sampling, packed as render-engine packs them (`sampling_uniform`):
 * `[metres per tile, hex scale, exponent, contrast]`, `[hex skip, triplanar sharpness, triplanar
 * skip, macro scale (m)]`, `[macro strength, 0, 0, 0]`, and the seed.
 */
export declare function samplingValues(s: ResolvedSampling): {
    params: number[][];
    seed: number;
};
export declare const samplingShading: string;
export declare const samplingShadowVertex: string;
