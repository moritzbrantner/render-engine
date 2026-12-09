/** Lighting.wind (render-engine `Wind`, #273); missing fields take `DEFAULT_WIND`'s. */
export interface Wind {
    /** Where it blows to on the ground plane, [x, z]; normalised. */
    direction?: readonly [number, number];
    /** 0 calm, 1 a fresh breeze: scales every material's response. */
    strength?: number;
    /** How much stronger a gust front blows, as a factor of `strength`. */
    gustStrength?: number;
    /** The distance between gust fronts (m). */
    gustSpacing?: number;
    /** How fast gust fronts travel (m/s). */
    gustSpeed?: number;
}
/** Where a material's branch and leaf weights come from (render-engine `WindWeights`). */
export type WindWeights = 'height' | 'vertexColor' | 'attribute';
/** How a LitMaterial's plants move in the wind (render-engine `FoliageWind`), metres at strength 1. */
export interface FoliageWind {
    /** The main bend: how far the top leans, growing as (height over the origin / height)². */
    sway?: number;
    /** The plant's height (m), where the main bend is full. */
    height?: number;
    /** Branch motion: a mid-frequency bob. */
    branch?: number;
    /** Leaf flutter along the normal. */
    flutter?: number;
    /**
     * 'height' (default), 'vertexColor' (red branch, green flutter, blue phase; the colour then no
     * longer tints) or 'attribute' (the same from the geometry's `_wind`, glTF `_WIND`: normalized
     * Uint8 × 4, zero without; the colour keeps tinting, #312).
     */
    weights?: WindWeights;
}
type Vec3 = readonly [number, number, number];
type Vec4 = readonly [number, number, number, number];
/** Lighting.wind's defaults (render-engine `Wind::default`): a light breeze along +x. */
export declare const DEFAULT_WIND: Readonly<Required<Wind>>;
/** Where a material's branch and leaf weights come from (render-engine `WindWeights`). */
export declare const WIND_WEIGHTS: readonly WindWeights[];
/** Grass `height` metres tall (render-engine `FoliageWind::grass`). */
export declare function grassWind(height: number): Required<FoliageWind>;
/** A tree `height` metres tall with weights in its `_wind` attribute (render-engine `FoliageWind::tree`). */
export declare function treeWind(height: number): Required<FoliageWind>;
/** A LitMaterial's `wind` parameter checked and filled in, or null. */
export declare function resolveWind(wind: FoliageWind | null | undefined): Readonly<Required<FoliageWind>> | null;
/** The frame's wind as the shader reads it (render-engine `wind::frame_fields`): two vec4s. */
export declare function windFrameFields(wind: Wind | null | undefined): [number[], number[]];
/** The material's response as the shader reads it: sway, height, branch, flutter. */
export declare function windMaterialFields(plant: Readonly<Required<FoliageWind>>): number[];
/**
 * How gusty the wind is at `[x, z]` at `time` (s), 0 calm to 1 a full gust (render-engine
 * `wind::gust`): two octaves of value noise drifting downwind, so gusts are local patches that
 * travel with the wind. Zero without wind.
 */
export declare function windGust(wind: Wind, [x, z]: readonly [number, number], time: number): number;
/**
 * Where a vertex at `world` is drawn at `time` (s) on a plant whose origin is `origin`, with world
 * normal `normal`, vertex colour `color` and `_wind` attribute `windAttribute` as the shader reads
 * it, 0 to 1 (render-engine `wind::displace`).
 */
export declare function windDisplace(wind: Wind, plant: FoliageWind, time: number, world: Vec3, origin: Vec3, normal: Vec3, color?: Vec4, windAttribute?: Vec4): [number, number, number];
export declare const windGustShader: string;
export declare const windVertex: string;
export {};
