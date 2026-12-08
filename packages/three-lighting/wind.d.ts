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

export const DEFAULT_WIND: Readonly<Required<Wind>>;
export const WIND_WEIGHTS: readonly WindWeights[];
/** Grass `height` metres tall (render-engine `FoliageWind::grass`). */
export function grassWind(height: number): Required<FoliageWind>;
/** A tree with weights in its `_wind` attribute (render-engine `FoliageWind::tree`). */
export function treeWind(height: number): Required<FoliageWind>;
export function resolveWind(wind: FoliageWind | null | undefined): Readonly<Required<FoliageWind>> | null;
/** Where a vertex is drawn at `time` (render-engine `wind::displace`). */
export function windDisplace(
  wind: Wind,
  plant: FoliageWind,
  time: number,
  world: readonly [number, number, number],
  origin: readonly [number, number, number],
  normal: readonly [number, number, number],
  /** COLOR_0, read under 'vertexColor'; white by default. */
  color?: readonly [number, number, number, number],
  /** `_wind` as the shader reads it (0 to 1), read under 'attribute'; zero by default. */
  windAttribute?: readonly [number, number, number, number],
): [number, number, number];
/** How gusty the wind is at `[x, z]` at `time` (s), 0 calm to 1 (render-engine `wind::gust`, #298). */
export function windGust(wind: Wind, position: readonly [number, number], time: number): number;
