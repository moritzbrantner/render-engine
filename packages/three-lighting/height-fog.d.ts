/** How many mist volumes a frame shades (render-engine `MAX_MIST_VOLUMES`). */
export const MAX_MIST_VOLUMES: 8;

/** A patch of mist (render-engine `MistVolume`): a box falling off with height above its floor and ramped over `edge` metres inside its faces, or a sphere thinning to its surface. */
export type MistVolume =
  | { shape: 'box'; min: [number, number, number]; max: [number, number, number]; density: number; falloff?: number; edge?: number }
  | { shape: 'sphere'; center: [number, number, number]; radius: number; density: number };

/** Lighting.heightFog (render-engine `HeightFog`, #279). */
export interface HeightFog {
  /** Linear RGB, blended into the exposed colour as it is. */
  color?: [number, number, number];
  /** Extinction (1/m) at and below `baseHeight`. */
  density?: number;
  baseHeight?: number;
  /** Density × e^(-falloff · h) at h metres above the base (1/m). */
  falloff?: number;
  /** Sun glow, rgb × a times the exposed sun light; a = 0 off. */
  directionalLightColor?: [number, number, number, number];
  directionalLightExponent?: number;
  /** At most `MAX_MIST_VOLUMES`. */
  volumes?: MistVolume[];
}

/** The fog's optical depth from `eye` to `world` over its first `distance` metres (render-engine `height_fog::optical_depth`). */
export function heightFogOpticalDepth(fog: HeightFog, eye: [number, number, number], world: [number, number, number], distance?: number): number;

/** The frame's height fog as the shader reads it (render-engine `height_fog::frame_fields`). */
export function heightFogFrameFields(fog: HeightFog | null): {
  color: number[];
  params: number[];
  glow: number[];
  count: number;
  mist: Float32Array;
};
