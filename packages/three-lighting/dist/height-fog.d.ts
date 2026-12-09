type V3 = readonly [number, number, number];
/** A patch of mist (render-engine `MistVolume`): a box falling off with height above its floor and ramped over `edge` metres inside its faces, or a sphere thinning to its surface. */
export type MistVolume = {
    shape: 'box';
    min: V3;
    max: V3;
    density: number;
    falloff?: number;
    edge?: number;
} | {
    shape: 'sphere';
    center: V3;
    radius: number;
    density: number;
};
/** Lighting.heightFog (render-engine `HeightFog`, #279). */
export interface HeightFog {
    /** Linear RGB, blended into the exposed colour as it is. */
    color?: V3;
    /** Extinction (1/m) at and below `baseHeight`. */
    density?: number;
    baseHeight?: number;
    /** Density × e^(-falloff · h) at h metres above the base (1/m). */
    falloff?: number;
    /** Sun glow, rgb × a times the exposed sun light; a = 0 off. */
    directionalLightColor?: readonly [number, number, number, number];
    directionalLightExponent?: number;
    /** At most `MAX_MIST_VOLUMES`. */
    volumes?: readonly MistVolume[];
}
/** The frame's height fog as the shader reads it (`heightFogFrameFields`). */
export interface HeightFogFrameFields {
    color: readonly number[];
    params: readonly number[];
    glow: readonly number[];
    count: number;
    mist: Float32Array;
}
/** How many mist volumes a frame shades (render-engine `MAX_MIST_VOLUMES`). */
export declare const MAX_MIST_VOLUMES = 8;
/**
 * The fog's optical depth along the view ray from `eye` to `world` over its first `distance`
 * metres (render-engine `height_fog::optical_depth`).
 */
export declare function heightFogOpticalDepth(fog: HeightFog, eye: V3, world: V3, distance?: number): number;
/**
 * The frame's height fog as the shader reads it (render-engine `height_fog::frame_fields`): colour
 * and density; base, falloff, sun-glow exponent, 1 when on; the sun glow; the volume count; and
 * three vec4s per volume.
 */
export declare function heightFogFrameFields(fog: HeightFog | null | undefined): HeightFogFrameFields;
export {};
