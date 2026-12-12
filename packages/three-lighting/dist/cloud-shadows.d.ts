type V2 = readonly [number, number];
type V3 = readonly [number, number, number];
/** Lighting.cloudShadows (render-engine `CloudShadows`, #374); missing fields take `DEFAULT_CLOUD_SHADOWS`'. */
export interface CloudShadows {
    /** The cloud layer's height (m, world y); at and above it nothing is shaded. */
    height?: number;
    /** About how far apart clouds are (m); the field repeats every `CLOUD_PERIOD` × scale metres. */
    scale?: number;
    /** How much of the sky the clouds cover, 0 clear to 1 overcast. */
    coverage?: number;
    /** How soft the clouds' edges are, in the field's units: 0.05 crisp, 0.5 very soft. */
    softness?: number;
    /** The share of the sun's direct light the thickest cloud takes, 0 to 1. */
    shade?: number;
    /** How fast the clouds drift (m/s, world [x, z]). */
    velocity?: V2;
}
/** render-engine's `CloudShadows::default()`: fair-weather cumulus. */
export declare const DEFAULT_CLOUD_SHADOWS: Readonly<Required<CloudShadows>>;
/** Cells of the coarsest octave after which the field repeats (render-engine `PERIOD`). */
export declare const CLOUD_PERIOD = 32;
/** The lowest sine of the sun's elevation the projection takes (render-engine `MIN_SUN_HEIGHT`). */
export declare const CLOUD_MIN_SUN_HEIGHT = 0.2;
/** The shade fades out over the last metres below the layer (render-engine `FADE_BELOW`). */
export declare const CLOUD_FADE_BELOW = 100;
/** The frame's cloud shadows as the shader reads them (`cloudShadowFrameFields`). */
export interface CloudShadowFrameFields {
    /** Height, 1 / scale, shade, 1 when on. */
    params: readonly number[];
    /** The coverage's bias, 1 / softness, clamped coverage. */
    cover: readonly number[];
    /** Each octave's drift in coarsest-octave cells, wrapped into the period: two vec4s. */
    drift: readonly number[];
}
/**
 * The frame's cloud shadows at `time` (s) as the shader reads them (render-engine
 * `cloud_shadows::frame_fields`); zero (off) without clouds, coverage or shade.
 */
export declare function cloudShadowFrameFields(clouds: CloudShadows | null | undefined, time: number): CloudShadowFrameFields;
/** How thick the cloud is over the layer point `[x, z]` (m) at `time` (s), 0 to 1 (render-engine `cloud_shadows::cover`). */
export declare function cloudCover(clouds: CloudShadows, [x, z]: V2, time: number): number;
/**
 * The share of the sun's direct light reaching `world` (m) through the clouds at `time` (s), the
 * sun towards the unit vector `toSun` (render-engine `cloud_shadows::visibility`): 1 in clear sky
 * down to 1 − shade under the thickest cloud.
 */
export declare function cloudShadowVisibility(clouds: CloudShadows, world: V3, toSun: V3, time: number): number;
export declare const cloudShadowShading: string;
export {};
