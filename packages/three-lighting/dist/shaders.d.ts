export declare const MAX_CASCADES = 4;
/** Shadow-casting point and spot lights per frame (each takes texture units). */
export declare const MAX_POINT_SHADOWS = 4;
export declare const MAX_SPOT_SHADOWS = 4;
/** The light-count defines of `litShading` before `Lighting` sets a frame's. */
export declare const NO_LOCAL_LIGHTS: Readonly<{
    LIT_POINT_LIGHTS: 0;
    LIT_SPOT_LIGHTS: 0;
    LIT_VARIABLE_LIGHTS: 0;
    LIT_POINT_SHADOWS: 0;
    LIT_SPOT_SHADOWS: 0;
}>;
export declare const litVertex: string;
export declare const litPrelude: string;
export declare const litMaterialUniforms: string;
export declare const litLighting: string;
export declare const litShading: string;
export declare const litFragment: string;
export declare const waterFragment: string;
export declare const shadowVertex: string;
export declare const shadowFragment: string;
export declare const localShadowVertex: string;
export declare const localShadowFragment: string;
export declare const fullscreenVertex: string;
export declare const tonemapFragment: string;
export declare const outputFragment: string;
