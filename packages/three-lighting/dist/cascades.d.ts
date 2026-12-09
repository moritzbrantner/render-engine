export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];
/** Bevy `CascadeShadowConfigBuilder` and the sun's shadow biases. */
export interface SunShadows {
    numCascades: number;
    minDistance: number;
    firstCascadeFarBound: number;
    maxDistance: number;
    overlapProportion: number;
    /** World-space offset towards the light (m). */
    depthBias: number;
    /** Offset along the surface normal, in shadow texels. */
    normalBias: number;
}
/** One fitted sun cascade (`fitCascade`). */
export interface Cascade {
    clipFromWorld: number[];
    cascadeFromWorld: number[];
    texelSize: number;
    diameter: number;
    depthRange: number;
}
/** One of a frame's sun cascades (`StaggeredCascades.update`); `redraw` false keeps an earlier frame's map. */
export type FrameCascade = Cascade & {
    far: number;
    redraw: boolean;
};
/** What `StaggeredCascades.update` fits a frame's cascades to. */
export interface CascadeFrame {
    shadows: SunShadows;
    mapSize: number;
    sunDirection: readonly number[];
    fovY: number;
    aspect: number;
    /** Column-major camera world matrix. */
    worldFromView: readonly number[];
    intervals?: readonly number[];
    scene?: unknown;
    peek?: boolean;
}
/** Bevy `CascadeShadowConfigBuilder` defaults. */
export declare const DEFAULT_SUN_SHADOWS: Readonly<SunShadows>;
/** One cascade covering `minDistance..maxDistance`. */
export declare function singleCascade(maxDistance: number): SunShadows;
/** Far bound of each cascade (Bevy `calculate_cascade_bounds`). */
export declare function farBounds(s: SunShadows): number[];
/** `[near, far]` view distances of each cascade. */
export declare function cascadeRanges(s: SunShadows): [number, number][];
/**
 * One cascade fitted to the camera frustum slice `near..far` (Bevy `calculate_cascade`).
 * `marginProportion` (default 0, Bevy's fit) widens it on every side by that share of its
 * diameter, rounded up to whole metres, so a camera that moves on stays inside it for a while
 * (`StaggeredCascades`); whole metres keep the texel size and its snapping stable.
 * @param {number[]} worldFromView column-major camera world matrix
 */
export declare function fitCascade(near: number, far: number, mapSize: number, sunDirection: readonly number[], fovY: number, aspect: number, worldFromView: readonly number[], marginProportion?: number): Cascade;
/**
 * Whether the camera frustum slice `near..far` lies inside `cascade` (a `fitCascade` result) with
 * `marginTexels` of its texels to spare on every side: then every receiver in the slice, moved by
 * the normal and depth biases and sampled by the filter, still finds its texels in that map.
 */
export declare function sliceInside(cascade: Cascade, near: number, far: number, fovY: number, aspect: number, worldFromView: readonly number[], mapSize: number, marginTexels?: number): boolean;
/** Share of a staggered cascade's diameter added on every side (`fitCascade`'s margin). */
export declare const STAGGER_MARGIN: number;
/**
 * Which sun cascades a frame redraws. Cascade `i` with an update interval `n` above 1 is redrawn
 * on the frames where `(frame + i) % n === 0`, so cascades of one interval take turns; in between
 * it keeps its map and the matrices it was drawn with, so its texels stay where they were and
 * nothing swims. A kept cascade is redrawn early when the current view slice no longer fits inside
 * it (`sliceInside`) or the sun turned more than half a degree since; every cascade is when the
 * cascade settings, the intervals, the map size or the scene change. Staggered cascades are fitted
 * with a margin (`STAGGER_MARGIN`); the others are Bevy's fit, drawn every frame.
 */
export declare class StaggeredCascades {
    #private;
    /** Forgets every kept cascade: the next frame redraws all. */
    reset(): void;
    /**
     * This frame's cascades, each `{ far, redraw, ...fitCascade }`; `redraw` false keeps the map and
     * the matrices of an earlier frame. `intervals[i]` (default 1) is cascade `i`'s interval;
     * `scene` is any identity of what the maps hold. With `peek`, fresh fits that change nothing
     * kept and advance no frame (`Lighting.prepare`).
     */
    update({ shadows, mapSize, sunDirection, fovY, aspect, worldFromView, intervals, scene, peek }: CascadeFrame): FrameCascade[];
}
