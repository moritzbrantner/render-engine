import type { Texture } from 'three';
/**
 * How the march refines its last layer (render-engine `ParallaxMappingMethod`): 'occlusion'
 * (parallax occlusion mapping, Bevy's default) interpolates between the last two layers; 'relief'
 * binary-searches between them in `maxReliefMappingSearchSteps` reads.
 */
export type ParallaxMappingMethod = 'occlusion' | 'relief';
/**
 * Parallax mapping fading with distance (render-engine `ParallaxFade`, beyond Bevy): from `start`
 * to `end` metres from the camera the depth and the layers fall to none; past `end` the depth map
 * is not read.
 */
export interface ParallaxFade {
    start: number;
    end: number;
}
/** A LitMaterial's parallax options (`resolveParallax`). */
export interface ParallaxOptions {
    depthMap?: Texture | null;
    parallaxDepthScale?: number;
    parallaxMappingMethod?: ParallaxMappingMethod;
    maxReliefMappingSearchSteps?: number;
    maxParallaxLayerCount?: number;
    parallaxFade?: ParallaxFade | null;
    /**
     * Pixel depth offset (render-engine `StandardMaterial::parallax_depth_offset`, #382; beyond
     * Bevy): the fragment's depth moves along the view ray to where it met the depth map
     * (`gl_FragDepth`), so intersections with other geometry follow the relief. Opaque and masked
     * materials only (LitMaterial leaves blended ones without).
     */
    parallaxDepthOffset?: boolean;
}
/** The resolved parallax mapping, every value present. */
export interface ParallaxValues {
    depthScale: number;
    method: ParallaxMappingMethod;
    maxSteps: number;
    maxLayerCount: number;
    fade: Readonly<ParallaxFade> | null;
    depthOffset: boolean;
}
/** The resolved parallax with the defines and uniforms a LitMaterial takes. */
export interface ResolvedParallax {
    parallax: Readonly<ParallaxValues> | null;
    defines: Record<string, string>;
    uniforms: Record<string, {
        value: unknown;
    }>;
}
/** Bevy's defaults: 0.1 deep, parallax occlusion mapping through up to 16 layers; relief mapping's 5 steps. */
export declare const PARALLAX_DEFAULTS: Readonly<Omit<ParallaxValues, 'fade'>>;
/**
 * A LitMaterial's parallax mapping as render-engine's `world.rs` fills `Material::parallax`: none
 * without a depth map; its depth scale, layers (at most 256), relief
 * steps (at most 32), fade and pixel depth offset (LIT_PARALLAX_DEPTH_OFFSET).
 */
export declare function resolveParallax({ depthMap, parallaxDepthScale, parallaxMappingMethod, maxReliefMappingSearchSteps, maxParallaxLayerCount, parallaxFade, parallaxDepthOffset }?: ParallaxOptions): ResolvedParallax;
/** The share of the depth and layers a fade leaves at `distance` from the camera (render-engine `ParallaxFade::share`). */
export declare function parallaxFadeShare(distance: number, fade: Readonly<ParallaxFade>): number;
/**
 * Bevy's `parallaxed_uv` on the CPU (render-engine `material::parallaxed_uv`): the UV at which the
 * view ray `vt` (from the camera towards the surface, in the tangent frame) meets the depth field
 * `depth` (the depth map's red channel at a UV, white deepest), from `uv`.
 */
export declare function parallaxedUv(depth: (uv: readonly [number, number]) => number, depthScale: number, maxLayerCount: number, method: ParallaxMappingMethod, maxSteps: number, uv: readonly [number, number], vt: readonly [number, number, number]): [number, number];
/**
 * `parallaxedUv` with the depth the ray met the field at (render-engine `material::parallax_hit`,
 * #382): 0 the surface, 1 `depthScale` UV units below it; `depth × depthScale / |vt.z|` UV units
 * along the ray, which a pixel depth offset moves the fragment's depth by.
 */
export declare function parallaxHit(depth: (uv: readonly [number, number]) => number, depthScale: number, maxLayerCount: number, method: ParallaxMappingMethod, maxSteps: number, uv: readonly [number, number], vt: readonly [number, number, number]): [number, number, number];
/**
 * The fragment shader's parallax (render-engine `parallaxed`), after the inputs and before any
 * texture is read: under LIT_DEPTH_MAP `vUv` and `vUv1` name the parallaxed UVs, which
 * `litParallax()` fills first thing in `main`. The depth map's set (LIT_DEPTH_MAP_UV1) is
 * marched; the other moves by the same shift on the surface through the two sets' screen-space
 * gradients (the same UVs on a geometry without `uv1`). Under LIT_PARALLAX_DEPTH_OFFSET (#382)
 * `litParallaxShift` is the world-space step from the mesh's surface to where the ray met the depth
 * map, and `litOffsetDepth()` the depth `main` writes for it.
 */
export declare const parallaxShading: string;
