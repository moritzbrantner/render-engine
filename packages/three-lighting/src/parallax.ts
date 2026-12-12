// Parallax mapping (render-engine `StandardMaterial::depth_map`, #362; Bevy `depth_map`,
// `parallax_mapping.wgsl`'s `parallaxed_uv`): a LitMaterial's UVs move along the view ray through
// a depth map before any texture is read, as `lit.wgsl`'s `parallaxed` moves them.

import { Vector4 } from 'three';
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
  uniforms: Record<string, { value: unknown }>;
}

/** Bevy's defaults: 0.1 deep, parallax occlusion mapping through up to 16 layers; relief mapping's 5 steps. */
export const PARALLAX_DEFAULTS: Readonly<Omit<ParallaxValues, 'fade'>> = Object.freeze({
  depthScale: 0.1,
  method: 'occlusion',
  maxSteps: 5,
  maxLayerCount: 16,
  depthOffset: false,
});

const METHODS: readonly string[] = ['occlusion', 'relief'];

/**
 * A LitMaterial's parallax mapping as render-engine's `world.rs` fills `Material::parallax`: none
 * without a depth map; its depth scale, layers (at most 256), relief
 * steps (at most 32), fade and pixel depth offset (LIT_PARALLAX_DEPTH_OFFSET).
 */
export function resolveParallax({ depthMap = null, parallaxDepthScale = 0.1, parallaxMappingMethod = 'occlusion', maxReliefMappingSearchSteps = 5, maxParallaxLayerCount = 16, parallaxFade = null, parallaxDepthOffset = false }: ParallaxOptions = {}): ResolvedParallax {
  if (!METHODS.includes(parallaxMappingMethod)) throw new Error(`unknown parallaxMappingMethod ${parallaxMappingMethod}`);
  if (!depthMap) return { parallax: null, defines: {}, uniforms: {} };
  const relief = parallaxMappingMethod === 'relief';
  const maxSteps = relief ? Math.min(Math.max(Math.floor(maxReliefMappingSearchSteps), 0), 32) : 0;
  const maxLayerCount = Math.min(maxParallaxLayerCount, 256);
  let fade: Readonly<ParallaxFade> | null = null;
  if (parallaxFade) {
    const start = Math.max(parallaxFade.start, 0);
    fade = Object.freeze({ start, end: Math.max(parallaxFade.end, start + 1e-3) });
  }
  const defines: Record<string, string> = { LIT_DEPTH_MAP: '' };
  if (relief) defines.LIT_RELIEF_MAPPING = '';
  if (fade) defines.LIT_PARALLAX_FADE = '';
  if (parallaxDepthOffset) defines.LIT_PARALLAX_DEPTH_OFFSET = '';
  return {
    parallax: Object.freeze({ depthScale: parallaxDepthScale, method: parallaxMappingMethod, maxSteps, maxLayerCount, fade, depthOffset: parallaxDepthOffset }),
    defines,
    uniforms: {
      depthMap: { value: depthMap },
      parallax: { value: new Vector4(parallaxDepthScale, maxLayerCount, maxSteps, fade ? fade.start : 0) },
      ...(fade ? { parallaxFadeEnd: { value: fade.end } } : {}),
    },
  };
}

/** The share of the depth and layers a fade leaves at `distance` from the camera (render-engine `ParallaxFade::share`). */
export function parallaxFadeShare(distance: number, fade: Readonly<ParallaxFade>): number {
  const start = Math.max(fade.start, 0);
  const end = Math.max(fade.end, start + 1e-3);
  const t = Math.min(Math.max((distance - start) / (end - start), 0), 1);
  return 1 - t * t * (3 - 2 * t);
}

/**
 * Bevy's `parallaxed_uv` on the CPU (render-engine `material::parallaxed_uv`): the UV at which the
 * view ray `vt` (from the camera towards the surface, in the tangent frame) meets the depth field
 * `depth` (the depth map's red channel at a UV, white deepest), from `uv`.
 */
export function parallaxedUv(
  depth: (uv: readonly [number, number]) => number,
  depthScale: number,
  maxLayerCount: number,
  method: ParallaxMappingMethod,
  maxSteps: number,
  uv: readonly [number, number],
  vt: readonly [number, number, number],
): [number, number] {
  const [u, v] = parallaxHit(depth, depthScale, maxLayerCount, method, maxSteps, uv, vt);
  return [u, v];
}

/**
 * `parallaxedUv` with the depth the ray met the field at (render-engine `material::parallax_hit`,
 * #382): 0 the surface, 1 `depthScale` UV units below it; `depth × depthScale / |vt.z|` UV units
 * along the ray, which a pixel depth offset moves the fragment's depth by.
 */
export function parallaxHit(
  depth: (uv: readonly [number, number]) => number,
  depthScale: number,
  maxLayerCount: number,
  method: ParallaxMappingMethod,
  maxSteps: number,
  uv: readonly [number, number],
  vt: readonly [number, number, number],
): [number, number, number] {
  if (maxLayerCount < 1) return [uv[0], uv[1], 0];
  let [u, v] = uv;
  let texture = depth([u, v]);
  if (texture === 0) return [u, v, 0];
  const steepness = Math.abs(vt[2]);
  const layerCount = maxLayerCount + (1 - maxLayerCount) * steepness;
  const layerDepth = 1 / layerCount;
  let du = (depthScale * layerDepth * vt[0]) / steepness;
  let dv = (-depthScale * layerDepth * vt[1]) / steepness;
  let current = 0;
  for (let i = 0; texture > current && i <= Math.trunc(layerCount); i++) {
    current += layerDepth;
    u += du;
    v += dv;
    texture = depth([u, v]);
  }
  if (method === 'relief') {
    du *= 0.5;
    dv *= 0.5;
    let dd = 0.5 * layerDepth;
    u -= du;
    v -= dv;
    current -= dd;
    for (let i = 0; i < maxSteps; i++) {
      texture = depth([u, v]);
      du *= 0.5;
      dv *= 0.5;
      dd *= 0.5;
      const sign = texture > current ? 1 : -1;
      u += sign * du;
      v += sign * dv;
      current += sign * dd;
    }
    return [u, v, current];
  }
  const pu = u - du;
  const pv = v - dv;
  const next = texture - current;
  const previous = depth([pu, pv]) - current + layerDepth;
  const weight = next / (next - previous);
  return [u + (pu - u) * weight, v + (pv - v) * weight, current - weight * layerDepth];
}

/**
 * The fragment shader's parallax (render-engine `parallaxed`), after the inputs and before any
 * texture is read: under LIT_DEPTH_MAP `vUv` and `vUv1` name the parallaxed UVs, which
 * `litParallax()` fills first thing in `main`. The depth map's set (LIT_DEPTH_MAP_UV1) is
 * marched; the other moves by the same shift on the surface through the two sets' screen-space
 * gradients (the same UVs on a geometry without `uv1`). Under LIT_PARALLAX_DEPTH_OFFSET (#382)
 * `litParallaxShift` is the world-space step from the mesh's surface to where the ray met the depth
 * map, and `litOffsetDepth()` the depth `main` writes for it.
 */
export const parallaxShading: string = /* glsl */ `
#ifdef LIT_DEPTH_MAP
uniform sampler2D depthMap;
// The depth scale (UV units), most layers, relief steps, and the fade's start (m).
uniform vec4 parallax;
#ifdef LIT_PARALLAX_FADE
uniform float parallaxFadeEnd;
#endif
vec2 litVertexUv() { return vUv; }
#ifdef LIT_UV1
vec2 litVertexUv1() { return vUv1; }
#else
vec2 litVertexUv1() { return vUv; }
#endif
vec2 litParallaxUv;
vec2 litParallaxUv1;
vec3 litParallaxShift;
#define vUv litParallaxUv
#define vUv1 litParallaxUv1

float sampleDepthMap(vec2 uv) {
    return textureLod(depthMap, uv, 0.0).r;
}

// Bevy parallaxed_uv; Vt from the camera towards the fragment, in the tangent frame. Beyond Bevy,
// z is the depth the ray met the depth map at (#382).
// parallax-hit-begin
vec3 parallaxedUv(float depthScale, float maxLayerCount, vec2 originalUv, vec3 Vt) {
    if (maxLayerCount < 1.0) {
        return vec3(originalUv, 0.0);
    }
    float textureDepth = sampleDepthMap(originalUv);
    if (textureDepth == 0.0) return vec3(originalUv, 0.0);
    vec2 uv = originalUv;
    float viewSteepness = abs(Vt.z);
    float layerCount = mix(maxLayerCount, 1.0, viewSteepness);
    float layerDepth = 1.0 / layerCount;
    vec2 deltaUv = depthScale * layerDepth * Vt.xy * vec2(1.0, -1.0) / viewSteepness;
    float currentLayerDepth = 0.0;
    for (int i = 0; textureDepth > currentLayerDepth && i <= int(layerCount); i++) {
        currentLayerDepth += layerDepth;
        uv += deltaUv;
        textureDepth = sampleDepthMap(uv);
    }
#ifdef LIT_RELIEF_MAPPING
    deltaUv *= 0.5;
    float deltaDepth = 0.5 * layerDepth;
    uv -= deltaUv;
    currentLayerDepth -= deltaDepth;
    int maxSteps = int(parallax.z);
    for (int i = 0; i < maxSteps; i++) {
        textureDepth = sampleDepthMap(uv);
        deltaUv *= 0.5;
        deltaDepth *= 0.5;
        if (textureDepth > currentLayerDepth) {
            uv += deltaUv;
            currentLayerDepth += deltaDepth;
        } else {
            uv -= deltaUv;
            currentLayerDepth -= deltaDepth;
        }
    }
    return vec3(uv, currentLayerDepth);
#else
    vec2 previousUv = uv - deltaUv;
    float nextDepth = textureDepth - currentLayerDepth;
    float previousDepth = sampleDepthMap(previousUv) - currentLayerDepth + layerDepth;
    float weight = nextDepth / (nextDepth - previousDepth);
    return vec3(mix(uv, previousUv, weight), currentLayerDepth - weight * layerDepth);
#endif
}

// parallax-hit-end

void litParallax() {
    vec2 uv0 = litVertexUv();
    vec2 uv1 = litVertexUv1();
    litParallaxUv = uv0;
    litParallaxUv1 = uv1;
    litParallaxShift = vec3(0.0);
    mat2 duv0 = mat2(dFdx(uv0), dFdy(uv0));
    mat2 duv1 = mat2(dFdx(uv1), dFdy(uv1));
#ifdef LIT_PARALLAX_DEPTH_OFFSET
    float worldArea = length(cross(dFdx(vWorld), dFdy(vWorld)));
#endif
    float depthScale = parallax.x;
    float layers = parallax.y;
#ifdef LIT_PARALLAX_FADE
    float share = 1.0 - smoothstep(parallax.w, parallaxFadeEnd, distance(cameraPosition, vWorld));
    if (share <= 0.0) {
        return;
    }
    depthScale *= share;
    layers = max(layers * share, 1.0);
#endif
    if (vHasTangents < 0.5) {
        return;
    }
    vec3 V = normalize(cameraPosition - vWorld);
    vec3 T = vTangent.xyz;
    vec3 B = vTangent.w * cross(vNormal, T);
    vec3 Vt = vec3(dot(V, T), dot(V, B), dot(V, vNormal));
#ifdef LIT_DEPTH_MAP_UV1
    vec2 marched = uv1;
    mat2 marchedDuv = duv1;
    mat2 otherDuv = duv0;
#else
    vec2 marched = uv0;
    mat2 marchedDuv = duv0;
    mat2 otherDuv = duv1;
#endif
    // Bevy flips Vt to point from the camera towards the surface.
    vec3 hit = parallaxedUv(depthScale, layers, marched, -Vt);
    vec2 shifted = hit.xy;
    litParallaxUv = shifted;
    litParallaxUv1 = shifted;
#ifdef LIT_PARALLAX_DEPTH_OFFSET
    // The hit's depth in UV units into metres through the marched set's scale on the surface,
    // along the view ray (render-engine parallax_march).
    float uvArea = abs(determinant(marchedDuv));
    if (uvArea > 1e-20) {
        litParallaxShift = -V * (hit.z * depthScale * sqrt(worldArea / uvArea) / max(abs(Vt.z), 1e-4));
    }
#endif
    if (any(notEqual(uv0, uv1))) {
        // The shift in screen pixels through the marched set's gradients, then into the other's.
        float det = determinant(marchedDuv);
        vec2 other = shifted - marched;
        if (abs(det) > 1e-20) {
            other = otherDuv * (mat2(marchedDuv[1].y, -marchedDuv[0].y, -marchedDuv[1].x, marchedDuv[0].x) * other / det);
        }
#ifdef LIT_DEPTH_MAP_UV1
        litParallaxUv = uv0 + other;
#else
        litParallaxUv1 = uv1 + other;
#endif
    }
}

#ifdef LIT_PARALLAX_DEPTH_OFFSET
uniform mat4 projectionMatrix;
// render-engine offset_depth (#382): the fragment's own depth plus the shift's through the camera,
// never nearer (window depth: NDC z halved, or as it is under a reversed depth buffer's clip
// control).
float litOffsetDepth() {
    vec4 surface = projectionMatrix * (viewMatrix * vec4(vWorld, 1.0));
    vec4 moved = projectionMatrix * (viewMatrix * vec4(vWorld + litParallaxShift, 1.0));
    float delta = moved.z / moved.w - surface.z / surface.w;
#ifdef USE_REVERSED_DEPTH_BUFFER
    return clamp(gl_FragCoord.z + delta, 0.0, gl_FragCoord.z);
#else
    return clamp(gl_FragCoord.z + 0.5 * delta, gl_FragCoord.z, 1.0);
#endif
}
#endif
#endif
`;
