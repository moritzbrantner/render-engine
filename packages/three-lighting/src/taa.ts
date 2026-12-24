// Temporal anti-aliasing on WebGL 2 (render-engine#360, the port of #356): render-engine's
// `TemporalAntiAliasing`, Bevy 0.20's `TemporalAntiAliasing` with its `MipBias`. Each frame the
// camera's projection moves by a sub-pixel Halton (2, 3) offset (`taaJitter`, `jitterProjection`),
// the main pass's opaque part writes every LitMaterial's and grass blade's motion vector beside its
// colour (WebGL 2 multiple render targets: a second, RG16F target; `LIT_TAA` in shaders.ts,
// `GRASS_TAA` in grass.ts), and a fullscreen pass (`taaResolveFragment`, a GLSL port of
// render-engine's `taa.wgsl`) blends the frame into a history reprojected along them, clipped to
// the frame's 3×3 colour variance in YCoCg, with render-engine's disocclusion test and reactive mask
// and optional RCAS sharpening. Tone mapping reads the resolved frame.
//
// `TemporalPass` holds a Lighting's targets, history and the frame before's matrices; Lighting
// drives it (`Lighting.temporalAntiAliasing`).

import {
  DataTexture,
  DepthTexture,
  FloatType,
  GLSL3,
  HalfFloatType,
  LinearFilter,
  LinearSRGBColorSpace,
  Matrix4,
  NearestFilter,
  NoBlending,
  OrthographicCamera,
  RGBAFormat,
  RGFormat,
  RedFormat,
  ShaderMaterial,
  UnsignedIntType,
  Vector3,
  Vector4,
  WebGLRenderTarget,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import type { Camera, IUniform, Material, Mesh, Object3D, PerspectiveCamera, Texture, WebGLRenderer } from 'three';

/**
 * Temporal anti-aliasing's settings (render-engine `TemporalAntiAliasing`, #356):
 * `Lighting.temporalAntiAliasing`.
 */
export interface TemporalAntiAliasing {
  /**
   * Robust contrast-adaptive sharpening of the resolved frame (Bevy's
   * `ContrastAdaptiveSharpening` strength, AMD's RCAS), 0 for none; at most 1.
   */
  sharpening: number;
  /**
   * Added to the level of detail material textures are sampled at (Bevy's `MipBias`, −1 under
   * TAA): the jitter's average sharpens what a lower level would blur.
   */
  mipBias: number;
  /**
   * Reject the history where the reprojected surface was hidden the frame before (no Bevy
   * counterpart): stops ghosts in what moving foliage and objects uncover.
   */
  disocclusion: boolean;
  /**
   * Lean on the current frame where blended draws, water and particles changed the opaque scene
   * (AMD FSR 2's reactive mask; no Bevy counterpart): they write no motion vectors.
   */
  reactive: boolean;
}

/** Bevy's: its resolve and mip bias alone (render-engine `TemporalAntiAliasing::BEVY`, the oracle's). */
export const TAA_BEVY: Readonly<TemporalAntiAliasing> = Object.freeze({ sharpening: 0, mipBias: -1, disocclusion: false, reactive: false });

/** Bevy's plus the disocclusion test and the reactive mask (render-engine `TemporalAntiAliasing::DEFAULT`). */
export const TAA_DEFAULT: Readonly<TemporalAntiAliasing> = Object.freeze({ ...TAA_BEVY, disocclusion: true, reactive: true });

/**
 * `Lighting.temporalAntiAliasing`'s value resolved: `true` is `TAA_DEFAULT`, an object fills its
 * missing fields from `TAA_DEFAULT` (sharpening clamped to [0, 1]), null or false is off.
 */
export function resolveTemporalAntiAliasing(value: Partial<TemporalAntiAliasing> | boolean | null | undefined): Readonly<TemporalAntiAliasing> | null {
  if (!value) return null;
  const settings = { ...TAA_DEFAULT, ...(value === true ? {} : value) };
  return Object.freeze({ ...settings, sharpening: Math.min(Math.max(settings.sharpening, 0), 1) });
}

/**
 * Bevy's jitter (render-engine `renderer::taa::HALTON`): the Halton (2, 3) sequence minus a half,
 * in pixels, by frame, as f32.
 */
export const TAA_JITTER: readonly (readonly [number, number])[] = Object.freeze(
  (
    [
      [0.0, 0.0],
      [0.0, -0.16666666],
      [-0.25, 0.16666669],
      [0.25, -0.3888889],
      [-0.375, -0.055555552],
      [0.125, 0.2777778],
      [-0.125, -0.2777778],
      [0.375, 0.055555582],
    ] as const
  ).map(([x, y]) => Object.freeze([Math.fround(x), Math.fround(y)] as const)),
);

/**
 * The sub-pixel offset of frame `frame` (pixels; Bevy's `TemporalJitter::offset`). Frames count
 * from 1 when TAA is turned on (Bevy's `FrameCount` by the first frame it renders), as
 * render-engine's do.
 */
export function taaJitter(frame: number): readonly [number, number] {
  return TAA_JITTER[((frame % TAA_JITTER.length) + TAA_JITTER.length) % TAA_JITTER.length];
}

/**
 * A column-major `clip_from_view` (three's `Matrix4.elements`) moved by `offset` pixels of a
 * `width × height` view (Bevy's `TemporalJitter::jitter_projection`, render-engine's
 * `jitter_projection`): a new array, the input unchanged.
 */
export function jitterProjection(elements: ArrayLike<number>, offset: readonly [number, number], width: number, height: number): number[] {
  const m = Array.from(elements);
  let x = (offset[0] * 2) / width;
  let y = (offset[1] * -2) / height;
  // Orthographic.
  if (m[15] === 1) {
    x *= m[0] * 0.5;
    y *= m[5] * 0.5;
  }
  m[8] += x;
  m[9] += y;
  return m;
}

/**
 * The dither patterns' offset on frame `frame` (pixels; render-engine's `dither_offset`): fades
 * and stochastic cut-outs move by the plastic sequence's steps over a 64-pixel tile, so the
 * history averages them.
 */
export function taaDitherOffset(frame: number): number {
  return Math.fround((frame % 64) * 5.588238);
}

// ------------------------------------------------------------------------------------ shaders

/**
 * A GLSL port of render-engine's `taa.wgsl` (Bevy 0.20's `taa.wesl` with its `TONEMAP` define, line
 * for line, plus the disocclusion test and the reactive mask). Over three's depth (0 near, 1 far
 * and where nothing was drawn) the depths it compares are render-engine's reverse-Z ones as their
 * ratios matter (`reverseDepth`: 1 / view distance, 0 for the sky). The frames are stored top row
 * first, as render-engine's are (the main pass renders upside down), so `uv` runs down the screen
 * like wgpu's.
 */
export const taaResolveFragment: string = /* glsl */ `
precision highp float;

// Controls how much to blend between the current and past samples.
// Lower numbers = less of the current sample and more of the past sample = more smoothing.
// Values chosen empirically (Bevy's).
const float DEFAULT_HISTORY_BLEND_RATE = 0.1;
const float MIN_HISTORY_BLEND_RATE = 0.015;
// The reactive mask: the change blended draws made (in the tone-mapped space below) that leans
// fully on the current frame, and how far it leans at most.
const float REACTIVE_SCALE = 4.0;
const float REACTIVE_MAX = 0.9;
// A history pixel the frame before held something at least this much nearer (a share of the
// reverse-Z depth) than where the camera alone would have moved this pixel's surface was hidden
// then.
const float DISOCCLUSION_MARGIN = 0.1;

uniform highp sampler2D viewTarget;
uniform highp sampler2D historyTexture;
uniform highp sampler2D motionTexture;
uniform highp sampler2D taaDepth;
uniform highp sampler2D previousDepth;
uniform highp sampler2D opaqueTexture;
// This frame's unjittered view_from_clip (three's), world_from_view, and the frame before's
// unjittered clip_from_world.
uniform mat4 viewFromClip;
uniform mat4 worldFromView;
uniform mat4 previousClipFromWorld;
// x 1 when the history is empty (Bevy's RESET), y 1 with the disocclusion test, z 1 with the
// reactive mask this frame, w 1 with the history's depth.
uniform vec4 flags;

layout(location = 0) out highp vec4 outColor;
layout(location = 1) out highp vec4 outHistory;
// This frame's reverse-Z depth, the next frame's previousDepth.
layout(location = 2) out highp vec4 outDepth;

float rcp(float x) { return 1.0 / x; }
float max3(vec3 x) { return max(x.r, max(x.g, x.b)); }
vec3 tonemap(vec3 color) { return color * rcp(max3(color) + 1.0); }
vec3 reverseTonemap(vec3 color) { return color * rcp(1.0 - max3(color)); }

// Playdead's (MIT-licensed).
vec3 RGB_to_YCoCg(vec3 rgb) {
    float y = (rgb.r / 4.0) + (rgb.g / 2.0) + (rgb.b / 4.0);
    float co = (rgb.r / 2.0) - (rgb.b / 2.0);
    float cg = (-rgb.r / 4.0) + (rgb.g / 2.0) - (rgb.b / 4.0);
    return vec3(y, co, cg);
}

vec3 YCoCg_to_RGB(vec3 ycocg) {
    float r = ycocg.x + ycocg.y - ycocg.z;
    float g = ycocg.x + ycocg.z;
    float b = ycocg.x - ycocg.y - ycocg.z;
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

vec3 clipTowardsAabbCenter(vec3 historyColor, vec3 currentColor, vec3 aabbMin, vec3 aabbMax) {
    vec3 pClip = 0.5 * (aabbMax + aabbMin);
    vec3 eClip = 0.5 * (aabbMax - aabbMin) + 0.00000001;
    vec3 vClip = historyColor - pClip;
    vec3 vUnit = vClip / eClip;
    vec3 aUnit = abs(vUnit);
    float maUnit = max3(aUnit);
    if (maUnit > 1.0) {
        return pClip + (vClip / maUnit);
    } else {
        return historyColor;
    }
}

vec3 sampleHistory(float u, float v) {
    return texture(historyTexture, vec2(u, v)).rgb;
}

// The texel uv falls in, clamped to the target (Bevy's nearest sampler clamps to the edge).
ivec2 texel(vec2 uv, vec2 size) {
    return clamp(ivec2(floor(uv * size)), ivec2(0), ivec2(size) - 1);
}

vec3 sampleViewTarget(vec2 uv, vec2 size) {
    vec3 s = texelFetch(viewTarget, texel(uv, size), 0).rgb;
    s = tonemap(s);
    return RGB_to_YCoCg(s);
}

// three's depth as render-engine's reverse-Z compares it: 1 / view distance (render-engine's is
// near / distance; only ratios and the sky's 0 matter), 0 where nothing was drawn.
float reverseDepth(float depth) {
    if (depth >= 1.0) {
        return 0.0;
    }
    vec4 v = viewFromClip * vec4(0.0, 0.0, depth * 2.0 - 1.0, 1.0);
    return -v.w / v.z;
}

float sampleDepth(vec2 uv, vec2 size) {
    return reverseDepth(texelFetch(taaDepth, texel(uv, size), 0).r);
}

// Where the camera alone moved the surface at uv and reverse-Z depth from, in clip space of the
// frame before; the sky (depth 0) a direction, from rotation alone.
vec4 previousClip(vec2 uv, float depth) {
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    vec4 v = viewFromClip * vec4(ndc, 0.0, 1.0);
    vec3 ray = v.xyz / v.w;
    ray /= -ray.z;
    vec4 world = depth > 0.0 ? worldFromView * vec4(ray / depth, 1.0) : vec4(mat3(worldFromView) * ray, 0.0);
    return previousClipFromWorld * world;
}

void main() {
    vec2 textureSize_ = vec2(textureSize(viewTarget, 0));
    vec2 texelSize = 1.0 / textureSize_;
    vec2 uv = gl_FragCoord.xy * texelSize;

    // Fetch the current sample
    vec4 originalColor = texelFetch(viewTarget, texel(uv, textureSize_), 0);
    vec3 currentColor = originalColor.rgb;
    currentColor = tonemap(currentColor);
    float ownDepth = sampleDepth(uv, textureSize_);

    float historyConfidence;
    if (flags.x > 0.5) {
        historyConfidence = 1.0 / MIN_HISTORY_BLEND_RATE;
    } else {
        // Pick the closest motion vector from 5 samples (reduces aliasing on the edges of moving entities)
        vec2 offset = texelSize * 2.0;
        vec2 dUvTl = uv + vec2(-offset.x, offset.y);
        vec2 dUvTr = uv + vec2(offset.x, offset.y);
        vec2 dUvBl = uv + vec2(-offset.x, -offset.y);
        vec2 dUvBr = uv + vec2(offset.x, -offset.y);
        vec2 closestUv = uv;
        float dTl = sampleDepth(dUvTl, textureSize_);
        float dTr = sampleDepth(dUvTr, textureSize_);
        float closestDepth = ownDepth;
        float dBl = sampleDepth(dUvBl, textureSize_);
        float dBr = sampleDepth(dUvBr, textureSize_);
        if (dTl > closestDepth) {
            closestUv = dUvTl;
            closestDepth = dTl;
        }
        if (dTr > closestDepth) {
            closestUv = dUvTr;
            closestDepth = dTr;
        }
        if (dBl > closestDepth) {
            closestUv = dUvBl;
            closestDepth = dBl;
        }
        if (dBr > closestDepth) {
            closestUv = dUvBr;
            closestDepth = dBr;
        }
        vec2 closestMotionVector = texelFetch(motionTexture, texel(closestUv, textureSize_), 0).rg;
        // Where nothing was drawn (the sky), the camera's rotation alone moved it.
        if (closestDepth == 0.0) {
            vec4 previous = previousClip(closestUv, 0.0);
            vec2 ndc = vec2(closestUv.x * 2.0 - 1.0, 1.0 - closestUv.y * 2.0);
            closestMotionVector = (ndc - previous.xy / previous.w) * vec2(0.5, -0.5);
        }

        // Reproject to find the equivalent sample from the past, with 5-sample Catmull-Rom
        // filtering (corners ignored).
        vec2 historyUv = uv - closestMotionVector;
        vec2 samplePosition = historyUv * textureSize_;
        vec2 texelCenter = floor(samplePosition - 0.5) + 0.5;
        vec2 f = samplePosition - texelCenter;
        vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
        vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
        vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
        vec2 w3 = f * f * (-0.5 + 0.5 * f);
        vec2 w12 = w1 + w2;
        vec2 texelPosition0 = (texelCenter - 1.0) * texelSize;
        vec2 texelPosition3 = (texelCenter + 2.0) * texelSize;
        vec2 texelPosition12 = (texelCenter + (w2 / w12)) * texelSize;
        vec3 historyColor = sampleHistory(texelPosition12.x, texelPosition0.y) * w12.x * w0.y;
        historyColor += sampleHistory(texelPosition0.x, texelPosition12.y) * w0.x * w12.y;
        historyColor += sampleHistory(texelPosition12.x, texelPosition12.y) * w12.x * w12.y;
        historyColor += sampleHistory(texelPosition3.x, texelPosition12.y) * w3.x * w12.y;
        historyColor += sampleHistory(texelPosition12.x, texelPosition3.y) * w12.x * w3.y;

        // Constrain past sample with 3x3 YCoCg variance clipping (reduces ghosting)
        vec3 sTl = sampleViewTarget(uv + vec2(-texelSize.x, texelSize.y), textureSize_);
        vec3 sTm = sampleViewTarget(uv + vec2(0.0, texelSize.y), textureSize_);
        vec3 sTr = sampleViewTarget(uv + vec2(texelSize.x, texelSize.y), textureSize_);
        vec3 sMl = sampleViewTarget(uv + vec2(-texelSize.x, 0.0), textureSize_);
        vec3 sMm = RGB_to_YCoCg(currentColor);
        vec3 sMr = sampleViewTarget(uv + vec2(texelSize.x, 0.0), textureSize_);
        vec3 sBl = sampleViewTarget(uv + vec2(-texelSize.x, -texelSize.y), textureSize_);
        vec3 sBm = sampleViewTarget(uv + vec2(0.0, -texelSize.y), textureSize_);
        vec3 sBr = sampleViewTarget(uv + vec2(texelSize.x, -texelSize.y), textureSize_);
        vec3 moment1 = sTl + sTm + sTr + sMl + sMm + sMr + sBl + sBm + sBr;
        vec3 moment2 = (sTl * sTl) + (sTm * sTm) + (sTr * sTr) + (sMl * sMl) + (sMm * sMm) + (sMr * sMr) + (sBl * sBl) + (sBm * sBm) + (sBr * sBr);
        vec3 mean = moment1 / 9.0;
        vec3 variance = (moment2 / 9.0) - (mean * mean);
        vec3 stdDeviation = sqrt(max(variance, vec3(0.0)));
        historyColor = RGB_to_YCoCg(historyColor);
        historyColor = clipTowardsAabbCenter(historyColor, sMm, mean - stdDeviation, mean + stdDeviation);
        historyColor = YCoCg_to_RGB(historyColor);

        // How confident we are that the history is representative of the current frame
        historyConfidence = texelFetch(historyTexture, texel(uv, textureSize_), 0).a;
        vec2 pixelMotionVector = abs(closestMotionVector) * textureSize_;
        if (pixelMotionVector.x < 0.01 && pixelMotionVector.y < 0.01) {
            // Increment when pixels are not moving
            historyConfidence += 10.0;
        } else {
            // Else reset
            historyConfidence = 1.0;
        }

        // Blend current and past sample, more of the history the more confident in it.
        float currentColorFactor = clamp(1.0 / historyConfidence, MIN_HISTORY_BLEND_RATE, DEFAULT_HISTORY_BLEND_RATE);

        // Reject history when motion vectors point off screen
        if (any(notEqual(clamp(historyUv, 0.0, 1.0), historyUv))) {
            currentColorFactor = 1.0;
            historyConfidence = 1.0;
        }

        // Disocclusion (#356): the history pixel held something clearly nearer than this pixel's
        // surface, moved by the camera alone, would have been.
        if (flags.y > 0.5 && flags.w > 0.5 && closestDepth > 0.0) {
            // Or than the nearest surface beside it (#676): the jitter puts an edge or something
            // thin into this pixel one frame and next to it the other, where the taps above, two
            // pixels out, miss it. It was not hidden then.
            for (int y = -1; y <= 1; y++) {
                for (int x = -1; x <= 1; x++) {
                    vec2 besideUv = uv + vec2(float(x), float(y)) * texelSize;
                    float beside = sampleDepth(besideUv, textureSize_);
                    if (beside > closestDepth) {
                        closestUv = besideUv;
                        closestDepth = beside;
                    }
                }
            }
            vec4 expected = previousClip(closestUv, closestDepth);
            float expectedDepth = 1.0 / expected.w;
            float held = texelFetch(previousDepth, texel(historyUv, textureSize_), 0).r;
            if (held > expectedDepth * (1.0 + DISOCCLUSION_MARGIN)) {
                currentColorFactor = 1.0;
                historyConfidence = 1.0;
            }
        }

        // The reactive mask (#356): where blended draws, water or particles changed the opaque
        // scene, lean on the current frame, their own motion unknown.
        if (flags.z > 0.5) {
            vec3 behind = tonemap(texelFetch(opaqueTexture, texel(uv, textureSize_), 0).rgb);
            float reactive = clamp(max3(abs(currentColor - behind)) * REACTIVE_SCALE, 0.0, 1.0);
            currentColorFactor = mix(currentColorFactor, 1.0, reactive * REACTIVE_MAX);
            historyConfidence = mix(historyConfidence, 1.0, reactive);
        }

        currentColor = mix(historyColor, currentColor, currentColorFactor);
    }

    // Write output to history and view target
    outHistory = vec4(currentColor, historyConfidence);
    currentColor = reverseTonemap(currentColor);
    outColor = vec4(currentColor, originalColor.a);
    outDepth = vec4(ownDepth, 0.0, 0.0, 0.0);
}
`;

/**
 * render-engine's `sharpen_fs` (`taa.wgsl`): Bevy 0.20's `robust_contrast_adaptive_sharpening`
 * (AMD FidelityFX RCAS, MIT) without its denoise, over the resolved HDR frame in the resolve's
 * reversible tone-mapped space.
 */
export const taaSharpenFragment: string = /* glsl */ `
precision highp float;
uniform highp sampler2D sharpenInput;
uniform float sharpness;
layout(location = 0) out highp vec4 outColor;

// This is set at the limit of providing unnatural results for sharpening.
const float FSR_RCAS_LIMIT = 0.1875;
// -4.0 instead of -1.0 to avoid issues with MSAA.
const vec2 peakC = vec2(10.0, -40.0);

float max3(vec3 x) { return max(x.r, max(x.g, x.b)); }
vec3 tonemap(vec3 color) { return color / (max3(color) + 1.0); }
vec3 reverseTonemap(vec3 color) { return color / (1.0 - max3(color)); }

vec3 sharpenTap(ivec2 p) {
    ivec2 size = textureSize(sharpenInput, 0);
    return tonemap(texelFetch(sharpenInput, clamp(p, ivec2(0), size - 1), 0).rgb);
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec3 b = sharpenTap(p + ivec2(0, -1));
    vec3 d = sharpenTap(p + ivec2(-1, 0));
    vec4 eFull = texelFetch(sharpenInput, p, 0);
    vec3 e = tonemap(eFull.rgb);
    vec3 f = sharpenTap(p + ivec2(1, 0));
    vec3 h = sharpenTap(p + ivec2(0, 1));
    // Min and max of ring.
    vec3 mn4 = min(min(b, d), min(f, h));
    vec3 mx4 = max(max(b, d), max(f, h));
    // Limiters; 4.0 to avoid issues with MSAA.
    vec3 hitMin = mn4 / (4.0 * mx4);
    vec3 hitMax = (peakC.x - mx4) / (peakC.y + 4.0 * mn4);
    vec3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-FSR_RCAS_LIMIT, min(0.0, max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)))) * sharpness;
    vec3 sharpened = (lobe * b + lobe * d + lobe * f + lobe * h + e) / (4.0 * lobe + 1.0);
    // Within the neighbourhood, so below 1 and reversible.
    outColor = vec4(reverseTonemap(clamp(sharpened, min(mn4, e), max(mx4, e))), eFull.a);
}
`;

/**
 * The opaque scene and its depth copied out of the main pass's targets (render-engine's opaque
 * snapshot): WebGL 2 cannot sample the depth and colour it draws into, so the sky, water, soft
 * particles and the reactive mask read the copy.
 */
export const taaCopyFragment: string = /* glsl */ `
precision highp float;
uniform highp sampler2D copyColor;
uniform highp sampler2D copyDepth;
layout(location = 0) out highp vec4 outColor;
layout(location = 1) out highp vec4 outDepth;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    outColor = texelFetch(copyColor, p, 0);
    outDepth = vec4(texelFetch(copyDepth, p, 0).r, 0.0, 0.0, 0.0);
}
`;

const fullscreenVertex = /* glsl */ `
void main() {
    gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

// ------------------------------------------------------------------------------------ the pass

/** The plain uniforms temporal anti-aliasing adds to a Lighting's frame uniforms. */
export function taaFrameUniforms(): Record<string, IUniform> {
  return {
    // This frame's and the frame before's unjittered clip_from_world (three's).
    taaClipFromWorld: { value: new Matrix4() },
    taaPreviousClipFromWorld: { value: new Matrix4() },
    // x the frame before's time (s), y the dither patterns' offset (px), z the material textures'
    // mip bias, w 1 under TAA.
    taaFrame: { value: new Vector4() },
    // The frame before's eye (grass blades turn to it).
    taaPreviousEye: { value: new Vector3() },
    // Per draw (TemporalPass.motion): the object's world matrix the frame before, its instances'
    // (or batch's) matrices then (x 1 when they moved this frame) and its skin's palette then.
    taaPreviousModel: { value: new Matrix4() },
    taaPreviousInstances: { value: null },
    taaPreviousBones: { value: null },
    taaPreviousFlags: { value: new Vector4() },
  };
}

/** A shader pass over a fullscreen triangle. */
type Quad = FullScreenQuad & { material: ShaderMaterial };

function quad(fragmentShader: string, uniforms: Record<string, IUniform>): Quad {
  return new FullScreenQuad(
    new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader: fullscreenVertex,
      fragmentShader,
      uniforms,
      depthTest: false,
      depthWrite: false,
      blending: NoBlending,
    }),
  ) as Quad;
}

const HALF = { type: HalfFloatType, format: RGBAFormat, minFilter: NearestFilter, magFilter: NearestFilter, colorSpace: LinearSRGBColorSpace } as const;

/** Sets texture `i` of a multiple-render-target `target` to a format of its own. */
function attachment(target: WebGLRenderTarget, i: number, format: typeof RGFormat | typeof RedFormat, type: typeof HalfFloatType | typeof FloatType): void {
  const t = target.textures[i];
  t.format = format;
  t.type = type;
}

/** The frame before's matrices of an instanced or batched object, or a skin's palette. */
interface MatrixHistory {
  /** What the source held when it last changed (its version then), as last drawn. */
  snapshot: Float32Array;
  /** Logical matrix data length before padding to the texture dimensions. */
  sourceLength: number;
  version: number;
  /** The matrices the frame before drew with, laid out as three's bone and batching textures. */
  previous: DataTexture;
  /** The frame they last changed in, and the last frame the object drew in. */
  moved: number;
  seen: number;
  key: WeakRef<object>;
}

/** Frames a history is kept for after its object last drew. */
const HISTORY_KEPT_FRAMES = 120;

type MotionObject = Object3D & {
  isInstancedMesh?: boolean;
  isBatchedMesh?: boolean;
  isSkinnedMesh?: boolean;
  instanceMatrix?: { array: ArrayLike<number>; version: number };
  _matricesTexture?: DataTexture | null;
  skeleton?: { boneMatrices: Float32Array | null; boneTexture: DataTexture | null; computeBoneTexture(): unknown };
};

/**
 * A Lighting's temporal anti-aliasing between frames: its targets (the main pass's colour,
 * motion vectors and depth; the opaque snapshot; the resolve's output, history and depth by
 * turns; the sharpening's), the jitter's phase and the frame before's camera, objects, instances
 * and skins.
 */
export class TemporalPass {
  declare settings: Readonly<TemporalAntiAliasing>;
  /** Frames since it was turned on, from 1: the jitter's phase and the history's parity. */
  frame = 1;
  /** This frame's: which history it writes (the other it reads) and whether it starts it over. */
  parity = 1;
  reset = true;
  #resetNext = true;
  #previous: { clip: Matrix4; eye: Vector3; time: number } | null = null;
  #clip = new Matrix4();
  #previousClip = new Matrix4();
  #worldFromView = new Matrix4();
  #viewFromClip = new Matrix4();
  /** The main pass's targets: colour and motion vectors, with its depth. */
  declare scene: WebGLRenderTarget;
  /** The opaque scene and its depth (`copy`). */
  declare snapshot: WebGLRenderTarget;
  declare resolved: [WebGLRenderTarget, WebGLRenderTarget];
  declare sharpened: WebGLRenderTarget | null;
  width = 0;
  height = 0;
  #resolveQuad: Quad;
  #sharpenQuad: Quad;
  #copyQuad: Quad;
  /** Each object's world matrix as the last frame that drew it did, and that frame. */
  #previousWorld = new WeakMap<Object3D, { matrix: Matrix4; frame: number }>();
  #histories = new WeakMap<object, MatrixHistory>();
  #textures = new Set<MatrixHistory>();
  /** Whether this frame's resolve reads the snapshot (the reactive mask). */
  #snapshotTaken = false;

  constructor(settings: Readonly<TemporalAntiAliasing>) {
    this.settings = settings;
    this.#resolveQuad = quad(taaResolveFragment, {
      viewTarget: { value: null },
      historyTexture: { value: null },
      motionTexture: { value: null },
      taaDepth: { value: null },
      previousDepth: { value: null },
      opaqueTexture: { value: null },
      viewFromClip: { value: new Matrix4() },
      worldFromView: { value: new Matrix4() },
      previousClipFromWorld: { value: new Matrix4() },
      flags: { value: new Vector4() },
    });
    this.#sharpenQuad = quad(taaSharpenFragment, { sharpenInput: { value: null }, sharpness: { value: 0 } });
    this.#copyQuad = quad(taaCopyFragment, { copyColor: { value: null }, copyDepth: { value: null } });
  }

  /** Starts the history over at the next frame (a camera cut). */
  resetHistory(): void {
    this.#resetNext = true;
  }

  /** Sizes the targets to `width × height`; new ones start the history over. */
  resize(width: number, height: number): void {
    if (width === this.width && height === this.height) return;
    this.#disposeTargets();
    this.scene = new WebGLRenderTarget(width, height, {
      ...HALF,
      count: 2,
      depthBuffer: true,
      depthTexture: new DepthTexture(width, height, UnsignedIntType),
    });
    attachment(this.scene, 1, RGFormat, HalfFloatType);
    this.snapshot = new WebGLRenderTarget(width, height, { ...HALF, count: 2, depthBuffer: false });
    attachment(this.snapshot, 1, RedFormat, FloatType);
    this.resolved = [0, 1].map(() => {
      const t = new WebGLRenderTarget(width, height, { ...HALF, count: 3, depthBuffer: false });
      // The history is read through a bilinear filter (Catmull-Rom's taps).
      t.textures[1].minFilter = LinearFilter;
      t.textures[1].magFilter = LinearFilter;
      attachment(t, 2, RedFormat, FloatType);
      return t;
    }) as [WebGLRenderTarget, WebGLRenderTarget];
    this.sharpened = null;
    this.width = width;
    this.height = height;
    this.#resetNext = true;
  }

  /** This frame's sub-pixel jitter (pixels). */
  get jitter(): readonly [number, number] {
    return taaJitter(this.frame);
  }

  /**
   * Begins a frame seen by `camera` (matrices updated, unjittered) at `time`: fills the frame
   * uniforms' temporal fields and returns its jittered projection.
   */
  begin(camera: PerspectiveCamera, time: number, uniforms: Record<string, IUniform>): Matrix4 {
    this.reset = this.#resetNext || this.#previous === null;
    this.#resetNext = false;
    this.parity = this.frame % 2;
    const clip = this.#clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    const eye = new Vector3().setFromMatrixPosition(camera.matrixWorld);
    const previous = this.#previous ?? { clip: clip.clone(), eye: eye.clone(), time };
    this.#previousClip.copy(previous.clip);
    this.#worldFromView.copy(camera.matrixWorld);
    this.#viewFromClip.copy(camera.projectionMatrixInverse);
    uniforms.taaClipFromWorld.value.copy(clip);
    uniforms.taaPreviousClipFromWorld.value.copy(previous.clip);
    uniforms.taaFrame.value.set(previous.time, taaDitherOffset(this.frame), this.settings.mipBias, 1);
    uniforms.taaPreviousEye.value.copy(previous.eye);
    this.#previous = { clip: clip.clone(), eye, time };
    return new Matrix4().fromArray(jitterProjection(camera.projectionMatrix.elements, this.jitter, this.width, this.height));
  }

  /**
   * Before `object` draws with `material` in the opaque part: the per-draw uniforms of its
   * position the frame before (`uniforms`, the frame's shared ones), uploaded for this draw.
   */
  motion(object: MotionObject, material: Material, uniforms: Record<string, IUniform>): void {
    // Where it was the frame before, if that frame drew it: an object shown again after a while
    // (pooled, hidden, culled) was nowhere then and starts still, as render-engine's instances do
    // (#398).
    const before = this.#previousWorld.get(object);
    uniforms.taaPreviousModel.value.copy(before?.frame === this.frame - 1 ? before.matrix : object.matrixWorld);
    const flags = uniforms.taaPreviousFlags.value as Vector4;
    flags.set(0, 0, 0, 0);
    // Instances that stand still (`userData.stillInstances`: the grass scatter's plants, #369, whose
    // lists are written again in another order as the eye moves) were where they are now.
    if (object.isInstancedMesh && object.instanceMatrix && !object.userData.stillInstances) {
      const h = this.#history(object, object.instanceMatrix.array as Float32Array, object.instanceMatrix.version);
      uniforms.taaPreviousInstances.value = h.previous;
      flags.x = h.moved === this.frame ? 1 : 0;
    } else if (object.isBatchedMesh && object._matricesTexture) {
      const texture = object._matricesTexture;
      const h = this.#history(texture, texture.image.data as Float32Array, texture.version, texture.image.width, texture.image.height);
      uniforms.taaPreviousInstances.value = h.previous;
      flags.x = h.moved === this.frame ? 1 : 0;
    }
    if (object.isSkinnedMesh && object.skeleton?.boneMatrices) {
      const skeleton = object.skeleton;
      if (!skeleton.boneTexture) skeleton.computeBoneTexture();
      const texture = skeleton.boneTexture!;
      // A palette changes every frame it is posed: the frame before's is its last.
      const h = this.#history(texture, skeleton.boneMatrices!, this.frame, texture.image.width, texture.image.height);
      uniforms.taaPreviousBones.value = h.previous;
      flags.y = 1;
    }
    (material as ShaderMaterial).uniformsNeedUpdate = true;
  }

  /**
   * The matrices `key` drew with the frame before, from `source` at `version` (three's layout:
   * four texels a matrix in a `width × height` float texture, by default square for `source`).
   */
  #history(key: object, source: Float32Array, version: number, width?: number, height?: number): MatrixHistory {
    let h = this.#histories.get(key);
    if (!h || h.sourceLength !== source.length) {
      if (h) this.#drop(h);
      let w = width ?? Math.max(4, Math.ceil(Math.sqrt(source.length / 4) / 4) * 4);
      let hh = height ?? Math.ceil(source.length / 4 / w);
      if (w * hh * 4 < source.length) [w, hh] = [w, Math.ceil(source.length / 4 / w)];
      const data = new Float32Array(w * hh * 4);
      data.set(source);
      const previous = new DataTexture(data, w, hh, RGBAFormat, FloatType);
      previous.needsUpdate = true;
      h = { snapshot: data.slice(), sourceLength: source.length, version, previous, moved: -1, seen: this.frame, key: new WeakRef(key) };
      this.#histories.set(key, h);
      this.#textures.add(h);
      return h;
    }
    if (h.seen !== this.frame) {
      const gap = h.seen !== this.frame - 1;
      h.seen = this.frame;
      if (gap) {
        // Not drawn the frame before: what it holds now is all the history it has.
        (h.previous.image.data as Float32Array).set(source);
        h.previous.needsUpdate = true;
        h.snapshot.set(source);
        h.version = version;
      } else if (version !== h.version) {
        // Upload the last snapshot directly and reuse the older texture buffer for this frame.
        const older = h.previous.image.data as Float32Array;
        h.previous.image.data = h.snapshot;
        h.snapshot = older;
        h.previous.needsUpdate = true;
        h.snapshot.set(source);
        h.version = version;
        h.moved = this.frame;
      }
    }
    return h;
  }

  #drop(h: MatrixHistory): void {
    h.previous.dispose();
    this.#textures.delete(h);
    const key = h.key.deref();
    if (key) this.#histories.delete(key);
  }

  /** Whether `copy` should take the colour for the reactive mask this frame. */
  wantsSnapshot(blended: boolean): boolean {
    // Reset frames initialize history entirely from the current sample.
    return !this.reset && this.settings.reactive && blended;
  }

  /**
   * Copies the main pass's opaque scene and depth into `snapshot` (with `colour`, for the
   * reactive mask too), or with `compile` compiles the copy.
   */
  copy(renderer: WebGLRenderer, compile: ((object: Object3D, camera: Camera) => void) | null, colour: boolean): void {
    const u = this.#copyQuad.material.uniforms;
    u.copyColor.value = this.scene.textures[0];
    u.copyDepth.value = this.scene.depthTexture;
    const target = renderer.getRenderTarget();
    renderer.setRenderTarget(this.snapshot);
    if (compile) compile((this.#copyQuad as unknown as { _mesh: Mesh })._mesh, CAMERA);
    else this.#copyQuad.render(renderer);
    renderer.setRenderTarget(target);
    if (colour) this.#snapshotTaken = true;
  }

  /**
   * The resolve (and sharpening) of the main pass's frame into this frame's history; returns
   * the texture tone mapping reads. With `compile` it compiles them instead.
   */
  resolve(renderer: WebGLRenderer, compile: ((object: Object3D, camera: Camera) => void) | null): Texture {
    const write = this.resolved[this.parity];
    const read = this.resolved[1 - this.parity];
    const u = this.#resolveQuad.material.uniforms;
    u.viewTarget.value = this.scene.textures[0];
    u.historyTexture.value = read.textures[1];
    u.motionTexture.value = this.scene.textures[1];
    u.taaDepth.value = this.scene.depthTexture;
    u.previousDepth.value = read.textures[2];
    u.opaqueTexture.value = this.snapshot.textures[0];
    u.viewFromClip.value.copy(this.#viewFromClip);
    u.worldFromView.value.copy(this.#worldFromView);
    u.previousClipFromWorld.value.copy(this.#previousClip);
    u.flags.value.set(this.reset ? 1 : 0, this.settings.disocclusion ? 1 : 0, this.settings.reactive && this.#snapshotTaken ? 1 : 0, 1);
    renderer.setRenderTarget(write);
    const draw = (q: Quad): void => {
      if (compile) compile((q as unknown as { _mesh: Mesh })._mesh, CAMERA);
      else q.render(renderer);
    };
    draw(this.#resolveQuad);
    this.#snapshotTaken = false;
    if (!(this.settings.sharpening > 0)) return write.textures[0];
    this.sharpened ??= new WebGLRenderTarget(this.width, this.height, { ...HALF, depthBuffer: false });
    this.#sharpenQuad.material.uniforms.sharpenInput.value = write.textures[0];
    this.#sharpenQuad.material.uniforms.sharpness.value = this.settings.sharpening;
    renderer.setRenderTarget(this.sharpened);
    draw(this.#sharpenQuad);
    return this.sharpened.texture;
  }

  /** After a frame: the world matrices of `objects` as it drew them, and the next frame's jitter. */
  end(objects: Iterable<Object3D>): void {
    for (const o of objects) {
      const m = this.#previousWorld.get(o);
      if (m) {
        m.matrix.copy(o.matrixWorld);
        m.frame = this.frame;
      } else this.#previousWorld.set(o, { matrix: o.matrixWorld.clone(), frame: this.frame });
    }
    for (const h of this.#textures) {
      if (this.frame - h.seen > HISTORY_KEPT_FRAMES || !h.key.deref()) this.#drop(h);
    }
    this.frame++;
  }

  #disposeTargets(): void {
    this.scene?.depthTexture?.dispose();
    this.scene?.dispose();
    this.snapshot?.dispose();
    for (const t of this.resolved ?? []) t.dispose();
    this.sharpened?.dispose();
    this.width = 0;
    this.height = 0;
  }

  dispose(): void {
    this.#disposeTargets();
    for (const h of [...this.#textures]) this.#drop(h);
    for (const q of [this.#resolveQuad, this.#sharpenQuad, this.#copyQuad]) q.material.dispose();
  }
}

// The camera fullscreen passes compile with: three's programs do not depend on it.
const CAMERA = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
