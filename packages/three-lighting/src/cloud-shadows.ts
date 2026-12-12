// Cloud shadows (render-engine `cloud_shadows`, #374): a cloud layer the scene does not draw dims
// the sun's direct light, drifting on `Lighting.time`, as `lit.wgsl`'s `cloud_shadow` does: three
// octaves of value noise over lattices repeating every `CLOUD_PERIOD` cells, looked up where the
// line towards the sun crosses the layer. Only the sun's direct light: the sky, ambient and
// environment light, the moon and local lights keep theirs. A shadow-only prototype: the sky draws
// no clouds. `cloudShadowVisibility` is the same reference as render-engine's
// `cloud_shadows::visibility`.

import { lowbias32 } from './wear.js';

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
export const DEFAULT_CLOUD_SHADOWS: Readonly<Required<CloudShadows>> = Object.freeze({
  height: 1200,
  scale: 600,
  coverage: 0.5,
  softness: 0.2,
  shade: 0.7,
  velocity: Object.freeze([7, 4]) as unknown as V2,
});

/** Cells of the coarsest octave after which the field repeats (render-engine `PERIOD`). */
export const CLOUD_PERIOD = 32;
/** The lowest sine of the sun's elevation the projection takes (render-engine `MIN_SUN_HEIGHT`). */
export const CLOUD_MIN_SUN_HEIGHT = 0.2;
/** The shade fades out over the last metres below the layer (render-engine `FADE_BELOW`). */
export const CLOUD_FADE_BELOW = 100;

const CONTRAST = 1.8;
// Each octave's weight, drift (a factor of the velocity and a turn, radians) and salt.
const OCTAVES: readonly (readonly [number, number, number, number])[] = [
  [0.55, 1.0, 0.0, 0x2c1b3c6d],
  [0.3, 1.25, 0.35, 0x297a2d39],
  [0.15, 1.6, -0.5, 0x632be5ab],
];

/** The frame's cloud shadows as the shader reads them (`cloudShadowFrameFields`). */
export interface CloudShadowFrameFields {
  /** Height, 1 / scale, shade, 1 when on. */
  params: readonly number[];
  /** The coverage's bias, 1 / softness, clamped coverage. */
  cover: readonly number[];
  /** Each octave's drift in coarsest-octave cells, wrapped into the period: two vec4s. */
  drift: readonly number[];
}

const OFF: CloudShadowFrameFields = Object.freeze({
  params: Object.freeze([0, 0, 0, 0]),
  cover: Object.freeze([0, 0, 0, 0]),
  drift: Object.freeze([0, 0, 0, 0, 0, 0, 0, 0]),
});

/**
 * The frame's cloud shadows at `time` (s) as the shader reads them (render-engine
 * `cloud_shadows::frame_fields`); zero (off) without clouds, coverage or shade.
 */
export function cloudShadowFrameFields(clouds: CloudShadows | null | undefined, time: number): CloudShadowFrameFields {
  if (!clouds) return OFF;
  const c = { ...DEFAULT_CLOUD_SHADOWS, ...clouds };
  if (!(c.coverage > 0 && c.shade > 0)) return OFF;
  const scale = Math.max(c.scale, 1);
  const softness = Math.max(c.softness, 1e-3);
  const coverage = Math.min(c.coverage, 1);
  const wrap = (x: number) => ((x % CLOUD_PERIOD) + CLOUD_PERIOD) % CLOUD_PERIOD;
  const drift = OCTAVES.flatMap(([, speed, turn]) => {
    const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
    const v = [(cos * c.velocity[0] - sin * c.velocity[1]) * speed, (sin * c.velocity[0] + cos * c.velocity[1]) * speed];
    // The field moves downwind: a point looks up the pattern velocity × time upwind of it.
    return v.map((x) => wrap((-x * time) / scale));
  });
  return {
    params: [c.height, 1 / scale, Math.min(c.shade, 1), 1],
    cover: [coverage * (1 + softness) - 1, 1 / softness, coverage, 0],
    drift: [...drift, 0, 0],
  };
}

function hash(x: number, y: number, mask: number, salt: number): number {
  const id = (((y & mask) * (mask + 1)) + (x & mask)) >>> 0;
  return (lowbias32((id ^ salt) >>> 0) >>> 8) / 16777216;
}

function noise(qx: number, qy: number, mask: number, salt: number): number {
  const [ix, iy] = [Math.floor(qx), Math.floor(qy)];
  const [fx, fy] = [qx - ix, qy - iy];
  const [wx, wy] = [fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)];
  const a = hash(ix, iy, mask, salt);
  const b = hash(ix + 1, iy, mask, salt);
  const c = hash(ix, iy + 1, mask, salt);
  const d = hash(ix + 1, iy + 1, mask, salt);
  const bottom = a + (b - a) * wx;
  const top = c + (d - c) * wx;
  return bottom + (top - bottom) * wy;
}

function coverAt(f: CloudShadowFrameFields, qx: number, qy: number): number {
  if (f.cover[2] === 1) return 1;
  let n = 0;
  OCTAVES.forEach(([weight, , , salt], k) => {
    const s = 1 << k;
    n += weight * noise((qx + f.drift[2 * k]) * s, (qy + f.drift[2 * k + 1]) * s, (CLOUD_PERIOD << k) - 1, salt);
  });
  n = Math.min(Math.max(0.5 + CONTRAST * (n - 0.5), 0), 1);
  const t = Math.min(Math.max((n + f.cover[0]) * f.cover[1], 0), 1);
  return t * t * (3 - 2 * t);
}

/** How thick the cloud is over the layer point `[x, z]` (m) at `time` (s), 0 to 1 (render-engine `cloud_shadows::cover`). */
export function cloudCover(clouds: CloudShadows, [x, z]: V2, time: number): number {
  const f = cloudShadowFrameFields(clouds, time);
  if (f.params[3] <= 0) return 0;
  return coverAt(f, x * f.params[1], z * f.params[1]);
}

/**
 * The share of the sun's direct light reaching `world` (m) through the clouds at `time` (s), the
 * sun towards the unit vector `toSun` (render-engine `cloud_shadows::visibility`): 1 in clear sky
 * down to 1 − shade under the thickest cloud.
 */
export function cloudShadowVisibility(clouds: CloudShadows, world: V3, toSun: V3, time: number): number {
  const rise = (clouds?.height ?? DEFAULT_CLOUD_SHADOWS.height) - world[1];
  if (rise <= 0) return 1;
  const f = cloudShadowFrameFields(clouds, time);
  if (f.params[3] <= 0) return 1;
  const along = rise / Math.max(toSun[1], CLOUD_MIN_SUN_HEIGHT);
  const qx = (world[0] + toSun[0] * along) * f.params[1];
  const qy = (world[2] + toSun[2] * along) * f.params[1];
  return 1 - f.params[2] * coverAt(f, qx, qy) * Math.min(Math.max(rise / CLOUD_FADE_BELOW, 0), 1);
}

// GLSL: `cloudShadow(p)` and `cloudShadowsOn()` for the lit shading, reading the frame block's
// `cloudParams`, `cloudCover` and `cloudDrift` (frame-block.js), as `lit.wgsl`'s `cloud_shadow`.
export const cloudShadowShading: string = /* glsl */ `
bool cloudShadowsOn() {
    return cloudParams.w > 0.5;
}
float cloudHash(ivec2 c, uint mask, uint salt) {
    uint v = ((uint(c.y) & mask) * (mask + 1u) + (uint(c.x) & mask)) ^ salt;
    v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
    return float(v >> 8u) * (1.0 / 16777216.0);
}
float cloudNoise(vec2 q, uint mask, uint salt) {
    vec2 i = floor(q);
    ivec2 c = ivec2(i);
    vec2 f = q - i;
    vec2 w = f * f * (vec2(3.0) - 2.0 * f);
    float a = cloudHash(c, mask, salt);
    float b = cloudHash(c + ivec2(1, 0), mask, salt);
    float d0 = cloudHash(c + ivec2(0, 1), mask, salt);
    float d1 = cloudHash(c + ivec2(1, 1), mask, salt);
    float bottom = a + (b - a) * w.x;
    float top = d0 + (d1 - d0) * w.x;
    return bottom + (top - bottom) * w.y;
}
float cloudCoverAt(vec2 q) {
    if (cloudCover.z == 1.0) return 1.0;
    float n = 0.55 * cloudNoise(q + cloudDrift[0].xy, 31u, 0x2c1b3c6du);
    n += 0.3 * cloudNoise((q + cloudDrift[0].zw) * 2.0, 63u, 0x297a2d39u);
    n += 0.15 * cloudNoise((q + cloudDrift[1].xy) * 4.0, 127u, 0x632be5abu);
    n = clamp(0.5 + 1.8 * (n - 0.5), 0.0, 1.0);
    return smoothstep(0.0, 1.0, (n + cloudCover.x) * cloudCover.y);
}
float cloudShadow(vec3 p) {
    float rise = cloudParams.x - p.y;
    if (rise <= 0.0) return 1.0;
    vec2 q = (p.xz + directionToLight.xz * (rise / max(directionToLight.y, 0.2))) * cloudParams.y;
    return 1.0 - cloudParams.z * cloudCoverAt(q) * clamp(rise / 100.0, 0.0, 1.0);
}
`;
