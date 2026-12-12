// Height fog and mist volumes (render-engine `height_fog`, #279): fog thickening towards the
// ground plus local mist boxes and spheres, integrated analytically along each lit fragment's
// view ray before the distance fog, as `lit.wgsl` does. `heightFogOpticalDepth` is the same
// reference as render-engine's `height_fog::optical_depth`.

type V3 = readonly [number, number, number];

/** A patch of mist (render-engine `MistVolume`): a box falling off with height above its floor and ramped over `edge` metres inside its faces, or a sphere thinning to its surface. */
export type MistVolume =
  | { shape: 'box'; min: V3; max: V3; density: number; falloff?: number; edge?: number }
  | { shape: 'sphere'; center: V3; radius: number; density: number };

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
export const MAX_MIST_VOLUMES = 8;

function exponentialHeightIntegral(k: number, h0: number, h1: number, length: number): number {
  const x = k * (h1 - h0);
  if (Math.abs(x) < 1e-3) return length * Math.exp(-k * 0.5 * (h0 + h1));
  return (length * (Math.exp(-k * h0) - Math.exp(-k * h1))) / x;
}

function layerDepth(fog: HeightFog, y0: number, y1: number, length: number): number {
  const h0 = y0 - (fog.baseHeight ?? 0);
  const h1 = y1 - (fog.baseHeight ?? 0);
  const density = fog.density ?? 0;
  if (h0 <= 0 && h1 <= 0) return density * length;
  let [below, above, lo, hi] = [0, length, h0, h1];
  if (h0 < 0) {
    const f = h0 / (h0 - h1);
    [below, above, lo] = [length * f, length * (1 - f), 0];
  } else if (h1 < 0) {
    const f = h0 / (h0 - h1);
    [below, above, hi] = [length * (1 - f), length * f, 0];
  }
  return density * (below + exponentialHeightIntegral(fog.falloff ?? 0, lo, hi, above));
}

function slab(o: ArrayLike<number>, d: ArrayLike<number>, min: V3, max: V3, inset: number, length: number): [number, number] | null {
  let t0 = 0;
  let t1 = length;
  for (let i = 0; i < 3; i++) {
    const lo = min[i] + inset;
    const hi = max[i] - inset;
    if (lo >= hi) return null;
    const inv = 1 / (Math.abs(d[i]) < 1e-8 ? 1e-8 : d[i]);
    const a = (lo - o[i]) * inv;
    const b = (hi - o[i]) * inv;
    t0 = Math.max(t0, Math.min(a, b));
    t1 = Math.min(t1, Math.max(a, b));
    if (t1 <= t0) return null;
  }
  return [t0, t1];
}

function volumeDepth(v: MistVolume, o: ArrayLike<number>, d: ArrayLike<number>, length: number): number {
  const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (v.shape === 'sphere') {
    const to = sub(v.center, o);
    const tc = dot(to, d);
    const b2 = dot(to, to) - tc * tc;
    const r2 = v.radius * v.radius;
    if (r2 - b2 <= 0) return 0;
    const w = Math.sqrt(r2 - b2);
    const s0 = Math.max(0, tc - w) - tc;
    const s1 = Math.min(length, tc + w) - tc;
    if (s1 <= s0) return 0;
    return v.density * ((1 - b2 / r2) * (s1 - s0) - (s1 ** 3 - s0 ** 3) / (3 * r2));
  }
  const edge = v.edge ?? 0;
  const steps = edge > 0 ? 2 : 1;
  let sum = 0;
  for (let j = 0; j < steps; j++) {
    const inset = edge > 0 ? (edge * (j + 0.5)) / steps : 0;
    const t = slab(o, d, v.min, v.max, inset, length);
    if (!t) break;
    const y0 = o[1] + d[1] * t[0] - v.min[1];
    const y1 = o[1] + d[1] * t[1] - v.min[1];
    sum += exponentialHeightIntegral(v.falloff ?? 0, y0, y1, t[1] - t[0]);
  }
  return (v.density * sum) / steps;
}

/**
 * The fog's optical depth along the view ray from `eye` to `world` over its first `distance`
 * metres (render-engine `height_fog::optical_depth`).
 */
export function heightFogOpticalDepth(fog: HeightFog, eye: V3, world: V3, distance = Infinity): number {
  const to = [world[0] - eye[0], world[1] - eye[1], world[2] - eye[2]];
  const full = Math.hypot(...to);
  if (full <= 0) return 0;
  const d = to.map((x) => x / full);
  const length = Math.min(distance, full);
  let depth = layerDepth(fog, eye[1], eye[1] + d[1] * length, length);
  if (fog.volumes) {
    const count = Math.min(fog.volumes.length, MAX_MIST_VOLUMES);
    for (let i = 0; i < count; i++) depth += volumeDepth(fog.volumes[i], eye, d, length);
  }
  return depth;
}

/**
 * The frame's height fog as the shader reads it (render-engine `height_fog::frame_fields`): colour
 * and density; base, falloff, sun-glow exponent, 1 when on; the sun glow; the volume count; and
 * three vec4s per volume.
 */
export function heightFogFrameFields(fog: HeightFog | null | undefined): HeightFogFrameFields {
  const mist = new Float32Array(4 * 3 * MAX_MIST_VOLUMES);
  if (!fog) return { color: [0, 0, 0, 0], params: [0, 0, 0, 0], glow: [0, 0, 0, 0], count: 0, mist };
  const volumes = (fog.volumes ?? []).slice(0, MAX_MIST_VOLUMES);
  volumes.forEach((v, i) => {
    const o = 12 * i;
    if (v.shape === 'sphere') {
      mist.set([...v.center, v.density, v.radius, 0, 0, 1], o);
    } else if (v.shape === 'box') {
      mist.set([...v.min, v.density, ...v.max, 0, Math.max(v.falloff ?? 0, 0), Math.max(v.edge ?? 0, 0), 0, 0], o);
    } else {
      throw new Error(`unknown mist shape ${(v as MistVolume).shape}`);
    }
  });
  return {
    color: [...(fog.color ?? [0.35, 0.4, 0.45]), Math.max(fog.density ?? 0, 0)],
    params: [fog.baseHeight ?? 0, Math.max(fog.falloff ?? 0, 0), fog.directionalLightExponent ?? 8, 1],
    glow: fog.directionalLightColor ?? [0, 0, 0, 0],
    count: volumes.length,
    mist,
  };
}
