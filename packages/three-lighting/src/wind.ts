// Foliage wind (render-engine `wind`, #273): a LitMaterial's vertices move in the Lighting's wind
// as `lit.wgsl`'s `wind_displace` moves them, in the main pass and in its shadows. `windDisplace`
// is the same reference as render-engine's `wind::displace`; `windGust` its gust field (#298).

import { hash3 } from './sampling.js';

/** Lighting.wind (render-engine `Wind`, #273); missing fields take `DEFAULT_WIND`'s. */
export interface Wind {
  /** Where it blows to on the ground plane, [x, z]; normalised. */
  direction?: readonly [number, number];
  /** 0 calm, 1 a fresh breeze: scales every material's response. */
  strength?: number;
  /** How much stronger a gust front blows, as a factor of `strength`. */
  gustStrength?: number;
  /** The distance between gust fronts (m). */
  gustSpacing?: number;
  /** How fast gust fronts travel (m/s). */
  gustSpeed?: number;
}

/** Where a material's branch and leaf weights come from (render-engine `WindWeights`). */
export type WindWeights = 'height' | 'vertexColor' | 'attribute';

/** How a LitMaterial's plants move in the wind (render-engine `FoliageWind`), metres at strength 1. */
export interface FoliageWind {
  /** The main bend: how far the top leans, growing as (height over the origin / height)². */
  sway?: number;
  /** The plant's height (m), where the main bend is full. */
  height?: number;
  /** Branch motion: a mid-frequency bob. */
  branch?: number;
  /** Leaf flutter along the normal. */
  flutter?: number;
  /**
   * 'height' (default), 'vertexColor' (red branch, green flutter, blue phase; the colour then no
   * longer tints) or 'attribute' (the same from the geometry's `_wind`, glTF `_WIND`: normalized
   * Uint8 × 4, zero without; the colour keeps tinting, #312).
   */
  weights?: WindWeights;
}

type Vec3 = readonly [number, number, number];
type Vec4 = readonly [number, number, number, number];

/** Lighting.wind's defaults (render-engine `Wind::default`): a light breeze along +x. */
export const DEFAULT_WIND: Readonly<Required<Wind>> = Object.freeze({ direction: [1, 0] as [number, number], strength: 0.5, gustStrength: 0.6, gustSpacing: 25, gustSpeed: 6 });

/** Where a material's branch and leaf weights come from (render-engine `WindWeights`). */
export const WIND_WEIGHTS: readonly WindWeights[] = Object.freeze(['height', 'vertexColor', 'attribute']);

/** Grass `height` metres tall (render-engine `FoliageWind::grass`). */
export function grassWind(height: number): Required<FoliageWind> {
  return { sway: 0.2 * height, height, branch: 0, flutter: 0.02 * height, weights: 'height' };
}

/** A tree `height` metres tall with weights in its `_wind` attribute (render-engine `FoliageWind::tree`). */
export function treeWind(height: number): Required<FoliageWind> {
  return { sway: 0.02 * height, height, branch: 0.08, flutter: 0.03, weights: 'attribute' };
}

/** A LitMaterial's `wind` parameter checked and filled in, or null. */
export function resolveWind(wind: FoliageWind | null | undefined): Readonly<Required<FoliageWind>> | null {
  if (!wind) return null;
  const weights = wind.weights ?? 'height';
  if (!WIND_WEIGHTS.includes(weights)) throw new Error(`unknown wind weights ${weights}`);
  return Object.freeze({ sway: wind.sway ?? 0, height: wind.height ?? 1, branch: wind.branch ?? 0, flutter: wind.flutter ?? 0, weights });
}

/** The frame's wind as the shader reads it (render-engine `wind::frame_fields`): two vec4s. */
export function windFrameFields(wind: Wind | null | undefined): [number[], number[]] {
  const strength = wind?.strength ?? DEFAULT_WIND.strength;
  if (!wind || !(strength > 0)) {
    return [[0, 0, 0, 0], [0, 0, 0, 0]];
  }
  const [x, z] = wind.direction ?? DEFAULT_WIND.direction;
  const length = Math.hypot(x, z);
  const [dx, dz] = length > 0 ? [x / length, z / length] : [1, 0];
  return [
    [dx, dz, strength, Math.max(wind.gustStrength ?? DEFAULT_WIND.gustStrength, 0)],
    [Math.max(wind.gustSpacing ?? DEFAULT_WIND.gustSpacing, 0.01), wind.gustSpeed ?? DEFAULT_WIND.gustSpeed, 0, 0],
  ];
}

/** The material's response as the shader reads it: sway, height, branch, flutter. */
export function windMaterialFields(plant: Readonly<Required<FoliageWind>>): number[] {
  return [plant.sway, Math.max(plant.height, 0.01), plant.branch, plant.flutter];
}

const TAU = 2 * Math.PI;
const fract = (x: number) => x - Math.floor(x);
const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(Math.max((x - e0) / (e1 - e0), 0), 1);
  return t * t * (3 - 2 * t);
};

/** Value noise in [0, 1] (render-engine `wind::noise`, `lit.wgsl`'s `wind_noise`). */
function windNoise(x: number, y: number, salt: number) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const [fx, fy] = [x - ix, y - iy];
  const fade = (f: number) => f * f * f * (f * (f * 6 - 15) + 10);
  const [wx, wy] = [fade(fx), fade(fy)];
  const a = hash3(ix, iy, salt)[0];
  const b = hash3(ix + 1, iy, salt)[0];
  const c = hash3(ix, iy + 1, salt)[0];
  const d = hash3(ix + 1, iy + 1, salt)[0];
  const bottom = a + (b - a) * wx;
  const top = c + (d - c) * wx;
  return bottom + (top - bottom) * wy;
}

/** `lit.wgsl`'s `wind_gust_at`: the gust at (x, z) at `time`, 0 calm to 1. */
function gustAt(x: number, z: number, time: number, dx: number, dz: number, spacing: number, speed: number) {
  const travel = speed * time;
  const q = [(x - dx * travel) / spacing, (z - dz * travel) / spacing];
  const r = [
    (x - dx * 1.3 * travel + dz * 0.35 * travel) / (0.45 * spacing) + 31.7,
    (z - dz * 1.3 * travel - dx * 0.35 * travel) / (0.45 * spacing) + 17.3,
  ];
  const n = 0.62 * windNoise(q[0], q[1], 0x68bc21eb) + 0.38 * windNoise(r[0], r[1], 0x02e5be93);
  return smoothstep(0.42, 0.72, n);
}

/**
 * How gusty the wind is at `[x, z]` at `time` (s), 0 calm to 1 a full gust (render-engine
 * `wind::gust`): two octaves of value noise drifting downwind, so gusts are local patches that
 * travel with the wind. Zero without wind.
 */
export function windGust(wind: Wind, [x, z]: readonly [number, number], time: number): number {
  const [frame, gust] = windFrameFields(wind);
  if (frame[2] <= 0) return 0;
  return gustAt(x, z, time, frame[0], frame[1], gust[0], gust[1]);
}

/**
 * Where a vertex at `world` is drawn at `time` (s) on a plant whose origin is `origin`, with world
 * normal `normal`, vertex colour `color` and `_wind` attribute `windAttribute` as the shader reads
 * it, 0 to 1 (render-engine `wind::displace`).
 */
export function windDisplace(
  wind: Wind,
  plant: FoliageWind,
  time: number,
  world: Vec3,
  origin: Vec3,
  normal: Vec3,
  color: Vec4 = [1, 1, 1, 1],
  windAttribute: Vec4 = [0, 0, 0, 0],
): [number, number, number] {
  const [frame, gust] = windFrameFields(wind);
  if (frame[2] <= 0) return [...world];
  const material = resolveWind(plant)!;
  const m = windMaterialFields(material);
  const dir = [frame[0], 0, frame[1]];
  const phase = fract(origin[0] * 0.1031 + origin[2] * 0.1137) * TAU;
  let strength = frame[2];
  if (frame[3] > 0) {
    strength *= 1 + frame[3] * gustAt(origin[0], origin[2], time, frame[0], frame[1], gust[0], gust[1]);
  }
  const h = Math.min(Math.max(world[1] - origin[1], 0) / m[1], 1);
  const source = { height: null, vertexColor: color, attribute: windAttribute }[material.weights];
  const [branchW, flutterW, offset] = source ? [source[0], source[1], source[2] * TAU] : [h, h, 0];
  const lean = m[0] * strength * (0.75 + 0.25 * Math.sin(time * 1.3 + phase)) * h * h;
  const rest = world.map((v, i) => v - origin[i]);
  const bent = rest.map((v, i) => v + dir[i] * lean);
  const bentLength = Math.hypot(...bent);
  let p = [...world];
  if (bentLength > 0) {
    const scale = Math.hypot(...rest) / bentLength;
    p = bent.map((v, i) => origin[i] + v * scale);
  }
  const b = phase + offset + (world[0] + world[1] + world[2]) * 0.7;
  const bob = m[2] * strength * branchW * Math.sin(time * 3.1 + b);
  const flutter = m[3] * strength * flutterW * Math.sin(time * 9.7 + 2.3 * b);
  const up = [dir[0] * 0.5, 1, dir[2] * 0.5];
  p = p.map((v, i) => v + up[i] * bob + normal[i] * flutter);
  return p as [number, number, number];
}

// GLSL: the frame's wind (`windFrame`, `windGust`: Lighting's) and its gust field `windGustAt`,
// which the grass blades (grass.js) bend by too.
export const windGustShader: string = /* glsl */ `
uniform vec4 windFrame;
uniform vec4 windGust;
// render-engine's gust field (#298, \`wind_gust_at\`): pcg3d value noise, two octaves drifting
// downwind.
uvec3 windPcg3d(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
float windHash(ivec2 c, uint salt) {
    return float(windPcg3d(uvec3(uint(c.x), uint(c.y), salt)).x >> 8u) * (1.0 / 16777216.0);
}
float windNoise(vec2 p, uint salt) {
    ivec2 i = ivec2(floor(p));
    vec2 f = p - floor(p);
    vec2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = windHash(i, salt);
    float b = windHash(i + ivec2(1, 0), salt);
    float c = windHash(i + ivec2(0, 1), salt);
    float d = windHash(i + ivec2(1, 1), salt);
    float bottom = a + (b - a) * w.x;
    float top = c + (d - c) * w.x;
    return bottom + (top - bottom) * w.y;
}
float windGustAt(vec2 p, float time) {
    vec2 dir = windFrame.xy;
    vec2 side = vec2(-dir.y, dir.x);
    float travel = windGust.y * time;
    vec2 q = (p - dir * travel) / windGust.x;
    vec2 r = (p - dir * (1.3 * travel) - side * (0.35 * travel)) / (0.45 * windGust.x);
    float n = 0.62 * windNoise(q, 0x68bc21ebu) + 0.38 * windNoise(r + vec2(31.7, 17.3), 0x02e5be93u);
    return smoothstep(0.42, 0.72, n);
}
`;

// GLSL: `windDisplace` for the lit and shadow vertex stages under LIT_WIND, with the frame's wind
// and the material's (`windMaterial`). Under LIT_WIND_ATTRIBUTE (#312) the weights come from the
// geometry's `_wind` attribute (glTF `_WIND` through GLTFLoader; normalized Uint8 × 4), zero where
// the geometry has none (`defaultAttributeValues`).
export const windVertex: string = /* glsl */ `
#ifdef LIT_WIND
${windGustShader}
uniform vec4 windMaterial;
#ifdef LIT_WIND_ATTRIBUTE
in vec4 _wind;
#endif
// At time (s): the frame's (windGust.z), or under temporal anti-aliasing (#360) the frame
// before's for the motion vectors.
vec3 windDisplaceAt(vec3 world, vec3 origin, vec3 normal, vec4 color, float time) {
    if (windFrame.z <= 0.0) {
        return world;
    }
    const float TAU = 6.283185307179586;
    vec4 m = windMaterial;
    vec3 dir = vec3(windFrame.x, 0.0, windFrame.y);
    float phase = fract(origin.x * 0.1031 + origin.z * 0.1137) * TAU;
    float strength = windFrame.z;
    if (windFrame.w > 0.0) {
        strength *= 1.0 + windFrame.w * windGustAt(origin.xz, time);
    }
    float h = min(max(world.y - origin.y, 0.0) / m.y, 1.0);
#if defined(LIT_WIND_VERTEX_COLOR)
    float branchW = color.r;
    float flutterW = color.g;
    float offset = color.b * TAU;
#elif defined(LIT_WIND_ATTRIBUTE)
    float branchW = _wind.x;
    float flutterW = _wind.y;
    float offset = _wind.z * TAU;
#else
    float branchW = h;
    float flutterW = h;
    float offset = 0.0;
#endif
    float lean = m.x * strength * (0.75 + 0.25 * sin(time * 1.3 + phase)) * h * h;
    vec3 rest = world - origin;
    vec3 bent = rest + dir * lean;
    float bentLength = length(bent);
    vec3 p = bentLength > 0.0 ? origin + bent * (length(rest) / bentLength) : world;
    float b = phase + offset + (world.x + world.y + world.z) * 0.7;
    p += (dir * 0.5 + vec3(0.0, 1.0, 0.0)) * (m.z * strength * branchW * sin(time * 3.1 + b));
    p += normal * (m.w * strength * flutterW * sin(time * 9.7 + 2.3 * b));
    return p;
}
vec3 windDisplace(vec3 world, vec3 origin, vec3 normal, vec4 color) {
    return windDisplaceAt(world, origin, normal, color, windGust.z);
}
#endif
`;
