// Particles on WebGL 2 (render-engine#126): render-engine's emitters (`src/particles.rs`),
// simulated on the CPU the way its GPU simulation (`src/shaders/particle_sim.wgsl`) replays
// bevy_hanabi, and drawn as camera-facing quads like `src/shaders/particles.wgsl`, in
// `Lighting`'s HDR pass after the blended geometry.
//
// The replay is exact where the engine's is (technical decisions D9): the spawner's per-step
// count, the effect's seed chain (`StdRng::seed_from_u64(seed).random::<u32>()`, ChaCha12), the
// per-particle stream (`pcg_hash(row ^ seed)`, by dead-stack row since render-engine#289), the
// dead-slot stack and the init and update passes. The engine's update threads reap and append in an order its atomics decide; here they
// run in alive-list order, one valid order of the same pass.
//
// The engine's opt-ins beyond hanabi (render-engine#130) draw as `particles_shaded.wgsl` does:
// a lit emitter (`lighting`) shades each quad through LitMaterial's fragment stage
// (`litShading`) as a StandardMaterial, a fogged one (`fog`) takes the scene's distance fog, and
// a soft one (`depthFade`) fades out in front of the opaque scene, read from the depth `Lighting`
// resolves after the opaque draws (WebGL 2 cannot sample the multisampled depth).

import {
  AddEquation,
  CustomBlending,
  DoubleSide,
  DynamicDrawUsage,
  Float32BufferAttribute,
  GLSL3,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Matrix4,
  Mesh,
  OneFactor,
  OneMinusSrcAlphaFactor,
  ShaderMaterial,
  SrcAlphaFactor,
  Vector2,
  Vector3,
  ZeroFactor,
} from 'three';
import { litShading, NO_LOCAL_LIGHTS } from './shaders.js';
import type { BufferAttribute, Camera, Scene, Texture, WebGLRenderer } from 'three';

type Vec2 = [number, number];
type Vec3 = [number, number, number];
type Vec4 = [number, number, number, number];

/** A constant, or uniform between `min` and `max` per particle (render-engine `Value`). */
export type Value<T> = T | { min: T; max: T };

/** render-engine `Spawner`: `count` particles over `spawnDuration` of every `period`, `cycles` times (0 = forever). */
export interface SpawnerSettings {
  count: number;
  spawnDuration: number;
  period: number;
  cycles: number;
}

/** render-engine `InitModifier`, applied in order. */
export type InitModifier =
  | { kind: 'positionSphere'; center: Vec3; radius: number; dimension: 'volume' | 'surface' }
  | { kind: 'position'; value: Value<Vec3> }
  | { kind: 'velocitySphere'; center: Vec3; speed: Value<number> }
  | { kind: 'velocity'; value: Value<Vec3> }
  | { kind: 'velocityCone'; direction: Vec3; spread: number; speed: Value<number> }
  | { kind: 'lifetime'; value: Value<number> }
  | { kind: 'age'; value: Value<number> }
  | { kind: 'size'; value: Value<number> }
  | { kind: 'color'; value: Value<Vec4> };

/** Keys `[normalised age, value]`, sorted by age. */
export type Gradient<T> = [number, T][];

/** render-engine `Emitter` in camelCase. Omitted fields take the engine's defaults. */
export interface EmitterDescription {
  capacity: number;
  spawner: SpawnerSettings;
  seed?: number;
  init?: InitModifier[];
  accel?: Vec3;
  sizeOverLife?: Gradient<Vec2> | null;
  colorOverLife?: { gradient: Gradient<Vec4>; blend: 'overwrite' | 'multiply' | 'add' } | null;
  orient?: 'cameraPlane' | 'alongVelocity';
  texture?: {
    texture: Texture | null;
    mapping: 'modulate' | 'modulateRgb' | 'modulateOpacityFromR';
    flipbook?: { grid: [number, number]; frames: number } | null;
  } | null;
  roundness?: number;
  /**
   * Soft particles: metres over which a particle fades out in front of the opaque scene (0:
   * hard). `Lighting.render` resolves the opaque draws' depth for it.
   */
  depthFade?: number;
  /** Lit particles: each quad shaded as a StandardMaterial under `Lighting`'s lights. */
  lighting?: { perceptualRoughness: number; metallic: number; reflectance: number } | null;
  /** Fogged particles: `Lighting.fog`, lit or not. */
  fog?: boolean;
  blend?: 'add' | 'alpha';
  active?: boolean;
  /** Cosmetic: spawns only `cosmeticScale` of what it asks for (render-engine#204, `applyParticleQuality`). */
  cosmetic?: boolean;
}

/** render-engine `ParticleState`, world space. */
export interface ParticleState {
  position?: Vec3;
  velocity?: Vec3;
  age?: number;
  lifetime?: number;
  size?: number;
  color?: Vec4;
}

// Gradient keys flattened for the per-particle path.
interface FlatGradient {
  times: Float32Array;
  values: Float32Array;
  n: number;
}

// The material of an emitter: Lighting reads these flags.
type EmitterMaterial = ShaderMaterial & { usesLighting?: boolean; readsSceneDepth?: boolean };

// The instance attributes' arrays `#quad` writes.
interface EmitterOut {
  position: Float32Array;
  velocity: Float32Array;
  size: Float32Array;
  color: Float32Array;
  sprite: Float32Array;
}

const f32 = Math.fround;

// ---------------------------------------------------------------------------------------------
// Random streams.

/** hanabi's `pcg_hash` (`vfx_common.wesl`), on u32. */
export function pcgHash(input: number): number {
  const state = (Math.imul(input >>> 0, 747796405) + 2891336453) >>> 0;
  const word = Math.imul(((state >>> ((state >>> 28) + 4)) ^ state) >>> 0, 277803737) >>> 0;
  return ((word >>> 22) ^ word) >>> 0;
}

const bits = new Uint32Array(1);
const asFloat = new Float32Array(bits.buffer);

/** hanabi's `to_float01`: 23 random mantissa bits as a float in [0, 1). */
export function toFloat01(u: number): number {
  bits[0] = (u & 0x007fffff) | 0x3f800000;
  return f32(asFloat[0] - 1);
}

/** The per-particle stream of `particle_sim.wgsl` (`frand`, `frand3`, `frand4`). */
class Stream {
  declare seed: number;

  constructor(seed: number) {
    this.seed = seed >>> 0;
  }

  frand(): number {
    this.seed = pcgHash(this.seed);
    return toFloat01(pcgHash(this.seed));
  }

  frand3(): number[] {
    const out: number[] = [];
    for (let i = 0; i < 3; i++) {
      this.seed = pcgHash(this.seed);
      out.push(toFloat01(this.seed));
    }
    return out;
  }

  frand4(): number[] {
    const r0 = pcgHash(this.seed);
    const r1 = pcgHash(r0);
    const r2 = pcgHash(r1);
    this.seed = r2;
    return [
      toFloat01(r0),
      toFloat01((((r0 & 0xff000000) >>> 8) | (r1 & 0x0000ffff)) >>> 0),
      toFloat01((((r1 & 0xffff0000) >>> 8) | (r2 & 0x000000ff)) >>> 0),
      toFloat01(r2 >>> 8),
    ];
  }
}

const U64 = (1n << 64n) - 1n;

/** rand_core's `pcg32`, which `seed_from_u64` fills the seed with. */
function pcg32(state: { v: bigint }): number {
  state.v = (state.v * 0x5851f42d4c957f2dn + 0xa17654e46fbe17f3n) & U64;
  const s = state.v;
  const xorshifted = Number((((s >> 18n) ^ s) >> 27n) & 0xffffffffn);
  const rot = Number(s >> 59n);
  return ((xorshifted >>> rot) | (xorshifted << ((32 - rot) & 31))) >>> 0;
}

const rotl = (x: number, n: number) => ((x << n) | (x >>> (32 - n))) >>> 0;

function quarter(x: number[], a: number, b: number, c: number, d: number): void {
  x[a] = (x[a] + x[b]) >>> 0;
  x[d] = rotl(x[d] ^ x[a], 16);
  x[c] = (x[c] + x[d]) >>> 0;
  x[b] = rotl(x[b] ^ x[c], 12);
  x[a] = (x[a] + x[b]) >>> 0;
  x[d] = rotl(x[d] ^ x[a], 8);
  x[c] = (x[c] + x[d]) >>> 0;
  x[b] = rotl(x[b] ^ x[c], 7);
}

/**
 * The effect seed of the step after `seed` (hanabi `compile_effects`; render-engine
 * `particles::next_seed`): `StdRng::seed_from_u64(seed).random::<u32>()`, the first word of
 * ChaCha12's first block keyed by eight `pcg32` outputs, counter and nonce zero.
 */
export function nextSeed(seed: number): number {
  const state = { v: BigInt(seed >>> 0) };
  // Work directly in the first block. The feed-forward for word zero only needs its constant.
  const firstWord = 0x61707865;
  const x = [firstWord, 0x3320646e, 0x79622d32, 0x6b206574, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 8; i++) x[4 + i] = pcg32(state);
  for (let round = 0; round < 6; round++) {
    quarter(x, 0, 4, 8, 12);
    quarter(x, 1, 5, 9, 13);
    quarter(x, 2, 6, 10, 14);
    quarter(x, 3, 7, 11, 15);
    quarter(x, 0, 5, 10, 15);
    quarter(x, 1, 6, 11, 12);
    quarter(x, 2, 7, 8, 13);
    quarter(x, 3, 4, 9, 14);
  }
  return (x[0] + firstWord) >>> 0;
}

// ---------------------------------------------------------------------------------------------
// Description.

/** render-engine `Spawner`: `count` particles over `spawnDuration` of every `period`, `cycles` times (0 = forever). */
export const Spawner: Readonly<{
  once(count: number): SpawnerSettings;
  rate(perSecond: number): SpawnerSettings;
  burst(count: number, period: number): SpawnerSettings;
}> = Object.freeze({
  /** `count` particles once, on the first step (hanabi `SpawnerSettings::once`). */
  once: (count: number) => ({ count, spawnDuration: 0, period: 0, cycles: 1 }),
  /** A steady rate; fractions carry over between steps (hanabi `SpawnerSettings::rate`). */
  rate: (perSecond: number) => ({ count: perSecond, spawnDuration: 1, period: 1, cycles: 0 }),
  /** `count` particles at once every `period` seconds, forever (hanabi `SpawnerSettings::burst`). */
  burst: (count: number, period: number) => ({ count, spawnDuration: 0, period, cycles: 0 }),
});

/** Most init modifiers per emitter, and keys per gradient (render-engine's limits). */
export const MAX_INIT_MODIFIERS: number = 8;
export const MAX_GRADIENT_KEYS: number = 8;

const ORIENT: Record<string, number> = { cameraPlane: 0, alongVelocity: 1 };
const MAPPING: Record<string, number> = { modulate: 1, modulateRgb: 2, modulateOpacityFromR: 3 };
const COLOR_BLEND = { overwrite: 0, multiply: 1, add: 2 };

/**
 * An emitter description with the engine's defaults filled in (`src/particles.rs`, `Emitter`).
 * Vectors are arrays; a `Value` is a constant (number or array) or `{ min, max }`.
 */
export function emitterDescription(desc: EmitterDescription): Required<EmitterDescription> {
  if (!(desc.capacity > 0)) throw new RangeError('emitter capacity must be positive');
  if (!desc.spawner) throw new TypeError('emitter needs a spawner (Spawner.once/rate/burst)');
  const d: Required<EmitterDescription> = {
    seed: 0,
    init: [],
    accel: [0, 0, 0],
    sizeOverLife: null,
    colorOverLife: null,
    orient: 'cameraPlane',
    texture: null,
    roundness: 0,
    depthFade: 0,
    lighting: null,
    fog: false,
    blend: 'alpha',
    active: true,
    cosmetic: false,
    ...desc,
  };
  // A repeating spawner whose cycles take no time would never finish its tick.
  if (d.spawner.cycles !== 1 && !(d.spawner.period > 0)) throw new RangeError('a repeating spawner needs a positive period');
  if (d.init.length > MAX_INIT_MODIFIERS) throw new RangeError(`at most ${MAX_INIT_MODIFIERS} init modifiers`);
  for (const g of [d.sizeOverLife, d.colorOverLife?.gradient]) {
    if (g && (g.length === 0 || g.length > MAX_GRADIENT_KEYS)) throw new RangeError(`gradients take 1 to ${MAX_GRADIENT_KEYS} keys`);
  }
  if (!(d.orient in ORIENT)) throw new TypeError(`orient: ${d.orient}`);
  if (d.blend !== 'add' && d.blend !== 'alpha') throw new TypeError(`blend: ${d.blend}`);
  if (d.texture && !(d.texture.mapping in MAPPING)) throw new TypeError(`texture mapping: ${d.texture.mapping}`);
  if (d.colorOverLife && !(d.colorOverLife.blend in COLOR_BLEND)) throw new TypeError(`colour blend: ${d.colorOverLife.blend}`);
  return d;
}

/** A gradient's value at normalised age `t` (hanabi's generated function: clamped, `mix`). */
export function sampleGradient<T extends number[]>(keys: Gradient<T>, t: number): T {
  if (keys.length === 1 || t <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) {
    const [ta, va] = keys[i - 1];
    const [tb, vb] = keys[i];
    if (t <= tb) {
      const s = f32((t - ta) / (tb - ta));
      return va.map((a, k) => f32(a * (1 - s) + vb[k] * s)) as T;
    }
  }
  return keys[keys.length - 1][1];
}

/** Gradient keys as `{ times, values }` Float32Arrays, `n` components per value. */
function flatten(keys: Gradient<number[]> | null | undefined, n: number): FlatGradient | null {
  if (!keys) return null;
  return { times: Float32Array.from(keys, (k) => k[0]), values: Float32Array.from(keys.flatMap((k) => k[1])), n };
}

/** `sampleGradient` into `out[at..at + n]`, without allocating (the per-particle path). */
function sampleInto(g: FlatGradient, t: number, out: Float32Array, at: number): void {
  const { times, values, n } = g;
  const k = times.length;
  let i = 1;
  if (k > 1 && t > times[0]) {
    while (i < k && t > times[i]) i++;
    if (i < k) {
      const s = f32((t - times[i - 1]) / (times[i] - times[i - 1]));
      for (let c = 0; c < n; c++) out[at + c] = values[(i - 1) * n + c] * (1 - s) + values[i * n + c] * s;
      return;
    }
    for (let c = 0; c < n; c++) out[at + c] = values[(k - 1) * n + c];
    return;
  }
  for (let c = 0; c < n; c++) out[at + c] = values[c];
}

// ---------------------------------------------------------------------------------------------
// Simulation.

/** hanabi's `EffectSpawner` cycle state (render-engine `SpawnerState`), in f32. */
class SpawnerState {
  cycleTime = 0;
  completedCycles = 0;
  sampledPeriod = 0;
  sampledSpawnDuration = 0;
  sampledCount = 0;
  remainder = 0;

  tick(s: SpawnerSettings, dt: number): number {
    const forever = s.cycles === 0;
    if (!forever && this.completedCycles >= s.cycles) return 0;
    dt = f32(dt);
    for (;;) {
      if (this.sampledPeriod === 0) {
        this.sampledPeriod = f32(s.cycles === 1 ? Math.max(s.spawnDuration, f32(1e-12)) : s.period);
        this.sampledSpawnDuration = f32(s.spawnDuration);
        this.sampledCount = f32(Math.max(s.count, 0));
      }
      const newTime = f32(this.cycleTime + dt);
      if (this.cycleTime <= this.sampledSpawnDuration) {
        const instant = this.sampledSpawnDuration < Math.max(f32(1e-5), f32(dt / 100));
        const add = instant
          ? this.sampledCount
          : f32(
              this.sampledCount *
                Math.min(1, Math.max(0, f32(f32(Math.min(newTime, this.sampledSpawnDuration) - this.cycleTime) / this.sampledSpawnDuration))),
            );
        this.remainder = f32(this.remainder + add);
      }
      this.cycleTime = newTime;
      if (this.cycleTime >= this.sampledPeriod) {
        dt = f32(this.cycleTime - this.sampledPeriod);
        this.cycleTime = 0;
        this.completedCycles++;
        this.sampledPeriod = 0;
        if (!forever && this.completedCycles >= s.cycles) break;
      } else {
        break;
      }
    }
    const count = Math.floor(this.remainder);
    this.remainder = f32(this.remainder - count);
    return count;
  }
}

const value = <T>(v: Value<T>, draw: (min: T, max: T) => T): T =>
  typeof v === 'object' && !Array.isArray(v) ? draw((v as { min: T }).min, (v as { max: T }).max) : (v as T);
const scalar = (v: Value<number>, r: Stream) => value(v, (min, max) => f32(min + r.frand() * (max - min)));
const vector = (v: Value<number[]>, r: Stream, rand: (this: Stream) => number[]) =>
  value(v, (min, max) => {
    const x = rand.call(r);
    return min.map((a, i) => f32(x[i] * (max[i] - a) + a));
  });

/** glam's `Vec3::any_orthonormal_pair` (Duff et al. 2017) around unit `d`. */
function orthonormalPair([x, y, z]: number[]): [number[], number[]] {
  const sign = z >= 0 ? 1 : -1;
  const k = -1 / (sign + z);
  const b = x * y * k;
  return [
    [1 + sign * x * x * k, sign * b, -sign * x],
    [b, sign + y * y * k, -y],
  ];
}

const normalize = (v: number[]) => {
  const l = Math.hypot(...v);
  return v.map((c) => c / l);
};

// Particle state layout per slot (as `particle_sim.wgsl`'s `Particle`).
const STRIDE = 13;
const [POS, AGE, VEL, LIFE, COLOR, SIZE] = [0, 3, 4, 7, 8, 12];

const vertexShader = /* glsl */ `
uniform vec3 cameraRight;
uniform vec3 cameraUp;
uniform vec3 eye;
uniform int orient;
uniform int flipbookColumns;
uniform vec2 flipbookScale;
in vec3 particlePosition;
in float particleSprite;
in vec3 particleVelocity;
in vec2 particleSize;
in vec4 particleColor;
out vec4 vColor;
out vec2 vUv;
// What LitMaterial's fragment stage reads (lit and fogged emitters): the world position and the
// quad's unit normal, towards the camera; no tangents.
out vec3 vWorld;
out vec3 vNormal;
out vec4 vTangent;
flat out float vHasTangents;
// The view distance along the camera's axis (soft emitters; the engine's near / depth).
out float vViewDistance;

void main() {
  vec2 corner = position.xy;
  vec3 axisX = cameraRight;
  vec3 axisY = cameraUp;
  if (orient == 1) {
    vec3 dir = normalize(particlePosition - eye);
    axisX = normalize(particleVelocity);
    axisY = cross(dir, axisX);
  }
  vec2 vpos = corner * particleSize;
  vec3 world = particlePosition + axisX * vpos.x + axisY * vpos.y;
  vec4 view = viewMatrix * vec4(world, 1.0);
  gl_Position = projectionMatrix * view;
  vViewDistance = -view.z;
  vWorld = world;
  // x × y is the camera's back axis for camera-plane quads; a velocity-aligned quad's turns to
  // the camera too.
  vec3 normal = normalize(cross(axisX, axisY));
  vNormal = dot(normal, eye - particlePosition) < 0.0 ? -normal : normal;
  vTangent = vec4(0.0);
  vHasTangents = 0.0;
  vColor = particleColor;
  vec2 uv = vec2(corner.x + 0.5, 0.5 - corner.y);
  if (flipbookColumns > 0) {
    int sprite = int(particleSprite + 0.5);
    vec2 ij = vec2(float(sprite % flipbookColumns), float(sprite / flipbookColumns));
    uv = (ij + uv) * flipbookScale;
  }
  vUv = uv;
}
`;

// The particle's colour after its texture and round mask, and the soft fade.
const particleFragment = /* glsl */ `
uniform sampler2D map;
uniform int mapping;
uniform float roundness;

vec4 particleColor() {
  vec4 color = vColor;
  if (mapping > 0) {
    vec4 tex = texture(map, vUv);
    if (mapping == 1) color = color * tex;
    else if (mapping == 2) color = vec4(color.rgb * tex.rgb, color.a);
    else color.a = color.a * tex.r;
  }
  if (roundness > 0.0) {
    float n = 2.0 / roundness;
    if (pow(abs(1.0 - 2.0 * vUv.x), n) + pow(abs(1.0 - 2.0 * vUv.y), n) > 1.0) discard;
  }
  return color;
}

#ifdef PARTICLE_SOFT
// The opaque scene's depth (three's projection, the MSAA depth resolved; Lighting.render) and
// three's depth-to-view-distance terms (the projection's elements 10 and 14).
uniform highp sampler2D sceneDepth;
uniform vec2 depthToDistance;
uniform float depthFade;
in float vViewDistance;

// Soft particles (render-engine particles.wgsl depth_fade): alpha fades to zero over the last
// depthFade metres of view distance in front of the opaque scene. Three's cleared depth (Bevy's
// reverse-Z 0: nothing drawn) is infinitely far.
float softFade() {
  float depth = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  float scene = depth >= 1.0 ? 1e30 : depthToDistance.y / (depth * 2.0 - 1.0 + depthToDistance.x);
  return clamp((scene - vViewDistance) / depthFade, 0.0, 1.0);
}
#endif

// render-engine particles_shaded.wgsl shaded_color: a lit particle is a StandardMaterial on its
// quad (base colour = the particle's colour after its texture, the quad's normal towards the
// camera, no emissive light or occlusion); a fogged one, lit or not, takes the distance fog like
// Bevy's main_pass_post_lighting_processing, alpha kept.
void main() {
  vec4 color = particleColor();
#ifdef PARTICLE_LIT
  MaterialSample m;
  m.baseColor = color;
  m.emissive = vec3(0.0);
  m.metallic = metallic;
  m.perceptualRoughness = perceptualRoughness;
  m.diffuseOcclusion = 1.0;
  m.Nt = vec3(0.0);
  color = vec4(litRadiance(vNormal, normalize(vNormal), m), color.a);
#endif
#ifdef PARTICLE_FOG
  if (fogOn()) {
    color.rgb = applyFog(color.rgb, vWorld);
  }
#endif
#ifdef PARTICLE_SOFT
  color.a *= softFade();
#endif
  fragColor = color;
}
`;

// Unlit and unfogged (hanabi's particles).
const fragmentShader = /* glsl */ `
precision highp float;
in vec4 vColor;
in vec2 vUv;
layout(location = 0) out highp vec4 fragColor;
${particleFragment}`;

// Lit or fogged: after LitMaterial's lights, shadows and fog.
const shadedFragmentShader = /* glsl */ `${litShading}
${particleFragment}`;

// Two triangles over hanabi's unit quad.
const CORNERS = [-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0];

const right = new Vector3();
const up = new Vector3();
const back = new Vector3();

/**
 * One render-engine emitter on WebGL 2: add it to the scene that `Lighting.render` draws, call
 * `step(dt)` at the game's simulation rate. Its particles draw after the blended geometry, back to
 * front by the emitter's position with the other emitters, additive (`blend: 'add'`) or
 * alpha-blended into the HDR target, depth-tested but not written. They are unlit and unfogged
 * unless the description asks for `lighting` or `fog`, which take `Lighting`'s lights, shadows,
 * exposure and fog; `depthFade` softens them against the opaque scene.
 *
 * The description is render-engine's `Emitter` in camelCase (`emitterDescription`); a texture
 * is `{ texture: THREE.Texture, mapping, flipbook: { grid: [columns, rows], frames } }`.
 */
export class ParticleEmitter extends Mesh<InstancedBufferGeometry, EmitterMaterial> {
  declare readonly isParticleEmitter: true;
  declare desc: Required<EmitterDescription>;
  /** Where new particles spawn (`World::set_emitter_transform`). */
  declare readonly transform: Matrix4;
  /** The effect seed the next step uses. */
  declare seed: number;
  /** Particles the spawner and bursts asked for in the last step. */
  declare spawnCount: number;
  /** The share (0 to 1) of its spawns a `cosmetic` emitter keeps (default 1; `applyParticleQuality`). */
  declare cosmeticScale: number;
  declare private spawner: SpawnerState;
  declare private bursts: [number, Matrix4][];
  declare private budgetCarry: number;
  declare private sizeKeys: FlatGradient | null;
  declare private colorKeys: FlatGradient | null;
  declare private colorBlend: number;
  declare private frames: number;
  declare private state: Float32Array;
  declare private dead: Uint32Array;
  declare private recycled: number;
  declare private current: Uint32Array;
  declare private next: Uint32Array;
  declare private alive: number;
  declare private out: EmitterOut;

  constructor(desc: EmitterDescription) {
    const geometry = new InstancedBufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(CORNERS, 3));
    const material: EmitterMaterial = new ShaderMaterial({
      glslVersion: GLSL3,
      vertexShader,
      fragmentShader,
      uniforms: {
        cameraRight: { value: new Vector3() },
        cameraUp: { value: new Vector3() },
        eye: { value: new Vector3() },
        orient: { value: 0 },
        flipbookColumns: { value: 0 },
        flipbookScale: { value: new Vector2(1, 1) },
        map: { value: null },
        mapping: { value: 0 },
        roundness: { value: 0 },
        metallic: { value: 0 },
        perceptualRoughness: { value: 0.5 },
        reflectance: { value: 0.5 },
        depthFade: { value: 0 },
        depthToDistance: { value: new Vector2() },
      },
      // Lighting sizes the lit shader's light loops (and binds its frame uniforms, sceneDepth
      // among them) on every material that uses them.
      defines: { ...NO_LOCAL_LIGHTS },
      transparent: true,
      // Depth tested like the lit geometry (Lighting's main pass uses three's depth convention).
      depthWrite: false,
      side: DoubleSide,
      blending: CustomBlending,
      blendEquation: AddEquation,
      blendEquationAlpha: AddEquation,
    });
    super(geometry, material);
    this.isParticleEmitter = true;
    this.frustumCulled = false;
    // After the blended geometry; among emitters, back to front by position (Lighting's sort).
    this.renderOrder = 1;
    /** Where new particles spawn (`World::set_emitter_transform`). */
    this.transform = new Matrix4();
    this.spawner = new SpawnerState();
    this.bursts = [];
    /** Particles the spawner and bursts asked for in the last step. */
    this.spawnCount = 0;
    /**
     * The cosmetic particle budget (render-engine `World::set_cosmetic_particle_scale`; see
     * `applyParticleQuality`): with `cosmetic: true` the emitter keeps this share (0 to 1) of its
     * spawns, the fraction carried from step to step. 1 keeps every one.
     */
    this.cosmeticScale = 1;
    this.budgetCarry = 0;
    this.setEmitter(desc);
    this.seed = this.desc.seed >>> 0;
  }

  /**
   * Replaces the description (`World::set_emitter`): alive particles keep their attributes and
   * the new modifiers apply to them; a different capacity drops them.
   */
  setEmitter(desc: EmitterDescription): void {
    const d = emitterDescription(desc);
    if (d.capacity !== this.desc?.capacity) this.#allocate(d.capacity);
    this.desc = d;
    this.sizeKeys = flatten(d.sizeOverLife, 2);
    this.colorKeys = flatten(d.colorOverLife?.gradient, 4);
    this.colorBlend = d.colorOverLife ? COLOR_BLEND[d.colorOverLife.blend] : -1;
    this.frames = d.texture?.flipbook?.frames ?? 0;
    const u = this.material.uniforms;
    const lighting = d.lighting ?? { perceptualRoughness: 0.5, metallic: 0, reflectance: 0.5 };
    u.perceptualRoughness.value = lighting.perceptualRoughness;
    u.metallic.value = lighting.metallic;
    u.reflectance.value = lighting.reflectance;
    u.depthFade.value = d.depthFade;
    const recompile = this.#setShader(Boolean(d.lighting), d.fog, d.depthFade > 0);
    u.orient.value = ORIENT[d.orient];
    u.roundness.value = d.roundness;
    u.mapping.value = d.texture ? MAPPING[d.texture.mapping] : 0;
    u.map.value = d.texture?.texture ?? null;
    const flipbook = d.texture?.flipbook;
    u.flipbookColumns.value = flipbook ? flipbook.grid[0] : 0;
    if (flipbook) u.flipbookScale.value.set(1 / flipbook.grid[0], 1 / flipbook.grid[1]);
    const m = this.material;
    m.blendSrc = SrcAlphaFactor;
    if (d.blend === 'add') {
      // hanabi `AlphaMode::Add`: colour scaled by alpha onto the target, alpha kept.
      Object.assign(m, { blendDst: OneFactor, blendSrcAlpha: ZeroFactor, blendDstAlpha: OneFactor });
    } else {
      Object.assign(m, { blendDst: OneMinusSrcAlphaFactor, blendSrcAlpha: OneFactor, blendDstAlpha: OneMinusSrcAlphaFactor });
    }
    // Blend factors and uniforms are read at each draw: only another shader needs its program.
    if (recompile) m.needsUpdate = true;
  }

  /**
   * The fragment stage for the emitter's opt-ins; whether it changed (setEmitter then flags the
   * material for update).
   */
  #setShader(lit: boolean, fog: boolean, soft: boolean): boolean {
    const m = this.material;
    const shader = lit || fog ? shadedFragmentShader : fragmentShader;
    let changed = m.fragmentShader !== shader;
    m.fragmentShader = shader;
    for (const [name, on] of Object.entries({ PARTICLE_LIT: lit, PARTICLE_FOG: fog, PARTICLE_SOFT: soft })) {
      if (on === (name in m.defines)) continue;
      changed = true;
      if (on) m.defines[name] = '';
      else delete m.defines[name];
    }
    // Lighting splits its main pass so the opaque depth is resolved before these draw.
    m.readsSceneDepth = soft;
    m.usesLighting = lit || fog;
    // A material can switch back to the unshaded shader after Lighting bound its frame block.
    if (!m.usesLighting && m.uniformsGroups.length) m.uniformsGroups = [];
    return changed;
  }

  /** Where new particles spawn; alive ones stay where they are (world-space simulation). */
  setTransform(worldFromEmitter: Matrix4): void {
    this.transform.copy(worldFromEmitter);
    this.position.setFromMatrixPosition(worldFromEmitter);
    this.updateMatrix();
  }

  /** `count` particles at `worldFromEmitter` on the next step, active or not (`World::burst`). */
  burst(count: number, worldFromEmitter: Matrix4 = this.transform): void {
    if (count > 0) this.bursts.push([count, worldFromEmitter.clone()]);
  }

  /** Particles alive after the last step (or `setParticles`). */
  get aliveCount(): number {
    return this.alive;
  }

  #allocate(capacity: number): void {
    this.state = new Float32Array(capacity * STRIDE);
    this.dead = new Uint32Array(capacity);
    this.recycled = 0;
    this.current = new Uint32Array(capacity);
    this.next = new Uint32Array(capacity);
    this.alive = 0;
    const g = this.geometry;
    const attribute = (name: string, size: number) => {
      const a = new InstancedBufferAttribute(new Float32Array(capacity * size), size);
      a.setUsage(DynamicDrawUsage);
      g.setAttribute(name, a);
    };
    attribute('particlePosition', 3);
    attribute('particleSprite', 1);
    attribute('particleVelocity', 3);
    attribute('particleSize', 2);
    attribute('particleColor', 4);
    g.instanceCount = 0;
    const a = g.attributes;
    this.out = {
      position: a.particlePosition.array as Float32Array,
      velocity: a.particleVelocity.array as Float32Array,
      size: a.particleSize.array as Float32Array,
      color: a.particleColor.array as Float32Array,
      sprite: a.particleSprite.array as Float32Array,
    };
  }

  /**
   * Replaces the particles with world-space states (`World::set_particles`): `{ position,
   * velocity, age, lifetime, size, color }`, defaults as `ParticleState::default`. Those whose
   * age has reached their lifetime are left out, and those beyond the capacity.
   */
  setParticles(states: Iterable<ParticleState>): void {
    const cap = this.desc.capacity;
    // Replacement occupies slots 0..n in order and discards all previously recycled slots.
    this.recycled = 0;
    let n = 0;
    for (const p of states) {
      if (n >= cap) break;
      const age = p.age ?? 0;
      const lifetime = p.lifetime ?? Infinity;
      if (!(age < lifetime)) continue;
      const s = this.state;
      const o = n * STRIDE;
      s.set(p.position ?? [0, 0, 0], o + POS);
      s[o + AGE] = age;
      s.set(p.velocity ?? [0, 0, 0], o + VEL);
      s[o + LIFE] = lifetime;
      s.set(p.color ?? [1, 1, 1, 1], o + COLOR);
      s[o + SIZE] = p.size ?? 1;
      this.current[n] = n;
      this.#quad(n, n);
      n++;
    }
    this.alive = n;
    this.#upload(n);
  }

  /** One simulation step of `dt` seconds (`World::step_particles` for this emitter). */
  step(dt: number): void {
    const d = this.desc;
    const spawn = d.active ? this.spawner.tick(d.spawner, dt) : 0;
    const seed = this.seed;
    this.seed = nextSeed(seed);
    // A burst per entry at its transform, then the spawner's, each taking the next dead rows.
    const entries: [number, Matrix4][] = [...this.bursts, [spawn, this.transform]];
    this.bursts = [];
    // The cosmetic particle budget (render-engine `EmitterState::tick`): bursts, then the spawner.
    const scale = f32(this.cosmeticScale);
    if (d.cosmetic && scale < 1) {
      for (const entry of entries) {
        this.budgetCarry = f32(this.budgetCarry + f32(f32(entry[0]) * Math.max(scale, 0)));
        const kept = Math.floor(this.budgetCarry);
        this.budgetCarry = f32(this.budgetCarry - kept);
        entry[0] = kept;
      }
    }
    this.spawnCount = entries.reduce((n, [count]) => n + count, 0);
    let rowOffset = 0;
    for (const [count, transform] of entries) {
      for (let i = 0; i < count; i++) {
        const row = this.alive + rowOffset + i;
        if (row >= d.capacity) break;
        // Reuse the most recently reaped slot first. Once all are live, row is the next fresh slot.
        const slot = this.recycled > 0 ? this.dead[--this.recycled] : row;
        // Seeded by the row, not the slot (render-engine#289).
        this.#init(slot, new Stream(pcgHash((row ^ seed) >>> 0)), transform);
        this.current[row] = slot;
      }
      rowOffset += count;
    }
    const n = Math.min(this.alive + this.spawnCount, d.capacity);
    // Update: age, accelerate, move, reap (back on the dead stack) or keep and draw.
    dt = f32(dt);
    const s = this.state;
    const [ax, ay, az] = d.accel;
    let alive = n;
    let drawn = 0;
    for (let j = 0; j < n; j++) {
      const slot = this.current[j];
      const o = slot * STRIDE;
      s[o + AGE] = s[o + AGE] + dt;
      s[o + VEL] = s[o + VEL] + f32(ax * dt);
      s[o + VEL + 1] = s[o + VEL + 1] + f32(ay * dt);
      s[o + VEL + 2] = s[o + VEL + 2] + f32(az * dt);
      for (let k = 0; k < 3; k++) s[o + POS + k] = s[o + POS + k] + f32(s[o + VEL + k] * dt);
      if (s[o + AGE] >= s[o + LIFE]) {
        alive--;
        this.dead[this.recycled++] = slot;
        continue;
      }
      this.next[drawn] = slot;
      this.#quad(drawn, slot);
      drawn++;
    }
    this.alive = alive;
    [this.current, this.next] = [this.next, this.current];
    this.#upload(drawn);
  }

  #init(slot: number, r: Stream, transform: Matrix4): void {
    const p: { position: number[]; velocity: number[]; age: number; lifetime: number; size: number; color: number[] } = { position: [0, 0, 0], velocity: [0, 0, 0], age: 0, lifetime: 1, size: 1, color: [1, 1, 1, 1] };
    for (const m of this.desc.init) {
      switch (m.kind) {
        case 'positionSphere': {
          const radius = m.dimension === 'surface' ? m.radius : f32(Math.pow(r.frand(), 1 / 3) * m.radius);
          const theta = f32(r.frand() * 2 * Math.PI);
          const z = f32(r.frand() * 2 - 1);
          const sinphi = Math.sin(Math.acos(z));
          const dir = [sinphi * Math.cos(theta), sinphi * Math.sin(theta), z];
          p.position = m.center.map((c, i) => f32(c + radius * dir[i]));
          break;
        }
        case 'position':
          p.position = vector(m.value, r, r.frand3);
          break;
        case 'velocitySphere': {
          const speed = scalar(m.speed, r);
          p.velocity = normalize(p.position.map((c, i) => c - m.center[i])).map((c) => f32(c * speed));
          break;
        }
        case 'velocity':
          p.velocity = vector(m.value, r, r.frand3);
          break;
        case 'velocityCone': {
          const axis = normalize(m.direction);
          const c = f32(1 - r.frand() * (1 - f32(Math.cos(m.spread))));
          const phi = f32(r.frand() * 2 * Math.PI);
          const speed = scalar(m.speed, r);
          const s = Math.sqrt(Math.max(1 - c * c, 0));
          const [t1, t2] = orthonormalPair(axis);
          p.velocity = axis.map((a, i) => f32((t1[i] * (s * Math.cos(phi)) + t2[i] * (s * Math.sin(phi)) + a * c) * speed));
          break;
        }
        case 'lifetime':
          p.lifetime = scalar(m.value, r);
          break;
        case 'age':
          p.age = scalar(m.value, r);
          break;
        case 'size':
          p.size = scalar(m.value, r);
          break;
        case 'color':
          p.color = vector(m.value, r, r.frand4);
          break;
        default:
          throw new TypeError(`init modifier ${(m as { kind: string }).kind}`);
      }
    }
    const e = transform.elements;
    const [x, y, z] = p.position;
    const [vx, vy, vz] = p.velocity;
    const o = slot * STRIDE;
    const s = this.state;
    for (let i = 0; i < 3; i++) {
      s[o + POS + i] = e[i] * x + e[4 + i] * y + e[8 + i] * z + e[12 + i];
      s[o + VEL + i] = e[i] * vx + e[4 + i] * vy + e[8 + i] * vz;
    }
    s[o + AGE] = p.age;
    s[o + LIFE] = p.lifetime;
    s.set(p.color, o + COLOR);
    s[o + SIZE] = p.size;
  }

  /** Instance `j` from slot `slot`, through the render modifiers (`render_attributes`). */
  #quad(j: number, slot: number): void {
    const s = this.state;
    const out = this.out;
    const o = slot * STRIDE;
    const t = f32(s[o + AGE] / s[o + LIFE]);
    for (let k = 0; k < 3; k++) {
      out.position[j * 3 + k] = s[o + POS + k];
      out.velocity[j * 3 + k] = s[o + VEL + k];
    }
    if (this.sizeKeys) {
      sampleInto(this.sizeKeys, t, out.size, j * 2);
    } else {
      out.size[j * 2] = s[o + SIZE];
      out.size[j * 2 + 1] = s[o + SIZE];
    }
    const color = out.color;
    if (this.colorKeys) {
      sampleInto(this.colorKeys, t, color, j * 4);
      if (this.colorBlend === COLOR_BLEND.multiply) for (let k = 0; k < 4; k++) color[j * 4 + k] *= s[o + COLOR + k];
      else if (this.colorBlend === COLOR_BLEND.add) for (let k = 0; k < 4; k++) color[j * 4 + k] += s[o + COLOR + k];
    } else {
      for (let k = 0; k < 4; k++) color[j * 4 + k] = s[o + COLOR + k];
    }
    out.sprite[j] = this.frames > 0 ? Math.trunc(f32(t * this.frames)) : 0;
  }

  #upload(count: number): void {
    const g = this.geometry;
    g.instanceCount = count;
    // In three.js marking an attribute dirty with no update range uploads the whole array.
    if (count === 0) return;
    for (const name of ['particlePosition', 'particleSprite', 'particleVelocity', 'particleSize', 'particleColor']) {
      const a = g.attributes[name] as BufferAttribute;
      a.clearUpdateRanges();
      a.addUpdateRange(0, count * a.itemSize);
      a.needsUpdate = true;
    }
  }

  override onBeforeRender(renderer: WebGLRenderer, scene: Scene, camera: Camera): void {
    const u = this.material.uniforms;
    camera.matrixWorld.extractBasis(right, up, back);
    u.cameraRight.value.copy(right).normalize();
    u.cameraUp.value.copy(up).normalize();
    u.eye.value.setFromMatrixPosition(camera.matrixWorld);
    const p = camera.projectionMatrix.elements;
    u.depthToDistance.value.set(p[10], p[14]);
  }

  override dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
  }
}
