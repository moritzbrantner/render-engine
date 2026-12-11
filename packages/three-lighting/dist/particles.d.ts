import { InstancedBufferGeometry, Matrix4, Mesh, ShaderMaterial } from 'three';
import type { Camera, Scene, Texture, WebGLRenderer } from 'three';
type Vec2 = [number, number];
type Vec3 = [number, number, number];
type Vec4 = [number, number, number, number];
/** A constant, or uniform between `min` and `max` per particle (render-engine `Value`). */
export type Value<T> = T | {
    min: T;
    max: T;
};
/** render-engine `Spawner`: `count` particles over `spawnDuration` of every `period`, `cycles` times (0 = forever). */
export interface SpawnerSettings {
    count: number;
    spawnDuration: number;
    period: number;
    cycles: number;
}
/** render-engine `InitModifier`, applied in order. */
export type InitModifier = {
    kind: 'positionSphere';
    center: Vec3;
    radius: number;
    dimension: 'volume' | 'surface';
} | {
    kind: 'position';
    value: Value<Vec3>;
} | {
    kind: 'velocitySphere';
    center: Vec3;
    speed: Value<number>;
} | {
    kind: 'velocity';
    value: Value<Vec3>;
} | {
    kind: 'velocityCone';
    direction: Vec3;
    spread: number;
    speed: Value<number>;
} | {
    kind: 'lifetime';
    value: Value<number>;
} | {
    kind: 'age';
    value: Value<number>;
} | {
    kind: 'size';
    value: Value<number>;
} | {
    kind: 'color';
    value: Value<Vec4>;
};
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
    colorOverLife?: {
        gradient: Gradient<Vec4>;
        blend: 'overwrite' | 'multiply' | 'add';
    } | null;
    orient?: 'cameraPlane' | 'alongVelocity';
    texture?: {
        texture: Texture | null;
        mapping: 'modulate' | 'modulateRgb' | 'modulateOpacityFromR';
        flipbook?: {
            grid: [number, number];
            frames: number;
        } | null;
    } | null;
    roundness?: number;
    /**
     * Soft particles: metres over which a particle fades out in front of the opaque scene (0:
     * hard). `Lighting.render` resolves the opaque draws' depth for it.
     */
    depthFade?: number;
    /** Lit particles: each quad shaded as a StandardMaterial under `Lighting`'s lights. */
    lighting?: {
        perceptualRoughness: number;
        metallic: number;
        reflectance: number;
    } | null;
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
type EmitterMaterial = ShaderMaterial & {
    usesLighting?: boolean;
    readsSceneDepth?: boolean;
};
/** hanabi's `pcg_hash` (`vfx_common.wesl`), on u32. */
export declare function pcgHash(input: number): number;
/** hanabi's `to_float01`: 23 random mantissa bits as a float in [0, 1). */
export declare function toFloat01(u: number): number;
/**
 * The effect seed of the step after `seed` (hanabi `compile_effects`; render-engine
 * `particles::next_seed`): `StdRng::seed_from_u64(seed).random::<u32>()`, the first word of
 * ChaCha12's first block keyed by eight `pcg32` outputs, counter and nonce zero.
 */
export declare function nextSeed(seed: number): number;
/** render-engine `Spawner`: `count` particles over `spawnDuration` of every `period`, `cycles` times (0 = forever). */
export declare const Spawner: Readonly<{
    once(count: number): SpawnerSettings;
    rate(perSecond: number): SpawnerSettings;
    burst(count: number, period: number): SpawnerSettings;
}>;
/** Most init modifiers per emitter, and keys per gradient (render-engine's limits). */
export declare const MAX_INIT_MODIFIERS: number;
export declare const MAX_GRADIENT_KEYS: number;
/**
 * An emitter description with the engine's defaults filled in (`src/particles.rs`, `Emitter`).
 * Vectors are arrays; a `Value` is a constant (number or array) or `{ min, max }`.
 */
export declare function emitterDescription(desc: EmitterDescription): Required<EmitterDescription>;
/** A gradient's value at normalised age `t` (hanabi's generated function: clamped, `mix`). */
export declare function sampleGradient<T extends number[]>(keys: Gradient<T>, t: number): T;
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
export declare class ParticleEmitter extends Mesh<InstancedBufferGeometry, EmitterMaterial> {
    #private;
    readonly isParticleEmitter: true;
    desc: Required<EmitterDescription>;
    /** Where new particles spawn (`World::set_emitter_transform`). */
    readonly transform: Matrix4;
    /** The effect seed the next step uses. */
    seed: number;
    /** Particles the spawner and bursts asked for in the last step. */
    spawnCount: number;
    /** The share (0 to 1) of its spawns a `cosmetic` emitter keeps (default 1; `applyParticleQuality`). */
    cosmeticScale: number;
    private spawner;
    private bursts;
    private budgetCarry;
    private sizeKeys;
    private colorKeys;
    private colorBlend;
    private frames;
    private state;
    private dead;
    private recycled;
    private current;
    private next;
    private alive;
    private out;
    constructor(desc: EmitterDescription);
    /**
     * Replaces the description (`World::set_emitter`): alive particles keep their attributes and
     * the new modifiers apply to them; a different capacity drops them.
     */
    setEmitter(desc: EmitterDescription): void;
    /** Where new particles spawn; alive ones stay where they are (world-space simulation). */
    setTransform(worldFromEmitter: Matrix4): void;
    /** `count` particles at `worldFromEmitter` on the next step, active or not (`World::burst`). */
    burst(count: number, worldFromEmitter?: Matrix4): void;
    /** Particles alive after the last step (or `setParticles`). */
    get aliveCount(): number;
    /**
     * Replaces the particles with world-space states (`World::set_particles`): `{ position,
     * velocity, age, lifetime, size, color }`, defaults as `ParticleState::default`. Those whose
     * age has reached their lifetime are left out, and those beyond the capacity.
     */
    setParticles(states: Iterable<ParticleState>): void;
    /** One simulation step of `dt` seconds (`World::step_particles` for this emitter). */
    step(dt: number): void;
    onBeforeRender(renderer: WebGLRenderer, scene: Scene, camera: Camera): void;
    dispose(): void;
}
export {};
