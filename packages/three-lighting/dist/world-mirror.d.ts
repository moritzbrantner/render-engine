import { BufferGeometry, Group, InstancedMesh, SkinnedMesh } from 'three';
import type { Material, PerspectiveCamera, Texture } from 'three';
import { type Lighting, type Sampler, type WaterParameters } from './index.js';
/** `[offset, count]` into the changes' data, in elements of the attribute's type. */
type Span = [number, number];
type Sphere4 = [number, number, number, number];
/** One command of `World::mirror_changes` (render-engine `src/mirror.rs`). */
export type MirrorCommand = {
    op: 'mesh' | 'setMesh';
    id: number;
    positions: Span;
    normals: Span | null;
    uvs: Span | null;
    uvs1: Span | null;
    tangents: Span | null;
    colors: Span | null;
    joints: Span | null;
    weights: Span | null;
    wind: Span | null;
    surfaceMask: Span | null;
    surfaceMask1: Span | null;
    indices: Span;
    sphere: Sphere4;
} | {
    op: 'positionsNormals';
    id: number;
    positions: Span;
    normals: Span;
    sphere: Sphere4;
} | {
    op: 'texture';
    id: number;
    width: number;
    height: number;
    /** Above 1: a 2D texture array, its layers in order in level 0. */
    layers: number;
    /** Whether it has mips (an array's are built here). */
    mipmapped: boolean;
    format: string;
    levels: Span[];
    sampler: Sampler;
} | {
    op: 'writeTexture';
    id: number;
    origin: [number, number];
    size: [number, number];
    pixels: Span;
} | {
    op: 'anisotropy';
    level: number;
} | {
    op: 'material';
    id: number;
    lit?: Record<string, unknown>;
    water?: WaterParameters;
} | {
    op: 'skin';
    id: number;
    joints: Span;
} | {
    op: 'batch';
    id: number;
    kind: 'instanced' | 'single' | 'skinned';
    mesh: number;
    material: number;
    skin: number | null;
    /** Its instances mirror: the object mirrors in x and the rows are in its frame. */
    mirrored?: boolean;
    fade: boolean;
    shadow: {
        casts: boolean;
        cascades: number;
        proxies: (number | null)[];
    };
} | {
    op: 'rows';
    rows: Span;
} | {
    op: 'count';
    id: number;
    count: number;
    sphere: Sphere4;
} | {
    op: 'dropBatch' | 'dropMesh' | 'dropTexture' | 'dropMaterial' | 'dropSkin';
    id: number;
};
/** What `World::mirror_changes` returns, as the page receives it. */
export interface MirrorChanges {
    /** The JSON array of commands, or the parsed array. */
    commands: string | readonly MirrorCommand[];
    /** The bytes the commands point into. */
    data: Uint8Array;
}
/** What one `WorldMirror.apply` did. */
export interface MirrorApplyWork {
    commands: number;
    /** Instance rows written. */
    rows: number;
    /** Vertex, index and texel bytes copied into three.js arrays (uploaded at the next render). */
    uploadBytes: number;
    /** Batches created and dropped. */
    batches: number;
    drops: number;
    ms: number;
}
/**
 * The three.js side of a mirrored render-engine `World` (#551). Add `root` to the scene that
 * `Lighting.render` draws, and `apply` the world's changes before each frame's render.
 */
export declare class WorldMirror {
    #private;
    /** Every batch of the world, as three.js objects. */
    readonly root: Group<import("three").Object3DEventMap>;
    constructor();
    /** Batches drawn now. */
    get batchCount(): number;
    /** The geometry of mesh `id`, the texture or material of `id` (for tests and tools). */
    geometry(id: number): BufferGeometry | undefined;
    texture(id: number): Texture | undefined;
    material(id: number): Material | undefined;
    /** Batch `id`'s object. */
    batch(id: number): InstancedMesh | SkinnedMesh | undefined;
    /** Every texture still alive, for `applyTextureQuality`. */
    textures(): Texture[];
    /** Applies one `World::mirror_changes`, in order. */
    apply(changes: MirrorChanges): MirrorApplyWork;
    /** Every batch, mesh, texture and material, freed. */
    dispose(): void;
}
/** `scene_json`'s output: render-engine's `Scene` as `Lighting`'s fields. */
export interface MirrorScene {
    camera: {
        eye: [number, number, number];
        target: [number, number, number];
        fovY: number;
        near: number;
    };
    ev100: number;
    shadowFilter: Lighting['shadowFilter'];
    tonemapping: Lighting['tonemapping'];
    clearColor: Lighting['clearColor'];
    sun: Lighting['sun'];
    minCasterTexels: number;
    cascadeUpdateIntervals: number[];
    moon: Lighting['moon'];
    sky: Lighting['sky'];
    pointLights: Lighting['pointLights'];
    spotLights: Lighting['spotLights'];
    shadowMapSize: number;
    pointShadowMapSize: number;
    ambient: Lighting['ambient'];
    environment: {
        intensity: number;
    } | null;
    fog: Lighting['fog'];
    time: number;
}
/**
 * Sets `lighting` to render-engine's `scene` (`render_engine::mirror::scene_json`): exposure, tone
 * mapping, shadow filter, clear colour, sun and cascades, moon, sky, lights, ambient light, fog
 * and time. The shadow map sizes are `Lighting`'s constructor options (`sceneLightingOptions`);
 * the environment map's cube maps are the page's (`loadCubemap`): a scene with one keeps
 * `lighting.environment`'s maps at the scene's intensity, one without clears it.
 */
export declare function applyScene(lighting: Lighting, scene: MirrorScene | string): MirrorScene;
/** `Lighting`'s constructor options for `scene`'s shadow maps. */
export declare function sceneLightingOptions(scene: MirrorScene): {
    shadowMapSize: number;
    pointShadowMapSize: number;
};
/**
 * Points `camera` as `scene`'s camera looks (eye, target, vertical field of view, near plane), at
 * `aspect`. A page with its own camera skips it.
 */
export declare function sceneCamera(camera: PerspectiveCamera, scene: MirrorScene, aspect?: number): PerspectiveCamera;
export {};
