import { BufferGeometry, Group, InstancedMesh } from 'three';
import type { Camera, CubeTexture, Material, PerspectiveCamera, Texture, WebGLRenderer } from 'three';
import { GrassField, type GrassInteractor, type GrassSpeciesParams, type GrassViewParams, type Lighting, type Sampler, type TextureData, type ScatterSpeciesParams, type WaterParameters } from './index.js';
import { type EmitterDescription } from './particles.js';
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
    op: 'materialColors';
    id: number;
    baseColor: [number, number, number];
    alpha: number;
    emissive: [number, number, number];
}
/** A palette, from joint `at` of them all. */
 | {
    op: 'skin';
    at: number;
    joints: Span;
} | {
    op: 'batch';
    id: number;
    kind: 'instanced' | 'single';
    mesh: number;
    material: number;
    /** Its rows name their palettes' first joints. */
    skinned?: boolean;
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
}
/** `posed`: around a skinned batch's mesh in all its poses, in the mesh's space. */
 | {
    op: 'count';
    id: number;
    count: number;
    sphere: Sphere4;
    posed?: Sphere4;
} | {
    op: 'grassSpecies';
    species: GrassSpeciesParams[];
} | {
    op: 'grassScatter';
    species: MirrorScatterSpecies[];
} | {
    op: 'grassTile';
    id: number;
    origin: [number, number];
    size: number;
    samples: number;
    /** f32, `samples²`. */
    heights: Span;
    /** u8 × 4 a sample. */
    coverage: Span;
    /** Species 4 to 7's (#591), u8 × 4 a sample, or none. */
    coverage1: Span | null;
    scatter: Span | null;
    split: 'mainDiagonal' | 'antiDiagonal';
} | {
    op: 'grassInteractors';
    interactors: GrassInteractor[];
}
/** Its texture as `{ $texture: id }`. */
 | {
    op: 'emitter';
    id: number;
    emitter: MirrorEmitter;
} | {
    op: 'emitterTransform';
    id: number;
    transform: number[];
} | {
    op: 'burst';
    id: number;
    count: number;
    transform: number[];
} | {
    op: 'stepParticles';
    dt: number;
    cosmeticScale: number;
} | {
    op: 'environment';
    diffuse: MirrorCubemap | null;
    specular: MirrorCubemap | null;
} | {
    op: 'frame';
    scene: MirrorScene;
    view: MirrorView | null;
} | {
    op: 'dropBatch' | 'dropMesh' | 'dropTexture' | 'dropMaterial' | 'dropGrassTile' | 'dropEmitter';
    id: number;
};
/** render-engine's `Emitter`, its texture by the world's id. */
export type MirrorEmitter = Omit<EmitterDescription, 'texture'> & {
    texture: (Omit<NonNullable<EmitterDescription['texture']>, 'texture'> & {
        texture: {
            $texture: number;
        };
    }) | null;
};
/** A scatter species as it crosses: each level's parts as `[mesh, material]` ids. */
export type MirrorScatterSpecies = ScatterSpeciesParams<{
    distance: number;
    parts: [number, number][];
}>;
/** One of the scene's environment cube maps: its levels' six faces each, in order. */
export interface MirrorCubemap {
    size: number;
    format: 'rgb9e5ufloat' | 'rgba16float';
    levels: Span[];
}
/**
 * render-engine's `ViewSettings` (`Viewport::set_view_settings`) as `Lighting`'s fields and the
 * grass field's view (`null`: no grass drawn). Light shafts do not cross (none on WebGL 2).
 */
export interface MirrorView {
    wind: Lighting['wind'];
    grass: GrassViewParams | null;
    waterEffects: Lighting['waterEffects'];
    heightFog: Lighting['heightFog'];
    cloudShadows: Lighting['cloudShadows'];
    colorGrading: Lighting['colorGrading'];
    debandDither: boolean;
}
/** `WorldMirror`'s options. */
export interface WorldMirrorOptions {
    /** The grass field's (`GrassFieldOptions`): its placing workers and main-thread budget. */
    grass?: {
        workers?: number;
        budgetMs?: number;
    };
    /**
     * The renderer that draws `root` (#558). With it a new batch is held out of `root` until
     * `prepare` has compiled its programs in the background and uploaded what it draws within
     * `uploadBudget`, and a shown batch whose material is set again draws the old one until the new
     * one's programs are ready; edits to a batch's instances go up in `prepare`, within the budget,
     * and it draws its last rows and count until they are up (#564): no `Lighting.render` compiles,
     * links or uploads anything of the world. Without it every batch draws from the `apply` that made
     * it (programs and uploads on the next render), as the oracle's captures want.
     */
    renderer?: WebGLRenderer;
    /**
     * Bytes of geometry, instance buffers, instance edits and textures `prepare` uploads a frame
     * (default {@link MIRROR_UPLOAD_BUDGET}); one held resource goes up every frame, however large
     * and beside whatever edits, and a batch's edits larger than the budget go
     * up alone. `Infinity` uploads everything held and edited at once, still before the batches show.
     */
    uploadBudget?: number;
}
/** `WorldMirrorOptions.uploadBudget`'s default: 16 MiB a frame. */
export declare const MIRROR_UPLOAD_BUDGET: number;
/** What one `WorldMirror.prepare` did for held batches (#558). */
export interface MirrorPrepareWork {
    /** Batches shown, or switched to their new material. */
    shown: number;
    /** Programs it started compiling. */
    programs: number;
    /** Bytes it uploaded. */
    uploadBytes: number;
    /** Geometries whose buffers it uploaded (vertex, index and instance buffers; #569). */
    uploads: number;
    /** Batches still held, drawing an old material, or with edits not yet up. */
    pending: number;
    ms: number;
}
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
    constructor({ grass, renderer, uploadBudget }?: WorldMirrorOptions);
    /**
     * Batches held until their programs and resources are ready, shown batches still drawing an old
     * material, batches whose edits are not up yet, and materials whose programs are still to warm
     * up or link (#575; always 0 without `renderer`). A still waits for 0, as it waits for
     * `Renderer::pipelines_compiling` on WebGPU.
     */
    get pending(): number;
    /**
     * Compiles now the programs of every material no batch draws yet, and the grass field's (#595),
     * which `prepare` would start a few a frame (#575): a still's or a loading screen's warm-up, so that they link while nothing
     * moves. As `prepare`, it first sets `lighting` to the last frame, whose lights, sky and fog the
     * programs depend on. Resolves once they and every compile in flight have linked, to how many
     * programs it created. Without `renderer`, nothing.
     */
    warm(lighting: Lighting, camera: PerspectiveCamera): Promise<number>;
    /** Resolves once the programs compiling now have linked; their batches show at a later `prepare`. */
    compiled(): Promise<void>;
    /** The world's grass field, once it has grass (species or tiles). */
    get grass(): GrassField | null;
    /** The last frame's scene (`World::mirror_frame`), as `applyScene` takes it. */
    get scene(): MirrorScene | null;
    /** The view settings the frames last carried. */
    get view(): MirrorView | null;
    /** The scene's environment cube maps, when the frames carried them. */
    get environment(): {
        diffuse: CubeTexture;
        specular: CubeTexture;
    } | null;
    /**
     * Sets `lighting` to the last frame (`World::mirror_frame`): the scene (`applyScene`), its
     * environment cube maps at the scene's intensity, and the view settings (`applyView`: wind,
     * water effects, height fog, cloud shadows, colour grading and dither); then updates the grass
     * field for `camera` drawing `height` pixels high, at the view's `GrassView` (hidden when it
     * has none). The WebGL 2 lane's `Renderer::prepare`: call it after `apply`, with the camera the
     * frame renders with (`sceneCamera` or the page's own), then `lighting.render`.
     *
     * With `renderer` (#558) it first works through the held batches: it starts compiling the
     * programs of those that need them (in the background, under this lighting's lights, sky and
     * passes), uploads what they draw within the budget, and shows those whose programs have linked
     * and whose resources are up. `camera` is then the `PerspectiveCamera` the frame renders with.
     * The grass field then appends blades within what the budget leaves, and they go up here too
     * (#571): new pages whole (none larger than the budget, #575), reused ones the blades appended.
     * Within what is left of the frame's compile slice, materials no batch draws yet warm up
     * (#575; see `warm`).
     */
    prepare(lighting: Lighting, camera: Camera, height: number): MirrorPrepareWork;
    /** The world's batches, held ones included. */
    get batchCount(): number;
    /** The geometry of mesh `id`, the texture or material of `id` (for tests and tools). */
    geometry(id: number): BufferGeometry | undefined;
    texture(id: number): Texture | undefined;
    material(id: number): Material | undefined;
    /** Batch `id`'s object. */
    batch(id: number): InstancedMesh | undefined;
    /** Every texture still alive, for `applyTextureQuality`. */
    textures(): Texture[];
    /**
     * Take ownership of decoded RGBA8 levels under the id from `World::reserve_mirror_texture`.
     * Call before applying commands that reference it. The arrays become texture storage and must
     * not be reused, detached or backed by growable Wasm memory. Returns the bytes to upload.
     */
    importTexture(id: number, image: Omit<TextureData, 'anisotropy'>): number;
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
        up: [number, number, number];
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
/**
 * Sets `lighting` to render-engine's view settings (`ViewSettings`, as `World::mirror_frame`
 * sends them): `wind`, `waterEffects`, `heightFog`, `cloudShadows`, `colorGrading` and
 * `debandDither`. The grass view is the grass field's (`WorldMirror.prepare`); a quality profile
 * resolved in Rust (`ResolvedQuality::apply_view`) has limited them already.
 */
export declare function applyView(lighting: Lighting, view: MirrorView): void;
/** `Lighting`'s constructor options for `scene`'s shadow maps. */
export declare function sceneLightingOptions(scene: MirrorScene): {
    shadowMapSize: number;
    pointShadowMapSize: number;
};
/**
 * Points `camera` as `scene`'s camera looks (eye, target, up, vertical field of view, near plane), at
 * `aspect`, with a far plane beyond any scene. A page with its own camera skips it.
 */
export declare function sceneCamera(camera: PerspectiveCamera, scene: MirrorScene, aspect?: number): PerspectiveCamera;
export {};
