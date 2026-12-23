import type { BufferGeometry, Camera, Material, Texture, WebGLRenderer } from 'three';
import { Group, InstancedBufferGeometry, Mesh, ShaderMaterial, Vector4 } from 'three';
import type { GrassSpeciesParams, GrassTile, GrassViewParams } from './grass-place.js';
import type { ScatterSpeciesParams } from './scatter-place.js';
import { GrassTrample, TrampleStamp } from './grass-trample.js';
import type { GrassInteractor } from './grass-trample.js';
export { GRASS_LEVELS, GrassSpecies, GrassView, grassDistanceDensity, grassGroundColor, MAX_GRASS_SPECIES, placeGrass, } from './grass-place.js';
export type { GrassBlade, GrassSpeciesParams, GrassTile, GrassViewParams } from './grass-place.js';
export { MAX_SCATTER_LEVELS, MAX_SCATTER_PARTS, MAX_SCATTER_SPECIES, placeScatter, SCATTER_CHANNELS, ScatterSpecies } from './scatter-place.js';
export type { ScatterLevelLike, ScatterPlant, ScatterSpeciesParams } from './scatter-place.js';
export { GrassTrample, MAX_GRASS_INTERACTORS, TRAMPLE_AGE_STEP, TRAMPLE_REST_AGE, TRAMPLE_REST_CRUSH, trampleContacts, TrampleStamp, trampleWindow } from './grass-trample.js';
export type { GrassInteractor, TrampleWindow } from './grass-trample.js';
/** What a `GrassField.update` did. */
export interface GrassWork {
    /** Squares (8 m) in the frustum and within the view's distance. */
    squares: number;
    /** Squares drawn. */
    drawn: number;
    /** Blade instances drawn, near (15 vertices) and far (7); the shader drops those not kept. */
    blades: {
        near: number;
        far: number;
    };
    /** Candidates placed (on the workers: appended), and tested, this update. */
    placed: number;
    tested: number;
    /** Squares in view still short of the blades their nearest point keeps (waiting or being placed). */
    pending: number;
    /** Blades kept by all squares. */
    cached: number;
    /** Workers placing the blades (0: the main thread does, within `budgetMs`), and their jobs in flight. */
    workers: number;
    jobs: number;
    /** Main-thread milliseconds of the update, and of its placing (or appending the workers' blades). */
    ms: number;
    placeMs: number;
    /**
     * The share of its blades each list keeps over its cap (twice `GrassView.maxBlades` drawn): 1
     * under it; below, the list thins evenly and widens its blades, as a lower `density` would.
     */
    thin: {
        near: number;
        far: number;
    };
    /** The scatter (#369). */
    scatter: ScatterWork;
    /** The blades' pages (#571). */
    pages: PageWork;
}
/**
 * A `GrassField`'s blade pages after an update (#571). A page squares let go of keeps its buffers
 * for the next page of its size, so a field streaming along creates few.
 */
export interface PageWork {
    /** Pages the squares hold, and those kept for reuse. */
    live: number;
    free: number;
    /** Pages this update created (each three buffers the next render creates: none for a reused one). */
    created: number;
    /**
     * Bytes of the pages' buffers this update appended blades to: what the next render uploads (a
     * new page's whole buffers, a reused one's appended blades), or `WorldMirror.prepare` before it.
     */
    uploadBytes: number;
}
/** What a `GrassField.update` did with the scatter (#369). */
export interface ScatterWork {
    /** Squares (8 m) in the frustum and within the scatter's reach, and those still short of plants. */
    squares: number;
    pending: number;
    /** Plants kept by all squares, and those this frame draws (inside the frustum, kept at their distance). */
    cached: number;
    plants: number;
    /** Instances drawn: a plant's parts, twice while it cross-fades between levels. */
    instances: number;
    /** The share of its plants the scatter keeps over its cap (`GrassView.maxScatter`), 1 under it. */
    thin: number;
    /** Whether this update wrote the instances again (the eye, the view or the plants changed). */
    rebuilt: boolean;
}
/** A part of a scatter level (#369): a kit primitive, drawn at every placement of its level. */
export interface ScatterPart {
    geometry: BufferGeometry;
    /**
     * A `LitMaterial` with `instanceFade: true` (each placement dithers in and out, #277): opaque,
     * masked or alpha-to-coverage, with any translucency, card fade or wind.
     */
    material: Material;
}
/** A level of detail of a scatter species (render-engine `ScatterLevel`): its parts and switch distance (m). */
export interface ScatterLevel {
    parts: readonly ScatterPart[];
    /** A plant nearer than this draws this level, else the next; they cross-fade over its last tenth. */
    distance: number;
}
/** A `GrassField`'s options. */
export interface GrassFieldOptions {
    species?: readonly Partial<GrassSpeciesParams>[];
    view?: GrassViewParams;
    /** Main-thread milliseconds each `update` may spend placing (without workers) or appending blades; 4. */
    budgetMs?: number;
    /** Module workers placing the blades: by default a quarter of the cores, 1 to 4; 0 places them on the main thread. */
    workers?: number;
    /** Small meshes scattered through the grass (#369, `setScatter`); none by default. */
    scatter?: readonly ScatterSpeciesParams<ScatterLevel>[];
}
/** The uniforms a field's two materials share. */
export interface GrassUniforms {
    grassSpecies: {
        value: Vector4[];
    };
    grassView: {
        value: Vector4;
    };
    grassPlanes: {
        value: Vector4[];
    };
    grassPixel: {
        value: number;
    };
    reflectance: {
        value: number;
    };
    /** The trample map (#590) the blades read, its window (corner x, z, side, 1 while read) and per species the trail's tint and recovery. */
    grassTrampleMap: {
        value: Texture;
    };
    grassTrampleWindow: {
        value: Vector4;
    };
    grassTrampleSpecies: {
        value: Vector4[];
    };
}
export declare const grassVertex: string;
export declare const grassFragment: string;
/**
 * Procedural grass (render-engine `World::set_grass_species`, `World::add_grass_tile`,
 * `Viewport::set_grass`; #298, #304): blades placed from the consumer's tiles of heights and
 * per-species coverage, drawn and lit by `Lighting` like a LitMaterial, bent by `lighting.wind`.
 * Add it to the scene, give it species and tiles (in world coordinates: the field's own transform
 * is ignored), and call `update(camera, height)` each frame before `lighting.render`.
 */
export declare class GrassField extends Group {
    #private;
    readonly isGrassField: true;
    /** How far and how dense (`GrassView`-shaped); may change between frames. */
    view: GrassViewParams;
    /** Main-thread milliseconds each `update` may spend placing or appending blades (at least one square). */
    budgetMs: number;
    /** Frames a square out of view keeps its blades before they are freed. */
    keepFrames: number;
    /** What the last `update` did. */
    work: GrassWork;
    /**
     * Bytes of uploads a frame may make (#571), of which `uploadSpent` are spent before `update`:
     * the update appends blades while what the next render uploads for them fits in the rest. When
     * nothing is spent, one band goes even beyond it, alone. `WorldMirror.prepare` sets both from
     * its upload budget; unlimited by default.
     */
    uploadBudget: number;
    uploadSpent: number;
    readonly uniforms: GrassUniforms;
    readonly nearMaterial: ShaderMaterial;
    readonly farMaterial: ShaderMaterial;
    /** Their trample variants (#590), drawn while the field reads a trample map (`stamp`). */
    readonly nearTrampleMaterial: ShaderMaterial;
    readonly farTrampleMaterial: ShaderMaterial;
    /**
     * @param {{ species?: object[], view?: object, budgetMs?: number, workers?: number }} options
     * `species` (up to `MAX_GRASS_SPECIES`, eight, `GrassSpecies`-shaped), `view` (`GrassView.HIGH` by default),
     * `workers`, how many module workers place the blades (by default a quarter of the cores, 1 to
     * 4; 0 places them on the main thread, as where workers are unavailable), and `budgetMs`, the
     * main-thread time each `update` may spend placing blades (without workers) or appending the
     * workers' (squares come in nearest and ahead first; the rest wait).
     */
    constructor({ species, view, budgetMs, workers, scatter }?: GrassFieldOptions);
    /**
     * The species (up to `MAX_GRASS_SPECIES`, eight, `GrassSpecies`-shaped); every square places its blades again, and its
     * plants (a scatter species may follow a grass species' lush clumps).
     */
    setSpecies(species: readonly Partial<GrassSpeciesParams>[]): void;
    /**
     * The scatter (#369, render-engine `World::set_grass_scatter`): up to 16 species of small kit
     * meshes (`ScatterSpecies`-shaped, each level's `parts` a geometry and a `LitMaterial` made with
     * `instanceFade: true`) placed through the grass on the tiles' `scatter` channels, as
     * render-engine's `grass::scatter` places them, and drawn as instanced meshes per species, level
     * and part. Every square places its plants again. `[]` for none.
     */
    setScatter(species: readonly ScatterSpeciesParams<ScatterLevel>[]): void;
    /**
     * Adds a tile of ground (`{ origin: [x, z], size, samples, heights, coverage, scatter }`,
     * render-engine `GrassTile`: heights `samples²` world y in metres, rows along +z; coverage
     * four bytes per point on the same or finer grid (see `GrassTile`), `scatter` four bytes per terrain
     * sample, one channel per scatter
     * channel, or none; `split` the terrain's diagonal, `TileSplit`; tiles may differ in `samples`, as
     * a chunk's levels of detail do, #308). Returns its handle for `removeTile`.
     */
    addTile(tile: GrassTile): number;
    /** Removes a tile added by `addTile`, freeing its blades and plants. */
    removeTile(handle: number): void;
    /**
     * This frame's grass for `camera` (a PerspectiveCamera) drawing `height` pixels high: culls the
     * squares against the frustum and the view's distance, appends the blades the workers placed
     * (or places them itself within `budgetMs`, without workers), queues what the squares in view
     * still need (nearest and ahead first) and sets what each draws.
     */
    update(camera: Camera, height: number): void;
    /**
     * What moves through the grass (#590, render-engine `World::set_grass_interactors`): spheres
     * and capsules in world space (`GrassInteractor`). Blades they reach bend away, lie flattened
     * behind them and stand up again over their species' `recovery`, tinted by its `trailTint`;
     * `stamp` keeps the trail in a trample map around the eye (`view.trampleExtent`). The list stays
     * until set again; `[]` stops stamping.
     */
    setInteractors(interactors: readonly GrassInteractor[]): void;
    /** The interactors `setInteractors` set (#590). */
    get interactors(): readonly GrassInteractor[];
    /**
     * Stamps this frame's interactors into the trample map (#590) around the eye of the last
     * `update`, at the scene's `time` (s, `Lighting.time`): call it after `update`, before
     * `lighting.render`. The map is made with the first interactor over the grass and dropped once
     * every trail has recovered; without it the blades read none and draw as they do without
     * interactors. Needs `EXT_color_buffer_float` (half-float render targets); without it the grass
     * does not react (a warning, once). Returns whether a map is read this frame.
     */
    stamp(renderer: WebGLRenderer, time: number): boolean;
    /**
     * What the field draws with, to compile ahead of its first blade and of its first contact
     * (#595): a mesh per blade program, as its pages draw them but holding no blade (compile them,
     * never draw them), those without a trample map (near, far) and those with one, and the stamp
     * that writes it. The last two are empty where the context has no half-float targets.
     */
    warmUps(renderer: WebGLRenderer): {
        plain: Mesh[];
        trampled: Mesh[];
        stamp: TrampleStamp | null;
    };
    /** The trample map while one is read (#590; for tests and tools). */
    get trample(): GrassTrample | null;
    /**
     * The geometries of the pages the last `update` appended blades to (#571): what the next render
     * uploads, `work.pages.uploadBytes` of them. `WorldMirror.prepare` uploads them before
     * `Lighting.render`, within its budget.
     */
    get appended(): InstancedBufferGeometry[];
    /**
     * Resolves once the workers have placed everything the squares in view at the last `update`
     * need (the next `update` appends and draws it); at once without workers, where `update` places
     * within its budget. For tests, captures and benchmarks.
     */
    settled(): Promise<void>;
    /** Frees every square's blades and plants, the workers and the field's materials. */
    dispose(): void;
}
