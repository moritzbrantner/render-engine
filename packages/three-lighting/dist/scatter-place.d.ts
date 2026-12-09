import type { GrassSpeciesParams, GrassTile, GrassViewParams, ResolvedTile, TilePart } from './grass-place.js';
/** How many scatter species a field has at most (render-engine `MAX_SCATTER_SPECIES`). */
export declare const MAX_SCATTER_SPECIES: 16;
/** How many scatter coverage channels a tile has (`GrassTile.scatter`). */
export declare const SCATTER_CHANNELS: 4;
/** How many levels of detail a scatter species has at most. */
export declare const MAX_SCATTER_LEVELS: 4;
/** How many parts (meshes with their materials) a level has at most. */
export declare const MAX_SCATTER_PARTS: 8;
/** A level of a scatter species as the placement reads it: its switch distance, or an object with one. */
export type ScatterLevelLike = number | {
    readonly distance: number;
};
/**
 * One kind of small plant or stone scattered through the grass field (render-engine
 * `ScatterSpecies`, #368): levels of detail (finest first, 1 to 4; `GrassField.setScatter` takes
 * their parts), how densely and where they grow and how each placement varies. Lengths in metres.
 */
export interface ScatterSpeciesParams<L = ScatterLevelLike> {
    /** Its levels, finest first: a plant nearer than a level's `distance` draws it, else the next. */
    levels: readonly L[];
    /** Plants per square metre where its coverage is full, near the camera. */
    density: number;
    /** The tiles' scatter channel (0 to 3) it grows by. */
    channel: number;
    /** The share of its channel's coverage it grows in, 0 to 1. */
    coverage: number;
    /** The size of its drifts (m). */
    driftSize: number;
    /** How strongly coverage picks drifts rather than single plants, 0 to 1. */
    drifting: number;
    /** The grass species (0 to 3) whose lush clumps it gathers in, or null. */
    grass: number | null;
    /** How strongly it follows `grass`, 0 to 1. */
    lushness: number;
    /** The smallest and largest scale of a placement. */
    scale: readonly [number, number];
    /** How far a placement sinks into the ground along its up axis, before its scale (m). */
    sink: number;
    /** How far a placement turns with the ground's slope: 0 upright, 1 along its normal. */
    align: number;
    /** The largest random lean of a placement (radians). */
    tilt: number;
    /** A tint multiplying its materials' colour (linear RGB). */
    tint: readonly [number, number, number];
    /** How much brightness varies between placements and hue between drifts, 0 to 1. */
    variation: number;
    /** Within this distance (m) every plant grows; beyond it the density falls with its square. */
    near: number;
    /** Beyond this distance (m, and the view's) no plant is drawn; they dither out over its last quarter. */
    distance: number;
}
/**
 * Scatter species presets (render-engine `ScatterSpecies::{flowers, ferns, stones}`), from their
 * levels and density: meadow flowers in drifts of about 7 m among grass species 0's lush clumps;
 * ferns and woodland flowers in drifts of about 5 m, leaning with the slope; stones lying along the
 * slope, a little sunk, scattered on their own.
 */
export declare const ScatterSpecies: Readonly<{
    flowers<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L>;
    ferns<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L>;
    stones<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L>;
}>;
/** A scatter species as the placement reads it (`scatterParams`): plain numbers, for the workers. */
export interface ScatterParams {
    index: number;
    cell: number;
    channel: number;
    coverage: number;
    driftSize: number;
    /** Twice `drifting`, at most 1: the share coverage picks by drifts (`clump_cover`'s). */
    byDrifts: number;
    /** The grass species it follows (a valid one), or -1. */
    grass: number;
    lushness: number;
    scale: [number, number];
    sink: number;
    align: number;
    tilt: number;
    tint: [number, number, number];
    variation: number;
    near: number;
    distance: number;
    /** Its levels' switch distances, finest first. */
    levels: number[];
    salts: {
        candidate: number;
        drift: number;
        driftTraits: number;
        plant: number;
        tilt: number;
    };
}
/**
 * A scatter species resolved for the placement, its index `index`, among `grassCount` grass
 * species (a `grass` past them is ignored, as render-engine ignores it).
 */
export declare function scatterParams(s: ScatterSpeciesParams<ScatterLevelLike>, index: number, grassCount: number): ScatterParams;
/** The grass species the lushness reads, resolved (MEADOW's defaults filled in). */
export declare function lushGrass(grass: readonly Partial<GrassSpeciesParams>[]): GrassSpeciesParams[];
export declare const P_X = 0;
export declare const P_Y = 1;
export declare const P_Z = 2;
export declare const P_RANK = 3;
export declare const P_COVER = 4;
export declare const P_SHARE = 5;
/** Its model matrix: x, y and z axes (scaled), then its origin; 12 floats. */
export declare const P_MATRIX = 6;
export declare const P_TINT = 18;
export declare const P_SPECIES = 21;
export declare const P_CELL_X = 22;
export declare const P_CELL_Z = 23;
export declare const PLANT_FIELDS = 24;
/** A growable list of placed plants. */
export declare class Plants {
    count: number;
    data: Float64Array<ArrayBuffer>;
    push(): number;
}
/**
 * Places scatter species `sp`'s candidates in `square` (`{ min, max }` of tile `t`) whose share
 * (rank over cover) is in `(from, to]`, appending them to `out` (render-engine `grass::scatter`'s
 * `candidate`, without the eye); `grass` are the field's grass species (`lushGrass`). Returns the
 * candidates tested.
 */
export declare function placeScatterSquare(t: ResolvedTile, square: {
    readonly min: readonly [number, number];
    readonly max: readonly [number, number];
}, sp: ScatterParams, grass: readonly GrassSpeciesParams[], from: number, to: number, out: Plants): number;
/** A placed band of plants, packed in share order (`placePlantBand`). */
export interface PlacedPlants {
    count: number;
    tested: number;
    /** `PLANT_FIELDS` floats a plant. */
    data: Float32Array<ArrayBuffer>;
}
/**
 * The plants a square needs placed next: every scatter species' candidates of share in `(from,
 * to]` on `part` (`{ min, max, maxScatter }` of tile `t`), packed in share order. What a placement
 * worker runs per job and square.
 */
export declare function placePlantBand(t: ResolvedTile, part: TilePart, species: readonly ScatterParams[], grass: readonly GrassSpeciesParams[], from: number, to: number, out: Plants): PlacedPlants;
/** How far a scatter species is drawn under `view` (m). */
export declare function scatterReach(sp: ScatterParams, view: GrassViewParams): number;
/**
 * The largest share of a species' plants a view keeps at `distance` metres (render-engine
 * `scatter_first_level`'s threshold): `keep` (the view's `scatterDensity` times any thinning) up
 * to `near`, falling with the distance squared beyond it, faded out over the last quarter of its
 * reach.
 */
export declare function scatterShare(sp: ScatterParams, reach: number, keep: number, distance: number): number;
/** What a frame draws of a plant (`plantDraws`). */
export interface PlantDraw {
    /** Its threshold (`rank ≤ threshold` keeps it) and the share of its pixels drawn. */
    threshold: number;
    visibility: number;
    /** The level it draws, and the share of the next one while they cross-fade. */
    level: number;
    blend: number;
}
/**
 * Whether a frame with the eye at (ex, ey, ez) keeps the plant at `o` of `d` and how it draws
 * (render-engine `candidate`'s eye-dependent half): its threshold, visibility, level and blend into
 * `out`, or false. `keep` is the view's `scatterDensity` times any thinning; `reach` the species'.
 */
export declare function plantDraws(d: ArrayLike<number>, o: number, sp: ScatterParams, reach: number, keep: number, ex: number, ey: number, ez: number, out: PlantDraw): boolean;
/** Whether a fade keeps any pixel (render-engine `Plant::draws`' filter). */
export declare const fadeDraws: (fade: number) => boolean;
/** One plant the scatter keeps (render-engine `grass::scatter::Plant`). */
export interface ScatterPlant {
    species: number;
    /** The lattice cell of its candidate, on its species' finest level. */
    cell: [number, number];
    /** Where it stands on the ground (m), before it sinks. */
    ground: [number, number, number];
    rank: number;
    threshold: number;
    /** The share of its pixels drawn (the dither fade). */
    visibility: number;
    /** Its placement, column-major (three's `Matrix4.elements`). */
    worldFromLocal: number[];
    tint: [number, number, number];
    level: number;
    blend: number;
    /** The levels it draws with each one's fade: its level at `v (1 − b)`, the next at `−v b` while they cross-fade. */
    draws: [number, number][];
}
/**
 * Every plant of `tile` that `view` keeps with the eye at `eye`, ignoring the frustum and any cap:
 * render-engine's `grass::scatter` (its CPU reference), `grass` the field's grass species (which a
 * species' `grass` names). For tests and for consumers that need the plants.
 */
export declare function placeScatter(tile: GrassTile, grass: readonly Partial<GrassSpeciesParams>[], species: readonly ScatterSpeciesParams<ScatterLevelLike>[], view: GrassViewParams, eye: readonly [number, number, number]): ScatterPlant[];
