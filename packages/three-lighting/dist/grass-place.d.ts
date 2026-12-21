/**
 * How many species a field's grass has at most: one coverage channel each, species 0 to 3 in a
 * tile's `coverage` and 4 to 7 in its `coverage1` (render-engine `MAX_GRASS_SPECIES`, #591).
 */
export declare const MAX_GRASS_SPECIES: 8;
/** The species a coverage set holds (render-engine `SPECIES_PER_SET`). */
export declare const SPECIES_PER_SET: 4;
/** Levels of the nested lattice (render-engine `grass::LEVELS`). */
export declare const GRASS_LEVELS: 5;
/** One kind of grass (render-engine `GrassSpecies`): lengths in metres, colours linear RGB. */
export interface GrassSpeciesParams {
    /** Blades per square metre at full coverage, near the camera. */
    density: number;
    /** The shortest and tallest blades: clumps and blades pick between them. */
    height: readonly [number, number];
    /** The blade's width at its root; it tapers to a point. */
    width: number;
    /** How much a blade arches over: 0 straight, 1 rising upright and bending over near the top. */
    curvature: number;
    /** The mean lean of a blade from vertical (radians), outwards from its clump. */
    lean: number;
    /** The size of a clump (the Voronoi cell); blades of a clump share height, colour and lean. */
    clumpSize: number;
    /**
     * How strongly blades follow their clump, 0 (independent) to 1: the height, colour, lean and
     * facing they share and the tuft. Where partial coverage grows is `coverClumping`'s.
     */
    clumping: number;
    /**
     * How partial coverage is thinned, 0 to 1 (render-engine `GrassSpecies::cover_clumping`): 0 keeps
     * the coverage's share of the blades evenly everywhere, 1 grows whole clumps at full density with
     * bare ground between (#340); values between pick that share by clumps, the rest by blades.
     */
    coverClumping: number;
    rootColor: readonly [number, number, number];
    tipColor: readonly [number, number, number];
    /** The colour of dry blades, which `dryness` mixes in by patches. */
    dryColor: readonly [number, number, number];
    /** The share of the field that is dry, in patches of about 9 m. */
    dryness: number;
    /** Brightness and hue variation between clumps and blades, 0 to 1. */
    variation: number;
    perceptualRoughness: number;
    /** The share of light passing through a blade (Bevy's diffuse transmission). */
    translucency: number;
    /** How dark the depths of a dense canopy get, 0 to 1 (#341): by depth below the clump's top and the cover. */
    rootOcclusion: number;
    /** How stiff the blades are in the wind: 1 the default response, 2 bends half as far. */
    stiffness: number;
    /** How much noise breaks up the edges of the coverage, 0 to 1. */
    edgeNoise: number;
    /** The share of broad blades (#341), 0 to 1: a few per clump, twice as wide. */
    broadBlades?: number;
    /** How long (s) a blade flattened by an interactor takes to stand up again (#590, at most 30; MEADOW's 4 when left out). */
    recovery?: number;
    /** The colour a flattened blade is multiplied by (#590), by how flat it lies; [1, 1, 1] none. */
    trailTint?: readonly [number, number, number];
}
/** How a field draws its grass (render-engine `GrassView`). */
export interface GrassViewParams {
    /** Beyond this distance (m) no blade grows; blades shrink into the ground over its last quarter. */
    distance: number;
    /** Within this distance (m) every candidate grows; beyond it the density falls with its square. */
    near: number;
    /** The share of the blades kept everywhere, 0 to 1; the blades widen by its inverse square root. */
    density: number;
    /** Up to this distance (m) blades have 7 segments (15 vertices), beyond it 3 (7 vertices). */
    lodDistance: number;
    /** The most blades drawn per frame, near and far each; over it a list thins evenly (`GrassWork.thin`). */
    maxBlades: number;
    /**
     * The share of the scattered plants kept everywhere (#368, `ScatterSpecies`), 0 to 1 (1 when
     * left out): a cheaper profile keeps fewer, as a lower `ScatterSpecies.density` would.
     */
    scatterDensity?: number;
    /**
     * The most scattered plants' instances drawn per frame (a plant's parts, twice while it
     * cross-fades between levels; 32 768 when left out): over it the plants thin evenly
     * (`GrassWork.scatter.thin`), as the blades do over `maxBlades`.
     */
    maxScatter?: number;
    /**
     * The side (m) of the square around the eye in which grass reacts to the interactors (#590,
     * `GrassField.setInteractors`): the trample map's window (64 when left out).
     */
    trampleExtent?: number;
    /** The trample map's texels per side (256 when left out); allocated only while something tramples. */
    trampleTexels?: number;
}
/**
 * A square of ground the grass grows on (render-engine `GrassTile`): `samples × samples` points
 * over `size` metres from `origin` ([x, z]) along +x and +z, rows along +z; heights are world y
 * (m), coverage one byte per species (0 none, 255 full), flat or per sample.
 * Both grass sets use the same square grid spanning the tile. Give
 * `(1 + subdivisions * (samples - 1))²` four-byte entries for any positive integer
 * subdivisions (1 for terrain spacing). Scatter always uses the terrain grid.
 */
export interface GrassTile {
    origin: readonly [number, number];
    size: number;
    samples: number;
    heights: ArrayLike<number>;
    coverage: ArrayLike<number> | ArrayLike<readonly [number, number, number, number]>;
    /**
     * The coverage of species 4 to 7 (#591, render-engine `GrassTile::coverage_1`), as `coverage`,
     * or none where none of them grows.
     */
    coverage1?: ArrayLike<number> | ArrayLike<readonly [number, number, number, number]> | null;
    /**
     * The diagonal its lattice cells are split along, as the terrain under it is triangulated
     * (render-engine `TileSplit`, #308): 'mainDiagonal' (the default) from (x, z) to (x + 1, z + 1),
     * 'antiDiagonal' from (x + 1, z) to (x, z + 1).
     */
    split?: 'mainDiagonal' | 'antiDiagonal';
    /**
     * The coverage of scatter channels 0 to 3 (#368, `ScatterSpecies.channel`; render-engine
     * `GrassTile::scatter`), as `coverage`, or none where nothing is scattered.
     */
    scatter?: ArrayLike<number> | ArrayLike<readonly [number, number, number, number]> | null;
}
/** One blade the placement keeps (render-engine `grass::Blade`). */
export interface GrassBlade {
    species: number;
    /** The lattice cell of its candidate, on its species' finest level. */
    cell: [number, number];
    root: [number, number, number];
    rank: number;
    threshold: number;
    /** Its full height (m), before it grows in or fades out with distance. */
    height: number;
    /** The height it is drawn at (m). */
    drawnHeight: number;
    facing: [number, number];
    lean: number;
    tone: number;
    bladeValue: number;
    dryness: number;
    /** The share its coverage and tuft keep (#340). */
    cover: number;
    /** Its clump's top (m, #341). */
    canopyTop: number;
    /** How far out in its clump, squared, at most 1 (#341). */
    clumpEdge: number;
}
/** A tile checked and flattened (`resolveTile`). */
export interface ResolvedTile {
    origin: [number, number];
    size: number;
    samples: number;
    spacing: number;
    end: [number, number];
    heights: Float32Array;
    coverage: Uint8Array;
    coverageSamples: number;
    subdivisions: number;
    /** Species 4 to 7's coverage (coverageSamples² × 4 bytes, #591), or null without them. */
    coverage1: Uint8Array | null;
    /** The scatter channels' coverage (samples² × 4 bytes), or null without scatter. */
    scatter: Uint8Array | null;
    anti: boolean;
    lo: number;
    hi: number;
}
/** A square of a tile: its corners ([x, z]). */
export interface GrassSquare {
    min: readonly [number, number];
    max: readonly [number, number];
}
/** A part of a tile (`tileParts`): its square, its heights' range and its coverage's most per species. */
export interface TilePart extends GrassSquare {
    min: [number, number];
    max: [number, number];
    lo: number;
    hi: number;
    maxCoverage: number[];
    /** The scatter channels' most (#368), 0 without scatter. */
    maxScatter: number[];
}
/** Where a square's placement left off (`placeSquare`). */
export interface PlaceCursor {
    level: number;
    row: number | null;
    tested: number;
}
/**
 * Grass species presets (render-engine `GrassSpecies::{MEADOW, SHORT, TALL_DRY, LAWN}`): lengths in
 * metres, colours linear RGB. Starting points; a consumer usually keeps its species in its own
 * configuration.
 */
export declare const GrassSpecies: Readonly<{
    MEADOW: Readonly<GrassSpeciesParams>;
    SHORT: Readonly<GrassSpeciesParams>;
    TALL_DRY: Readonly<GrassSpeciesParams>;
    LAWN: Readonly<GrassSpeciesParams>;
}>;
/**
 * How a field draws its grass (render-engine `GrassView::{HIGH, MEDIUM, LOW}`): `distance` (m)
 * beyond which nothing grows, `near` (m) within which every candidate grows, `density` (0 to 1)
 * of the blades kept everywhere, `lodDistance` (m) up to which blades have 7 segments (3 beyond),
 * `maxBlades` drawn per frame, near and far each, and the scatter's (#368) `scatterDensity` and
 * `maxScatter` instances.
 */
export declare const GrassView: Readonly<{
    HIGH: Readonly<GrassViewParams>;
    MEDIUM: Readonly<GrassViewParams>;
    LOW: Readonly<GrassViewParams>;
}>;
/**
 * The colour the ground under dense grass of `species` should have, so the grass hands over to
 * the terrain beyond the view's distance without a line (render-engine
 * `GrassSpecies::ground_color`).
 */
export declare function grassGroundColor(species: Partial<GrassSpeciesParams>): [number, number, number];
export declare const clamp: (v: number, lo: number, hi: number) => number;
export declare const smoothstep: (e0: number, e1: number, x: number) => number;
/**
 * The share of candidate blades `view` keeps at `distance` metres from the eye, before coverage
 * (render-engine `grass::distance_density`).
 */
export declare function grassDistanceDensity(view: GrassViewParams, distance: number): number;
/** 4^-(ℓ+1): the lowest rank of level ℓ (0 for the top level). */
export declare function levelFloor(level: number): number;
/** The finest lattice level a threshold of at most `t` can keep, or -1 when nothing is kept. */
export declare function firstLevel(t: number): number;
/**
 * The share of candidates a point keeps for its coverage, before the tuft and the distance:
 * `byClumps` (`coverClumping`) of it by clumps, the rest evenly by single blades.
 */
export declare function clumpCover(cov: number, clumpRank: number, d2: number, byClumps: number): number;
/** A candidate's rank from its level and a uniform number, in f32 like render-engine. */
export declare function rank(level: number, u: number): number;
/** A cell's three uniform numbers under `salt` (render-engine `sampling::hash3`), into `out`. */
export declare function hashInto(out: Float64Array | number[], cx: number, cy: number, salt: number): void;
export declare function hashX(cx: number, cy: number, salt: number): number;
/** The species' salt for `stream` (render-engine `grass::species_salt`). */
export declare const speciesSalt: (species: number, stream: number) => number;
/**
 * Value noise over a lattice of `scale` metres (render-engine `wind::noise` at `p / scale`), its
 * lattice values kept for the nodes around `[x0, x1) × [z0, z1)`.
 */
declare class NoiseGrid {
    scale: number;
    salt: number;
    ix: number;
    iz: number;
    nx: number;
    nz: number;
    values: Float64Array;
    constructor(scale: number, salt: number, x0: number, z0: number, x1: number, z1: number);
    at(px: number, pz: number): number;
}
/** The clump lattice of a species around a square: per Voronoi cell its jittered centre and traits. */
declare class ClumpGrid {
    size: number;
    ix: number;
    iz: number;
    nx: number;
    nz: number;
    cells: Float64Array;
    constructor(size: number, species: number, x0: number, z0: number, x1: number, z1: number);
}
export declare function resolveTile(tile: GrassTile): ResolvedTile;
/**
 * The ground and the scatter's coverage at (px, pz) of a tile (render-engine `GrassTile::{height_at,
 * normal_at, scatter_at}`), into `out`: its height, its smooth normal (x, y, z) and scatter channels
 * 0 to 3 (0 without scatter).
 */
export declare function groundAt(t: ResolvedTile, px: number, pz: number, out: Float64Array): void;
/** A grass species' coverage (channel `species`) at (px, pz) of a tile (`GrassTile::coverage_at`). */
export declare function coverageAt(t: ResolvedTile, px: number, pz: number, species: number): number;
/** The most parts `tileParts` cuts a tile into. */
export declare const MAX_TILE_PARTS: number;
/**
 * A tile part's key, unique over every part of every tile of a field: the field and its workers
 * name a square by it (#594: keys of 16 parts a tile let a worker place a square on another's
 * lattices).
 */
export declare const partKey: (tile: number, part: number) => number;
/** The tile whose part `key` names (`partKey`). */
export declare const keyTile: (key: number) => number;
/**
 * Cull and choose density and blade LOD on roughly 8 m regions. A large region submits
 * the density of its nearest corner even for blades far outside the view. Bound the
 * worker queue and draw count to 8 × 8 regions per tile. Main and worker use the same
 * whole-cell cuts, including on grids that do not divide evenly.
 */
export declare function tileParts(t: ResolvedTile): TilePart[];
/** A species as the placement and the shader read it, clamped like render-engine's uniform. */
export declare function speciesParams(s: Partial<GrassSpeciesParams>, index: number): {
    index: number;
    raw: GrassSpeciesParams;
    cell: number;
    h0: number;
    h1: number;
    lean: number;
    clumpSize: number;
    clumping: number;
    coverClumping: number;
    edgeNoise: number;
    dryness: number;
    variation: number;
    salts: {
        candidate: number;
        blade: number;
        edge: number;
        patch: number;
        dry: number;
        field: number;
    };
};
/** A growable list of placed candidates. */
export declare class Candidates {
    count: number;
    data: Float64Array<ArrayBuffer>;
    push(): number;
}
/**
 * Places the candidates of `square` (`{ min, max }` of a tile `t`) for species `sp` whose share
 * (rank over cover × tuft, the cover being the share its coverage keeps there, #340: kept where
 * the distance's share of blades is at least that) is in `(tLo, tHi]`, appending them to `out`
 * (render-engine `grass::candidate`, without the eye), from where `at` (`{ level, row, tested }`)
 * left off. Past `deadline` (`performance.now()`) it stops
 * after a row, keeping its place in `at`; returns whether it finished. `at.tested` counts the
 * candidates tested.
 */
export declare function placeSquare(t: ResolvedTile, square: GrassSquare, sp: SpeciesParams, memo: SquareMemo, tLo: number, tHi: number, out: Candidates, at: PlaceCursor, deadline?: number): boolean;
/** The lattices a square's placement reads for species `sp`, kept with the square. */
export declare function squareMemo(square: GrassSquare, sp: SpeciesParams): {
    noise: {
        edge: NoiseGrid;
        patch: NoiseGrid;
        dry: NoiseGrid;
        field: NoiseGrid;
    };
    clumps: ClumpGrid;
};
/** How far the box `[x0, x1] × [y0, y1] × [z0, z1]`'s nearest point is from the eye `(ex, ey, ez)`. */
export declare function boxDistance(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, ex: number, ey: number, ez: number): number;
/** Whether a box is at least partly inside each of the six planes `p` (nx, ny, nz, d each). */
export declare function boxIn(p: ArrayLike<number>, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean;
/**
 * Every blade of `tile` that `view` keeps with the eye at `eye` (`[x, y, z]`), ignoring the
 * frustum: render-engine's `grass::place` (its CPU reference), with `{ species, cell: [x, z],
 * root: [x, y, z], rank, threshold, height, drawnHeight, facing: [x, z], lean, tone, bladeValue,
 * dryness, cover, canopyTop, clumpEdge }` per blade. For tests and for consumers that need the
 * blades (to keep them out of a footprint, say).
 */
export declare function placeGrass(tile: GrassTile, species: readonly Partial<GrassSpeciesParams>[], view: GrassViewParams, eye: readonly [number, number, number]): GrassBlade[];
export declare const HEIGHT_RANGE = 16;
/**
 * Packs the candidates of `out` as blades `first…` of `root` (4 floats a blade), `data` (4 words)
 * and `wind` (1 word), in the order of their share: one placing's band, appended after a square's
 * blades of lower share, keeps them sorted. Sorted as numbers, each key the share's f32 bits
 * (ordered like the shares, which are not negative) above its index.
 */
export declare function packCandidates(out: Candidates, root: Float32Array, data: Uint32Array, wind: Uint32Array, first: number): void;
/** The share of packed blade `i` of `root` (its sign is the species' third bit, #591). */
export declare const bladeShare: (root: ArrayLike<number>, i: number) => number;
/**
 * The blades a square needs placed next: its candidates of share in `(from, to]` for each species
 * of `species` (`speciesParams`) that grows on `part` (`{ min, max, maxCoverage }` of tile `t`),
 * their lattices kept in `memo` (by species index), packed in share order. What a placement worker
 * runs per job, start to end.
 */
export declare function placeBand(t: ResolvedTile, part: TilePart, species: readonly SpeciesParams[], memo: (SquareMemo | undefined)[], from: number, to: number, out: Candidates): PlacedBand;
/** A species as the placement and the shader read it (`speciesParams`). */
export type SpeciesParams = ReturnType<typeof speciesParams>;
/** The lattices a square's placement reads for a species (`squareMemo`). */
export type SquareMemo = ReturnType<typeof squareMemo>;
/** A placed band, packed (`placeBand`). */
export interface PlacedBand {
    count: number;
    tested: number;
    root: Float32Array<ArrayBuffer>;
    data: Uint32Array<ArrayBuffer>;
    wind: Uint32Array<ArrayBuffer>;
}
export {};
