import type { Camera, Group, ShaderMaterial } from 'three';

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
}

/** render-engine's `GrassSpecies::{MEADOW, SHORT, TALL_DRY}`. */
export const GrassSpecies: Readonly<{
  MEADOW: Readonly<GrassSpeciesParams>;
  SHORT: Readonly<GrassSpeciesParams>;
  TALL_DRY: Readonly<GrassSpeciesParams>;
}>;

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
}

/** render-engine's `GrassView::{HIGH, MEDIUM, LOW}`. */
export const GrassView: Readonly<{
  HIGH: Readonly<GrassViewParams>;
  MEDIUM: Readonly<GrassViewParams>;
  LOW: Readonly<GrassViewParams>;
}>;

/**
 * A square of ground the grass grows on (render-engine `GrassTile`): `samples × samples` points
 * over `size` metres from `origin` ([x, z]) along +x and +z, rows along +z; heights are world y
 * (m), coverage one byte per species (0 none, 255 full), flat (`samples² × 4`) or per sample.
 */
export interface GrassTile {
  origin: readonly [number, number];
  size: number;
  samples: number;
  heights: ArrayLike<number>;
  coverage: ArrayLike<number> | ArrayLike<readonly [number, number, number, number]>;
  /**
   * The diagonal its lattice cells are split along, as the terrain under it is triangulated
   * (render-engine `TileSplit`, #308): 'mainDiagonal' (the default) from (x, z) to (x + 1, z + 1),
   * 'antiDiagonal' from (x + 1, z) to (x, z + 1).
   */
  split?: 'mainDiagonal' | 'antiDiagonal';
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
}

export const MAX_GRASS_SPECIES: 4;
export const GRASS_LEVELS: 5;

/** The colour the ground under dense grass of `species` should have (render-engine `GrassSpecies::ground_color`). */
export function grassGroundColor(species: Partial<GrassSpeciesParams>): [number, number, number];
/** The share of candidate blades `view` keeps at `distance` metres (render-engine `grass::distance_density`). */
export function grassDistanceDensity(view: GrassViewParams, distance: number): number;
/** Every blade of `tile` that `view` keeps with the eye at `eye`, ignoring the frustum (render-engine `grass::place`). */
export function placeGrass(
  tile: GrassTile,
  species: readonly Partial<GrassSpeciesParams>[],
  view: GrassViewParams,
  eye: readonly [number, number, number],
): GrassBlade[];

/** What a `GrassField.update` did. */
export interface GrassWork {
  /** Squares (8 m) in the frustum and within the view's distance. */
  squares: number;
  /** Squares drawn. */
  drawn: number;
  /** Blade instances drawn, near (15 vertices) and far (7); the shader drops those not kept. */
  blades: { near: number; far: number };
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
  thin: { near: number; far: number };
}

/**
 * Procedural grass on WebGL 2 (render-engine `World::set_grass_species`, `World::add_grass_tile`,
 * `Viewport::set_grass`): add it to the scene, give it species and tiles in world coordinates,
 * and call `update(camera, height)` each frame before `Lighting.render`, which lights it. The
 * blades are placed in a small pool of module workers (#333, `grass-worker.js` beside this module),
 * nearest squares and those ahead first, or on the main thread where workers are unavailable.
 */
export class GrassField extends Group {
  constructor(options?: {
    species?: readonly Partial<GrassSpeciesParams>[];
    view?: GrassViewParams;
    /** Main-thread milliseconds each `update` may spend placing (without workers) or appending blades; 4. */
    budgetMs?: number;
    /** Module workers placing the blades: by default a quarter of the cores, 1 to 4; 0 places them on the main thread. */
    workers?: number;
  });
  readonly isGrassField: true;
  view: GrassViewParams;
  /** Main-thread milliseconds each `update` may spend placing (without workers) or appending blades (at least one square). */
  budgetMs: number;
  /** Frames a square out of view keeps its blades. */
  keepFrames: number;
  readonly work: GrassWork;
  readonly nearMaterial: ShaderMaterial;
  readonly farMaterial: ShaderMaterial;
  /** Up to four species; every square places its blades again. */
  setSpecies(species: readonly Partial<GrassSpeciesParams>[]): void;
  /** Adds a tile; tiles may differ in `samples` (a chunk's levels of detail). Returns its handle. */
  addTile(tile: GrassTile): number;
  removeTile(handle: number): void;
  /** This frame's grass for `camera` drawing `height` pixels high. */
  update(camera: Camera, height: number): void;
  /**
   * Resolves once the workers have placed what the squares in view at the last `update` need (the
   * next `update` appends and draws it, within `budgetMs`); at once without workers. For tests,
   * captures and benchmarks.
   */
  settled(): Promise<void>;
  dispose(): void;
}
