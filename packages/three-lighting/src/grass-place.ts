// Procedural grass placement (render-engine `grass::place`, #298; on WebGL 2 #304): what does not
// depend on three.js, shared by `GrassField` (grass.js), its placement workers (grass-worker.js,
// #333) and the reference `placeGrass`. Plain data in and typed arrays out, so a module worker
// can import it without an import map.

/**
 * How many species a field's grass has at most: one coverage channel each, species 0 to 3 in a
 * tile's `coverage` and 4 to 7 in its `coverage1` (render-engine `MAX_GRASS_SPECIES`, #591).
 */
export const MAX_GRASS_SPECIES: 8 = 8;
/** The species a coverage set holds (render-engine `SPECIES_PER_SET`). */
export const SPECIES_PER_SET: 4 = 4;
/** Levels of the nested lattice (render-engine `grass::LEVELS`). */
export const GRASS_LEVELS: 5 = 5;
const TOP = GRASS_LEVELS - 1;

// Hash salts of the placement's streams (render-engine `grass::salt`).
const SALT_SPECIES = 0x9e3779b9;
const SALT_CANDIDATE = 0x1b873593;
const SALT_BLADE = 0x2c1b3c6d;
const SALT_CLUMP = 0x297a2d39;
const SALT_CLUMP_TRAITS = 0x6eed0e9d;
const SALT_EDGE = 0x5bd1e995;
const SALT_DRY = 0x68e31da4;
const SALT_PATCH = 0x165667b1;
const SALT_FIELD = 0x27d4eb2f;

const TAU = 2 * Math.PI;
const fround = Math.fround;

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
export const GrassSpecies = Object.freeze({
  /** A lush meadow grass, 25–60 cm. */
  MEADOW: Object.freeze({
    density: 800,
    height: Object.freeze([0.25, 0.6]),
    width: 0.016,
    curvature: 0.55,
    lean: 0.3,
    clumpSize: 0.45,
    clumping: 0.6,
    coverClumping: 1,
    rootColor: Object.freeze([0.03, 0.065, 0.016]),
    tipColor: Object.freeze([0.16, 0.32, 0.05]),
    dryColor: Object.freeze([0.34, 0.28, 0.11]),
    dryness: 0.3,
    variation: 0.65,
    perceptualRoughness: 0.55,
    translucency: 0.35,
    rootOcclusion: 0.55,
    stiffness: 1,
    edgeNoise: 0.6,
    broadBlades: 0.06,
    recovery: 4,
    trailTint: Object.freeze([1.25, 1.2, 0.95]),
  }),
  /** Short grass of grazed ground and woodland floors, 8–20 cm. */
  SHORT: Object.freeze({
    density: 1100,
    height: Object.freeze([0.07, 0.18]),
    width: 0.011,
    curvature: 0.35,
    lean: 0.35,
    clumpSize: 0.3,
    clumping: 0.4,
    coverClumping: 0.8,
    rootColor: Object.freeze([0.026, 0.058, 0.014]),
    tipColor: Object.freeze([0.14, 0.28, 0.048]),
    dryColor: Object.freeze([0.26, 0.22, 0.09]),
    dryness: 0.15,
    variation: 0.4,
    perceptualRoughness: 0.6,
    translucency: 0.3,
    rootOcclusion: 0.55,
    stiffness: 1.6,
    edgeNoise: 0.7,
    broadBlades: 0,
    recovery: 1.5,
    trailTint: Object.freeze([1.15, 1.12, 1]),
  }),
  /** Tall dry grass of sunny slopes, 50–110 cm. */
  TALL_DRY: Object.freeze({
    density: 320,
    height: Object.freeze([0.5, 1.1]),
    width: 0.01,
    curvature: 0.7,
    lean: 0.35,
    clumpSize: 0.6,
    clumping: 0.75,
    coverClumping: 1,
    rootColor: Object.freeze([0.05, 0.06, 0.018]),
    tipColor: Object.freeze([0.36, 0.33, 0.11]),
    dryColor: Object.freeze([0.38, 0.3, 0.13]),
    dryness: 0.55,
    variation: 0.55,
    perceptualRoughness: 0.5,
    translucency: 0.4,
    rootOcclusion: 0.6,
    stiffness: 0.8,
    edgeNoise: 0.5,
    broadBlades: 0.03,
    recovery: 9,
    trailTint: Object.freeze([1.1, 1.05, 0.9]),
  }),
  /**
   * A mown lawn of gardens and parks, 4–8 cm (#591): short, even and dense, thinning evenly, a
   * fresh uniform green, no dry or broad blades, stiff in the wind.
   */
  LAWN: Object.freeze({
    density: 1400,
    height: Object.freeze([0.04, 0.08]),
    width: 0.008,
    curvature: 0.2,
    lean: 0.18,
    clumpSize: 0.2,
    clumping: 0.1,
    coverClumping: 0,
    rootColor: Object.freeze([0.03, 0.075, 0.016]),
    tipColor: Object.freeze([0.12, 0.3, 0.045]),
    dryColor: Object.freeze([0.2, 0.22, 0.07]),
    dryness: 0,
    variation: 0.15,
    perceptualRoughness: 0.6,
    translucency: 0.3,
    rootOcclusion: 0.45,
    stiffness: 2.5,
    edgeNoise: 0.15,
    broadBlades: 0,
    recovery: 2,
    trailTint: Object.freeze([1.2, 1.18, 1]),
  }),
}) as Readonly<{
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
export const GrassView: Readonly<{
  HIGH: Readonly<GrassViewParams>;
  MEDIUM: Readonly<GrassViewParams>;
  LOW: Readonly<GrassViewParams>;
}> = Object.freeze({
  HIGH: Object.freeze({ distance: 120, near: 12, density: 1, lodDistance: 24, maxBlades: 400_000, scatterDensity: 1, maxScatter: 32_768, trampleExtent: 64, trampleTexels: 256 }),
  MEDIUM: Object.freeze({ distance: 90, near: 9, density: 0.7, lodDistance: 16, maxBlades: 250_000, scatterDensity: 0.7, maxScatter: 16_384, trampleExtent: 48, trampleTexels: 160 }),
  LOW: Object.freeze({ distance: 60, near: 6, density: 0.45, lodDistance: 10, maxBlades: 120_000, scatterDensity: 0.45, maxScatter: 8_192, trampleExtent: 32, trampleTexels: 96 }),
});

/**
 * The colour the ground under dense grass of `species` should have, so the grass hands over to
 * the terrain beyond the view's distance without a line (render-engine
 * `GrassSpecies::ground_color`).
 */
export function grassGroundColor(species: Partial<GrassSpeciesParams>): [number, number, number] {
  const {
    rootColor = GrassSpecies.MEADOW.rootColor,
    tipColor = GrassSpecies.MEADOW.tipColor,
    dryColor = GrassSpecies.MEADOW.dryColor,
    rootOcclusion = GrassSpecies.MEADOW.rootOcclusion,
    dryness = GrassSpecies.MEADOW.dryness,
  } = species;
  const light = 1 - 0.25 * rootOcclusion;
  const dry = dryness * 0.5;
  const channel = (i: 0 | 1 | 2): number => {
    const green = (rootColor[i] + (tipColor[i] - rootColor[i]) * 0.72) * light;
    return green + (dryColor[i] * 0.9 - green) * dry;
  };
  return [channel(0), channel(1), channel(2)];
}

/** A species with its defaults (MEADOW's) filled in. */
function resolveSpecies(s: Partial<GrassSpeciesParams>): GrassSpeciesParams {
  return { ...GrassSpecies.MEADOW, ...s };
}

export const clamp = (v: number, lo: number, hi: number): number => (v < lo ? lo : v > hi ? hi : v);
export const smoothstep = (e0: number, e1: number, x: number): number => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * The share of candidate blades `view` keeps at `distance` metres from the eye, before coverage
 * (render-engine `grass::distance_density`).
 */
export function grassDistanceDensity(view: GrassViewParams, distance: number): number {
  const near = Math.max(view.near, 0.01);
  const falloff = distance > near ? (near / distance) * (near / distance) : 1;
  const fade = 1 - smoothstep(0.75 * view.distance, view.distance, distance);
  return falloff * fade * clamp(view.density, 0, 1);
}

/** 4^-(ℓ+1): the lowest rank of level ℓ (0 for the top level). */
export function levelFloor(level: number): number {
  return level >= TOP ? 0 : 1 / 4 ** (level + 1);
}

/** The finest lattice level a threshold of at most `t` can keep, or -1 when nothing is kept. */
export function firstLevel(t: number): number {
  if (!(t > 0)) return -1;
  for (let l = 0; l < TOP; l++) if (levelFloor(l) <= t) return l;
  return TOP;
}

// Clumps at low coverage (#340, render-engine `grass::clump_cover`): coverage picks clumps by
// their own rank and grows them from their centres, rather than thinning single blades.
const CLUMP_RADIAL = 0.45;
const CLUMP_SOFT = 0.12;
const CLUMP_FIELDS = 5;

/** Where a point lies in its clump (`d2` its squared distance from the centre, in clump cells). */
function clumpDepth(d2: number) {
  return 1 - Math.exp(-(3.18 + 3.73 * d2) * d2);
}

/** The value of the clumps' rank and depth below which a share `cov` of the ground lies. */
function clumpLevel(cov: number) {
  const a = 1 - CLUMP_RADIAL;
  const b = CLUMP_RADIAL;
  const corner = (0.5 * b) / a;
  if (cov <= corner) return Math.sqrt(2 * a * b * cov);
  if (cov < 1 - corner) return a * cov + 0.5 * b;
  return 1 - Math.sqrt(2 * a * b * Math.max(1 - cov, 0));
}

/**
 * The share of candidates a point keeps for its coverage, before the tuft and the distance:
 * `byClumps` (`coverClumping`) of it by clumps, the rest evenly by single blades.
 */
export function clumpCover(cov: number, clumpRank: number, d2: number, byClumps: number): number {
  if (cov <= 0 || cov >= 1) return clamp(cov, 0, 1);
  const v = (1 - CLUMP_RADIAL) * clumpRank + CLUMP_RADIAL * clumpDepth(d2);
  const soft = CLUMP_SOFT * 4 * cov * (1 - cov);
  const kept = clamp((clumpLevel(cov) - v) / Math.max(soft, 1e-6) + 0.5, 0, 1);
  return cov + (kept - cov) * byClumps;
}

const LEVEL_TOP = [1, 1 / 4, 1 / 16, 1 / 64, 1 / 256];
const LEVEL_QUARTER = LEVEL_TOP.map((t) => fround(t * 0.25));

/** A candidate's rank from its level and a uniform number, in f32 like render-engine. */
export function rank(level: number, u: number): number {
  if (level >= TOP) return fround(LEVEL_TOP[TOP] * u);
  return fround(LEVEL_QUARTER[level] * fround(1 + fround(3 * u)));
}

// ------------------------------------------------------------------------------------- hashes

// pcg3d (render-engine `sampling::pcg3d`) without allocation: `hash` leaves a cell's three uniform
// numbers in H0, H1, H2 (render-engine `sampling::hash3`), `hashX` returns the first.
let H0 = 0;
let H1 = 0;
let H2 = 0;
function hash(cx: number, cy: number, salt: number) {
  let x = (Math.imul(cx | 0, 1664525) + 1013904223) | 0;
  let y = (Math.imul(cy | 0, 1664525) + 1013904223) | 0;
  let z = (Math.imul(salt | 0, 1664525) + 1013904223) | 0;
  x = (x + Math.imul(y, z)) | 0;
  y = (y + Math.imul(z, x)) | 0;
  z = (z + Math.imul(x, y)) | 0;
  x ^= x >>> 16;
  y ^= y >>> 16;
  z ^= z >>> 16;
  x = (x + Math.imul(y, z)) | 0;
  y = (y + Math.imul(z, x)) | 0;
  z = (z + Math.imul(x, y)) | 0;
  H0 = (x >>> 8) / 16777216;
  H1 = (y >>> 8) / 16777216;
  H2 = (z >>> 8) / 16777216;
}

/** A cell's three uniform numbers under `salt` (render-engine `sampling::hash3`), into `out`. */
export function hashInto(out: Float64Array | number[], cx: number, cy: number, salt: number): void {
  hash(cx, cy, salt);
  out[0] = H0;
  out[1] = H1;
  out[2] = H2;
}

export function hashX(cx: number, cy: number, salt: number): number {
  let x = (Math.imul(cx | 0, 1664525) + 1013904223) | 0;
  let y = (Math.imul(cy | 0, 1664525) + 1013904223) | 0;
  let z = (Math.imul(salt | 0, 1664525) + 1013904223) | 0;
  x = (x + Math.imul(y, z)) | 0;
  y = (y + Math.imul(z, x)) | 0;
  z = (z + Math.imul(x, y)) | 0;
  x ^= x >>> 16;
  y ^= y >>> 16;
  z ^= z >>> 16;
  return (((x + Math.imul(y, z)) | 0) >>> 8) / 16777216;
}

/** The species' salt for `stream` (render-engine `grass::species_salt`). */
export const speciesSalt = (species: number, stream: number): number => Math.imul(species + 1, SALT_SPECIES) ^ stream;

/**
 * Value noise over a lattice of `scale` metres (render-engine `wind::noise` at `p / scale`), its
 * lattice values kept for the nodes around `[x0, x1) × [z0, z1)`.
 */
class NoiseGrid {
  declare scale: number;
  declare salt: number;
  declare ix: number;
  declare iz: number;
  declare nx: number;
  declare nz: number;
  declare values: Float64Array;

  constructor(scale: number, salt: number, x0: number, z0: number, x1: number, z1: number) {
    this.scale = scale;
    this.salt = salt;
    this.ix = Math.floor(x0 / scale) - 1;
    this.iz = Math.floor(z0 / scale) - 1;
    this.nx = Math.floor(x1 / scale) + 3 - this.ix;
    const nz = Math.floor(z1 / scale) + 3 - this.iz;
    this.nz = nz;
    this.values = new Float64Array(this.nx * nz);
    for (let j = 0; j < nz; j++) {
      for (let i = 0; i < this.nx; i++) this.values[j * this.nx + i] = hashX(this.ix + i, this.iz + j, salt);
    }
  }

  at(px: number, pz: number): number {
    const x = px / this.scale;
    const z = pz / this.scale;
    const ix = Math.floor(x);
    const iz = Math.floor(z);
    const i = ix - this.ix;
    const j = iz - this.iz;
    const fx = x - ix;
    const fz = z - iz;
    const wx = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
    const wz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
    let bottom;
    let top;
    if (i >= 0 && j >= 0 && i + 1 < this.nx && j + 1 < this.nz) {
      const v = this.values;
      const k = j * this.nx + i;
      bottom = v[k] + (v[k + 1] - v[k]) * wx;
      top = v[k + this.nx] + (v[k + this.nx + 1] - v[k + this.nx]) * wx;
    } else {
      const s = this.salt;
      const a = hashX(ix, iz, s);
      const c = hashX(ix, iz + 1, s);
      bottom = a + (hashX(ix + 1, iz, s) - a) * wx;
      top = c + (hashX(ix + 1, iz + 1, s) - c) * wx;
    }
    return bottom + (top - bottom) * wz;
  }
}

/** The clump lattice of a species around a square: per Voronoi cell its jittered centre and traits. */
class ClumpGrid {
  declare size: number;
  declare ix: number;
  declare iz: number;
  declare nx: number;
  declare nz: number;
  declare cells: Float64Array;

  constructor(size: number, species: number, x0: number, z0: number, x1: number, z1: number) {
    this.size = size;
    this.ix = Math.floor(x0 / size) - 2;
    this.iz = Math.floor(z0 / size) - 2;
    this.nx = Math.floor(x1 / size) + 3 - this.ix;
    this.nz = Math.floor(z1 / size) + 3 - this.iz;
    const n = this.nx * this.nz;
    // x, z of each centre (in clump cells), then t.x, t.y and t.z (its rank, #340) of its traits.
    this.cells = new Float64Array(n * CLUMP_FIELDS);
    const clumpSalt = speciesSalt(species, SALT_CLUMP);
    const traitSalt = speciesSalt(species, SALT_CLUMP_TRAITS);
    for (let j = 0; j < this.nz; j++) {
      for (let i = 0; i < this.nx; i++) {
        const k = (j * this.nx + i) * CLUMP_FIELDS;
        const [cx, cz] = [this.ix + i, this.iz + j];
        hash(cx, cz, clumpSalt);
        this.cells[k] = cx + H0;
        this.cells[k + 1] = cz + H1;
        hash(cx, cz, traitSalt);
        this.cells[k + 2] = H0;
        this.cells[k + 3] = H1;
        this.cells[k + 4] = H2;
      }
    }
  }
}

// ---------------------------------------------------------------------------------- tiles

const TILE_SPLITS: readonly string[] = ['mainDiagonal', 'antiDiagonal'];
/** Copy either of the two public four-channel formats into packed bytes. */
function channelBytes(bytes: GrassTile['coverage']): Uint8Array {
  if (!bytes.length || typeof bytes[0] === 'number') return Uint8Array.from(bytes as ArrayLike<number>);
  const flat = new Uint8Array(bytes.length * 4);
  for (let i = 0; i < bytes.length; i++) {
    const sample = bytes[i];
    if (typeof sample === 'number' || sample.length !== 4) throw new Error('expected four channels per sample');
    flat.set(sample, i * 4);
  }
  return flat;
}

export function resolveTile(tile: GrassTile): ResolvedTile {
  const n = tile.samples;
  const split = tile.split ?? 'mainDiagonal';
  if (!TILE_SPLITS.includes(split)) throw new Error(`unknown grass tile split ${split}`);
  if (!(Number.isInteger(n) && n >= 2)) throw new Error('a grass tile needs at least 2 samples per side');
  if (!(tile.size > 0)) throw new Error('a grass tile needs a positive size');
  if (tile.heights.length !== n * n) throw new Error('a grass tile needs one height per sample');
  const coverage = channelBytes(tile.coverage);
  const coverageSamples = Math.sqrt(coverage.length / 4);
  const subdivisions = (coverageSamples - 1) / (n - 1);
  if (!Number.isInteger(subdivisions) || subdivisions < 1) {
    throw new Error('coverage must be a square grid subdividing every terrain cell equally');
  }
  const coverage1 = tile.coverage1 && tile.coverage1.length > 0 ? channelBytes(tile.coverage1) : null;
  if (coverage1 && coverage1.length !== coverage.length) throw new Error('species 4 to 7 must use the same coverage grid');
  const scatter = tile.scatter && tile.scatter.length > 0 ? channelBytes(tile.scatter) : null;
  if (scatter && scatter.length !== n * n * 4) throw new Error('a grass tile needs no scatter coverage or one per sample');
  const heights = Float32Array.from(tile.heights);
  let [lo, hi] = [Infinity, -Infinity];
  for (const h of heights) [lo, hi] = [Math.min(lo, h), Math.max(hi, h)];
  const origin: [number, number] = [fround(tile.origin[0]), fround(tile.origin[1])];
  const size = fround(tile.size);
  return {
    origin,
    size,
    samples: n,
    spacing: fround(size / (n - 1)),
    end: [fround(origin[0] + size), fround(origin[1] + size)],
    heights,
    coverage,
    coverageSamples,
    subdivisions,
    coverage1,
    scatter,
    anti: split === 'antiDiagonal',
    lo,
    hi,
  };
}

// The lattice cell a point falls in on a tile, clamped to it, and where in it (`Located`).
let LC = 0;
let LR = 0;
let LFX = 0;
let LFZ = 0;
function locate(t: ResolvedTile, px: number, pz: number) {
  const last = t.samples - 2;
  const lx = (px - t.origin[0]) / t.spacing;
  const lz = (pz - t.origin[1]) / t.spacing;
  LC = clamp(Math.floor(lx), 0, last);
  LR = clamp(Math.floor(lz), 0, last);
  LFX = clamp(lx - LC, 0, 1);
  LFZ = clamp(lz - LR, 0, 1);
}

/** The ground height at the located point, on the lattice's triangles (`GrassTile::height_at`). */
function locatedHeight(t: ResolvedTile) {
  const n = t.samples;
  const k = LR * n + LC;
  const h = t.heights;
  const h00 = h[k];
  const h11 = h[k + n + 1];
  if (t.anti) {
    // From (x + 1, z) to (x, z + 1) (#308).
    if (LFX + LFZ <= 1) return h00 + (h[k + 1] - h00) * LFX + (h[k + n] - h00) * LFZ;
    return h11 + (h[k + n] - h11) * (1 - LFX) + (h[k + 1] - h11) * (1 - LFZ);
  }
  if (LFX >= LFZ) return h00 + (h[k + 1] - h00) * LFX + (h11 - h[k + 1]) * LFZ;
  return h00 + (h11 - h[k + n]) * LFX + (h[k + n] - h00) * LFZ;
}

/** Species `species`' coverage at the located point: 0 to 3 in `coverage`, 4 to 7 in `coverage1` (#591). */
function locatedCoverage(t: ResolvedTile, species: number) {
  const bytes = species < SPECIES_PER_SET ? t.coverage : t.coverage1;
  if (!bytes) return 0;
  const channel = species % SPECIES_PER_SET;
  const scale = t.subdivisions;
  if (scale === 1) return locatedChannel(bytes, channel, t.samples);
  // Keep the terrain location intact for height and slope, including at the far edge.
  const x = LFX * scale;
  const z = LFZ * scale;
  const u = Math.min(Math.floor(x), scale - 1);
  const v = Math.min(Math.floor(z), scale - 1);
  return locatedChannel(bytes, channel, t.coverageSamples, LC * scale + u, LR * scale + v, x - u, z - v);
}

function locatedChannel(c: Uint8Array, channel: number, n: number, col = LC, row = LR, fx = LFX, fz = LFZ) {
  const k = (row * n + col) * 4 + channel;
  const n4 = n * 4;
  const bottom = c[k] / 255 + (c[k + 4] / 255 - c[k] / 255) * fx;
  const top = c[k + n4] / 255 + (c[k + n4 + 4] / 255 - c[k + n4] / 255) * fx;
  return bottom + (top - bottom) * fz;
}

/**
 * The ground and the scatter's coverage at (px, pz) of a tile (render-engine `GrassTile::{height_at,
 * normal_at, scatter_at}`), into `out`: its height, its smooth normal (x, y, z) and scatter channels
 * 0 to 3 (0 without scatter).
 */
export function groundAt(t: ResolvedTile, px: number, pz: number, out: Float64Array): void {
  locate(t, px, pz);
  out[0] = locatedHeight(t);
  const n = t.samples;
  const h = t.heights;
  const k = LR * n + LC;
  const dx = ((h[k + 1] - h[k]) * (1 - LFZ) + (h[k + n + 1] - h[k + n]) * LFZ) / t.spacing;
  const dz = ((h[k + n] - h[k]) * (1 - LFX) + (h[k + n + 1] - h[k + 1]) * LFX) / t.spacing;
  const l = Math.sqrt(dx * dx + 1 + dz * dz);
  out[1] = -dx / l;
  out[2] = 1 / l;
  out[3] = -dz / l;
  for (let c = 0; c < 4; c++) out[4 + c] = t.scatter ? locatedChannel(t.scatter, c, n) : 0;
}

/** A grass species' coverage (channel `species`) at (px, pz) of a tile (`GrassTile::coverage_at`). */
export function coverageAt(t: ResolvedTile, px: number, pz: number, species: number): number {
  locate(t, px, pz);
  return locatedCoverage(t, species);
}

/** The most parts `tileParts` cuts a tile into a side. */
const PARTS_PER_SIDE = 8;
/** The most parts `tileParts` cuts a tile into. */
export const MAX_TILE_PARTS = PARTS_PER_SIDE * PARTS_PER_SIDE;

/**
 * A tile part's key, unique over every part of every tile of a field: the field and its workers
 * name a square by it (#594: keys of 16 parts a tile let a worker place a square on another's
 * lattices).
 */
export const partKey = (tile: number, part: number): number => tile * MAX_TILE_PARTS + part;

/** The tile whose part `key` names (`partKey`). */
export const keyTile = (key: number): number => Math.floor(key / MAX_TILE_PARTS);

/**
 * Cull and choose density and blade LOD on roughly 8 m regions. A large region submits
 * the density of its nearest corner even for blades far outside the view. Bound the
 * worker queue and draw count to 8 × 8 regions per tile. Main and worker use the same
 * whole-cell cuts, including on grids that do not divide evenly.
 */
export function tileParts(t: ResolvedTile): TilePart[] {
  const cells = t.samples - 1;
  const perSide = Math.min(cells, PARTS_PER_SIDE, Math.max(4, Math.ceil(t.size / 8)));
  const cut = (k: number) => Math.floor(k * cells / perSide);
  const n = t.samples;
  const edge = (k: number) => (k === perSide ? t.size : fround(cut(k) * t.spacing));
  const parts: TilePart[] = [];
  for (let j = 0; j < perSide; j++) {
    for (let i = 0; i < perSide; i++) {
      let [lo, hi] = [Infinity, -Infinity];
      const cov: number[] = new Array(MAX_GRASS_SPECIES).fill(0);
      const scatter = [0, 0, 0, 0];
      for (let r = cut(j); r <= cut(j + 1); r++) {
        for (let c = cut(i); c <= cut(i + 1); c++) {
          const k = r * n + c;
          lo = Math.min(lo, t.heights[k]);
          hi = Math.max(hi, t.heights[k]);
          if (t.scatter) for (let s = 0; s < 4; s++) scatter[s] = Math.max(scatter[s], t.scatter[k * 4 + s]);
        }
      }
      const scale = t.subdivisions;
      for (let r = cut(j) * scale; r <= cut(j + 1) * scale; r++) {
        for (let c = cut(i) * scale; c <= cut(i + 1) * scale; c++) {
          const k = r * t.coverageSamples + c;
          for (let s = 0; s < 4; s++) cov[s] = Math.max(cov[s], t.coverage[k * 4 + s]);
          if (t.coverage1) for (let s = 0; s < 4; s++) cov[4 + s] = Math.max(cov[4 + s], t.coverage1[k * 4 + s]);
        }
      }
      parts.push({
        min: [fround(t.origin[0] + edge(i)), fround(t.origin[1] + edge(j))],
        max: [fround(t.origin[0] + edge(i + 1)), fround(t.origin[1] + edge(j + 1))],
        lo,
        hi,
        maxCoverage: cov,
        maxScatter: scatter,
      });
    }
  }
  return parts;
}

// ------------------------------------------------------------------------------- placement

/** A species as the placement and the shader read it, clamped like render-engine's uniform. */
export function speciesParams(s: Partial<GrassSpeciesParams>, index: number) {
  const r = resolveSpecies(s);
  return {
    index,
    raw: r,
    cell: fround(1 / fround(Math.sqrt(fround(Math.max(r.density, 1e-3))))),
    h0: r.height[0],
    h1: Math.max(r.height[1], r.height[0]),
    lean: r.lean,
    clumpSize: Math.max(r.clumpSize, 0.01),
    clumping: clamp(r.clumping, 0, 1),
    coverClumping: clamp(r.coverClumping, 0, 1),
    edgeNoise: clamp(r.edgeNoise, 0, 1),
    dryness: clamp(r.dryness, 0, 1),
    variation: clamp(r.variation, 0, 1),
    salts: {
      candidate: speciesSalt(index, SALT_CANDIDATE),
      blade: speciesSalt(index, SALT_BLADE),
      edge: speciesSalt(index, SALT_EDGE),
      patch: speciesSalt(index, SALT_PATCH),
      dry: speciesSalt(index, SALT_DRY),
      field: speciesSalt(index, SALT_FIELD),
    },
  };
}

// The fields of a placed candidate, as `Candidates` keeps them.
const F_X = 0;
const F_Y = 1;
const F_Z = 2;
const F_RANK = 3;
const F_COVER = 4; // coverage × tuft: the threshold before the distance's share
const F_HEIGHT = 5;
const F_FACING_X = 6;
const F_FACING_Z = 7;
const F_LEAN = 8;
const F_TONE = 9;
const F_BLADE = 10; // the blade's own brightness
const F_DRY = 11;
const F_GROUND_X = 12;
const F_GROUND_Z = 13;
const F_UX = 14; // the wind's phase and frequencies: u.x, b.x, b.z
const F_BX = 15;
const F_BZ = 16;
const F_SPECIES = 17;
const F_CELL_X = 18;
const F_CELL_Z = 19;
// The canopy (#341): its clump's top (over 1.6 times the species' tallest blade) and how far out
// in the clump (squared, at most 1).
const F_TOP = 20;
const F_EDGE = 21;
const FIELDS = 22;

/** A growable list of placed candidates. */
export class Candidates {
  count = 0;
  data = new Float64Array(FIELDS * 256);

  push(): number {
    if ((this.count + 1) * FIELDS > this.data.length) {
      const grown = new Float64Array(this.data.length * 2);
      grown.set(this.data);
      this.data = grown;
    }
    return this.count++ * FIELDS;
  }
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
export function placeSquare(
  t: ResolvedTile,
  square: GrassSquare,
  sp: SpeciesParams,
  memo: SquareMemo,
  tLo: number,
  tHi: number,
  out: Candidates,
  at: PlaceCursor,
  deadline = Infinity,
): boolean {
  const x0 = square.min[0];
  const z0 = square.min[1];
  const x1 = square.max[0];
  const z1 = square.max[1];
  const c = sp.cell;
  const cx0 = Math.floor(x0 / c);
  const cz0 = Math.floor(z0 / c);
  const cx1 = Math.floor(x1 / c);
  const cz1 = Math.floor(z1 / c);
  const noise = memo.noise;
  const clumps = memo.clumps;
  const centres = clumps.cells;
  const s = sp.salts;
  const clumpSize = sp.clumpSize;
  const clumping = sp.clumping;
  const en = sp.edgeNoise;
  const n = t.samples;
  const h = t.heights;
  let tested = 0;
  const tuftLow = 1 - 0.5 * clumping;
  const clumpShare = sp.coverClumping;
  for (let level = at.level; level < GRASS_LEVELS; level++, at.row = null) {
    // A share of at most tHi needs a rank of at most tHi.
    if (!(levelFloor(level) < tHi)) continue;
    const block = 2 ** level;
    const bx0 = Math.floor(cx0 / block);
    const bz0 = Math.floor(cz0 / block);
    const bx1 = Math.floor(cx1 / block);
    const bz1 = Math.floor(cz1 / block);
    for (let bz = at.row ?? bz0; bz <= bz1; bz++) {
      // At least a row a call, so every call gets on.
      if (tested > 0 && performance.now() > deadline) {
        at.level = level;
        at.row = bz;
        at.tested += tested;
        return false;
      }
      for (let bx = bx0; bx <= bx1; bx++) {
        // `LevelBlocks::cell`: a corner of a higher level belongs to that level.
        if (level < TOP && (bx & 1) === 0 && (bz & 1) === 0) continue;
        const cellX = bx * block;
        const cellZ = bz * block;
        tested++;
        hash(cellX, cellZ, s.candidate);
        const ux = H0;
        const uz = H2;
        const g = rank(level, uz);
        if (!(g <= tHi)) continue;
        const px = fround(fround(cellX + ux * block) * c);
        const pz = fround(fround(cellZ + H1 * block) * c);
        if (px < x0 || pz < z0 || px >= x1 || pz >= z1) continue;
        locate(t, px, pz);
        let cov = locatedCoverage(t, sp.index);
        if (cov <= 0) continue;
        // Its share's bounds from the coverage alone (any edge noise, any clump, any tuft): outside
        // the band, it is not placed (above) or placed already (below). A clump the coverage keeps
        // keeps every blade (#340) unless the coverage is surely none; one it drops keeps none
        // unless the coverage is surely full.
        const spread = (cov - 0.5) * (1 + 2 * en) + 0.5;
        const covHi = clamp(spread + 0.5 * en, 0, 1);
        const covLo = clamp(spread - 0.5 * en, 0, 1);
        if (g > (covHi + ((covHi > 0 ? 1 : 0) - covHi) * clumpShare) * tHi) continue;
        if (g <= (covLo + ((covLo >= 1 ? 1 : 0) - covLo) * clumpShare) * tuftLow * tLo) continue;
        // Noise breaks up the coverage's transitions without moving full or empty ground.
        const edge = noise.edge.at(px, pz);
        cov = clamp((cov - 0.5) * (1 + 2 * en) + 0.5 + en * (edge - 0.5), 0, 1);
        // The clump: the nearest of the 3 × 3 jittered centres around the clump cell.
        const qx = px / clumpSize;
        const qz = pz / clumpSize;
        const qcx = Math.floor(qx);
        const qcz = Math.floor(qz);
        let best = Infinity;
        let bestK = 0;
        for (let dz = -1; dz <= 1; dz++) {
          const row = (qcz + dz - clumps.iz) * clumps.nx - clumps.ix;
          for (let dx = -1; dx <= 1; dx++) {
            const k = (row + qcx + dx) * CLUMP_FIELDS;
            const ex = qx - centres[k];
            const ez = qz - centres[k + 1];
            const d = ex * ex + ez * ez;
            if (d < best) {
              best = d;
              bestK = k;
            }
          }
        }
        const edgeShare = Math.min(best, 1);
        const cover = clumpCover(cov, centres[bestK + 4], best, clumpShare) * (1 - 0.5 * clumping * edgeShare);
        // Its share: an eye keeps it where the distance keeps that share of the blades (the
        // threshold, coverage × tuft × share, is at least its rank). Over 1, none does.
        const share = g / cover;
        if (!(share > tLo && share <= tHi)) continue;
        hash(cellX, cellZ, s.blade);
        const bx_ = H0;
        const by_ = H1;
        const bz_ = H2;
        const tx = centres[bestK + 2];
        const ty = centres[bestK + 3];
        const heightShare = bx_ + (tx - bx_) * clumping;
        const profile = 1 - 0.45 * clumping * edgeShare;
        const patch = noise.patch.at(px, pz);
        // Clumps differ in height (#341); the canopy's top is its clump's centre.
        const scale = (1 + 0.8 * clumping * (tx - 0.5)) * (0.55 + 0.45 * cov) * (1 + sp.variation * (patch - 0.5));
        const height = (sp.h0 + (sp.h1 - sp.h0) * heightShare) * profile * scale;
        const top = (sp.h0 + (sp.h1 - sp.h0) * (0.75 + (tx - 0.75) * clumping)) * scale;
        // Facing: the blade's own direction, turned out of its clump.
        const angle = by_ * TAU;
        const ox = Math.cos(angle);
        const oz = Math.sin(angle);
        let rx = qx - centres[bestK];
        let rz = qz - centres[bestK + 1];
        const rl = Math.sqrt(rx * rx + rz * rz);
        if (rl > 0) {
          rx /= rl;
          rz /= rl;
        } else {
          rx = ox;
          rz = oz;
        }
        let fx = ox + (rx - ox) * 0.7 * clumping;
        let fz = oz + (rz - oz) * 0.7 * clumping;
        const fl = Math.sqrt(fx * fx + fz * fz);
        if (fl > 1e-6) {
          fx /= fl;
          fz /= fl;
        } else {
          fx = ox;
          fz = oz;
        }
        const lean = sp.lean * (0.4 + 0.8 * bz_) * (1 + 0.6 * clumping * edgeShare);
        const dry = smoothstep(0.85 - 0.6 * sp.dryness, 1.15 - 0.6 * sp.dryness, noise.dry.at(px, pz));
        const field = noise.field.at(px, pz);
        const tone = clamp(0.5 + 0.8 * (ty - 0.5) + 1.2 * (patch - 0.5) + 1.0 * (field - 0.5), 0, 1);
        // The ground: its height and smooth normal (`GrassTile::normal_at`).
        const y = locatedHeight(t);
        const k = LR * n + LC;
        const h00 = h[k];
        const h10 = h[k + 1];
        const h01 = h[k + n];
        const h11 = h[k + n + 1];
        const gdx = ((h10 - h00) * (1 - LFZ) + (h11 - h01) * LFZ) / t.spacing;
        const gdz = ((h01 - h00) * (1 - LFX) + (h11 - h10) * LFX) / t.spacing;
        const gl = Math.sqrt(gdx * gdx + 1 + gdz * gdz);
        const o = out.push();
        const d = out.data;
        d[o + F_X] = px;
        d[o + F_Y] = y;
        d[o + F_Z] = pz;
        d[o + F_RANK] = g;
        d[o + F_COVER] = cover;
        d[o + F_HEIGHT] = height;
        d[o + F_FACING_X] = fx;
        d[o + F_FACING_Z] = fz;
        d[o + F_LEAN] = lean;
        d[o + F_TONE] = tone;
        d[o + F_BLADE] = bx_;
        d[o + F_DRY] = dry;
        d[o + F_GROUND_X] = -gdx / gl;
        d[o + F_GROUND_Z] = -gdz / gl;
        d[o + F_UX] = ux;
        d[o + F_BX] = bx_;
        d[o + F_BZ] = bz_;
        d[o + F_SPECIES] = sp.index;
        d[o + F_CELL_X] = cellX;
        d[o + F_CELL_Z] = cellZ;
        d[o + F_TOP] = top / (1.6 * sp.h1);
        d[o + F_EDGE] = edgeShare;
      }
    }
  }
  at.level = GRASS_LEVELS;
  at.tested += tested;
  return true;
}

/** The lattices a square's placement reads for species `sp`, kept with the square. */
export function squareMemo(square: GrassSquare, sp: SpeciesParams) {
  const [x0, z0] = square.min;
  const [x1, z1] = square.max;
  const grid = (scale: number, salt: number) => new NoiseGrid(scale, salt, x0, z0, x1, z1);
  return {
    noise: {
      edge: grid(1.3, sp.salts.edge),
      patch: grid(5.5, sp.salts.patch),
      dry: grid(9, sp.salts.dry),
      field: grid(23, sp.salts.field),
    },
    clumps: new ClumpGrid(sp.clumpSize, sp.index, x0, z0, x1, z1),
  };
}

/** How far the box `[x0, x1] × [y0, y1] × [z0, z1]`'s nearest point is from the eye `(ex, ey, ez)`. */
export function boxDistance(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, ex: number, ey: number, ez: number): number {
  const dx = ex < x0 ? x0 - ex : ex > x1 ? ex - x1 : 0;
  const dy = ey < y0 ? y0 - ey : ey > y1 ? ey - y1 : 0;
  const dz = ez < z0 ? z0 - ez : ez > z1 ? ez - z1 : 0;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Whether a box is at least partly inside each of the six planes `p` (nx, ny, nz, d each). */
export function boxIn(p: ArrayLike<number>, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean {
  for (let i = 0; i < 24; i += 4) {
    const nx = p[i];
    const ny = p[i + 1];
    const nz = p[i + 2];
    if (nx * (nx >= 0 ? x1 : x0) + ny * (ny >= 0 ? y1 : y0) + nz * (nz >= 0 ? z1 : z0) + p[i + 3] < 0) return false;
  }
  return true;
}

/**
 * Every blade of `tile` that `view` keeps with the eye at `eye` (`[x, y, z]`), ignoring the
 * frustum: render-engine's `grass::place` (its CPU reference), with `{ species, cell: [x, z],
 * root: [x, y, z], rank, threshold, height, drawnHeight, facing: [x, z], lean, tone, bladeValue,
 * dryness, cover, canopyTop, clumpEdge }` per blade. For tests and for consumers that need the
 * blades (to keep them out of a footprint, say).
 */
export function placeGrass(
  tile: GrassTile,
  species: readonly Partial<GrassSpeciesParams>[],
  view: GrassViewParams,
  eye: readonly [number, number, number],
): GrassBlade[] {
  const t = resolveTile(tile);
  const blades: GrassBlade[] = [];
  const square = { min: t.origin, max: t.end };
  species.slice(0, MAX_GRASS_SPECIES).forEach((s, k) => {
    const sp = speciesParams(s, k);
    const nearest = boxDistance(t.origin[0], t.lo, t.origin[1], t.end[0], t.hi + sp.raw.height[1], t.end[1], ...eye);
    // A blade is kept where the distance's share of blades is at least its own share: at most
    // the share at the tile's nearest point.
    const most = grassDistanceDensity(view, nearest);
    if (firstLevel(most) < 0) return;
    const out = new Candidates();
    placeSquare(t, square, sp, squareMemo(square, sp), -1, most, out, { level: 0, row: null, tested: 0 });
    const d = out.data;
    for (let i = 0; i < out.count; i++) {
      const o = i * FIELDS;
      const distance = Math.hypot(d[o + F_X] - eye[0], d[o + F_Y] - eye[1], d[o + F_Z] - eye[2]);
      const threshold = d[o + F_COVER] * grassDistanceDensity(view, distance);
      const g = d[o + F_RANK];
      if (g > threshold) continue;
      const fade = 1 - smoothstep(0.75 * view.distance, view.distance, distance);
      const grow = smoothstep(0, 1, (threshold - g) / Math.max(0.25 * threshold, 1e-12));
      const drawnHeight = d[o + F_HEIGHT] * grow * (0.35 + 0.65 * fade);
      if (drawnHeight < 0.004) continue;
      blades.push({
        species: k,
        cell: [d[o + F_CELL_X], d[o + F_CELL_Z]],
        root: [d[o + F_X], d[o + F_Y], d[o + F_Z]],
        rank: g,
        threshold,
        height: d[o + F_HEIGHT],
        drawnHeight,
        facing: [d[o + F_FACING_X], d[o + F_FACING_Z]],
        lean: d[o + F_LEAN],
        tone: d[o + F_TONE],
        bladeValue: d[o + F_BLADE],
        dryness: d[o + F_DRY],
        cover: d[o + F_COVER],
        canopyTop: d[o + F_TOP] * 1.6 * sp.h1,
        clumpEdge: d[o + F_EDGE],
      });
    }
  });
  return blades;
}

// ---------------------------------------------------------------------------------- packing

// The blade's stored shape, 36 bytes: root and share (rank over cover × tuft; f32 ×4, the share's
// sign bit, never set by a share, the species' third bit, #591, so species 0 to 3 keep their
// bytes); then u32 words: the canopy (#341, `canopyWord`) and full height (unorm16 of
// HEIGHT_RANGE m), facing (snorm16 ×2), ground normal x, z (snorm16 ×2), traits (species' low 2
// bits, tone 7, blade value 7, dryness 6, lean 10 of π); the wind's u.x (10 bits), b.x (11) and
// b.z (11). `grassVertex` reads it; `bladeShare` reads a share back.
export const HEIGHT_RANGE = 16;

const unorm16 = (v: number) => Math.round(clamp(v, 0, 1) * 65535);
const snorm16 = (v: number) => Math.round(clamp(v, -1, 1) * 32767) & 0xffff;
const quantize = (v: number, bits: number) => Math.min(Math.floor(v * 2 ** bits), 2 ** bits - 1);
// A rank's f32 bits, and how many candidates one placing may sort (keys stay below 2^53).
const RANK_F32 = new Float32Array(1);
const RANK_BITS = new Uint32Array(RANK_F32.buffer);
const INDEX_RANGE = 2 ** 22;
let keyScratch = new Float64Array(0);

/**
 * Packs the candidates of `out` as blades `first…` of `root` (4 floats a blade), `data` (4 words)
 * and `wind` (1 word), in the order of their share: one placing's band, appended after a square's
 * blades of lower share, keeps them sorted. Sorted as numbers, each key the share's f32 bits
 * (ordered like the shares, which are not negative) above its index.
 */
export function packCandidates(out: Candidates, root: Float32Array, data: Uint32Array, wind: Uint32Array, first: number): void {
  const d = out.data;
  if (keyScratch.length < out.count) keyScratch = new Float64Array(out.count * 2);
  const keys = keyScratch.subarray(0, out.count);
  for (let i = 0; i < out.count; i++) {
    RANK_F32[0] = d[i * FIELDS + F_RANK] / d[i * FIELDS + F_COVER];
    keys[i] = RANK_BITS[0] * INDEX_RANGE + i;
  }
  keys.sort();
  for (let i = 0; i < out.count; i++) packBlade(d, (keys[i] % INDEX_RANGE) * FIELDS, root, data, wind, first + i);
}

/**
 * The canopy a blade stands in (#341, render-engine `grass_place.wgsl`'s `canopy_word`): its cover
 * (6 bits), its clump's top over 1.6 times the species' tallest blade (6) and how far out in the
 * clump (4), rounded.
 */
const canopyWord = (cover: number, top: number, edge: number) =>
  Math.floor(clamp(cover, 0, 1) * 63 + 0.5) | (Math.floor(clamp(top, 0, 1) * 63 + 0.5) << 6) | (Math.floor(clamp(edge, 0, 1) * 15 + 0.5) << 12);

/** The share of packed blade `i` of `root` (its sign is the species' third bit, #591). */
export const bladeShare = (root: ArrayLike<number>, i: number): number => Math.abs(root[i * 4 + 3]);

/** Packs the candidate at `o` of `d` as blade `i` (see `packCandidates`). */
function packBlade(d: Float64Array, o: number, r: Float32Array, w: Uint32Array, wind: Uint32Array, i: number) {
  r[i * 4] = d[o + F_X];
  r[i * 4 + 1] = d[o + F_Y];
  r[i * 4 + 2] = d[o + F_Z];
  const share = d[o + F_RANK] / d[o + F_COVER];
  r[i * 4 + 3] = d[o + F_SPECIES] >= SPECIES_PER_SET ? -share : share;
  w[i * 4] = (canopyWord(d[o + F_COVER], d[o + F_TOP], d[o + F_EDGE]) | (unorm16(d[o + F_HEIGHT] / HEIGHT_RANGE) << 16)) >>> 0;
  w[i * 4 + 1] = (snorm16(d[o + F_FACING_X]) | (snorm16(d[o + F_FACING_Z]) << 16)) >>> 0;
  w[i * 4 + 2] = (snorm16(d[o + F_GROUND_X]) | (snorm16(d[o + F_GROUND_Z]) << 16)) >>> 0;
  // render-engine's traits (truncated like its `u32(x · 127)`), and the lean.
  const lean = Math.round(clamp(d[o + F_LEAN] / Math.PI, 0, 1) * 1023);
  w[i * 4 + 3] =
    ((d[o + F_SPECIES] & 3) |
      ((Math.trunc(d[o + F_TONE] * 127) & 127) << 2) |
      ((Math.trunc(d[o + F_BLADE] * 127) & 127) << 9) |
      ((Math.trunc(d[o + F_DRY] * 63) & 63) << 16) |
      (lean << 22)) >>>
    0;
  wind[i] = (quantize(d[o + F_UX], 10) | (quantize(d[o + F_BX], 11) << 10) | (quantize(d[o + F_BZ], 11) << 21)) >>> 0;
}

/**
 * The blades a square needs placed next: its candidates of share in `(from, to]` for each species
 * of `species` (`speciesParams`) that grows on `part` (`{ min, max, maxCoverage }` of tile `t`),
 * their lattices kept in `memo` (by species index), packed in share order. What a placement worker
 * runs per job, start to end.
 */
export function placeBand(
  t: ResolvedTile,
  part: TilePart,
  species: readonly SpeciesParams[],
  memo: (SquareMemo | undefined)[],
  from: number,
  to: number,
  out: Candidates,
): PlacedBand {
  out.count = 0;
  const at: PlaceCursor = { level: 0, row: null, tested: 0 };
  for (const sp of species) {
    if (part.maxCoverage[sp.index] === 0) continue;
    memo[sp.index] ??= squareMemo(part, sp);
    at.level = 0;
    at.row = null;
    placeSquare(t, part, sp, memo[sp.index]!, from, to, out, at);
  }
  const root = new Float32Array(out.count * 4);
  const data = new Uint32Array(out.count * 4);
  const wind = new Uint32Array(out.count);
  packCandidates(out, root, data, wind, 0);
  return { count: out.count, tested: at.tested, root, data, wind };
}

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
