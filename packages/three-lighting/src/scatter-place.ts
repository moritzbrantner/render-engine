// The grass scatter's placement on WebGL 2 (render-engine `grass::scatter`, #368; here #369): small
// kit meshes (flowers, ferns, stones) through the grass field, on the same nested global lattice
// as the blades, in drifts. What does not depend on three.js, shared by `GrassField` (grass.js),
// its placement workers (grass-worker.js) and the reference `placeScatter`. Plain data in and typed
// arrays out, so a module worker can import it without an import map.
//
// As for the blades, the placement splits at the eye: per 8 m square, what does not depend on it
// (the candidate's cell, coverage, drift, the grass's lushness, its rank over that cover, its
// placement and tint) is placed once and kept in the order of that share (`placePlantBand`); per
// frame, what does (the distance's share, each plant's dither fade, its level and cross-fade) is a
// few operations a kept plant (`plantDraws`).

import type { GrassSpeciesParams, GrassTile, GrassViewParams, ResolvedTile, TilePart } from './grass-place.js';
import { boxDistance, clamp, clumpCover, coverageAt, GrassSpecies, groundAt, hashInto, hashX, levelFloor, MAX_GRASS_SPECIES, rank, resolveTile, smoothstep, speciesSalt } from './grass-place.js';

/** How many scatter species a field has at most (render-engine `MAX_SCATTER_SPECIES`). */
export const MAX_SCATTER_SPECIES: 16 = 16;
/** How many scatter coverage channels a tile has (`GrassTile.scatter`). */
export const SCATTER_CHANNELS: 4 = 4;
/** How many levels of detail a scatter species has at most. */
export const MAX_SCATTER_LEVELS: 4 = 4;
/** How many parts (meshes with their materials) a level has at most. */
export const MAX_SCATTER_PARTS: 8 = 8;

// Hash salts (render-engine `grass::salt`): the grass's streams the lushness reads, and the
// scatter's own.
const SALT_CANDIDATE = 0x1b873593;
const SALT_CLUMP = 0x297a2d39;
const SALT_CLUMP_TRAITS = 0x6eed0e9d;
const SALT_EDGE = 0x5bd1e995;
const SALT_SCATTER = 0x85ebca6b;
const SALT_DRIFT = 0xc2b2ae35;
const SALT_DRIFT_TRAITS = 0x7feb352d;
const SALT_PLANT = 0x846ca68b;
const SALT_TILT = 0x9e3779b1;

const TAU = 2 * Math.PI;
const fround = Math.fround;
const LEVELS = 5;

/** A level of a scatter species as the placement reads it: its switch distance, or an object with one. */
export type ScatterLevelLike = number | { readonly distance: number };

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
export const ScatterSpecies = Object.freeze({
  flowers<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L> {
    return {
      levels,
      density,
      channel: 0,
      coverage: 1,
      driftSize: 7,
      drifting: 0.8,
      grass: 0,
      lushness: 0.6,
      scale: [0.8, 1.2],
      sink: 0,
      align: 0.2,
      tilt: 0.08,
      tint: [1, 1, 1],
      variation: 0.3,
      near: 24,
      distance: 60,
    };
  },
  ferns<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L> {
    return {
      ...ScatterSpecies.flowers(levels, density),
      driftSize: 5,
      drifting: 0.7,
      grass: null,
      lushness: 0,
      align: 0.35,
      tilt: 0.12,
      variation: 0.35,
      near: 20,
      distance: 55,
    };
  },
  stones<L>(levels: readonly L[], density: number): ScatterSpeciesParams<L> {
    return {
      ...ScatterSpecies.flowers(levels, density),
      driftSize: 4,
      drifting: 0.4,
      grass: null,
      lushness: 0,
      scale: [0.6, 1.3],
      sink: 0.02,
      align: 0.9,
      tilt: 0.15,
      variation: 0.25,
      near: 30,
      distance: 70,
    };
  },
});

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
  salts: { candidate: number; drift: number; driftTraits: number; plant: number; tilt: number };
}

/** A scatter species' salt for `stream` (render-engine `scatter_salt`). */
const scatterSalt = (species: number, stream: number) => Math.imul(species + 1, SALT_SCATTER) ^ stream;

/**
 * A scatter species resolved for the placement, its index `index`, among `grassCount` grass
 * species (a `grass` past them is ignored, as render-engine ignores it).
 */
export function scatterParams(s: ScatterSpeciesParams<ScatterLevelLike>, index: number, grassCount: number): ScatterParams {
  if (s.levels.length < 1 || s.levels.length > MAX_SCATTER_LEVELS) throw new Error(`a scatter species has 1 to ${MAX_SCATTER_LEVELS} levels`);
  const g = s.grass;
  return {
    index,
    cell: fround(1 / fround(Math.sqrt(fround(Math.max(s.density, 1e-4))))),
    channel: (s.channel >>> 0) % SCATTER_CHANNELS,
    coverage: clamp(s.coverage, 0, 1),
    driftSize: fround(Math.max(s.driftSize, 0.01)),
    byDrifts: Math.min(2 * clamp(s.drifting, 0, 1), 1),
    grass: g !== null && g !== undefined && g >= 0 && g < Math.min(grassCount, MAX_GRASS_SPECIES) ? g : -1,
    lushness: clamp(s.lushness, 0, 1),
    scale: [s.scale[0], s.scale[1]],
    sink: s.sink,
    align: clamp(s.align, 0, 1),
    tilt: s.tilt,
    tint: [s.tint[0], s.tint[1], s.tint[2]],
    variation: s.variation,
    near: Math.max(s.near, 0.01),
    distance: s.distance,
    levels: s.levels.map((l) => (typeof l === 'number' ? l : l.distance)),
    salts: {
      candidate: scatterSalt(index, SALT_CANDIDATE),
      drift: scatterSalt(index, SALT_DRIFT),
      driftTraits: scatterSalt(index, SALT_DRIFT_TRAITS),
      plant: scatterSalt(index, SALT_PLANT),
      tilt: scatterSalt(index, SALT_TILT),
    },
  };
}

/** The grass species the lushness reads, resolved (MEADOW's defaults filled in). */
export function lushGrass(grass: readonly Partial<GrassSpeciesParams>[]): GrassSpeciesParams[] {
  return grass.slice(0, MAX_GRASS_SPECIES).map((s) => ({ ...GrassSpecies.MEADOW, ...s }));
}

// --------------------------------------------------------------------------------- placement

// A placed plant's fields (`PLANT_FIELDS` floats): where it stands, its rank, cover and share (rank
// over cover: a frame keeps it where the distance's share is at least that), its model matrix's
// axes and translation, its tint, species and cell.
export const P_X = 0;
export const P_Y = 1;
export const P_Z = 2;
export const P_RANK = 3;
export const P_COVER = 4;
export const P_SHARE = 5;
/** Its model matrix: x, y and z axes (scaled), then its origin; 12 floats. */
export const P_MATRIX = 6;
export const P_TINT = 18;
export const P_SPECIES = 21;
export const P_CELL_X = 22;
export const P_CELL_Z = 23;
export const PLANT_FIELDS = 24;

/** A growable list of placed plants. */
export class Plants {
  count = 0;
  data = new Float64Array(PLANT_FIELDS * 64);

  push(): number {
    if ((this.count + 1) * PLANT_FIELDS > this.data.length) {
      const grown = new Float64Array(this.data.length * 2);
      grown.set(this.data);
      this.data = grown;
    }
    return this.count++ * PLANT_FIELDS;
  }
}

const H = new Float64Array(3);
const GROUND = new Float64Array(8);

// The nearest of the 3 × 3 jittered centres around q's lattice cell (render-engine `voronoi`):
// its squared distance and cell, in f32 like render-engine.
let VD = 0;
let VX = 0;
let VZ = 0;
function voronoi(qx: number, qz: number, salt: number) {
  const cx = Math.floor(qx);
  const cz = Math.floor(qz);
  VD = Infinity;
  for (let dz = -1; dz <= 1; dz++) {
    for (let dx = -1; dx <= 1; dx++) {
      const kx = cx + dx;
      const kz = cz + dz;
      hashInto(H, kx, kz, salt);
      const ex = fround(qx - fround(kx + H[0]));
      const ez = fround(qz - fround(kz + H[1]));
      const d = fround(fround(ex * ex) + fround(ez * ez));
      if (d < VD) {
        VD = d;
        VX = kx;
        VZ = kz;
      }
    }
  }
}

/** Value noise at (x, z) (render-engine `wind::noise`). */
function valueNoise(x: number, z: number, salt: number) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const wx = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const wz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const a = hashX(ix, iz, salt);
  const b = hashX(ix + 1, iz, salt);
  const c = hashX(ix, iz + 1, salt);
  const d = hashX(ix + 1, iz + 1, salt);
  const bottom = a + (b - a) * wx;
  return bottom + (c + (d - c) * wx - bottom) * wz;
}

/**
 * How lush grass species `g` (`gs`) grows at (px, pz) of tile `t` (render-engine `lushness`):
 * the share of blades its coverage and clumps keep there times twice a smooth step of its clump's
 * height trait, about 1 on average where it is full.
 */
function lushness(t: ResolvedTile, gs: GrassSpeciesParams, g: number, px: number, pz: number) {
  let cov = coverageAt(t, px, pz, g);
  if (cov <= 0) return 0;
  const en = gs.edgeNoise;
  const edge = valueNoise(fround(px / fround(1.3)), fround(pz / fround(1.3)), speciesSalt(g, SALT_EDGE));
  cov = clamp((cov - 0.5) * (1 + 2 * en) + 0.5 + en * (edge - 0.5), 0, 1);
  const size = fround(gs.clumpSize);
  voronoi(fround(px / size), fround(pz / size), speciesSalt(g, SALT_CLUMP));
  const d2 = VD;
  hashInto(H, VX, VZ, speciesSalt(g, SALT_CLUMP_TRAITS));
  const tuft = 1 - 0.5 * gs.clumping * Math.min(d2, 1);
  return clumpCover(cov, H[2], d2, clamp(gs.coverClumping, 0, 1)) * tuft * 2 * smoothstep(0.2, 0.8, H[0]);
}

/**
 * Places scatter species `sp`'s candidates in `square` (`{ min, max }` of tile `t`) whose share
 * (rank over cover) is in `(from, to]`, appending them to `out` (render-engine `grass::scatter`'s
 * `candidate`, without the eye); `grass` are the field's grass species (`lushGrass`). Returns the
 * candidates tested.
 */
export function placeScatterSquare(
  t: ResolvedTile,
  square: { readonly min: readonly [number, number]; readonly max: readonly [number, number] },
  sp: ScatterParams,
  grass: readonly GrassSpeciesParams[],
  from: number,
  to: number,
  out: Plants,
): number {
  const [x0, z0] = square.min;
  const [x1, z1] = square.max;
  const c = sp.cell;
  const cx0 = Math.floor(x0 / c);
  const cz0 = Math.floor(z0 / c);
  const cx1 = Math.floor(x1 / c);
  const cz1 = Math.floor(z1 / c);
  const s = sp.salts;
  let tested = 0;
  for (let level = 0; level < LEVELS; level++) {
    // A share of at most `to` needs a rank of at most `to`.
    if (!(levelFloor(level) < to)) continue;
    const block = 2 ** level;
    const bx0 = Math.floor(cx0 / block);
    const bz0 = Math.floor(cz0 / block);
    const bx1 = Math.floor(cx1 / block);
    const bz1 = Math.floor(cz1 / block);
    for (let bz = bz0; bz <= bz1; bz++) {
      for (let bx = bx0; bx <= bx1; bx++) {
        // `LevelBlocks::cell`: a corner of a higher level belongs to that level.
        if (level < LEVELS - 1 && (bx & 1) === 0 && (bz & 1) === 0) continue;
        const cellX = bx * block;
        const cellZ = bz * block;
        tested++;
        hashInto(H, cellX, cellZ, s.candidate);
        const g = rank(level, H[2]);
        if (!(g <= to)) continue;
        const px = fround(fround(cellX + H[0] * block) * c);
        const pz = fround(fround(cellZ + H[1] * block) * c);
        if (px < x0 || pz < z0 || px >= x1 || pz >= z1) continue;
        groundAt(t, px, pz, GROUND);
        const cov = GROUND[4 + sp.channel] * sp.coverage;
        if (cov <= 0) continue;
        // Drifts: coverage picks whole drifts, from their centres out (#340's clumps).
        voronoi(fround(px / sp.driftSize), fround(pz / sp.driftSize), s.drift);
        const d2 = VD;
        hashInto(H, VX, VZ, s.driftTraits);
        const driftWarmth = H[0];
        let cover = clumpCover(cov, H[2], d2, sp.byDrifts);
        if (sp.grass >= 0) cover *= 1 + sp.lushness * (lushness(t, grass[sp.grass], sp.grass, px, pz) - 1);
        cover = clamp(cover, 0, 1);
        if (!(cover > 0)) continue;
        const share = g / cover;
        if (!(share > from && share <= to)) continue;
        const o = out.push();
        writePlant(out.data, o, sp, cellX, cellZ, px, pz, g, cover, share, driftWarmth);
      }
    }
  }
  return tested;
}

/** Writes a kept candidate's placement at `o` (render-engine `candidate`'s second half); GROUND holds its ground. */
function writePlant(d: Float64Array, o: number, sp: ScatterParams, cellX: number, cellZ: number, px: number, pz: number, g: number, cover: number, share: number, warmth: number) {
  const gy = GROUND[0];
  hashInto(H, cellX, cellZ, sp.salts.plant);
  const yaw = H[0] * TAU;
  const scale = sp.scale[0] + (sp.scale[1] - sp.scale[0]) * H[1];
  hashInto(H, cellX, cellZ, sp.salts.tilt);
  const lean = sp.tilt * H[0];
  const towards = H[1] * TAU;
  const w = H[2];
  // Up: the ground's normal by `align`, leaned towards `towards`.
  const a = sp.align;
  const sl = Math.sin(lean);
  let ux = GROUND[1] * a + sl * Math.cos(towards);
  let uy = 1 + (GROUND[2] - 1) * a;
  let uz = GROUND[3] * a + sl * Math.sin(towards);
  const ul = Math.hypot(ux, uy, uz);
  ux /= ul;
  uy /= ul;
  uz /= ul;
  // basis(up) (+y to up the shortest way) × a turn about y, scaled.
  const k = 1 / (1 + uy);
  const b0x = 1 - k * ux * ux;
  const b0y = -ux;
  const b0z = -k * ux * uz;
  const b2x = -k * ux * uz;
  const b2y = -uz;
  const b2z = 1 - k * uz * uz;
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const m = P_MATRIX;
  d[o + m] = (b0x * cy - b2x * sy) * scale;
  d[o + m + 1] = (b0y * cy - b2y * sy) * scale;
  d[o + m + 2] = (b0z * cy - b2z * sy) * scale;
  d[o + m + 3] = ux * scale;
  d[o + m + 4] = uy * scale;
  d[o + m + 5] = uz * scale;
  d[o + m + 6] = (b0x * sy + b2x * cy) * scale;
  d[o + m + 7] = (b0y * sy + b2y * cy) * scale;
  d[o + m + 8] = (b0z * sy + b2z * cy) * scale;
  const sunk = sp.sink * scale;
  d[o + m + 9] = px - ux * sunk;
  d[o + m + 10] = gy - uy * sunk;
  d[o + m + 11] = pz - uz * sunk;
  const bright = 1 + 0.3 * sp.variation * (2 * w - 1);
  const warm = sp.variation * (warmth - 0.5);
  d[o + P_TINT] = sp.tint[0] * bright * (1 + 0.1 * warm);
  d[o + P_TINT + 1] = sp.tint[1] * bright;
  d[o + P_TINT + 2] = sp.tint[2] * bright * (1 - 0.12 * warm);
  d[o + P_X] = px;
  d[o + P_Y] = gy;
  d[o + P_Z] = pz;
  d[o + P_RANK] = g;
  d[o + P_COVER] = cover;
  d[o + P_SHARE] = share;
  d[o + P_SPECIES] = sp.index;
  d[o + P_CELL_X] = cellX;
  d[o + P_CELL_Z] = cellZ;
}

/** A placed band of plants, packed in share order (`placePlantBand`). */
export interface PlacedPlants {
  count: number;
  tested: number;
  /** `PLANT_FIELDS` floats a plant. */
  data: Float32Array<ArrayBuffer>;
}

let keyScratch = new Float64Array(0);

/**
 * The plants a square needs placed next: every scatter species' candidates of share in `(from,
 * to]` on `part` (`{ min, max, maxScatter }` of tile `t`), packed in share order. What a placement
 * worker runs per job and square.
 */
export function placePlantBand(t: ResolvedTile, part: TilePart, species: readonly ScatterParams[], grass: readonly GrassSpeciesParams[], from: number, to: number, out: Plants): PlacedPlants {
  out.count = 0;
  let tested = 0;
  for (const sp of species) {
    if (part.maxScatter[sp.channel] === 0) continue;
    tested += placeScatterSquare(t, part, sp, grass, from, to, out);
  }
  const data = new Float32Array(out.count * PLANT_FIELDS);
  const d = out.data;
  if (keyScratch.length < out.count) keyScratch = new Float64Array(out.count * 2);
  const keys = keyScratch.subarray(0, out.count);
  for (let i = 0; i < out.count; i++) keys[i] = i;
  keys.sort((a, b) => d[a * PLANT_FIELDS + P_SHARE] - d[b * PLANT_FIELDS + P_SHARE] || a - b);
  for (let i = 0; i < out.count; i++) data.set(d.subarray(keys[i] * PLANT_FIELDS, (keys[i] + 1) * PLANT_FIELDS), i * PLANT_FIELDS);
  return { count: out.count, tested, data };
}

// ------------------------------------------------------------------------------ per frame

/** How far a scatter species is drawn under `view` (m). */
export function scatterReach(sp: ScatterParams, view: GrassViewParams): number {
  return Math.min(sp.distance, view.distance);
}

/**
 * The largest share of a species' plants a view keeps at `distance` metres (render-engine
 * `scatter_first_level`'s threshold): `keep` (the view's `scatterDensity` times any thinning) up
 * to `near`, falling with the distance squared beyond it, faded out over the last quarter of its
 * reach.
 */
export function scatterShare(sp: ScatterParams, reach: number, keep: number, distance: number): number {
  const r = sp.near / Math.max(distance, 1e-3);
  return keep * Math.min(1, r * r * (1 - smoothstep(0.75 * reach, reach, distance)));
}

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
export function plantDraws(d: ArrayLike<number>, o: number, sp: ScatterParams, reach: number, keep: number, ex: number, ey: number, ez: number, out: PlantDraw): boolean {
  const dx = d[o + P_X] - ex;
  const dy = d[o + P_Y] - ey;
  const dz = d[o + P_Z] - ez;
  const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const k = d[o + P_COVER] * keep;
  const r = sp.near / Math.max(distance, 1e-3);
  const reachShare = k * (r * r) * (1 - smoothstep(0.75 * reach, reach, distance));
  const threshold = Math.min(k, reachShare);
  const g = d[o + P_RANK];
  if (g > threshold) return false;
  out.threshold = threshold;
  out.visibility = smoothstep(0, 1, (reachShare - g) / Math.max(0.25 * g, 1e-12));
  const levels = sp.levels;
  const last = levels.length - 1;
  let level = last;
  for (let l = 0; l < last; l++) {
    if (distance < levels[l]) {
      level = l;
      break;
    }
  }
  out.level = level;
  out.blend = level < last ? clamp((distance - 0.9 * levels[level]) / (0.1 * levels[level]), 0, 1) : 0;
  return true;
}

/** Whether a fade keeps any pixel (render-engine `Plant::draws`' filter). */
export const fadeDraws = (fade: number): boolean => Math.abs(fade) * 32767 >= 1;

// ---------------------------------------------------------------------------- the reference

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
export function placeScatter(
  tile: GrassTile,
  grass: readonly Partial<GrassSpeciesParams>[],
  species: readonly ScatterSpeciesParams<ScatterLevelLike>[],
  view: GrassViewParams,
  eye: readonly [number, number, number],
): ScatterPlant[] {
  const t = resolveTile(tile);
  const lush = lushGrass(grass);
  const keep = clamp(view.scatterDensity ?? 1, 0, 1);
  const square = { min: t.origin, max: t.end };
  const nearest = boxDistance(t.origin[0], t.lo, t.origin[1], t.end[0], t.hi, t.end[1], ...eye);
  const plants: ScatterPlant[] = [];
  const out = new Plants();
  const draw: PlantDraw = { threshold: 0, visibility: 0, level: 0, blend: 0 };
  species.slice(0, MAX_SCATTER_SPECIES).forEach((s, k) => {
    const sp = scatterParams(s, k, lush.length);
    const reach = scatterReach(sp, view);
    out.count = 0;
    placeScatterSquare(t, square, sp, lush, -1, scatterShare(sp, reach, keep, nearest), out);
    const d = out.data;
    for (let i = 0; i < out.count; i++) {
      const o = i * PLANT_FIELDS;
      if (!plantDraws(d, o, sp, reach, keep, ...eye, draw)) continue;
      const m = Array.from(d.subarray(o + P_MATRIX, o + P_MATRIX + 12));
      const v = draw.visibility;
      plants.push({
        species: k,
        cell: [d[o + P_CELL_X], d[o + P_CELL_Z]],
        ground: [d[o + P_X], d[o + P_Y], d[o + P_Z]],
        rank: d[o + P_RANK],
        threshold: draw.threshold,
        visibility: v,
        worldFromLocal: [...m.slice(0, 3), 0, ...m.slice(3, 6), 0, ...m.slice(6, 9), 0, ...m.slice(9, 12), 1],
        tint: [d[o + P_TINT], d[o + P_TINT + 1], d[o + P_TINT + 2]],
        level: draw.level,
        blend: draw.blend,
        draws: (
          [
            [draw.level, v * (1 - draw.blend)],
            [draw.level + 1, -v * draw.blend],
          ] as [number, number][]
        ).filter(([, f]) => fadeDraws(f)),
      });
    }
  });
  return plants;
}
