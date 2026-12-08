// Procedural grass on WebGL 2 (render-engine `grass`, #298; here #304). render-engine places its
// blades every frame in a compute pass (`grass_place.wgsl`); WebGL 2 has none, so this port splits
// that work in two:
//
// - On the CPU, per 8 m square of each tile (render-engine's `TilePart`), the part of the
//   placement that does not depend on the eye: the same lattice, ranks, coverage, edge noise,
//   clumps, heights, facing, lean, tone and dryness as `grass::place`, bit for bit where it
//   decides which cell a blade belongs to. A square keeps the candidates whose rank is at most
//   its cached threshold, sorted by rank; since a threshold keeps a rank-sorted prefix, the
//   square draws the prefix its nearest point can keep this frame, and extends its cache (by the
//   candidates between the old and a new threshold, appended in order) only when the camera comes
//   close enough to need more: it never re-places what it has.
// - On the GPU, per blade vertex, the rest of `grass_place.wgsl` (the threshold at the blade's
//   own distance, growing in, the far fade, width compensation, the wind's bend from the gust
//   field, the near-to-far morph) and all of `grass.wgsl`: the Bezier blade, edge-on turn, rounded
//   normals, colour, and the lighting of `litRadiance` once per vertex with one sun-shadow lookup
//   shared by the transmitted lobe, then the fog. Fragments only interpolate.
//
// A `GrassField` is a three.js Group of one instanced mesh per square in view: 15 vertices a blade
// within `lodDistance`, 7 beyond. `Lighting` lights it like a LitMaterial (it receives the sun's
// shadow and casts none, as render-engine's).

import {
  BufferAttribute,
  DoubleSide,
  Frustum,
  GLSL3,
  Group,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Matrix4,
  Mesh,
  ShaderMaterial,
  Vector3,
  Vector4,
  WebGLCoordinateSystem,
} from 'three';
import { litLighting, litMaterialUniforms, litPrelude, NO_LOCAL_LIGHTS } from './shaders.js';
import { windGustShader } from './wind.js';

/** How many species a field's grass has at most: one coverage channel each. */
export const MAX_GRASS_SPECIES = 4;
/** Levels of the nested lattice (render-engine `grass::LEVELS`). */
export const GRASS_LEVELS = 5;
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

/**
 * Grass species presets (render-engine `GrassSpecies::{MEADOW, SHORT, TALL_DRY}`): lengths in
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
    rootColor: Object.freeze([0.022, 0.05, 0.012]),
    tipColor: Object.freeze([0.11, 0.24, 0.035]),
    dryColor: Object.freeze([0.34, 0.28, 0.11]),
    dryness: 0.3,
    variation: 0.65,
    perceptualRoughness: 0.55,
    translucency: 0.35,
    rootOcclusion: 0.55,
    stiffness: 1,
    edgeNoise: 0.6,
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
    rootColor: Object.freeze([0.02, 0.045, 0.01]),
    tipColor: Object.freeze([0.1, 0.21, 0.035]),
    dryColor: Object.freeze([0.26, 0.22, 0.09]),
    dryness: 0.15,
    variation: 0.4,
    perceptualRoughness: 0.6,
    translucency: 0.3,
    rootOcclusion: 0.55,
    stiffness: 1.6,
    edgeNoise: 0.7,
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
    rootColor: Object.freeze([0.04, 0.05, 0.015]),
    tipColor: Object.freeze([0.28, 0.26, 0.09]),
    dryColor: Object.freeze([0.38, 0.3, 0.13]),
    dryness: 0.55,
    variation: 0.55,
    perceptualRoughness: 0.5,
    translucency: 0.4,
    rootOcclusion: 0.6,
    stiffness: 0.8,
    edgeNoise: 0.5,
  }),
});

/**
 * How a field draws its grass (render-engine `GrassView::{HIGH, MEDIUM, LOW}`): `distance` (m)
 * beyond which nothing grows, `near` (m) within which every candidate grows, `density` (0 to 1)
 * of the blades kept everywhere, `lodDistance` (m) up to which blades have 7 segments (3 beyond)
 * and `maxBlades` drawn per frame, near and far each.
 */
export const GrassView = Object.freeze({
  HIGH: Object.freeze({ distance: 120, near: 12, density: 1, lodDistance: 24, maxBlades: 400_000 }),
  MEDIUM: Object.freeze({ distance: 90, near: 9, density: 0.7, lodDistance: 16, maxBlades: 250_000 }),
  LOW: Object.freeze({ distance: 60, near: 6, density: 0.45, lodDistance: 10, maxBlades: 120_000 }),
});

const lerp3 = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);

/**
 * The colour the ground under dense grass of `species` should have, so the grass hands over to
 * the terrain beyond the view's distance without a line (render-engine
 * `GrassSpecies::ground_color`).
 */
export function grassGroundColor(species) {
  const s = resolveSpecies(species);
  const green = lerp3(s.rootColor, s.tipColor, 0.72).map((v) => v * (1 - 0.25 * s.rootOcclusion));
  return lerp3(green, s.dryColor.map((v) => v * 0.9), s.dryness * 0.5);
}

/** A species with its defaults (MEADOW's) filled in. */
function resolveSpecies(s) {
  return { ...GrassSpecies.MEADOW, ...s };
}

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const smoothstep = (e0, e1, x) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

/**
 * The share of candidate blades `view` keeps at `distance` metres from the eye, before coverage
 * (render-engine `grass::distance_density`).
 */
export function grassDistanceDensity(view, distance) {
  const near = Math.max(view.near, 0.01);
  const falloff = distance > near ? (near / distance) * (near / distance) : 1;
  const fade = 1 - smoothstep(0.75 * view.distance, view.distance, distance);
  return falloff * fade * clamp(view.density, 0, 1);
}

/** 4^-(ℓ+1): the lowest rank of level ℓ (0 for the top level). */
function levelFloor(level) {
  return level >= TOP ? 0 : 1 / 4 ** (level + 1);
}

/** The finest lattice level a threshold of at most `t` can keep, or -1 when nothing is kept. */
function firstLevel(t) {
  if (!(t > 0)) return -1;
  for (let l = 0; l < TOP; l++) if (levelFloor(l) <= t) return l;
  return TOP;
}

const LEVEL_TOP = [1, 1 / 4, 1 / 16, 1 / 64, 1 / 256];
const LEVEL_QUARTER = LEVEL_TOP.map((t) => fround(t * 0.25));

/** A candidate's rank from its level and a uniform number, in f32 like render-engine. */
function rank(level, u) {
  if (level >= TOP) return fround(LEVEL_TOP[TOP] * u);
  return fround(LEVEL_QUARTER[level] * fround(1 + fround(3 * u)));
}

// ------------------------------------------------------------------------------------- hashes

// pcg3d (render-engine `sampling::pcg3d`) without allocation: `hash` leaves a cell's three uniform
// numbers in H0, H1, H2 (render-engine `sampling::hash3`), `hashX` returns the first.
let H0 = 0;
let H1 = 0;
let H2 = 0;
function hash(cx, cy, salt) {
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

function hashX(cx, cy, salt) {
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
const speciesSalt = (species, stream) => Math.imul(species + 1, SALT_SPECIES) ^ stream;

/**
 * Value noise over a lattice of `scale` metres (render-engine `wind::noise` at `p / scale`), its
 * lattice values kept for the nodes around `[x0, x1) × [z0, z1)`.
 */
class NoiseGrid {
  constructor(scale, salt, x0, z0, x1, z1) {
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

  at(px, pz) {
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
  constructor(size, species, x0, z0, x1, z1) {
    this.size = size;
    this.ix = Math.floor(x0 / size) - 2;
    this.iz = Math.floor(z0 / size) - 2;
    this.nx = Math.floor(x1 / size) + 3 - this.ix;
    this.nz = Math.floor(z1 / size) + 3 - this.iz;
    const n = this.nx * this.nz;
    // x, z of each centre (in clump cells), then t.x, t.y of each cell's traits.
    this.cells = new Float64Array(n * 4);
    const clumpSalt = speciesSalt(species, SALT_CLUMP);
    const traitSalt = speciesSalt(species, SALT_CLUMP_TRAITS);
    for (let j = 0; j < this.nz; j++) {
      for (let i = 0; i < this.nx; i++) {
        const k = (j * this.nx + i) * 4;
        const [cx, cz] = [this.ix + i, this.iz + j];
        hash(cx, cz, clumpSalt);
        this.cells[k] = cx + H0;
        this.cells[k + 1] = cz + H1;
        hash(cx, cz, traitSalt);
        this.cells[k + 2] = H0;
        this.cells[k + 3] = H1;
      }
    }
  }
}

// ---------------------------------------------------------------------------------- tiles

/**
 * A tile checked and flattened: `{ origin: [x, z], size, samples, heights, coverage, split }` with
 * heights `samples²` world y (m, rows along +z) and coverage `samples² × 4` bytes (one channel
 * per species, 0 none to 255 full), or `samples²` arrays of four; `split` the diagonal its cells
 * are split along (render-engine `TileSplit`, #308): 'mainDiagonal' (the default) or
 * 'antiDiagonal'.
 */
const TILE_SPLITS = ['mainDiagonal', 'antiDiagonal'];
function resolveTile(tile) {
  const n = tile.samples;
  const split = tile.split ?? 'mainDiagonal';
  if (!TILE_SPLITS.includes(split)) throw new Error(`unknown grass tile split ${split}`);
  if (!(Number.isInteger(n) && n >= 2)) throw new Error('a grass tile needs at least 2 samples per side');
  if (!(tile.size > 0)) throw new Error('a grass tile needs a positive size');
  if (tile.heights.length !== n * n) throw new Error('a grass tile needs one height per sample');
  let coverage = tile.coverage;
  if (coverage.length === n * n && typeof coverage[0] !== 'number') {
    const flat = new Uint8Array(n * n * 4);
    coverage.forEach((c, i) => flat.set(c, i * 4));
    coverage = flat;
  }
  if (coverage.length !== n * n * 4) throw new Error('a grass tile needs one coverage per sample');
  const heights = Float32Array.from(tile.heights);
  let [lo, hi] = [Infinity, -Infinity];
  for (const h of heights) [lo, hi] = [Math.min(lo, h), Math.max(hi, h)];
  const origin = [fround(tile.origin[0]), fround(tile.origin[1])];
  const size = fround(tile.size);
  return {
    origin,
    size,
    samples: n,
    spacing: fround(size / (n - 1)),
    end: [fround(origin[0] + size), fround(origin[1] + size)],
    heights,
    coverage: Uint8Array.from(coverage),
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
function locate(t, px, pz) {
  const last = t.samples - 2;
  const lx = (px - t.origin[0]) / t.spacing;
  const lz = (pz - t.origin[1]) / t.spacing;
  LC = clamp(Math.floor(lx), 0, last);
  LR = clamp(Math.floor(lz), 0, last);
  LFX = clamp(lx - LC, 0, 1);
  LFZ = clamp(lz - LR, 0, 1);
}

/** The ground height at the located point, on the lattice's triangles (`GrassTile::height_at`). */
function locatedHeight(t) {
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

function locatedCoverage(t, channel) {
  const n = t.samples;
  const k = (LR * n + LC) * 4 + channel;
  const c = t.coverage;
  const n4 = n * 4;
  const bottom = c[k] / 255 + (c[k + 4] / 255 - c[k] / 255) * LFX;
  const top = c[k + n4] / 255 + (c[k + n4 + 4] / 255 - c[k + n4] / 255) * LFX;
  return bottom + (top - bottom) * LFZ;
}

/**
 * The tile in up to 4 × 4 squares of whole lattice cells, partitioning it exactly, in f32 like
 * render-engine's `GrassTile::parts`: `{ min, max, lo, hi, maxCoverage }`.
 */
function tileParts(t) {
  const cells = t.samples - 1;
  const perSide = [4, 2, 1].find((s) => cells % s === 0) ?? 1;
  const step = cells / perSide;
  const n = t.samples;
  const edge = (k) => (k === perSide ? t.size : fround(k * step * t.spacing));
  const parts = [];
  for (let j = 0; j < perSide; j++) {
    for (let i = 0; i < perSide; i++) {
      let [lo, hi] = [Infinity, -Infinity];
      const cov = [0, 0, 0, 0];
      for (let r = j * step; r <= (j + 1) * step; r++) {
        for (let c = i * step; c <= (i + 1) * step; c++) {
          const k = r * n + c;
          lo = Math.min(lo, t.heights[k]);
          hi = Math.max(hi, t.heights[k]);
          for (let s = 0; s < 4; s++) cov[s] = Math.max(cov[s], t.coverage[k * 4 + s]);
        }
      }
      parts.push({
        min: [fround(t.origin[0] + edge(i)), fround(t.origin[1] + edge(j))],
        max: [fround(t.origin[0] + edge(i + 1)), fround(t.origin[1] + edge(j + 1))],
        lo,
        hi,
        maxCoverage: cov,
      });
    }
  }
  return parts;
}

// ------------------------------------------------------------------------------- placement

/** A species as the placement and the shader read it, clamped like render-engine's uniform. */
function speciesParams(s, index) {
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
const FIELDS = 20;

/** A growable list of placed candidates. */
class Candidates {
  count = 0;
  data = new Float64Array(FIELDS * 256);

  push() {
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
 * (rank over coverage × tuft: kept where the distance's share of blades is at least that) is in
 * `(tLo, tHi]`, appending them to `out` (render-engine `grass::candidate`, without the eye), from
 * where `at` (`{ level, row, tested }`) left off. Past `deadline` (`performance.now()`) it stops
 * after a row, keeping its place in `at`; returns whether it finished. `at.tested` counts the
 * candidates tested.
 */
function placeSquare(t, square, sp, memo, tLo, tHi, out, at, deadline = Infinity) {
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
        // Its share's bounds from the coverage alone (any edge noise, any tuft): outside the band,
        // it is not placed (above) or placed already (below).
        const spread = (cov - 0.5) * (1 + 2 * en) + 0.5;
        if (g > clamp(spread + 0.5 * en, 0, 1) * tHi) continue;
        if (g <= clamp(spread - 0.5 * en, 0, 1) * tuftLow * tLo) continue;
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
            const k = (row + qcx + dx) * 4;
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
        const cover = cov * (1 - 0.5 * clumping * edgeShare);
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
        const height = (sp.h0 + (sp.h1 - sp.h0) * heightShare) * profile * (0.55 + 0.45 * cov) * (1 + sp.variation * (patch - 0.5));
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
        const tone = clamp(0.5 + 0.6 * (ty - 0.5) + 0.9 * (patch - 0.5) + 0.7 * (field - 0.5), 0, 1);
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
        d[o + F_BLADE] = clamp(bx_ * 0.5 + uz * 0.5, 0, 1);
        d[o + F_DRY] = dry;
        d[o + F_GROUND_X] = -gdx / gl;
        d[o + F_GROUND_Z] = -gdz / gl;
        d[o + F_UX] = ux;
        d[o + F_BX] = bx_;
        d[o + F_BZ] = bz_;
        d[o + F_SPECIES] = sp.index;
        d[o + F_CELL_X] = cellX;
        d[o + F_CELL_Z] = cellZ;
      }
    }
  }
  at.level = GRASS_LEVELS;
  at.tested += tested;
  return true;
}

/** The lattices a square's placement reads for species `sp`, kept with the square. */
function squareMemo(square, sp) {
  const [x0, z0] = square.min;
  const [x1, z1] = square.max;
  const grid = (scale, salt) => new NoiseGrid(scale, salt, x0, z0, x1, z1);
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
function boxDistance(x0, y0, z0, x1, y1, z1, ex, ey, ez) {
  const dx = ex < x0 ? x0 - ex : ex > x1 ? ex - x1 : 0;
  const dy = ey < y0 ? y0 - ey : ey > y1 ? ey - y1 : 0;
  const dz = ez < z0 ? z0 - ez : ez > z1 ? ez - z1 : 0;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** Whether a box is at least partly inside each of the six planes `p` (nx, ny, nz, d each). */
function boxIn(p, x0, y0, z0, x1, y1, z1) {
  for (let i = 0; i < 24; i += 4) {
    const nx = p[i];
    const ny = p[i + 1];
    const nz = p[i + 2];
    if (nx * (nx >= 0 ? x1 : x0) + ny * (ny >= 0 ? y1 : y0) + nz * (nz >= 0 ? z1 : z0) + p[i + 3] < 0) return false;
  }
  return true;
}

const byNearest = (a, b) => a.nearest - b.nearest;

/**
 * Every blade of `tile` that `view` keeps with the eye at `eye` (`[x, y, z]`), ignoring the
 * frustum: render-engine's `grass::place` (its CPU reference), with `{ species, cell: [x, z],
 * root: [x, y, z], rank, threshold, height, drawnHeight, facing: [x, z], lean, tone, bladeValue,
 * dryness }` per blade. For tests and for consumers that need the blades (to keep them out of a
 * footprint, say).
 */
export function placeGrass(tile, species, view, eye) {
  const t = resolveTile(tile);
  const blades = [];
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
      });
    }
  });
  return blades;
}

// ------------------------------------------------------------------------------------ shaders

// The blade's stored shape, 36 bytes: root and share (rank over coverage × tuft; f32 ×4); then
// u32 words: coverage × tuft (unorm16) and full height (unorm16 of HEIGHT_RANGE m), facing
// (snorm16 ×2), ground normal x, z
// (snorm16 ×2), traits (species 2 bits, tone 7, blade value 7, dryness 6, lean 10 of π); the
// wind's u.x (10 bits), b.x (11) and b.z (11).
const HEIGHT_RANGE = 16;

// The blade vertex: grass_place.wgsl's shaping for this frame, then grass.wgsl's blade, lit by
// litLighting with this vertex's values as its inputs.
export const grassVertex = /* glsl */ `
${litPrelude}
// litLighting's inputs, per blade vertex.
vec3 vWorld;
vec3 vNormal;
vec2 vUv;
vec4 vTangent;
vec4 vColor;
float vHasTangents;
vec4 grassClip;
#define LIT_FRAG_COORD grassClip.xy
${litMaterialUniforms}
// Every blade transmits (Bevy's diffuse transmission through 4 mm and a forward scatter towards
// the sun, #274) its species' share, and shares one sun-shadow lookup with the transmitted lobe.
#define LIT_TRANSLUCENCY
#define LIT_GIVEN_SUN_SHADOW
vec4 translucency;
float litSunShadow;
${litLighting}
${windGustShader}

in vec4 grassRoot;
in uvec4 grassData;
in uint grassWind;
// Per species, four vec4s: curvature, width, stiffness, variation; root colour + translucency;
// tip colour + root occlusion; dry colour + perceptual roughness.
uniform vec4 grassSpecies[16];
// GrassView: near, distance, density, lod distance.
uniform vec4 grassView;
// The camera's frustum, inside where dot(xyz, p) + w >= 0.
uniform vec4 grassPlanes[6];
// A pixel's width per metre of distance.
uniform float grassPixel;
out vec3 vRadiance;

const float GRASS_TAU = 6.283185307179586;

vec3 grassBezier(vec3 p0, vec3 p1, vec3 p2, float t) {
    float s = 1.0 - t;
    return s * s * p0 + 2.0 * s * t * p1 + t * t * p2;
}

float grassWidth(float t) {
    return (1.0 - pow(t, 1.8)) * (1.0 - 0.25 * t);
}

bool grassInFrustum(vec3 centre, float radius) {
    for (int i = 0; i < 6; i++) {
        if (dot(grassPlanes[i].xyz, centre) + grassPlanes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

void main() {
    // A blade not kept this frame collapses to a point.
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    vRadiance = vec3(0.0);
    vec3 root = grassRoot.xyz;
    float share = grassRoot.w;
    vec2 coverHeight = unpackUnorm2x16(grassData.x);
    uint traits = grassData.w;
    int si = int(traits & 3u);
    vec4 sp0 = grassSpecies[si * 4];
    vec4 sp1 = grassSpecies[si * 4 + 1];
    vec4 sp2 = grassSpecies[si * 4 + 2];
    vec4 sp3 = grassSpecies[si * 4 + 3];

    // grass_place.wgsl: kept at its own distance (its rank at most the threshold, coverage ×
    // tuft × the distance's share of blades: its share at most the distance's), grown in as its
    // rank nears the threshold, shrunk into the ground over the far fade, widened as the
    // neighbours thin out.
    float d = length(root - cameraPosition);
    float near = max(grassView.x, 0.01);
    float falloff = d > near ? (near / d) * (near / d) : 1.0;
    float fade = 1.0 - smoothstep(0.75 * grassView.y, grassView.y, d);
    float density = clamp(grassView.z, 0.0, 1.0);
    float kept = falloff * fade * density;
    if (share > kept) {
        return;
    }
    // Outside the frustum with its full height (grass_place.wgsl's test).
    float full = coverHeight.y * ${HEIGHT_RANGE.toFixed(1)};
    if (!grassInFrustum(root + vec3(0.0, 0.5 * full, 0.0), 0.6 * full + 0.05)) {
        return;
    }
    float grow = smoothstep(0.0, 1.0, (kept - share) / max(0.25 * kept, 1e-12));
    float height = full * grow * mix(0.35, 1.0, fade);
    if (height < 0.004) {
        return;
    }
    // Never narrower than about a pixel at the blade's distance.
    float bladeWidth = max(sp0.y * min(inversesqrt(max(falloff * density, 0.04)), 5.0), 1.2 * grassPixel * d);
    vec2 facing = unpackSnorm2x16(grassData.y);
    float leanAngle0 = float(traits >> 22u) / 1023.0 * PI;
    vec2 tilt = facing * leanAngle0;
    float gust = 0.0;
    if (windFrame.z > 0.0) {
        // The wind (#273): the gust field at the root and each blade's own sway and flick.
        float time = windGust.z;
        float ux = (float(grassWind & 1023u) + 0.5) / 1024.0;
        float bx = (float((grassWind >> 10u) & 2047u) + 0.5) / 2048.0;
        float bz = (float(grassWind >> 21u) + 0.5) / 2048.0;
        gust = windGustAt(root.xz, time);
        float strength = windFrame.z * (1.0 + windFrame.w * gust);
        float phase = (bz + ux) * GRASS_TAU;
        float sway = 0.75 + 0.25 * sin(time * 1.3 * (0.8 + 0.4 * bz) + phase);
        float flick = 0.08 * sin(time * (3.1 + 1.7 * bx) + 2.3 * phase);
        float bend = strength * (0.55 * sway + flick) / max(sp0.z, 0.05);
        tilt += windFrame.xy * min(bend, 1.2);
    }
    float lod = grassView.w;
    // Stored as render-engine stores them: f16 height, width and tilt, 5-bit morph and gust.
    vec2 size = unpackHalf2x16(packHalf2x16(vec2(height, bladeWidth)));
    tilt = unpackHalf2x16(packHalf2x16(tilt));
    float morph = float(uint(smoothstep(0.75 * lod, lod, d) * 31.0) & 31u) / 31.0;
    gust = float(uint(gust * 31.0) & 31u) / 31.0;
    float tone = float((traits >> 2u) & 127u) / 127.0;
    float bladeValue = float((traits >> 9u) & 127u) / 127.0;
    float dryness = float((traits >> 16u) & 63u) / 63.0;

    // grass.wgsl's blade.
    float h = size.x;
    float w = size.y;
    facing = normalize(facing);
    vec2 gxz = unpackSnorm2x16(grassData.z);
    vec3 ground = vec3(gxz.x, sqrt(max(1.0 - dot(gxz, gxz), 0.0)), gxz.y);
    vec3 toEye = cameraPosition - root;
    float distance = length(toEye);
    // Blades seen edge-on turn their plane a little to the camera; the lean keeps its direction.
    vec2 view = toEye.xz;
    if (dot(view, view) < 1e-8) {
        view = facing;
    }
    view = normalize(view);
    float facingView = dot(facing, view);
    float edgeOn = 1.0 - abs(facingView);
    vec2 turned = normalize(facing + view * ((facingView >= 0.0 ? 1.0 : -1.0) * 0.6 * edgeOn));
    vec3 side = vec3(-turned.y, 0.0, turned.x);

    // The spine: a quadratic Bezier rising from the root at the base lean and curving over to the
    // tip's, scaled to the blade's length.
    float lean = length(tilt);
    vec2 dir = facing;
    if (lean > 1e-4) {
        dir = tilt / lean;
    }
    float curvature = sp0.x;
    float aBase = min(lean, 1.35) * (1.0 - 0.7 * curvature);
    float aTip = min(min(lean, 1.35) * (1.0 + 0.6 * curvature) + 0.25 * curvature, 1.6);
    vec3 baseDir = vec3(dir.x * sin(aBase), cos(aBase), dir.y * sin(aBase));
    vec3 tipDir = vec3(dir.x * sin(aTip), cos(aTip), dir.y * sin(aTip));
    vec3 p1 = baseDir * (0.5 * h);
    vec3 p2 = p1 + tipDir * (0.5 * h);
    // Jahrmann and Wimmer's length estimate of a quadratic Bezier.
    float estimate = (2.0 * length(p2) + length(p1) + length(p2 - p1)) / 3.0;
    float scale = h / max(estimate, 1e-6);
    p1 = root + p1 * scale;
    p2 = root + p2 * scale;

    int vertex = int(position.x + 0.5);
    float t = 1.0;
    float across = 0.0;
    if (vertex < 2 * GRASS_SEGMENTS) {
        t = float(vertex / 2) / float(GRASS_SEGMENTS);
        across = (vertex & 1) == 1 ? 1.0 : -1.0;
    }
    vec3 spine = grassBezier(root, p1, p2, t);
    float width = grassWidth(t);
#if GRASS_SEGMENTS > 3
    if (morph > 0.0) {
        // Near the switch, the 7-segment blade folds onto the 3-segment one.
        float j = min(floor(t * 3.0), 2.0);
        float s = t * 3.0 - j;
        vec3 a = grassBezier(root, p1, p2, j / 3.0);
        vec3 c = grassBezier(root, p1, p2, (j + 1.0) / 3.0);
        spine = mix(spine, mix(a, c, s), morph);
        width = mix(width, mix(grassWidth(j / 3.0), grassWidth((j + 1.0) / 3.0), s), morph);
    }
#endif
    vec3 world = spine + side * (across * 0.5 * w * width);
    vec3 tangent = normalize(2.0 * (1.0 - t) * (p1 - root) + 2.0 * t * (p2 - p1));
    // Rounded across the blade: the normal turns towards each edge.
    vec3 flatNormal = normalize(cross(tangent, side));
    vec3 normal = normalize(flatNormal + side * (0.45 * across));

    // Colour: root to tip; the tone from yellow-green to deep green and the blade's own
    // brightness (fading with distance); dry patches; darker at the root; a gust brightens.
    float variation = sp0.w;
    float nearShare = 1.0 - smoothstep(grassView.x, 3.0 * grassView.x, distance);
    vec3 green = mix(sp1.rgb, sp2.rgb, pow(t, 0.8));
    vec3 hue = mix(vec3(1.2, 1.06, 0.6), vec3(0.85, 1.0, 1.15), tone);
    green *= mix(vec3(1.0), hue, variation);
    float brightness = 1.0 + variation * (0.9 * (tone - 0.5) + 0.35 * nearShare * (bladeValue - 0.5));
    vec3 dry = mix(sp3.rgb * 0.6, sp3.rgb, t);
    vec3 color = mix(green, dry, dryness) * brightness;
    color *= mix(1.0 - sp2.w, 1.0, smoothstep(0.0, 0.75, t));
    color *= 1.0 + 0.15 * gust * windFrame.z;

    // The face towards the camera; up close a third of the ground's normal, all of it towards the
    // view's distance, so far grass shades as the terrain beyond it.
    vec3 V = normalize(cameraPosition - world);
    vec3 bladeNormal = dot(flatNormal, V) < 0.0 ? -normal : normal;
    float upShare = mix(0.35, 1.0, smoothstep(grassView.x, 0.6 * grassView.y, distance));
    vec3 N = normalize(mix(bladeNormal, ground, upShare));
    MaterialSample m;
    m.baseColor = vec4(color, 1.0);
    m.emissive = vec3(0.0);
    m.metallic = 0.0;
    m.perceptualRoughness = sp3.w;
    m.diffuseOcclusion = 1.0;
    m.Nt = vec3(0.0, 0.0, 1.0);
    m.Nw = vec3(0.0);
    translucency = vec4(sp1.w, 0.004, 1.5, 6.0);
    litSunShadow = 1.0;
    if (hasSun > 0.5 && sunShadows > 0.5) {
        litSunShadow = sunShadow(world, ground);
    }
    vec4 clip = projectionMatrix * viewMatrix * vec4(world, 1.0);
    grassClip = clip;
    vWorld = world;
    vNormal = N;
    vec3 radiance = litRadiance(N, N, m);
    if (fogOn()) {
        radiance = applyFog(radiance, world);
    }
    vRadiance = radiance;
    gl_Position = clip;
}
`;

export const grassFragment = /* glsl */ `
in vec3 vRadiance;
layout(location = 0) out highp vec4 fragColor;
void main() {
    fragColor = vec4(vRadiance, 1.0);
}
`;

// A near blade (7 segments, 15 vertices) then a far one (3, 7) as triangle lists from their
// strips; each vertex's index in its blade in position.x.
const NEAR_VERTICES = 15;
const FAR_VERTICES = 7;
const strip = (n) => Array.from({ length: n - 2 }, (_, k) => [k, k + 1, k + 2]).flat();
const BLADE_INDICES = new Uint16Array([...strip(NEAR_VERTICES), ...strip(FAR_VERTICES)]);
const NEAR_INDICES = (NEAR_VERTICES - 2) * 3;
const FAR_INDICES = (FAR_VERTICES - 2) * 3;
const BLADE_POSITIONS = new Float32Array(Array.from({ length: NEAR_VERTICES }, (_, i) => [i, 0, 0]).flat());

function grassMaterial(segments, uniforms) {
  const m = new ShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: grassVertex,
    fragmentShader: grassFragment,
    uniforms,
    defines: { ...NO_LOCAL_LIGHTS, GRASS_SEGMENTS: segments },
    side: DoubleSide,
  });
  // Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial; it casts
  // no shadow.
  m.usesLighting = true;
  m.isGrassMaterial = true;
  m.toneMapped = false;
  return m;
}

// ------------------------------------------------------------------------------------ the field

const unorm16 = (v) => Math.round(clamp(v, 0, 1) * 65535);
const snorm16 = (v) => Math.round(clamp(v, -1, 1) * 32767) & 0xffff;
const quantize = (v, bits) => Math.min(Math.floor(v * 2 ** bits), 2 ** bits - 1);
// A rank's f32 bits, and how many candidates one placing may sort (keys stay below 2^53).
const RANK_F32 = new Float32Array(1);
const RANK_BITS = new Uint32Array(RANK_F32.buffer);
const INDEX_RANGE = 2 ** 22;
// Blades drawn per blade `GrassView.maxBlades` counts (kept ones): see `update`.
const INSTANCES_PER_BLADE = 2;

/** One 8 m square of a tile: its cached candidates, sorted by rank, and their instanced mesh. */
class Square {
  constructor(tile, part) {
    this.tile = tile;
    this.part = part;
    // Every candidate with rank ≤ `cached` is placed (-1: none yet; a rank may be 0).
    this.cached = -1;
    this.count = 0;
    this.capacity = 0;
    this.root = null;
    this.data = null;
    this.wind = null;
    this.mesh = null;
    this.memo = [];
    this.seen = 0;
    // Whether a species of the field grows on it; this update's nearest distance and threshold.
    this.grows = false;
    this.nearest = 0;
    this.threshold = 0;
    this.drawn = 0;
  }
}

/**
 * Procedural grass (render-engine `World::set_grass_species`, `World::add_grass_tile`,
 * `Viewport::set_grass`; #298, #304): blades placed from the consumer's tiles of heights and
 * per-species coverage, drawn and lit by `Lighting` like a LitMaterial, bent by `lighting.wind`.
 * Add it to the scene, give it species and tiles (in world coordinates: the field's own transform
 * is ignored), and call `update(camera, height)` each frame before `lighting.render`.
 */
export class GrassField extends Group {
  /**
   * @param {{ species?: object[], view?: object, budgetMs?: number }} options `species` (up to four,
   * `GrassSpecies`-shaped), `view` (`GrassView.HIGH` by default) and `budgetMs`, the main-thread
   * time each `update` may spend placing blades (squares come in nearest first; the rest wait).
   */
  constructor({ species = [], view = GrassView.HIGH, budgetMs = 4 } = {}) {
    super();
    this.isGrassField = true;
    /** How far and how dense (`GrassView`-shaped); may change between frames. */
    this.view = view;
    /** Main-thread milliseconds each `update` may spend placing blades (at least one square). */
    this.budgetMs = budgetMs;
    /** Frames a square out of view keeps its blades before they are freed. */
    this.keepFrames = 120;
    /**
     * What the last `update` did: `squares` in view, `drawn` squares drawn, `blades` (near and
     * far instances drawn, kept or collapsed by the shader), `placed` candidates placed and
     * `tested` candidates tested, `pending` squares still to place, `cached` blades kept in all
     * squares, and its main-thread milliseconds (`ms`, of which `placeMs` placing).
     */
    this.work = { squares: 0, drawn: 0, blades: { near: 0, far: 0 }, placed: 0, tested: 0, pending: 0, cached: 0, ms: 0, placeMs: 0 };
    this.uniforms = {
      grassSpecies: { value: Array.from({ length: 16 }, () => new Vector4()) },
      grassView: { value: new Vector4() },
      grassPlanes: { value: Array.from({ length: 6 }, () => new Vector4()) },
      grassPixel: { value: 0 },
      // Every blade's reflectance (render-engine's 0.35).
      reflectance: { value: 0.35 },
    };
    this.nearMaterial = grassMaterial(7, this.uniforms);
    this.farMaterial = grassMaterial(3, this.uniforms);
    this.#species = [];
    this.#tiles = new Map();
    this.#next = 1;
    this.#frame = 0;
    this.setSpecies(species);
  }

  #species;
  #tiles;
  #next;
  #frame;
  // The square being placed (`#place`), the candidates it placed so far and their sort keys, and
  // how many candidates this update tested.
  #job = null;
  #candidates = new Candidates();
  #keys = new Float64Array(0);
  #tested = 0;
  #frustum = new Frustum();
  #planes = new Float64Array(24);
  #inView = [];
  #clip = new Matrix4();
  #eye = new Vector3();

  /** The species (up to four, `GrassSpecies`-shaped); every square places its blades again. */
  setSpecies(species) {
    if (species.length > MAX_GRASS_SPECIES) throw new Error(`a grass field has at most ${MAX_GRASS_SPECIES} species`);
    this.#species = species.map((s, i) => speciesParams(s, i));
    const u = this.uniforms.grassSpecies.value;
    u.forEach((v) => v.set(0, 0, 0, 0));
    this.#species.forEach((p, i) => {
      const s = p.raw;
      u[i * 4].set(clamp(s.curvature, 0, 1), s.width, Math.max(s.stiffness, 0.05), clamp(s.variation, 0, 1));
      u[i * 4 + 1].set(...s.rootColor, clamp(s.translucency, 0, 1));
      u[i * 4 + 2].set(...s.tipColor, clamp(s.rootOcclusion, 0, 1));
      u[i * 4 + 3].set(...s.dryColor, clamp(s.perceptualRoughness, 0.089, 1));
    });
    for (const tile of this.#tiles.values()) {
      for (const square of tile.squares) {
        this.#release(square);
        square.grows = this.#grows(square);
      }
    }
  }

  #grows(square) {
    return this.#species.some((s) => square.part.maxCoverage[s.index] > 0);
  }

  /**
   * Adds a tile of ground (`{ origin: [x, z], size, samples, heights, coverage }`, render-engine
   * `GrassTile`: heights `samples²` world y in metres, rows along +z; coverage `samples² × 4`
   * bytes, one channel per species; `split` the terrain's diagonal, `TileSplit`; tiles may differ in
   * `samples`, as a chunk's levels of detail do, #308). Returns its handle for `removeTile`.
   */
  addTile(tile) {
    const t = resolveTile(tile);
    const handle = this.#next++;
    const squares = tileParts(t).map((part) => new Square(t, part));
    for (const square of squares) square.grows = this.#grows(square);
    this.#tiles.set(handle, { t, squares });
    return handle;
  }

  /** Removes a tile added by `addTile`, freeing its blades. */
  removeTile(handle) {
    const tile = this.#tiles.get(handle);
    if (!tile) return;
    for (const square of tile.squares) this.#release(square);
    this.#tiles.delete(handle);
  }

  /**
   * This frame's grass for `camera` (a PerspectiveCamera) drawing `height` pixels high: culls the
   * squares against the frustum and the view's distance, places the blades the squares in view
   * need (within `budgetMs`, nearest first) and sets what each draws.
   */
  update(camera, height) {
    const start = performance.now();
    const frame = ++this.#frame;
    const view = this.view;
    camera.updateMatrixWorld();
    const eye = camera.getWorldPosition(this.#eye).toArray();
    this.#clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.#frustum.setFromProjectionMatrix(this.#clip, WebGLCoordinateSystem, camera.reversedDepth);
    const planes = this.#planes;
    this.#frustum.planes.forEach((p, k) => {
      planes.set([p.normal.x, p.normal.y, p.normal.z, p.constant], k * 4);
      this.uniforms.grassPlanes.value[k].set(p.normal.x, p.normal.y, p.normal.z, p.constant);
    });
    this.uniforms.grassView.value.set(view.near, view.distance, view.density, view.lodDistance);
    this.uniforms.grassPixel.value = 2 / (camera.projectionMatrix.elements[5] * Math.max(height, 1));
    const tallest = this.#species.reduce((m, s) => Math.max(m, s.raw.height[1]), 0);
    const work = { squares: 0, drawn: 0, blades: { near: 0, far: 0 }, placed: 0, tested: 0, pending: 0, cached: 0, ms: 0, placeMs: 0 };
    // Every square in view with what its nearest point keeps, nearest first.
    const inView = this.#inView;
    inView.length = 0;
    const [ex, ey, ez] = eye;
    for (const { t, squares } of this.#tiles.values()) {
      const hi = t.hi + tallest + 0.05;
      const tileIn =
        this.#species.length > 0 &&
        boxDistance(t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1], ex, ey, ez) < view.distance &&
        boxIn(planes, t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1]);
      for (const square of squares) {
        let keep = false;
        const p = square.part;
        if (tileIn && square.grows) {
          const top = p.hi + tallest + 0.05;
          const nearest = boxDistance(p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1], ex, ey, ez);
          const threshold = grassDistanceDensity(view, nearest);
          if (nearest < view.distance && threshold > 0 && boxIn(planes, p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1])) {
            square.nearest = nearest;
            square.threshold = threshold;
            square.seen = frame;
            inView.push(square);
            keep = true;
          }
        }
        if (!keep && square.mesh) square.mesh.visible = false;
        if (!keep && square.count > 0 && frame - square.seen > this.keepFrames) this.#release(square);
      }
    }
    inView.sort(byNearest);
    work.squares = inView.length;
    // Place what the nearest squares lack, within the budget: a square's placing may run over
    // several updates, and what it has meanwhile draws on (a coarser thinning of the same blades).
    const placeStart = performance.now();
    const deadline = placeStart + this.budgetMs;
    const job = this.#job;
    if (job && job.square.seen !== frame) this.#job = null;
    for (const s of inView) {
      if (s.cached >= s.threshold && this.#job?.square !== s) continue;
      if (performance.now() > deadline) {
        work.pending++;
        continue;
      }
      if (!this.#job) {
        // Twice what it needs now, so an approaching camera places again only now and then; but
        // no more blades a job than the budget can place and append in an update (at most the
        // square's candidates of that rank band at its highest coverage), so a near square fills
        // in over a few jobs, as a coarser thinning of itself.
        const p = s.part;
        const area = (p.max[0] - p.min[0]) * (p.max[1] - p.min[1]);
        const perRank = this.#species.reduce((sum, sp) => sum + ((p.maxCoverage[sp.index] / 255) * area) / (sp.cell * sp.cell), 0);
        const room = Math.max(2048, this.budgetMs * 2000);
        const target = Math.min(1, 2 * s.threshold, Math.max(s.cached, 0) + room / Math.max(perRank, 1e-9));
        this.#candidates.count = 0;
        this.#job = { square: s, target, k: 0, at: { level: 0, row: null, tested: 0 } };
      }
      if (this.#job.square !== s) {
        work.pending++;
        continue;
      }
      const placed = this.#place(deadline);
      if (placed < 0) work.pending++;
      else work.placed += placed;
    }
    work.tested = this.#tested;
    this.#tested = 0;
    work.placeMs = performance.now() - placeStart;
    // What each square draws: the prefix its nearest point keeps, near or far blades.
    let [nearTotal, farTotal] = [0, 0];
    for (const s of inView) {
      s.drawn = s.count === 0 ? 0 : upperBound(s.root, s.count, s.threshold);
      // Far squares let go of what they placed for a nearer camera.
      if (s.cached > 4 * s.threshold && this.#job?.square !== s) this.#truncate(s, 2 * s.threshold);
      if (s.nearest < view.lodDistance) nearTotal += s.drawn;
      else farTotal += s.drawn;
    }
    // Over the budget, every square thins alike: its blades are in the order they thin out in.
    // A square draws every blade its nearest point keeps, and the vertex shader drops those its
    // own distance or the frustum does not (about half), so the budget is twice `maxBlades`.
    const cap = INSTANCES_PER_BLADE * view.maxBlades;
    const nearScale = Math.min(1, cap / Math.max(nearTotal, 1));
    const farScale = Math.min(1, cap / Math.max(farTotal, 1));
    for (const s of inView) {
      const near = s.nearest < view.lodDistance;
      const count = Math.floor(s.drawn * (near ? nearScale : farScale));
      if (count === 0) {
        if (s.mesh) s.mesh.visible = false;
        continue;
      }
      const mesh = s.mesh;
      mesh.visible = true;
      mesh.geometry.instanceCount = count;
      mesh.material = near ? this.nearMaterial : this.farMaterial;
      mesh.geometry.setDrawRange(near ? 0 : NEAR_INDICES, near ? NEAR_INDICES : FAR_INDICES);
      work.drawn++;
      work.blades[near ? 'near' : 'far'] += count;
    }
    for (const { squares } of this.#tiles.values()) for (const s of squares) work.cached += s.count;
    work.ms = performance.now() - start;
    this.work = work;
  }

  /**
   * Runs the placing job (a square's candidates with ranks above what it has, up to the job's
   * target) until `deadline`: when it finishes, the blades it placed; otherwise -1.
   */
  #place(deadline) {
    const job = this.#job;
    const square = job.square;
    for (; job.k < this.#species.length; job.k++, job.at.level = 0, job.at.row = null) {
      const sp = this.#species[job.k];
      if (square.part.maxCoverage[sp.index] === 0) continue;
      square.memo[sp.index] ??= squareMemo(square.part, sp);
      const before = job.at.tested;
      const done = placeSquare(square.tile, square.part, sp, square.memo[sp.index], square.cached, job.target, this.#candidates, job.at, deadline);
      this.#tested += job.at.tested - before;
      if (!done) return -1;
    }
    this.#job = null;
    return this.#commit(square, job.target);
  }

  /** Appends the job's candidates to `square`, which now has every rank up to `threshold`. */
  #commit(square, threshold) {
    const out = this.#candidates;
    square.cached = threshold;
    if (out.count === 0) return 0;
    // Appended in rank order after what it has (all of lower rank): sorted as numbers, each key
    // the rank's f32 bits (ordered like the ranks, which are not negative) above its index.
    const d = out.data;
    if (this.#keys.length < out.count) this.#keys = new Float64Array(out.count * 2);
    const keys = this.#keys.subarray(0, out.count);
    for (let i = 0; i < out.count; i++) {
      RANK_F32[0] = d[i * FIELDS + F_RANK] / d[i * FIELDS + F_COVER];
      keys[i] = RANK_BITS[0] * INDEX_RANGE + i;
    }
    keys.sort();
    const first = square.count;
    const count = first + out.count;
    if (count > square.capacity) this.#allocate(square, Math.max(256, Math.ceil(count * 1.5)));
    for (let i = 0; i < out.count; i++) packBlade(d, (keys[i] % INDEX_RANGE) * FIELDS, square, first + i);
    square.count = count;
    const { grassRoot, grassData, grassWind } = square.mesh.geometry.attributes;
    for (const [a, size] of [
      [grassRoot, 4],
      [grassData, 4],
      [grassWind, 1],
    ]) {
      a.addUpdateRange(first * size, out.count * size);
      a.needsUpdate = true;
    }
    return out.count;
  }

  /** Keeps only `square`'s candidates with ranks up to `threshold`, freeing the rest. */
  #truncate(square, threshold) {
    square.count = upperBound(square.root, square.count, threshold);
    square.cached = threshold;
    if (square.capacity > 4 * square.count + 256) this.#allocate(square, Math.max(256, Math.ceil(square.count * 1.5)));
  }

  /** Gives `square` room for `capacity` blades (keeping its own), in a new mesh. */
  #allocate(square, capacity) {
    const root = new Float32Array(capacity * 4);
    const data = new Uint32Array(capacity * 4);
    const wind = new Uint32Array(capacity);
    if (square.count > 0) {
      root.set(square.root.subarray(0, square.count * 4));
      data.set(square.data.subarray(0, square.count * 4));
      wind.set(square.wind.subarray(0, square.count));
    }
    [square.root, square.data, square.wind, square.capacity] = [root, data, wind, capacity];
    const geometry = new InstancedBufferGeometry();
    // Its own attributes over the shared arrays: disposing it frees only its buffers.
    geometry.setIndex(new BufferAttribute(BLADE_INDICES, 1));
    geometry.setAttribute('position', new BufferAttribute(BLADE_POSITIONS, 3));
    geometry.setAttribute('grassRoot', new InstancedBufferAttribute(root, 4));
    geometry.setAttribute('grassData', new InstancedBufferAttribute(data, 4));
    geometry.setAttribute('grassWind', new InstancedBufferAttribute(wind, 1));
    geometry.instanceCount = 0;
    if (square.mesh) {
      square.mesh.geometry.dispose();
      square.mesh.geometry = geometry;
    } else {
      const mesh = new Mesh(geometry, this.nearMaterial);
      mesh.frustumCulled = false;
      mesh.matrixAutoUpdate = false;
      mesh.visible = false;
      mesh.userData.notShadowCaster = true;
      square.mesh = mesh;
      this.add(mesh);
    }
  }

  /** Frees `square`'s blades and mesh; it places them again when it comes into view. */
  #release(square) {
    if (this.#job?.square === square) this.#job = null;
    if (square.mesh) {
      square.mesh.geometry.dispose();
      this.remove(square.mesh);
    }
    square.mesh = null;
    square.root = square.data = square.wind = null;
    square.count = square.capacity = 0;
    square.cached = -1;
    square.memo = [];
  }

  /** Frees every square's blades and the field's materials. */
  dispose() {
    for (const { squares } of this.#tiles.values()) for (const s of squares) this.#release(s);
    this.#tiles.clear();
    this.nearMaterial.dispose();
    this.farMaterial.dispose();
  }
}

/** How many of a square's `count` blades (rank in `root`'s w, sorted) have rank ≤ `threshold`. */
function upperBound(root, count, threshold) {
  let [lo, hi] = [0, count];
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (root[mid * 4 + 3] <= threshold) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Packs the candidate at `o` of `d` as blade `i` of `square` (see `grassVertex`). */
function packBlade(d, o, square, i) {
  const r = square.root;
  r[i * 4] = d[o + F_X];
  r[i * 4 + 1] = d[o + F_Y];
  r[i * 4 + 2] = d[o + F_Z];
  r[i * 4 + 3] = d[o + F_RANK] / d[o + F_COVER];
  const w = square.data;
  w[i * 4] = (unorm16(d[o + F_COVER]) | (unorm16(d[o + F_HEIGHT] / HEIGHT_RANGE) << 16)) >>> 0;
  w[i * 4 + 1] = (snorm16(d[o + F_FACING_X]) | (snorm16(d[o + F_FACING_Z]) << 16)) >>> 0;
  w[i * 4 + 2] = (snorm16(d[o + F_GROUND_X]) | (snorm16(d[o + F_GROUND_Z]) << 16)) >>> 0;
  // render-engine's traits (truncated like its `u32(x · 127)`), and the lean.
  const lean = Math.round(clamp(d[o + F_LEAN] / Math.PI, 0, 1) * 1023);
  w[i * 4 + 3] =
    (d[o + F_SPECIES] |
      ((Math.trunc(d[o + F_TONE] * 127) & 127) << 2) |
      ((Math.trunc(d[o + F_BLADE] * 127) & 127) << 9) |
      ((Math.trunc(d[o + F_DRY] * 63) & 63) << 16) |
      (lean << 22)) >>>
    0;
  square.wind[i] = (quantize(d[o + F_UX], 10) | (quantize(d[o + F_BX], 11) << 10) | (quantize(d[o + F_BZ], 11) << 21)) >>> 0;
}
