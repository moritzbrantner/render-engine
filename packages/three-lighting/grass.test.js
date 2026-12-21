// Procedural grass on WebGL 2 (#304, render-engine `grass`, #298): `placeGrass` keeps the blades
// render-engine's CPU reference keeps (tests/fixtures/grass/place.json, written by tests/grass.rs),
// a GrassField's squares hold and draw exactly those blades as the camera moves, placed on the main
// thread or in its module workers alike (#333), and in headless Chromium (SwiftShader) the field,
// placed in workers served as they are, draws, bends in the wind, stands still in still air and
// leaves a scene without grass as it was.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { PerspectiveCamera } from 'three';
import { coverageAt, groundAt, resolveTile, tileParts } from './dist/grass-place.js';
import { GrassField, GrassSpecies, GrassView, grassDistanceDensity, grassGroundColor, grassSupport, hash3, MAX_GRASS_SPECIES, placeGrass } from './dist/index.js';

const root = resolve(import.meta.dir, '../..');
const fixture = JSON.parse(await Bun.file(resolve(root, 'tests/fixtures/grass/place.json')).text());
// Six species, a lawn (#591, species 4) and a tinted meadow (5) in the second coverage set.
const eight = JSON.parse(await Bun.file(resolve(root, 'tests/fixtures/grass/place-eight.json')).text());

const key = (species, [x, z]) => `${species},${x},${z}`;

test('placeGrass keeps the blades render-engine’s reference keeps', () => matchesReference(fixture));

test('placeGrass keeps the reference’s blades of species 4 to 7 (#591)', () => {
  matchesReference(eight);
  const grown = new Set(eight.blades.map((b) => b[0]));
  expect([...grown].sort()).toEqual([0, 1, 4, 5]);
  // Without the second set species 4 to 7 grow nowhere, and the first four keep their blades.
  const first = placeGrass({ ...eight.tile, coverage1: null }, eight.species, eight.view, eight.eye);
  expect(first.every((b) => b.species < 4)).toBe(true);
  expect(first).toEqual(placeGrass(eight.tile, eight.species, eight.view, eight.eye).filter((b) => b.species < 4));
});

test('fine grass coverage preserves the terrain and scatter grid and interior patches', () => {
  const coverage = Array.from({ length: 17 ** 2 }, (_, k) => [Math.abs(k % 17 - 4) <= 2 ? 0 : 255, 0, 0, 0]);
  const coverage1 = new Uint8Array(coverage.length * 4);
  coverage1[(4 * 17 + 4) * 4] = 255;
  const tile = {
    origin: [0, 0], size: 4, samples: 3, heights: [0, 0, 1, 0, 2, 1, 0, 0, 0],
    coverage, coverage1, scatter: new Uint8Array(36).fill(127),
  };
  const t = resolveTile(tile);
  expect(coverageAt(t, 0.375, 1, 0)).toBe(0.5);
  expect(coverageAt(t, 4, 4, 0)).toBe(1);
  expect(coverageAt(t, 1, 1, 4)).toBe(1);
  expect(tileParts(t).map((part) => part.maxCoverage[4])).toEqual([255, 0, 0, 0]);
  const ground = new Float64Array(8);
  groundAt(t, 1, 1, ground);
  expect(ground[0]).toBe(1);
  expect(ground[4]).toBeCloseTo(127 / 255);
  const blades = placeGrass(tile, eight.species, eight.view, [1, 2, 1]);
  const lawn = blades.filter((b) => b.species === 0);
  expect(lawn.some((b) => b.root[0] < 0.5)).toBe(true);
  expect(lawn.some((b) => b.root[0] > 1.5)).toBe(true);
  expect(lawn.every((b) => b.root[0] < 0.5 || b.root[0] > 1.5)).toBe(true);
  for (const length of [0, 10, 16]) {
    expect(() => resolveTile({ ...tile, coverage: new Uint8Array(length * 4), coverage1: null })).toThrow();
  }
  expect(() => resolveTile({ ...tile, coverage1: tile.scatter })).toThrow();
  expect(() => resolveTile({ ...tile, scatter: coverage1 })).toThrow();
});

/** `placeGrass` against a fixture render-engine's `tests/grass.rs` writes. */
function matchesReference(fixture) {
  const blades = placeGrass(fixture.tile, fixture.species, fixture.view, fixture.eye);
  const ours = new Map(blades.map((b) => [key(b.species, b.cell), b]));
  const reference = fixture.blades;
  let missing = 0;
  const worst = { root: 0, height: 0, drawn: 0, shape: 0 };
  for (const r of reference) {
    const b = ours.get(key(r[0], [r[1], r[2]]));
    if (!b) {
      missing++;
      continue;
    }
    worst.root = Math.max(worst.root, ...b.root.map((v, i) => Math.abs(v - r[3 + i])));
    worst.height = Math.max(worst.height, Math.abs(b.height - r[8]));
    worst.drawn = Math.max(worst.drawn, Math.abs(b.drawnHeight - r[9]));
    const shape = [b.rank, b.threshold, ...b.facing, b.lean, b.tone, b.bladeValue, b.dryness, b.cover, b.canopyTop, b.clumpEdge];
    worst.shape = Math.max(worst.shape, ...shape.map((v, i) => Math.abs(v - r[[6, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18][i]])));
  }
  console.log(JSON.stringify({ reference: reference.length, ours: blades.length, missing, worst }));
  // f32 against f64 may move a blade across its threshold: a few per mille at most.
  expect(reference.length).toBeGreaterThan(500);
  expect(missing * 1000).toBeLessThanOrEqual(reference.length * 3);
  expect(Math.abs(blades.length - reference.length) * 1000).toBeLessThanOrEqual(reference.length * 3);
  // Roots within 1 mm (render-engine's placement test's tolerance); the shape as closely.
  expect(worst.root).toBeLessThan(1e-3);
  expect(worst.height).toBeLessThan(1e-4);
  expect(worst.drawn).toBeLessThan(1e-3);
  expect(worst.shape).toBeLessThan(1e-3);
}

test('grass ground colour combines the three channels after root occlusion', () => {
  const colors = { rootColor: [0.2, 0.5, 0.9], tipColor: [0.7, 0.25, 0.4], dryColor: [0.4, 0.8, 0.3] };
  for (const [rootOcclusion, dryness, expected] of [
    [0, 0, [0.56, 0.32, 0.54]],
    [0.5, 0, [0.49, 0.28, 0.4725]],
    [0.5, 0.8, [0.438, 0.456, 0.3915]],
  ]) {
    const actual = grassGroundColor({ ...colors, rootOcclusion, dryness });
    actual.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 12));
  }
  expect(grassGroundColor({})).toEqual(grassGroundColor(GrassSpecies.MEADOW));
});

test('grass ground colour reads only its palette properties', async () => {
  const samples = [];
  for (const metadata of [0, 32, 256]) {
    const input = { ...GrassSpecies.MEADOW };
    for (let i = 0; i < metadata; i++) input['tag' + i] = i;
    const metrics = { reads: 0, enumerations: 0 };
    const counted = new Proxy(input, {
      get(target, key) { metrics.reads++; return Reflect.get(target, key); },
      ownKeys(target) { metrics.enumerations++; return Reflect.ownKeys(target); },
    });
    expect(grassGroundColor(counted)).toEqual(grassGroundColor(GrassSpecies.MEADOW));
    samples.push({ dimensions: { properties: Object.keys(input).length }, metrics });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-grass-ground-color.jsonl'),
      samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const row of samples) expect(row.metrics).toEqual({ reads: 5, enumerations: 0 });
});

test('presets and helpers follow render-engine', () => {
  expect(GrassView.HIGH).toEqual({ distance: 120, near: 12, density: 1, lodDistance: 24, maxBlades: 400_000, scatterDensity: 1, maxScatter: 32_768, trampleExtent: 64, trampleTexels: 256 });
  expect([GrassSpecies.MEADOW.recovery, GrassSpecies.SHORT.recovery, GrassSpecies.TALL_DRY.recovery]).toEqual([4, 1.5, 9]);
  expect(GrassView.LOW.density).toBe(0.45);
  expect(grassDistanceDensity(GrassView.HIGH, 6)).toBe(1);
  expect(grassDistanceDensity(GrassView.HIGH, 24)).toBeCloseTo(0.25, 12);
  expect(grassDistanceDensity(GrassView.HIGH, 120)).toBe(0);
  // render-engine's MEADOW.ground_color().
  const ground = grassGroundColor(GrassSpecies.MEADOW);
  const green = [0.03, 0.065, 0.016].map((v, i) => (v + ([0.16, 0.32, 0.05][i] - v) * 0.72) * (1 - 0.25 * 0.55));
  ground.forEach((v, i) => expect(v).toBeCloseTo(green[i] + ([0.34, 0.28, 0.11][i] * 0.9 - green[i]) * 0.15, 12));
  // render-engine's LAWN (#591): its ground colour its green alone, no dry share.
  expect(GrassSpecies.LAWN).toMatchObject({ density: 1400, height: [0.04, 0.08], coverClumping: 0, dryness: 0, broadBlades: 0, stiffness: 2.5 });
  const lawn = GrassSpecies.LAWN;
  grassGroundColor(lawn).forEach((v, i) => expect(v).toBeCloseTo((lawn.rootColor[i] + (lawn.tipColor[i] - lawn.rootColor[i]) * 0.72) * (1 - 0.25 * lawn.rootOcclusion), 12));
  expect(MAX_GRASS_SPECIES).toBe(8);
  expect(() => new GrassField({ species: Array(9).fill(lawn) })).toThrow();
  expect(() => new GrassField().addTile({ ...fixture.tile, coverage1: new Uint8Array(4) })).toThrow();
  expect(grassSupport('webgl2')).toEqual({ supported: true, placement: 'cpu' });
  expect(grassSupport('webgpu')).toEqual({ supported: true, placement: 'gpu' });
  expect(hash3(-3, 7, 11).length).toBe(3);
  expect(() => new GrassField().addTile({ ...fixture.tile, samples: 3 })).toThrow();
  expect(() => new GrassField().addTile({ ...fixture.tile, split: 'diagonal' })).toThrow();
  // Tiles of different samples share a field, as a chunk's levels of detail do (#308).
  const mixed = new GrassField({ species: fixture.species });
  mixed.addTile(fixture.tile);
  const coarse = { origin: [100, 100], size: 16, samples: 9, heights: new Float32Array(81), coverage: new Uint8Array(81 * 4) };
  expect(() => mixed.addTile(coarse)).not.toThrow();
});

test('coverClumping 0 thins evenly however much blades clump; 1 grows whole clumps', () => {
  // render-engine's `no_cover_clumping_thins_evenly_however_much_blades_clump`: each square metre
  // keeps the coverage's share of the blades it holds at full coverage.
  const size = 12;
  const samples = 13;
  const flat = (coverage) => ({
    origin: [0, 0],
    size,
    samples,
    heights: new Float32Array(samples * samples),
    coverage: new Uint8Array(samples * samples * 4).map((_, i) => (i % 4 === 0 ? Math.round(coverage * 255) : 0)),
  });
  const view = { ...GrassView.HIGH, near: 60 };
  const eye = [6, 1.7, 6];
  const perMetre = (blades) => {
    const n = new Array(size * size).fill(0);
    for (const b of blades) n[Math.min(Math.floor(b.root[2]), size - 1) * size + Math.min(Math.floor(b.root[0]), size - 1)]++;
    return n;
  };
  const thinning = (species) => {
    const s = [{ ...species, edgeNoise: 0 }];
    const full = perMetre(placeGrass(flat(1), s, view, eye));
    const kept = perMetre(placeGrass(flat(0.3), s, view, eye));
    const shares = kept.map((k, i) => k / full[i]);
    const mean = shares.reduce((a, v) => a + v, 0) / shares.length;
    const spread = Math.sqrt(shares.reduce((a, v) => a + (v - mean) ** 2, 0) / shares.length) / mean;
    return { share: kept.reduce((a, v) => a + v, 0) / full.reduce((a, v) => a + v, 0), spread };
  };
  const coverage = Math.round(0.3 * 255) / 255;
  for (const clumping of [0, 0.6, 1]) {
    const { share, spread } = thinning({ ...GrassSpecies.MEADOW, clumping, coverClumping: 0 });
    expect(Math.abs(share - coverage)).toBeLessThan(0.015);
    expect(spread).toBeLessThan(0.1);
  }
  const clumps = thinning({ ...GrassSpecies.MEADOW, coverClumping: 1 });
  expect(Math.abs(clumps.share - coverage)).toBeLessThan(0.03);
  expect(clumps.spread).toBeGreaterThan(0.3);
});

/** The blades a field draws this frame, as its shader keeps them (`grassVertex`), by key. */
function drawn(field, eye, view) {
  const blades = new Map();
  for (const mesh of field.children) {
    if (!mesh.visible) continue;
    const g = mesh.geometry;
    const rootArray = g.attributes.grassRoot.array;
    const data = g.attributes.grassData.array;
    for (let i = 0; i < g.instanceCount; i++) {
      const r = rootArray.subarray(i * 4, i * 4 + 4);
      // Its share (rank over cover × tuft) against the distance's share of blades; the share's
      // sign bit is the species' third (#591).
      const share = Math.abs(r[3]);
      const species = (data[i * 4 + 3] & 3) | (r[3] < 0 || Object.is(r[3], -0) ? 4 : 0);
      const height = (data[i * 4] >>> 16) * (16 / 65535);
      const distance = Math.hypot(r[0] - eye[0], r[1] - eye[1], r[2] - eye[2]);
      const kept = grassDistanceDensity(view, distance);
      if (share > kept) continue;
      const t = Math.min(Math.max((kept - share) / Math.max(0.25 * kept, 1e-12), 0), 1);
      const fade = Math.min(Math.max((distance - 0.75 * view.distance) / (0.25 * view.distance), 0), 1);
      if (height * t * t * (3 - 2 * t) * (0.35 + 0.65 * (1 - fade * fade * (3 - 2 * fade))) < 0.004) continue;
      blades.set(`${species},${r[0]},${r[2]}`, [...r]);
    }
  }
  return blades;
}

/** A camera at `eye` looking at `target`, its matrices up to date; wide enough for the whole tile. */
function camera(eye, target) {
  const c = new PerspectiveCamera(100, 2, 0.1, 500);
  c.position.set(...eye);
  c.lookAt(...target);
  c.updateMatrixWorld();
  return c;
}

/** An update that places everything in view: on the workers, then appended; or at once. */
async function settle(field, cam) {
  field.update(cam, 64);
  for (let k = 0; k < 50 && field.work.pending > 0; k++) {
    await field.settled();
    field.update(cam, 64);
  }
}

// On the main thread (`workers: 0`, as where workers are unavailable) and on the workers (#333).
for (const workers of [0, 2]) {
  test(`a field’s squares draw the reference’s blades as the camera comes and goes (${workers} workers)`, async () => {
    const view = { ...fixture.view, maxBlades: 1e9 };
    const field = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers });
    field.addTile(fixture.tile);
    // From far off towards the tile and back: squares extend their blades, then let them go.
    const target = [0, 0, 0];
    const path = [[-28, 4, 2], [-20, 3, 2], [-16, 2.2, 2], fixture.eye, [-16, 2.2, 2], [-28, 4, 2]];
    const cached = [];
    for (const eye of path) {
      await settle(field, camera(eye, target));
      expect(field.work.workers).toBe(workers);
      const ours = drawn(field, eye, view);
      // The reference's blades with this eye, roots in f32 like the stored ones.
      const reference = placeGrass(fixture.tile, fixture.species, view, eye);
      let missing = 0;
      for (const b of reference) {
        const k = `${b.species},${Math.fround(b.root[0])},${Math.fround(b.root[2])}`;
        if (!ours.has(k)) missing++;
      }
      const extra = ours.size - (reference.length - missing);
      cached.push(field.work.cached);
      expect(field.work.pending).toBe(0);
      // The stored share (f32) and height (16 bits) may move a blade across its threshold or the
      // 4 mm it needs to be drawn: a few per mille.
      console.log(JSON.stringify({ workers, eye, reference: reference.length, missing, extra, cached: field.work.cached }));
      expect(missing * 1000).toBeLessThanOrEqual(reference.length * 3);
      expect(Math.abs(extra) * 1000).toBeLessThanOrEqual(reference.length * 3);
    }
    // Coming closer places more; back far off, the squares let go of what that view no longer needs.
    expect(cached[3]).toBeGreaterThan(4 * cached[0]);
    expect(cached[5]).toBeLessThan(cached[3] / 2);
    // Beyond the view's distance, and out of view, for longer than `keepFrames`: nothing is kept.
    // Out of view for long enough, squares free everything.
    field.keepFrames = 0;
    field.update(camera([-60, 6, 2], [-120, 0, 2]), 64);
    field.update(camera([-60, 6, 2], [-120, 0, 2]), 64);
    expect(field.work.squares).toBe(0);
    expect(field.work.cached).toBe(0);
    expect(field.children.length).toBe(0);
    field.dispose();
  });
}

// More than four species (#591): a field of the eight-species fixture draws the reference's
// blades of every species, its third bit carried in the share's sign through the workers too.
for (const workers of [0, 2]) {
  test(`a field draws the reference’s blades of species 4 to 7 (${workers} workers)`, async () => {
    const view = { ...eight.view, maxBlades: 1e9 };
    const field = new GrassField({ species: eight.species, view, budgetMs: Infinity, workers });
    field.addTile(eight.tile);
    await settle(field, camera(eight.eye, [0, 0, 0]));
    const ours = drawn(field, eight.eye, view);
    const reference = placeGrass(eight.tile, eight.species, view, eight.eye);
    const missing = reference.filter((b) => !ours.has(`${b.species},${Math.fround(b.root[0])},${Math.fround(b.root[2])}`)).length;
    const bySpecies = (keys) => [0, 1, 4, 5].map((s) => keys.filter((k) => k === s).length);
    const drawnSpecies = bySpecies([...ours.keys()].map((k) => Number(k.split(',')[0])));
    const referenceSpecies = bySpecies(reference.map((b) => b.species));
    console.log(JSON.stringify({ workers, reference: reference.length, missing, drawnSpecies, referenceSpecies }));
    expect(missing * 1000).toBeLessThanOrEqual(reference.length * 3);
    drawnSpecies.forEach((n, i) => expect(Math.abs(n - referenceSpecies[i]) * 100).toBeLessThanOrEqual(referenceSpecies[i] + 100));
    expect(Math.min(...referenceSpecies)).toBeGreaterThan(20);
    field.dispose();
  });
}

test('culling regions cover irregular grass and scatter grids once with conservative shared edges', () => {
  for (const cells of [1, 3, 17, 64]) {
    const samples = cells + 1;
    const heights = new Float32Array(samples ** 2);
    const coverage = new Uint8Array(4 * samples ** 2);
    const scatter = coverage.slice();
    const center = Math.floor(cells / 2);
    const index = center * samples + center;
    heights[index] = 7;
    coverage[4 * index] = 200;
    scatter[4 * index + 2] = 180;
    const parts = tileParts(resolveTile({ origin: [-32, -32], samples, size: cells * 8, heights, coverage, scatter }));
    expect(parts.length).toBeLessThanOrEqual(64);
    const visits = new Uint8Array(cells ** 2);
    for (const { min, max, hi, maxCoverage, maxScatter } of parts) {
      const [x0, z0, x1, z1] = [...min, ...max].map(v => (v + 32) / 8);
      expect(x1 > x0 && z1 > z0).toBe(true);
      for (let z = z0; z < z1; z++) for (let x = x0; x < x1; x++) visits[z * cells + x]++;
      const includes = x0 <= center && center <= x1 && z0 <= center && center <= z1;
      expect([hi, maxCoverage[0], maxScatter[2]]).toEqual(includes ? [7, 200, 180] : [0, 0, 0]);
    }
    expect(visits.every(n => n === 1)).toBe(true);
  }
});

for (const workers of [0, 2]) {
  test(`large tiles cull before drawing without losing blade roots (${workers} workers)`, async () => {
    const tile = { ...fixture.tile, origin: [-32, 0], size: 64 };
    const view = { ...fixture.view, distance: 80, near: 9, lodDistance: 12, maxBlades: 1e9 };
    const eye = [0, 4, -16];
    const field = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers });
    field.addTile(tile);
    await settle(field, camera(eye, [0, 0, 32]));
    const reference = placeGrass(tile, fixture.species, view, eye);
    const roots = drawn(field, eye, view);
    const missing = reference.filter(b => !roots.has(`${b.species},${Math.fround(b.root[0])},${Math.fround(b.root[2])}`));
    const submitted = field.work.blades.near + field.work.blades.far;
    console.log({ workers, submitted, kept: roots.size, reference: reference.length, missing: missing.length });
    field.dispose();
    expect(reference.length).toBeGreaterThan(1000);
    expect(missing.length).toBeLessThan(reference.length * 0.003);
    expect(roots.size).toBeLessThanOrEqual(reference.length * 1.003);
    expect(submitted).toBeLessThan(reference.length * 1.75);
  });
}

test('a field over its cap thins evenly, as a lower density would (#341)', async () => {
  // A cap of a quarter of what the view keeps: the list keeps that share everywhere (low
  // coverage as much as full), so it draws the reference's blades at that lower density.
  const open = { ...fixture.view, maxBlades: 1e9 };
  const free = new GrassField({ species: fixture.species, view: open, budgetMs: Infinity, workers: 0 });
  free.addTile(fixture.tile);
  const cam = camera(fixture.eye, [0, 0, 0]);
  await settle(free, cam);
  const all = free.work.blades.near + free.work.blades.far;
  free.dispose();
  const view = { ...fixture.view, lodDistance: 1e3, maxBlades: Math.floor(all / 8) };
  const field = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers: 0 });
  field.addTile(fixture.tile);
  await settle(field, cam);
  const thin = field.work.thin.near;
  expect(thin).toBeGreaterThan(0.1);
  expect(thin).toBeLessThan(0.5);
  const thinned = { ...view, density: view.density * thin };
  const ours = drawn(field, fixture.eye, thinned);
  const reference = placeGrass(fixture.tile, fixture.species, thinned, fixture.eye);
  let missing = 0;
  for (const b of reference) {
    if (!ours.has(`${b.species},${Math.fround(b.root[0])},${Math.fround(b.root[2])}`)) missing++;
  }
  console.log(JSON.stringify({ thin, reference: reference.length, ours: ours.size, missing }));
  expect(reference.length).toBeGreaterThan(50);
  expect(missing * 1000).toBeLessThanOrEqual(reference.length * 5);
  expect(Math.abs(ours.size - (reference.length - missing)) * 1000).toBeLessThanOrEqual(reference.length * 5);
  field.dispose();
});

/**
 * Every blade `field` draws, packed as stored (root, data, wind) by species and root: fields that
 * placed in other bands, pages or threads compare blade for blade.
 */
function packedBlades(field) {
  const all = new Map();
  for (const m of field.children.filter((m) => m.visible && m.geometry?.attributes.grassRoot)) {
    const { grassRoot, grassData, grassWind } = m.geometry.attributes;
    for (let i = 0; i < m.geometry.instanceCount; i++) {
      const r = grassRoot.array.subarray(i * 4, i * 4 + 4);
      all.set(`${grassData.array[i * 4 + 3] & 3},${r[0]},${r[2]}`, [...r, ...grassData.array.subarray(i * 4, i * 4 + 4), grassWind.array[i]].join());
    }
  }
  return all;
}

/** A field per count of `workers` over `tiles`, settled for `cam`: what each draws, packed. */
async function placedOn(workers, tiles, view, cam) {
  const fields = workers.map((n) => new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers: n }));
  for (const field of fields) {
    for (const tile of tiles) field.addTile(tile);
    await settle(field, cam);
  }
  const blades = fields.map(packedBlades);
  console.log(JSON.stringify({ workers, tiles: tiles.length, blades: blades.map((b) => b.size), meshes: fields.map((f) => f.children.filter((m) => m.visible).length) }));
  for (const f of fields) f.dispose();
  return blades;
}

test('the workers draw what the main thread draws', async () => {
  const view = { ...fixture.view, maxBlades: 1e9 };
  // Every blade drawn, packed as stored: the same, though placed in bands (and kept over pages)
  // of other sizes.
  const [main, workers] = await placedOn([0, 3], [fixture.tile], view, camera(fixture.eye, [0, 0, 0]));
  expect(main.size).toBeGreaterThan(1000);
  expect(workers.size).toBe(main.size);
  for (const [key, packed] of main) expect(workers.get(key)).toBe(packed);
});

test('workers preserve coverage subdivisions independently of the height grid', async () => {
  const view = { ...fixture.view, maxBlades: 1e9 };
  const n = (fixture.tile.samples - 1) * 3 + 1;
  const coverage = Array.from({ length: n * n }, (_, i) => [i % n < n / 2 ? 255 : 0, 0, 0, 0]);
  const tile = { ...fixture.tile, coverage };
  const [main, worker] = await placedOn([0, 1], [tile], view, camera(fixture.eye, [0, 0, 0]));
  expect(main.size).toBeGreaterThan(0);
  expect(worker).toEqual(main);
});

// A tile is cut into up to 8 × 8 squares (`tileParts`; worldgen's 64 m tiles are): a worker keeps
// each square's lattices under a key of its own, so squares of neighbouring tiles never share them
// (#594: keys of 16 squares a tile collided, and a worker placed a square on another's lattices,
// a third fewer blades and the wrong clumps there, by how the jobs fell to the workers).
test('a worker keeps the squares of neighbouring large tiles apart (#594)', async () => {
  const view = { ...fixture.view, distance: 80, near: 9, lodDistance: 12, maxBlades: 1e9 };
  const tiles = [-64, 0].map((x) => ({ ...fixture.tile, origin: [x, 0], size: 64 }));
  expect(tileParts(resolveTile(tiles[0])).length).toBe(64);
  // One worker places every square: a key two squares shared would hand it the other's lattices.
  const [main, worker] = await placedOn([0, 1], tiles, view, camera([0, 6, -8], [0, 0, 40]));
  expect(main.size).toBeGreaterThan(10_000);
  let differ = 0;
  for (const [key, packed] of main) if (worker.get(key) !== packed) differ++;
  expect({ differ, size: worker.size }).toEqual({ differ: 0, size: main.size });
});

// A new page goes up whole: under an upload budget no page holds more than the budget sends in
// one update, so no update's uploads pass it (#575), and the field draws the same blades. Bands of
// a millisecond's placing (2048 blades at most) fit the budget's pages.
test('under an upload budget no page outgrows it, no update uploads past it, and the blades are the same', async () => {
  // Ten times the fixture's density, every blade kept out to the view's distance: without a
  // budget, the nearest squares fill pages of 16 384 blades (576 KiB).
  const species = fixture.species.map((s) => ({ ...s, density: 10 * s.density }));
  const view = { ...fixture.view, density: 1, near: 24, lodDistance: 24, maxBlades: 1e9 };
  const cam = camera(fixture.eye, [0, 0, 0]);
  const pages = (f) => f.children.filter((m) => m.geometry?.attributes.grassWind).map((m) => m.geometry.attributes.grassWind.count);
  const run = (budget) => {
    const field = new GrassField({ species, view, budgetMs: 1, workers: 0 });
    field.uploadBudget = budget;
    field.addTile(fixture.tile);
    const uploads = [];
    for (let k = 0; k < 3000 && (k === 0 || field.work.pending > 0); k++) {
      field.update(cam, 64);
      uploads.push(field.work.pages.uploadBytes);
    }
    field.update(cam, 64);
    return { field, uploads };
  };
  const budget = 256 * 1024;
  const free = run(Infinity);
  const held = run(budget);
  const largest = (r) => Math.max(...pages(r.field));
  const most = (r) => Math.max(...r.uploads);
  console.log(JSON.stringify({ budget, free: { largest: largest(free), most: most(free), pages: pages(free.field).length }, held: { largest: largest(held), most: most(held), pages: pages(held.field).length, updates: held.uploads.length } }));
  expect(largest(free) * 36).toBeGreaterThan(budget);
  expect(held.field.work.pending).toBe(0);
  expect(largest(held) * 36).toBeLessThanOrEqual(budget);
  expect(held.uploads.every((b) => b <= budget)).toBe(true);
  const [ours, theirs] = [packedBlades(held.field), packedBlades(free.field)];
  expect(ours.size).toBeGreaterThan(100_000);
  expect(ours.size).toBe(theirs.size);
  for (const [key, packed] of theirs) expect(ours.get(key)).toBe(packed);
  free.field.dispose();
  held.field.dispose();
});

test('a worker cancels only the named queued job and keeps the remaining order', async () => {
  const worker = new Worker(new URL('./fixtures/grass-worker-queue.js', import.meta.url), { type: 'module' });
  const place = job => ({ type: 'place', job, squares: [] });
  const cancel = job => ({ type: 'cancel', job });
  const replies = [];
  try {
    await new Promise((resolve, reject) => {
      worker.onerror = event => reject(new Error(event.message));
      worker.onmessage = ({ data }) => {
        replies.push([data.type, data.job]);
        if (data.job === 3) worker.postMessage([cancel(1), place(4)]);
        if (data.job === 4) resolve();
      };
      worker.postMessage([place(1), place(2), place(3), cancel(2), cancel(2), cancel(99)]);
    });
    expect(replies).toEqual([['cancelled', 2], ['placed', 1], ['placed', 3], ['placed', 4]]);
  } finally {
    worker.terminate();
  }
});

test('a field places on the main thread when its workers fail', async () => {
  const view = { ...fixture.view, maxBlades: 1e9 };
  const cam = camera(fixture.eye, [0, 0, 0]);
  const reference = placeGrass(fixture.tile, fixture.species, view, fixture.eye).length;
  const [Real, warn] = [globalThis.Worker, console.warn];
  const warnings = [];
  console.warn = (m) => warnings.push(m);
  try {
    // A worker that fails to load (a bundler that left it out), and one that cannot be made.
    globalThis.Worker = class {
      constructor() {
        setTimeout(() => this.onerror?.({ message: 'not found' }), 5);
      }
      postMessage() {}
      terminate() {}
    };
    const failing = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers: 2 });
    failing.addTile(fixture.tile);
    failing.update(cam, 64);
    expect(failing.work.workers).toBe(2);
    expect(failing.work.pending).toBeGreaterThan(0);
    await failing.settled();
    failing.update(cam, 64);
    expect(failing.work.workers).toBe(0);
    expect(failing.work.pending).toBe(0);
    expect(drawn(failing, fixture.eye, view).size).toBeGreaterThan(reference * 0.99);
    failing.dispose();
    globalThis.Worker = class {
      constructor() {
        throw new Error('no workers here');
      }
    };
    const none = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers: 2 });
    none.addTile(fixture.tile);
    none.update(cam, 64);
    expect(none.work.workers).toBe(0);
    expect(none.work.pending).toBe(0);
    none.dispose();
  } finally {
    globalThis.Worker = Real;
    console.warn = warn;
  }
  expect(warnings).toEqual(['GrassField: placing on the main thread (not found)', 'GrassField: placing on the main thread (no workers here)']);
});

test('jobs of squares that left the view, of a removed tile or of old species come to nothing', async () => {
  const view = { ...fixture.view, maxBlades: 1e9 };
  const near = camera(fixture.eye, [0, 0, 0]);
  const away = camera(fixture.eye, [-120, 0, 2]);
  const field = new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers: 1 });
  const tile = field.addTile(fixture.tile);
  // Looking away at once: the jobs not yet started are cancelled (one already running is kept).
  field.update(near, 64);
  expect(field.work.jobs).toBeGreaterThan(0);
  field.update(away, 64);
  expect(field.work.squares).toBe(0);
  await field.settled();
  field.update(away, 64);
  expect(field.work.jobs).toBe(0);
  const kept = field.work.cached;
  // A tile removed while its squares are being placed: nothing of it comes back.
  field.update(near, 64);
  field.removeTile(tile);
  await field.settled();
  field.update(near, 64);
  expect(field.work.squares).toBe(0);
  expect(field.work.cached).toBe(0);
  expect(field.children.length).toBe(0);
  // New species while placing: the blades of the old ones are dropped, the new ones placed.
  field.addTile(fixture.tile);
  field.update(near, 64);
  field.setSpecies(fixture.species.slice(0, 1));
  await settle(field, near);
  const reference = placeGrass(fixture.tile, fixture.species.slice(0, 1), view, fixture.eye);
  const ours = drawn(field, fixture.eye, view);
  expect([...ours.keys()].every((k) => k.startsWith('0,'))).toBe(true);
  expect(Math.abs(ours.size - reference.length) * 1000).toBeLessThanOrEqual(reference.length * 3);
  console.log(JSON.stringify({ kept, reference: reference.length, ours: ours.size }));
  field.dispose();
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { GrassField, GrassSpecies, GrassView, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const fixture = await (await fetch('/tests/fixtures/grass/place.json')).json();
  window.run = async () => {
    const [W, H] = [96, 64];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.ambient = { color: [0.6, 0.7, 1], brightness: 800 };
    lighting.sun = { direction: [0.4, -0.6, 0.3], color: [1, 1, 1], illuminance: 30000, shadows: { numCascades: 1, minDistance: 0.1, firstCascadeFarBound: 60, maxDistance: 60, overlapProportion: 0.2, depthBias: 0.02, normalBias: 1.8 } };
    lighting.pointLights = [{ position: [-6, 1.5, 1], color: [1, 0.6, 0.3], intensity: 20000, range: 12, radius: 0.1, shadows: null }];
    lighting.clearColor = [0.4, 0.5, 0.7];
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 500);
    camera.position.set(-14, 2, 0);
    camera.lookAt(4, 0, 0);
    camera.updateMatrixWorld();
    const scene = new THREE.Scene();
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(64, 64).rotateX(-Math.PI / 2), new LitMaterial({ baseColor: [0.12, 0.09, 0.05] }));
    ground.position.y = -0.8;
    ground.receiveShadow = true;
    scene.add(ground);
    const frame = (time) => {
      lighting.time = time;
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const diff = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 8 ? 1 : 0), 0);
    const same = (a, b) => a.every((v, i) => v === b[i]);
    const bare = frame(1);
    // A field with species but no tiles (and one with neither) draws nothing.
    const field = new GrassField({ species: fixture.species, view: { ...GrassView.HIGH, lodDistance: 10 }, budgetMs: Infinity });
    scene.add(field);
    field.update(camera, H);
    const empty = same(frame(1), bare);
    field.addTile(fixture.tile);
    field.update(camera, H);
    // Placed in module workers served as they are (#333), then appended.
    for (let k = 0; k < 50 && field.work.pending > 0; k++) {
      await field.settled();
      field.update(camera, H);
    }
    const work = JSON.parse(JSON.stringify(field.work));
    lighting.wind = null;
    const grassy = frame(1);
    const still = same(frame(2), grassy);
    lighting.wind = { direction: [0, 1], strength: 1 };
    const a = frame(1);
    const b = frame(2);
    scene.remove(field);
    const removed = same(frame(1), bare);
    return { empty, shows: diff(grassy, bare), still, moved: diff(a, b), removed, work, error: renderer.getContext().getError() };
  };
  // More than four species (#591): species 5 (red) alone, then species 1 (green) alone, over the
  // whole tile from above; the sums of red and green of each frame.
  window.colours = async () => {
    const [W, H] = [48, 48];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.ambient = { color: [0.6, 0.7, 1], brightness: 800 };
    lighting.sun = { direction: [0.4, -0.6, 0.3], color: [1, 1, 1], illuminance: 30000, shadows: null };
    lighting.clearColor = [0.4, 0.4, 0.4];
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
    camera.position.set(0, 12, 0.01);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    const coloured = (c) => ({ ...GrassSpecies.SHORT, density: 400, rootColor: c.map((v) => v * 0.5), tipColor: c, dryColor: c, dryness: 0, variation: 0 });
    const [green, red] = [[0.02, 0.5, 0.02], [0.5, 0.02, 0.02]];
    const species = [GrassSpecies.MEADOW, coloured(green), GrassSpecies.TALL_DRY, GrassSpecies.SHORT, GrassSpecies.LAWN, coloured(red), GrassSpecies.SHORT, GrassSpecies.MEADOW];
    const n = fixture.tile.samples * fixture.tile.samples;
    const sums = [];
    for (const [first, second] of [[[0, 0, 0, 0], [0, 255, 0, 0]], [[0, 255, 0, 0], [0, 0, 0, 0]]]) {
      const scene = new THREE.Scene();
      const field = new GrassField({ species, view: { ...GrassView.HIGH, near: 200, distance: 400, maxBlades: 1e9 }, budgetMs: Infinity });
      scene.add(field);
      const fill = (c) => Uint8Array.from({ length: n * 4 }, (_, i) => c[i % 4]);
      field.addTile({ ...fixture.tile, coverage: fill(first), coverage1: fill(second) });
      field.update(camera, H);
      for (let k = 0; k < 50 && field.work.pending > 0; k++) {
        await field.settled();
        field.update(camera, H);
      }
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      const sum = (c) => pixels.reduce((s, v, i) => (i % 4 === c ? s + v : s), 0);
      sums.push([sum(0), sum(1)]);
      field.dispose();
    }
    return { red: sums[0], green: sums[1], error: renderer.getContext().getError() };
  };
  window.ready = true;
</script>`;

const server = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(request) {
    const path = decodeURIComponent(new URL(request.url).pathname);
    if (path === '/') return new Response(page, { headers: { 'content-type': 'text/html' } });
    const file = resolve(root, `.${path}`);
    if (!file.startsWith(`${root}/`)) return new Response(null, { status: 403 });
    const body = Bun.file(file);
    return (await body.exists()) ? new Response(body) : new Response(null, { status: 404 });
  },
});

// CI installs Chromium for this test; elsewhere it is skipped without one.
let browser = null;
try {
  browser = await chromium.launch({ headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'] });
} catch (error) {
  if (process.env.CI) throw error;
  console.warn(`grass.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('the field draws, bends in the wind and stands still in still air', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.run());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.empty).toBe(true);
  expect(r.removed).toBe(true);
  expect(r.work.workers).toBeGreaterThan(0);
  expect(r.work.pending).toBe(0);
  expect(r.work.blades.near).toBeGreaterThan(1000);
  expect(r.work.blades.far).toBeGreaterThan(1000);
  expect(r.shows).toBeGreaterThan(4000);
  expect(r.still).toBe(true);
  expect(r.moved).toBeGreaterThan(500);
}, 300_000);

test.skipIf(!browser)('species 4 to 7 draw in their own colours (#591)', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.colours());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  // Species 5 draws red, not as species 1 (green).
  expect(r.red[0]).toBeGreaterThan(2 * r.red[1]);
  expect(r.green[1]).toBeGreaterThan(2 * r.green[0]);
}, 300_000);
