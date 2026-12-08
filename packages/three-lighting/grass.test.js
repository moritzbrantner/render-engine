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
import { GrassField, GrassSpecies, GrassView, grassDistanceDensity, grassGroundColor, grassSupport, hash3, placeGrass } from './index.js';

const root = resolve(import.meta.dir, '../..');
const fixture = JSON.parse(await Bun.file(resolve(root, 'tests/fixtures/grass/place.json')).text());

const key = (species, [x, z]) => `${species},${x},${z}`;

test('placeGrass keeps the blades render-engine’s reference keeps', () => {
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
    const shape = [b.rank, b.threshold, ...b.facing, b.lean, b.tone, b.bladeValue, b.dryness];
    worst.shape = Math.max(worst.shape, ...shape.map((v, i) => Math.abs(v - r[[6, 7, 10, 11, 12, 13, 14, 15][i]])));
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
});

test('presets and helpers follow render-engine', () => {
  expect(GrassView.HIGH).toEqual({ distance: 120, near: 12, density: 1, lodDistance: 24, maxBlades: 400_000 });
  expect(GrassView.LOW.density).toBe(0.45);
  expect(grassDistanceDensity(GrassView.HIGH, 6)).toBe(1);
  expect(grassDistanceDensity(GrassView.HIGH, 24)).toBeCloseTo(0.25, 12);
  expect(grassDistanceDensity(GrassView.HIGH, 120)).toBe(0);
  // render-engine's MEADOW.ground_color().
  const ground = grassGroundColor(GrassSpecies.MEADOW);
  const green = [0.022, 0.05, 0.012].map((v, i) => (v + ([0.11, 0.24, 0.035][i] - v) * 0.72) * (1 - 0.25 * 0.55));
  ground.forEach((v, i) => expect(v).toBeCloseTo(green[i] + ([0.34, 0.28, 0.11][i] * 0.9 - green[i]) * 0.15, 12));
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
      // Its share (rank over coverage × tuft) against the distance's share of blades.
      const height = (data[i * 4] >>> 16) * (16 / 65535);
      const distance = Math.hypot(r[0] - eye[0], r[1] - eye[1], r[2] - eye[2]);
      const kept = grassDistanceDensity(view, distance);
      if (r[3] > kept) continue;
      const t = Math.min(Math.max((kept - r[3]) / Math.max(0.25 * kept, 1e-12), 0), 1);
      const fade = Math.min(Math.max((distance - 0.75 * view.distance) / (0.25 * view.distance), 0), 1);
      if (height * t * t * (3 - 2 * t) * (0.35 + 0.65 * (1 - fade * fade * (3 - 2 * fade))) < 0.004) continue;
      blades.set(`${data[i * 4 + 3] & 3},${r[0]},${r[2]}`, [...r]);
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

test('the workers draw what the main thread draws, in the same order', async () => {
  const view = { ...fixture.view, maxBlades: 1e9 };
  const cam = camera(fixture.eye, [0, 0, 0]);
  const fields = [0, 3].map((workers) => new GrassField({ species: fixture.species, view, budgetMs: Infinity, workers }));
  for (const field of fields) {
    field.addTile(fixture.tile);
    await settle(field, cam);
  }
  // Each square's blades, as drawn: the same arrays, though placed in bands of other sizes.
  const squares = fields.map((f) => f.children.filter((m) => m.visible).map((m) => m.geometry));
  expect(squares[0].length).toBe(squares[1].length);
  expect(squares[0].length).toBeGreaterThan(4);
  const byOrigin = (gs) => new Map(gs.map((g) => [`${g.attributes.grassRoot.array[0]},${g.attributes.grassRoot.array[2]}`, g]));
  const [main, workers] = squares.map(byOrigin);
  let compared = 0;
  for (const [key, a] of main) {
    const b = workers.get(key);
    expect(b).toBeDefined();
    expect(b.instanceCount).toBe(a.instanceCount);
    for (const name of ['grassRoot', 'grassData', 'grassWind']) {
      const size = a.attributes[name].itemSize;
      const [x, y] = [a.attributes[name].array, b.attributes[name].array];
      for (let i = 0; i < a.instanceCount * size; i++) if (x[i] !== y[i]) throw new Error(`${name} ${key} differs at ${i}`);
    }
    compared += a.instanceCount;
  }
  console.log(JSON.stringify({ squares: main.size, compared }));
  for (const f of fields) f.dispose();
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
  import { GrassField, GrassView, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/index.js';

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
