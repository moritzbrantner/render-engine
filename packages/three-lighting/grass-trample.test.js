// Grass that reacts to objects on WebGL 2 (#590, render-engine `grass/trample.rs`): the window and
// contacts are render-engine's (tests/fixtures/grass/trample.json, written by
// tests/grass_trample.rs), and in headless Chromium (SwiftShader) a GrassField's trample map is
// the reference's frame after frame, a ball leaves a trail that stands up again, and a field whose
// trails have recovered, or that nothing touches, draws exactly the frame without interactors.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { resolveTile } from './dist/grass-place.js';
import { groundAt } from './dist/grass-place.js';
import { GrassSpecies, TRAMPLE_REST_AGE, TRAMPLE_REST_CRUSH, trampleContacts, trampleWindow } from './dist/index.js';

const root = resolve(import.meta.dir, '../..');
const fixture = JSON.parse(await Bun.file(resolve(root, 'tests/fixtures/grass/trample.json')).text());

test('the window follows render-engine’s and the contacts find the ground under them', () => {
  const t = resolveTile(fixture.tile);
  const g = new Float64Array(8);
  const ground = (x, z) => {
    if (x < t.origin[0] || z < t.origin[1] || x >= t.origin[0] + t.size || z >= t.origin[1] + t.size) return null;
    groundAt(t, x, z, g);
    return [g[0], -g[1] / g[2], -g[3] / g[2]];
  };
  const { trampleExtent, trampleTexels } = fixture.view;
  let stamped = 0;
  for (const f of fixture.frames) {
    const w = trampleWindow(f.eye, trampleExtent, trampleTexels);
    expect([w.originX, w.originZ]).toEqual(f.origin);
    // MEADOW's tallest blade (render-engine `GrassSpecies::tallest`).
    const contacts = trampleContacts(f.interactors, ground, f.eye, w, 0.6 * 1.24 * 1.325);
    // The ball and, for a while, the body: the hovering one (second) reaches no grass.
    expect(contacts.length).toBe(Math.max(f.interactors.length - 1, 0));
    stamped += contacts.length;
  }
  expect(stamped).toBeGreaterThan(16);
  expect(GrassSpecies.MEADOW.recovery).toBe(fixture.species[0].recovery);
  expect([...GrassSpecies.MEADOW.trailTint]).toEqual([1.25, 1.2, 0.95]);
  fixture.species[0].trailTint.forEach((v, i) => expect(v).toBeCloseTo(GrassSpecies.MEADOW.trailTint[i], 6));
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { GrassField, GrassView, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const fixture = await (await fetch('/tests/fixtures/grass/trample.json')).json();
  const halves = (h) => {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    return s * (e === 0 ? m * 2 ** -24 : e === 31 ? Infinity : (1 + m / 1024) * 2 ** (e - 15));
  };
  /** The map a field reads, by slot: [x, z, crush, age] each. */
  const map = (renderer, field) => {
    const t = field.trample;
    const n = t.texels;
    const out = new Uint16Array(n * n * 4);
    renderer.readRenderTargetPixels(t.targets[t.current], 0, 0, n, n, out);
    return Array.from(out, halves);
  };

  window.stampFixture = async () => {
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const field = new GrassField({ species: fixture.species, view: { ...GrassView.HIGH, ...fixture.view }, workers: 0 });
    field.addTile(fixture.tile);
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    const frames = [];
    for (const f of fixture.frames) {
      camera.position.set(...f.eye);
      camera.lookAt(f.eye[0], f.eye[1] - 1, f.eye[2] + 4);
      field.update(camera, 64);
      field.setInteractors(f.interactors);
      const read = field.stamp(renderer, f.time);
      if (!read) {
        frames.push(null);
        continue;
      }
      const texels = map(renderer, field);
      const t = field.trample;
      frames.push({ origin: [t.window.originX, t.window.originZ], texels });
    }
    field.dispose();
    return { frames, n: fixture.view.trampleTexels, error: renderer.getContext().getError() };
  };

  window.trail = async () => {
    const [W, H] = [128, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.ambient = { color: [0.6, 0.7, 1], brightness: 800 };
    lighting.sun = { direction: [0.4, -0.6, 0.3], color: [1, 1, 1], illuminance: 30000, shadows: { numCascades: 1, minDistance: 0.1, firstCascadeFarBound: 30, maxDistance: 30, overlapProportion: 0.2, depthBias: 0.02, normalBias: 1.8 } };
    lighting.clearColor = [0.4, 0.5, 0.7];
    lighting.wind = null;
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 500);
    camera.position.set(-3, 2.2, -2);
    camera.lookAt(0, 0, 0.5);
    camera.updateMatrixWorld();
    const scene = new THREE.Scene();
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(32, 32).rotateX(-Math.PI / 2), new LitMaterial({ baseColor: [0.12, 0.09, 0.05] }));
    ground.receiveShadow = true;
    scene.add(ground);
    const flat = { ...fixture.tile, heights: fixture.tile.heights.map(() => 0) };
    const field = new GrassField({ species: [fixture.species[0], { ...fixture.species[0], recovery: 1.5, height: [0.07, 0.18] }], view: { ...GrassView.HIGH, ...fixture.view }, budgetMs: Infinity, workers: 0 });
    field.addTile(flat);
    scene.add(field);
    const frame = (time) => {
      lighting.time = time;
      field.update(camera, H);
      const read = field.stamp(renderer, time);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return { pixels, read };
    };
    for (let k = 0; k < 50 && field.work.pending > 0; k++) frame(1);
    const diff = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 8 ? 1 : 0), 0);
    const same = (a, b) => a.every((v, i) => v === b[i]);
    const untouched = frame(1);
    field.setInteractors([{ start: [0, 3, 0.5], radius: 0.5 }]);
    const hovering = frame(1);
    let rolled = null;
    for (let k = 0; k < 8; k++) {
      field.setInteractors([{ start: [-2 + 0.5 * k, 0.3, 0.5], radius: 0.35 }]);
      rolled = frame(1 + 0.125 * k);
    }
    field.setInteractors([]);
    const rising = frame(4);
    const up = frame(2 + fixture.species[0].recovery + 0.5);
    return {
      blades: field.work.blades,
      hoveringSame: same(hovering.pixels, untouched.pixels),
      hoveringRead: hovering.read,
      trail: diff(rolled.pixels, untouched.pixels),
      rolledRead: rolled.read,
      left: diff(rising.pixels, untouched.pixels),
      upSame: same(up.pixels, untouched.pixels),
      upRead: up.read,
      error: renderer.getContext().getError(),
    };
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
  console.warn(`grass-trample.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

async function run(name) {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate((n) => window[n](), name);
  await tab.close();
  return { r, errors };
}

test.skipIf(!browser)('a field’s trample map is render-engine’s reference frame after frame', async () => {
  const { r, errors } = await run('stampFixture');
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  const n = r.n;
  let worst = 0;
  let compared = 0;
  fixture.frames.forEach((f, k) => {
    const ours = r.frames[k];
    expect(ours).not.toBeNull();
    expect(ours.origin).toEqual(f.origin);
    const expected = new Map(f.texels.map(([x, y, ...v]) => [y * n + x, v]));
    let bad = 0;
    for (let i = 0; i < n * n; i++) {
      const want = expected.get(i) ?? [0, 0, TRAMPLE_REST_CRUSH, TRAMPLE_REST_AGE];
      const got = ours.texels.slice(4 * i, 4 * i + 4);
      const off = got.some((v, c) => Math.abs(v - want[c]) > Math.max(Math.abs(v), Math.abs(want[c]), 0.25) * (2 / 1024));
      if (off) bad++;
      else worst = Math.max(worst, ...got.map((v, c) => Math.abs(v - want[c])));
      compared++;
    }
    // A texel on an interactor's edge may fall in or out by a rounding: a few per frame.
    expect(bad).toBeLessThanOrEqual(4);
  });
  console.log(JSON.stringify({ frames: fixture.frames.length, compared, worst }));
  expect(worst).toBeLessThan(0.02);
}, 120_000);

test.skipIf(!browser)('a ball leaves a trail that stands up again, and untouched grass draws as before', async () => {
  const { r, errors } = await run('trail');
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.blades.near).toBeGreaterThan(1000);
  expect(r.hoveringRead).toBe(false);
  expect(r.hoveringSame).toBe(true);
  expect(r.rolledRead).toBe(true);
  expect(r.trail).toBeGreaterThan(600);
  expect(r.left).toBeGreaterThan(100);
  expect(r.left).toBeLessThan(r.trail);
  expect(r.upRead).toBe(false);
  expect(r.upSame).toBe(true);
}, 300_000);
