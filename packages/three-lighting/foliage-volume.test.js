// Crown volume (render-engine `FoliageVolume`, #342), as its tests/foliage_volume.rs checks: the
// reference maths against the same vectors, and in headless Chromium (SwiftShader) on small cards
// in a sphere crown: crown normals give it a lit and a shaded side, the interior is darker under
// indirect light, against the sun the rim glows and the core does not, the sheen brightens the
// sunlit side, and the crown turns with the object.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { CROWN_DEFAULTS, LitMaterial, crownDepth, crownFromBounds, crownGradient, crownLightPath, crownShare, crownVolume } from './dist/index.js';

test('reference geometry', () => {
  const v = crownVolume([0, 5, 0], [4, 2, 4]);
  const g = crownGradient(v, [2, 6, 0]);
  expect(g[0]).toBeGreaterThan(0);
  expect(g[1]).toBeGreaterThan(g[0]);
  expect(crownDepth(v, [0, 5, 0])).toBe(1);
  expect(crownDepth(v, [2, 5, 0])).toBeCloseTo(0.5, 6);
  expect(crownDepth(v, [0, 8, 0])).toBe(0);
  expect(crownLightPath(v, [0, 5, 0], [0, 1, 0])).toBeCloseTo(1, 5);
  expect(crownLightPath(v, [0, 3, 0], [0, 1, 0])).toBeCloseTo(2, 4);
  expect(crownLightPath(v, [0, 8, 0], [0, 1, 0])).toBe(0);
  expect(crownLightPath(v, [0, 1, 0], [0, 1, 0])).toBeCloseTo(2, 4);
  expect(crownLightPath(v, [5, 5, 0], [0, 1, 0])).toBe(0);
  expect(crownShare(v, 0, [0, 6, 0])).toBeCloseTo(CROWN_DEFAULTS.nearShare, 6);
  expect(crownShare(v, 100, [0, 6, 0])).toBeCloseTo(CROWN_DEFAULTS.farShare, 6);
  expect(crownShare(v, 100, [0, -1, 0])).toBe(0);
  const fit = crownFromBounds([-1, 2, -3], [1, 6, 3]);
  expect(fit.centre).toEqual([0, 4, 0]);
  expect(fit.radii).toEqual([1, 2, 3]);
});

test('diagonal light crosses two radii and flat axes are clamped for queries and material packing', () => {
  const v = crownVolume([0, 0, 0], [2, 4, 0.5]);
  const local = [1.2, 3.2, 0];
  expect(crownGradient(v, local)).toEqual([0.3, 0.2, 0]);
  expect(crownDepth(v, local)).toBeCloseTo(0, 12);
  expect(crownLightPath(v, local, [-1.2, -3.2, 0])).toBeCloseTo(2, 12);
  expect(crownLightPath(v, local, [0, 0, 0])).toBe(0);
  v.radii = [0, -2, 2];
  const flat = [0.0005, -0.0005, 0];
  expect(crownGradient(v, flat)).toEqual([500, -500, 0]);
  expect(crownDepth(v, flat)).toBeCloseTo(1 - Math.SQRT1_2, 12);
  expect(crownLightPath(v, flat, [0, 0, 3])).toBeCloseTo(Math.SQRT1_2, 12);
  const material = new LitMaterial({ foliageVolume: v });
  expect(material.uniforms.foliageVolume.value[1].toArray()).toEqual([1e-3, 1e-3, 2, v.farShare]);
  material.dispose();
});

test('each crown query reads the three half-axes once per point', async () => {
  const samples = [];
  for (const points of [1, 16, 256]) {
    const v = crownVolume([0, 2, 0], [3, 2, 1]);
    let reads = 0;
    v.radii = new Proxy(v.radii, { get(target, key) {
      if (key === '0' || key === '1' || key === '2') reads++;
      return Reflect.get(target, key);
    } });
    let total = 0, maxReads = 0;
    const measure = query => {
      const before = reads;
      total += query();
      maxReads = Math.max(maxReads, reads - before);
    };
    for (let i = 0; i < points; i++) {
      const local = [i % 4, 1, 0];
      measure(() => crownGradient(v, local)[0]);
      measure(() => crownDepth(v, local));
      measure(() => crownShare(v, i, local));
      measure(() => crownLightPath(v, local, [1, 2, 0]));
    }
    expect(total).toBeGreaterThan(0);
    samples.push({ dimensions: { points }, metrics: { radius_reads: reads, max_reads_per_query: maxReads } });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'foliage-crown-queries.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const s of samples) expect(s.metrics.max_reads_per_query).toBeLessThanOrEqual(3);
});

test('the volume defines only on lit materials', () => {
  const crown = { centre: [0, 0, 0], radii: [2, 2, 2] };
  expect(new LitMaterial({ foliageVolume: crown }).defines.LIT_FOLIAGE_VOLUME).toBe('');
  expect(new LitMaterial({ foliageVolume: crown }).foliageVolume.interiorShade).toBe(CROWN_DEFAULTS.interiorShade);
  expect(new LitMaterial({ foliageVolume: crown, unlit: true }).defines.LIT_FOLIAGE_VOLUME).toBeUndefined();
  expect(new LitMaterial({}).foliageVolume).toBeNull();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  // A sphere crown of radius 2 at the object's origin, every term off.
  const off = { centre: [0, 0, 0], radii: [2, 2, 2], nearShare: 0, farShare: 0, interiorShade: 0, density: 0, selfShadow: 0, sheen: [0, 0, 0] };
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 2000 };
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 0, 10);
    camera.lookAt(0, 0, 0);
    // The median channel sum of the pixels a card at 'at' (object frame) covers (its multisampled
    // edges blend with the black background).
    const card = (at, volume, { translucent = false, sun = null, matrix = null, ambient = 2000 } = {}) => {
      lighting.ambient = { color: [1, 1, 1], brightness: ambient };
      lighting.sun = sun ? { direction: sun, color: [1, 1, 1], illuminance: 20000, shadows: null } : null;
      const h = 0.25 / (matrix ? new THREE.Vector3().setFromMatrixColumn(matrix, 0).length() : 1);
      const geometry = new THREE.PlaneGeometry(2 * h, 2 * h);
      geometry.translate(...at);
      const material = new LitMaterial({
        baseColor: [0.2, 0.45, 0.1],
        perceptualRoughness: 0.8,
        doubleSided: true,
        translucency: translucent ? { forwardScatter: 2 } : null,
        foliageVolume: volume,
      });
      const mesh = new THREE.Mesh(geometry, material);
      if (matrix) {
        mesh.matrixAutoUpdate = false;
        mesh.matrix.copy(matrix);
      }
      const scene = new THREE.Scene();
      scene.add(mesh);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      const lit = [];
      for (let i = 0; i < W * H; i++) {
        const s = pixels[i * 4] + pixels[i * 4 + 1] + pixels[i * 4 + 2];
        if (s > 3) lit.push(s);
      }
      geometry.dispose();
      material.dispose();
      lit.sort((a, b) => a - b);
      return lit.length > 20 ? lit[lit.length >> 1] : -1;
    };
    const east = [1.2, 0, 0];
    const west = [-1.2, 0, 0];
    const fromEast = { sun: [-1, 0, 0] };
    const full = { ...off, nearShare: 1, farShare: 1 };
    const backlit = { sun: [0, 0, 1], translucent: true, ambient: 200 };
    const sheenSun = { sun: [0, -0.3, -1] };
    const turned = { ...off, nearShare: 1, farShare: 1, interiorShade: 0.5, density: 1, selfShadow: 1 };
    return {
      flat: [card(east, null, fromEast), card(west, null, fromEast)],
      sides: [card(east, full, fromEast), card(west, full, fromEast)],
      interior: [card([0, 0, 0.3], null), card([0, 0, 0.3], { ...off, interiorShade: 0.8 }), card([0, 0, 1.98], null), card([0, 0, 1.98], { ...off, interiorShade: 0.8 })],
      plain: [card([0, 0, 1.5], null, backlit), card([1.75, 0, 0.6], null, backlit)],
      through: [card([0, 0, 1.5], { ...off, density: 1.6 }, backlit), card([1.75, 0, 0.6], { ...off, density: 1.6 }, backlit)],
      sheen: [card([0, 0.3, 1.95], off, sheenSun), card([0, 0.3, 1.95], { ...off, sheen: [0.05, 0.05, 0.05] }, sheenSun)],
      turned: [
        card(east, turned, { sun: [1, 0, 0], translucent: true, matrix: new THREE.Matrix4().makeRotationZ(Math.PI) }),
        card(west, turned, { sun: [1, 0, 0], translucent: true }),
      ],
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
  console.warn(`foliage-volume.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('crowns shade as one mass', async () => {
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
  // Crown normals: the sunward side lights up, the far side does not.
  expect(Math.abs(r.flat[0] - r.flat[1])).toBeLessThan(2);
  expect(r.sides[0]).toBeGreaterThan(r.flat[0] + 40);
  expect(r.sides[1]).toBeLessThan(r.sides[0] - 40);
  // Interior shade: the core darkens, the shell keeps its light.
  expect(r.interior[1]).toBeLessThan(0.6 * r.interior[0]);
  expect(Math.abs(r.interior[3] - r.interior[2])).toBeLessThan(3);
  // Against the sun: the core goes dark, the rim keeps more of its glow.
  expect(Math.abs(r.plain[0] - r.plain[1])).toBeLessThan(0.2 * r.plain[0]);
  expect(r.through[0]).toBeLessThan(0.5 * r.plain[0]);
  expect(r.through[1]).toBeGreaterThan(0.45 * r.plain[1]);
  expect(r.through[1]).toBeGreaterThan(1.5 * r.through[0]);
  // The sheen brightens the sunlit side.
  expect(r.sheen[1]).toBeGreaterThan(r.sheen[0] + 10);
  // The crown turns with the object.
  expect(Math.abs(r.turned[0] - r.turned[1])).toBeLessThan(1.5);
}, 180_000);
