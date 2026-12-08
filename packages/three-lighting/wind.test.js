// Foliage wind (render-engine `wind`, #273): `windDisplace` matches render-engine's reference on the
// vectors its tests/wind.rs checks, and in headless Chromium (SwiftShader) a LitMaterial in the wind
// moves in the main pass and in its shadow, while in still air it draws exactly as without.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial, windDisplace, windGust } from './index.js';

test('windDisplace matches render-engine’s reference', () => {
  const wind = { direction: [0.6, 0.8], strength: 0.9, gustStrength: 0.6, gustSpacing: 25, gustSpeed: 6 };
  const tree = { sway: 0.5, height: 2, branch: 0.1, flutter: 0.04, weights: 'vertexColor' };
  const close = (a, b) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(1e-4));
  close(windDisplace(wind, tree, 3.25, [3.3, 2.2, -1.4], [3, 1, -2], [0, 0, 1], [0.5, 0.8, 0.25, 1]), [3.37383, 2.189593, -1.351014]);
  close(windDisplace(wind, { ...tree, weights: 'height' }, 11.5, [-4.1, 0.7, 6.2], [-4, 0, 6], [1, 0, 0], [1, 1, 1, 1]), [-4.061428, 0.729732, 6.238954]);
  // The gust field (#298), as render-engine's `wind::gust` computes it.
  close(
    [[3, -2], 3.25, [-4, 6], 11.5, [12.5, 40.25], 7, [-80, 3], 100].reduce((out, v, i, a) => (i % 2 ? out : [...out, windGust(wind, v, a[i + 1])]), []),
    [1, 0.171641, 0.910411, 0],
  );
  // Still air and the origin stay put.
  expect(windDisplace({ ...wind, strength: 0 }, tree, 1, [1, 2, 3], [0, 0, 0], [1, 0, 0], [1, 1, 1, 1])).toEqual([1, 2, 3]);
  expect(windDisplace(wind, { ...tree, weights: 'height' }, 1, [0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1, 1])).toEqual([0, 0, 0]);
});

test('wind defines and validates', () => {
  expect(() => new LitMaterial({ wind: { weights: 'uv2' } })).toThrow();
  const m = new LitMaterial({ wind: { sway: 0.3, height: 1, weights: 'vertexColor' } });
  expect(m.defines.LIT_WIND).toBe('');
  expect(m.defines.LIT_WIND_VERTEX_COLOR).toBe('');
  expect(new LitMaterial().wind).toBeNull();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/index.js';

  const luts = await loadToneMappingLuts();
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.time = 2.5;
    lighting.ambient = { color: [1, 1, 1], brightness: 300 };
    lighting.sun = { direction: [1, -0.5, 0], color: [1, 1, 1], illuminance: 20000, shadows: { numCascades: 1, minDistance: 0.1, firstCascadeFarBound: 30, maxDistance: 30, overlapProportion: 0.2, depthBias: 0.02, normalBias: 1.8 } };
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 10, 0.01);
    camera.lookAt(0, 0, 0);
    const ground = new THREE.PlaneGeometry(40, 40).rotateX(-Math.PI / 2);
    // A 4 m card standing on the ground, facing +x.
    const card = new THREE.PlaneGeometry(1, 4).rotateY(Math.PI / 2).translate(0, 2, 0);
    const plain = new LitMaterial();
    const leaves = (wind) => new LitMaterial({ baseColor: [0.2, 0.5, 0.1], doubleSided: true, wind });
    const still = leaves(null);
    const swaying = leaves({ sway: 1.5, height: 4, branch: 0.1, flutter: 0.05 });
    const frame = (material, x) => {
      const scene = new THREE.Scene();
      const g = new THREE.Mesh(ground, plain);
      g.receiveShadow = true;
      scene.add(g);
      const c = new THREE.Mesh(card, material);
      c.position.x = x;
      c.castShadow = true;
      scene.add(c);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const diff = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 8 ? 1 : 0), 0);
    const out = {};
    for (const x of [0, -7]) {
      lighting.wind = null;
      const reference = frame(still, x);
      const stillSwaying = diff(frame(swaying, x), reference);
      lighting.wind = { direction: [0, 1], strength: 1 };
      out[x] = { stillSwaying, windyStill: diff(frame(still, x), reference), windy: diff(frame(swaying, x), reference) };
    }
    out.error = renderer.getContext().getError();
    return out;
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
  console.warn(`wind.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('wind moves the main pass and the shadows, still air changes nothing', async () => {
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
  for (const x of [0, -7]) {
    expect(r[x].stillSwaying).toBe(0);
    expect(r[x].windyStill).toBe(0);
    expect(r[x].windy).toBeGreaterThan(200);
  }
}, 180_000);
