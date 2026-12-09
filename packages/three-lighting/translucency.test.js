// Foliage translucency (render-engine `Translucency`, #274), as its tests/translucency.rs checks: in
// headless Chromium (SwiftShader) a backlit leaf card glows with it, more with forward scatter, and
// zero transmission compiles nothing. Bevy parity is the oracle's foliage_translucency.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial } from './dist/index.js';

test('translucency defines only with transmission', () => {
  expect(new LitMaterial({ translucency: true }).defines.LIT_TRANSLUCENCY).toBe('');
  expect(new LitMaterial({ translucency: { diffuseTransmission: 0 } }).defines.LIT_TRANSLUCENCY).toBeUndefined();
  expect(new LitMaterial({ translucency: true }).translucency.thickness).toBe(0.005);
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { FOLIAGE_TRANSLUCENCY, Lighting, LitMaterial, POINT_LIGHT_SHADOWS, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  window.run = () => {
    const [W, H] = [64, 64];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 11;
    lighting.ambient = { color: [1, 1, 1], brightness: 200 };
    lighting.sun = { direction: [0, -0.2, 1], color: [1, 1, 1], illuminance: 20000, shadows: null };
    lighting.pointLights = [{ position: [0.3, 0.2, -1], color: [1, 0.6, 0.3], intensity: 20000, range: 5, radius: 0, shadows: POINT_LIGHT_SHADOWS }];
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 0, 3);
    camera.lookAt(0, 0, 0);
    const geometry = new THREE.PlaneGeometry(2, 2);
    const mean = (translucency) => {
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, new LitMaterial({ baseColor: [0.2, 0.45, 0.1], doubleSided: true, translucency })));
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      let sum = 0;
      for (let i = 0; i < W * H; i++) sum += pixels[i * 4] + pixels[i * 4 + 1] + pixels[i * 4 + 2];
      return sum / (W * H);
    };
    return { plain: mean(null), glow: mean(true), scatter: mean(FOLIAGE_TRANSLUCENCY), error: renderer.getContext().getError() };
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
  console.warn(`translucency.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('backlit leaves glow, more with forward scatter', async () => {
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
  expect(r.glow).toBeGreaterThan(r.plain * 1.5);
  expect(r.scatter).toBeGreaterThan(r.glow * 1.1);
}, 180_000);
