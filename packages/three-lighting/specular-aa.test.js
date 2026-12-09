// Geometric specular anti-aliasing (render-engine `SpecularAntiAliasing`, #264): the roughness never
// decreases and is unchanged where the normal does not vary (render-engine's tests/specular_aa.rs
// checks), and in headless Chromium (SwiftShader) a LitMaterial with it draws a flat normal map as
// without and widens the lobe of a bumpy one.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { SPECULAR_AA_DEFAULTS, specularAntiAliasingRoughness } from './dist/index.js';

test('the roughness never decreases and a constant normal keeps it', () => {
  for (let i = 0; i <= 100; i++) {
    const p = i / 100;
    expect(specularAntiAliasingRoughness(p, 0)).toBe(p);
    let last = p;
    for (let k = 0; k <= 200; k++) {
      const r = specularAntiAliasingRoughness(p, (k / 20) ** 3);
      expect(r).toBeGreaterThanOrEqual(p);
      expect(r).toBeGreaterThanOrEqual(last - 1e-9);
      last = r;
    }
    expect(specularAntiAliasingRoughness(p, 1e9) ** 4).toBeLessThanOrEqual(Math.min(p ** 4 + SPECULAR_AA_DEFAULTS.threshold, 1) + 1e-9);
  }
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
  const normalMap = (texel) => {
    const SIZE = 64;
    const data = new Uint8Array(SIZE * SIZE * 4);
    for (let i = 0; i < SIZE * SIZE; i++) data.set(texel(i % SIZE, Math.floor(i / SIZE)), i * 4);
    const t = new THREE.DataTexture(data, SIZE, SIZE);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    t.colorSpace = THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  window.run = () => {
    const [W, H] = [160, 90];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const geometry = new THREE.PlaneGeometry(200, 200, 1, 1).rotateX(-Math.PI / 2);
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0, 400, 400, 400, 0, 0, 400, 0], 2));
    geometry.setAttribute('tangent', new THREE.Float32BufferAttribute(new Array(4).fill([1, 0, 0, -1]).flat(), 4));
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.ambient = { color: [1, 1, 1], brightness: 500 };
    lighting.sun = { direction: [0, -0.25, 1], color: [1, 1, 1], illuminance: 60000, shadows: null };
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 1000);
    camera.position.set(0, 1.7, 0);
    camera.lookAt(0, 0.6, -10);
    const frame = (normal, specularAntiAliasing) => {
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, new LitMaterial({ baseColor: [0.3, 0.3, 0.3], perceptualRoughness: 0.15, normalMapTexture: normal, specularAntiAliasing })));
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const flat = normalMap(() => [128, 128, 255, 255]);
    const bumpy = normalMap((x, y) => {
      const h = Math.sin(x * 12.9898 + y * 78.233) * 43758.5453;
      const a = h - Math.floor(h);
      const b = (h * 7.1) - Math.floor(h * 7.1);
      const n = [a - 0.5, b - 0.5, 0.6];
      const l = Math.hypot(...n);
      return [...n.map((v) => Math.round((v / l / 2 + 0.5) * 255)), 255];
    });
    const diff = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 2 ? 1 : 0), 0);
    return {
      flat: diff(frame(flat, null), frame(flat, true)),
      bumpy: diff(frame(bumpy, null), frame(bumpy, true)),
      channels: W * H * 4,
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
  console.warn(`specular-aa.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a flat normal map shades as without, a bumpy one widens its lobe', async () => {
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
  expect(r.flat).toBe(0);
  expect(r.bumpy * 50).toBeGreaterThan(r.channels);
}, 180_000);
