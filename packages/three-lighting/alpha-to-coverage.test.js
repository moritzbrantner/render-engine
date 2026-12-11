// Alpha-to-coverage (render-engine `AlphaMode::AlphaToCoverage`, #276), as its
// tests/alpha_to_coverage.rs checks: in headless Chromium (SwiftShader) a soft-edged disc drawn
// with 'alphaToCoverage' covers its edge pixels partially where 'mask' covers them all or nothing.
// Bevy parity is the oracle's alpha_to_coverage_grass.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial } from './dist/index.js';

test('alphaToCoverage defines and turns three’s alphaToCoverage on', () => {
  const m = new LitMaterial({ alphaMode: 'alphaToCoverage' });
  expect(m.defines.LIT_ALPHA_TO_COVERAGE).toBe('');
  expect(m.alphaToCoverage).toBe(true);
  expect(m.uniforms.alphaCutoff.value).toBe(0.5);
  expect(new LitMaterial({ alphaMode: 'mask' }).alphaToCoverage).toBe(false);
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
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const lighting = new Lighting(luts);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 6, 0.001);
    camera.lookAt(0, 0, 0);
    const SIZE = 64;
    const data = new Uint8Array(SIZE * SIZE * 4);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) {
        const r = Math.hypot((x + 0.5) / SIZE - 0.5, (y + 0.5) / SIZE - 0.5);
        data.set([255, 255, 255, Math.round(Math.min(Math.max((0.4 - r) / 0.1, 0), 1) * 255)], (y * SIZE + x) * 4);
      }
    }
    const texture = new THREE.DataTexture(data, SIZE, SIZE);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.magFilter = THREE.LinearFilter;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.generateMipmaps = true;
    texture.needsUpdate = true;
    const geometry = new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
    const render = (material) => {
      const scene = new THREE.Scene();
      if (material) scene.add(new THREE.Mesh(geometry, new LitMaterial({ ...material, unlit: true })));
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const partial = (alphaMode) => {
      const pixels = render({ baseColorTexture: texture, alphaMode });
      let full = 0;
      for (let i = 0; i < W * H; i++) full = Math.max(full, pixels[i * 4]);
      let n = 0;
      for (let i = 0; i < W * H; i++) if (pixels[i * 4] > 8 && pixels[i * 4] + 8 < full) n++;
      return n;
    };
    const mask = partial('mask'), coverage = partial('alphaToCoverage');

    // Both sides of the leaf edge have the same linear RGB. For any sample
    // pattern the resolved frame must retain that colour and stay opaque.
    lighting.clearColor = [0.19, 0.33, 0.15];
    const empty = render();
    const leaf = render({ baseColor: lighting.clearColor, baseColorTexture: texture, alphaMode: 'alphaToCoverage' });
    let opaqueAlpha = 255, opaqueRgbError = 0;
    for (let i = 0; i < leaf.length; i += 4) {
      opaqueAlpha = Math.min(opaqueAlpha, leaf[i + 3]);
      for (let channel = 0; channel < 3; channel++) {
        opaqueRgbError = Math.max(opaqueRgbError, Math.abs(empty[i + channel] - leaf[i + channel]));
      }
    }

    lighting.clearAlpha = 0.25;
    const blended = render({ baseColor: lighting.clearColor, alpha: 0.5, alphaMode: 'blend' });
    const centre = 4 * (W * (H / 2) + W / 2);
    return { mask, coverage, opaqueAlpha, opaqueRgbError,
      transparentClear: blended[3], transparentCentre: blended[centre + 3], error: renderer.getContext().getError() };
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
  console.warn(`alpha-to-coverage.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('coverage softens the edge without making an opaque frame translucent', async () => {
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
  expect(r.coverage).toBeGreaterThan(2 * r.mask + 20);
  expect(r.opaqueAlpha).toBe(255);
  expect(r.opaqueRgbError).toBeLessThanOrEqual(2);
  expect(r.transparentClear).toBe(64);
  expect(Math.abs(r.transparentCentre - 159)).toBeLessThanOrEqual(1);
}, 180_000);
