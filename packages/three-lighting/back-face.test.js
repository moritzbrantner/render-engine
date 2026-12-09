// Back-face normals of double-sided LitMaterials (render-engine `BackFaceNormals`, #278), as
// render-engine's tests/back_face_normals.rs checks: in headless Chromium (SwiftShader) a vertical
// card with upward normals, lit from above and seen from its back, turns dark flipped and shades
// like its front kept or mirrored; front faces never change.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial } from './dist/index.js';

test('backFaceNormals is checked and only defines on double-sided materials', () => {
  expect(() => new LitMaterial({ backFaceNormals: 'bent' })).toThrow();
  expect(new LitMaterial().backFaceNormals).toBe('flip');
  expect(new LitMaterial({ doubleSided: true, backFaceNormals: 'keep' }).defines.LIT_BACK_FACE_KEEP).toBe('');
  expect(new LitMaterial({ doubleSided: true, backFaceNormals: 'mirror' }).defines.LIT_BACK_FACE_MIRROR).toBe('');
  expect(new LitMaterial({ backFaceNormals: 'keep' }).defines.LIT_BACK_FACE_KEEP).toBeUndefined();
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
    const [W, H] = [64, 64];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    // A 2 m card in the XY plane facing +Z, its normals authored straight up.
    const geometry = new THREE.PlaneGeometry(2, 2);
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute(new Array(4).fill([0, 1, 0]).flat(), 3));
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 100 };
    lighting.sun = { direction: [0, -1, 0], color: [1, 1, 1], illuminance: 20000, shadows: null };
    const frame = (backFaceNormals, eyeZ) => {
      const camera = new THREE.PerspectiveCamera(30, W / H, 0.1, 100);
      camera.position.set(0, 0, eyeZ);
      camera.lookAt(0, 0, 0);
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, new LitMaterial({ baseColor: [0.5, 0.5, 0.5], perceptualRoughness: 0.9, doubleSided: true, backFaceNormals })));
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      let sum = 0;
      let n = 0;
      for (let y = H / 4; y < (3 * H) / 4; y++) {
        for (let x = W / 4; x < (3 * W) / 4; x++) {
          for (let c = 0; c < 3; c++) sum += pixels[(y * W + x) * 4 + c];
          n += 3;
        }
      }
      return sum / n;
    };
    return {
      front: ['flip', 'keep', 'mirror'].map((mode) => frame(mode, 6)),
      back: ['flip', 'keep', 'mirror'].map((mode) => frame(mode, -6)),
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
  console.warn(`back-face.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('back faces flip, keep or mirror the authored normal', async () => {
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
  const [lit] = r.front;
  expect(r.front[1]).toBe(lit);
  expect(r.front[2]).toBe(lit);
  expect(r.back[0]).toBeLessThan(lit * 0.5);
  expect(Math.abs(r.back[1] - lit)).toBeLessThan(1);
  expect(Math.abs(r.back[2] - lit)).toBeLessThan(1);
}, 180_000);
