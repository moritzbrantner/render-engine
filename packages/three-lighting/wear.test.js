// Outpost kit wear (render-engine `Wear`, #215): the roof's unit drop against mmorpg's TypeScript
// reference on the CPU (the same table as render-engine's tests/wear.rs), and in headless
// Chromium (SwiftShader) a LitMaterial roof drops exactly the units the CPU mirror drops, the
// same check as tests/wear.rs's on the engine.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { recessTone, roofPlacement, roofTile, roofUnitGone, roofUnitHash } from './dist/wear.js';

// (unit, uv, seam, origin, wear) and what mmorpg's `web/src/world/outpost-wear.ts` computes for
// them: placement, tile, hash, gone and the recess tone's byte.
const REFERENCE = [
  [0, [0.25, 0.5], false, [0, 0, 0], 1, 0x00000000, [32768, 32768], 0x846ad56a, false, 103],
  [5, [3.9, 1.2], false, [12.34, 0.5, -7.89], 0.5, 0xa89197b9, [32771, 32769], 0x8eff048e, false, 237],
  [63, [-2.3, 7.75], false, [-101.256, 3.004, 55.5], 1, 0x65b0225c, [32765, 32775], 0x76a3077c, false, 173],
  [17, [0.97, 2.1], true, [1, 2, 3], 0.25, 0x8a6aa218, [32769, 32770], 0xdff26396, false, 158],
  [17, [1.02, 2.1], true, [1, 2, 3], 0.25, 0x8a6aa218, [32769, 32770], 0xdff26396, false, 158],
  [42, [11.5, 0.01], false, [-0.005, -0.004, 0.006], 0.8, 0x04f9ffb7, [32779, 32768], 0xc176dfad, false, 36],
  [31, [100.25, -40.75], true, [2048.125, 9.875, -4096.5], 1, 0x0f54235f, [32868, 32727], 0x9cf10fa2, false, 105],
  [8, [6.6, 3.3], false, [0.1, 0.2, 0.3], 0.07, 0xae5f70bc, [32774, 32771], 0x73da05a3, false, 65],
  [23, [2.4, 5.6], false, [3.21, -0.5, 9.99], 1, 0x28d9eb4e, [32770, 32773], 0x05d2c3e2, true, 2],
  [27, [2.4, 5.6], false, [3.21, -0.5, 9.99], 0.5, 0x28d9eb4e, [32770, 32773], 0x01296a64, true, 162],
];

test('the roof drop matches the TypeScript reference', () => {
  for (const [unit, uv, seam, origin, wear, placement, tile, h, gone, tone] of REFERENCE) {
    expect(roofPlacement(origin)).toBe(placement);
    expect(roofTile(uv, seam)).toEqual(tile);
    expect(roofUnitHash(unit, tile, placement)).toBe(h);
    expect(roofUnitGone(h, wear)).toBe(gone);
    expect(recessTone(h)).toBeCloseTo(0.39 + (0.61 * tone) / 255, 6);
  }
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts, roofPlacement, roofTile, roofUnitGone, roofUnitHash } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  // 8 x 8 tiles of 8 x 8 units of 8 x 8 texels, 64 pixels per metre: tests/wear.rs's roof.
  const [TILES, UNITS, TEXELS, PIXELS] = [8, 8, 8, 64];
  const SIZE = TILES * PIXELS;
  const unit = (row, col) => row * (UNITS - 1) + (col % (UNITS - 1));

  window.run = () => {
    const canvas = document.createElement('canvas');
    canvas.width = SIZE;
    canvas.height = SIZE;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
    const target = new THREE.WebGLRenderTarget(SIZE, SIZE, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      colorSpace: THREE.SRGBColorSpace,
      depthBuffer: false,
    });
    const side = UNITS * TEXELS;
    const texels = new Uint8Array(side * side * 4);
    for (let y = 0; y < side; y++) {
      for (let x = 0; x < side; x++) {
        const id = unit(Math.floor(y / TEXELS), Math.floor(x / TEXELS));
        texels.set([Math.round(((id + 0.5) / 64) * 255), 0, 255, 255], (y * side + x) * 4);
      }
    }
    const mask = new THREE.DataTexture(texels, side, side, THREE.RGBAFormat, THREE.UnsignedByteType);
    mask.wrapS = mask.wrapT = THREE.RepeatWrapping;
    mask.magFilter = mask.minFilter = THREE.LinearFilter;
    mask.colorSpace = THREE.NoColorSpace;
    mask.needsUpdate = true;
    const s = TILES;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute([0, 0, 0, s, 0, 0, s, s, 0, 0, s, 0], 3));
    geometry.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute([0, s, s, s, s, 0, 0, 0], 2));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    const material = new LitMaterial({ baseColor: [0.5, 0.5, 0.5], unlit: true, wear: { mask, kind: 'roof', amount: 0 } });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 0 };
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 1000);

    const results = [];
    for (const origin of [[1.25, -3.5, 2], [-20.37, 0, 5.01]]) {
      const roof = new THREE.Mesh(geometry, material);
      roof.position.set(...origin);
      const scene = new THREE.Scene();
      scene.add(roof);
      const half = TILES / 2;
      camera.position.set(origin[0] + half, origin[1] + half, origin[2] + half / Math.tan((20 * Math.PI) / 180));
      camera.lookAt(origin[0] + half, origin[1] + half, origin[2]);
      const frame = (amount) => {
        material.uniforms.wearAmount.value = amount;
        lighting.render(renderer, scene, camera, target);
        const pixels = new Uint8Array(SIZE * SIZE * 4);
        renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, pixels);
        return pixels;
      };
      // Each unit's centre, by unit row from the top (WebGL reads from the bottom row).
      const centres = (pixels) => {
        const out = [];
        const step = PIXELS / UNITS;
        for (let v = 0; v < TILES * UNITS; v++) {
          for (let u = 0; u < TILES * UNITS; u++) {
            const [x, y] = [u * step + step / 2, SIZE - 1 - (v * step + step / 2)];
            const i = (y * SIZE + x) * 4;
            out.push(pixels[i] + pixels[i + 1] + pixels[i + 2]);
          }
        }
        return out;
      };
      const pristine = centres(frame(0));
      const placement = roofPlacement(origin);
      for (const wear of [0.5, 1]) {
        const got = centres(frame(wear)).map((l, i) => l * 2 < pristine[i]);
        let wrong = 0;
        let missing = 0;
        for (let v = 0; v < TILES * UNITS; v++) {
          for (let u = 0; u < TILES * UNITS; u++) {
            const [row, col] = [v % UNITS, u % UNITS];
            const uv = [(u + 0.5) / UNITS, (v + 0.5) / UNITS];
            const h = roofUnitHash(unit(row, col), roofTile(uv, col % (UNITS - 1) === 0), placement);
            const want = roofUnitGone(h, wear);
            if (got[v * TILES * UNITS + u] !== want) wrong++;
            if (want) missing++;
          }
        }
        results.push({ origin, wear, wrong, missing });
      }
    }
    return { results, error: renderer.getContext().getError() };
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
  console.warn(`wear.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a worn LitMaterial roof drops the units the CPU mirror drops', async () => {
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
  for (const { wrong, missing, wear } of r.results) {
    expect(wrong).toBe(0);
    // 7 % × wear of 4096 units.
    expect(missing).toBeGreaterThan(4096 * 0.07 * wear * 0.6);
    expect(missing).toBeLessThan(4096 * 0.07 * wear * 1.4);
  }
}, 180_000);
