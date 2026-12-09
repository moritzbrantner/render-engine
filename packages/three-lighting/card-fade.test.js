// Edge-on card fade (render-engine `CardFade`, #299), as its tests/card_fade.rs checks: in
// headless Chromium (SwiftShader) a cut-out card facing the camera draws exactly as without the
// fade, one turned past `end` is gone ('mask' and 'alphaToCoverage' alike) and one in between
// covers less.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { cardFadeCoverage, FOLIAGE_CARD_FADE, LitMaterial } from './dist/index.js';

test('cardFade defines its numbers on cut-out materials only', () => {
  const m = new LitMaterial({ alphaMode: 'mask', cardFade: true });
  expect(m.defines.LIT_CARD_FADE).toBe('');
  expect(m.cardFade).toEqual(FOLIAGE_CARD_FADE);
  expect(m.uniforms.cardFade.value.toArray()).toEqual([0.35, 0.1]);
  // `end` is at most `start`, both in [0, 1].
  expect(new LitMaterial({ alphaMode: 'alphaToCoverage', cardFade: { start: 2, end: 3 } }).cardFade).toEqual({ start: 1, end: 1 });
  for (const alphaMode of ['opaque', 'blend']) {
    const plain = new LitMaterial({ alphaMode, cardFade: true });
    expect(plain.defines.LIT_CARD_FADE).toBeUndefined();
    expect(plain.cardFade).toBeNull();
  }
  expect(new LitMaterial({ alphaMode: 'mask' }).cardFade).toBeNull();
});

test('cardFadeCoverage is WGSL smoothstep between end and start', () => {
  expect(cardFadeCoverage(1)).toBe(1);
  expect(cardFadeCoverage(0.35)).toBe(1);
  expect(cardFadeCoverage(0.1)).toBe(0);
  expect(cardFadeCoverage(0)).toBe(0);
  expect(cardFadeCoverage(0.225)).toBeCloseTo(0.5, 6);
  expect(cardFadeCoverage(0.2)).toBeCloseTo(0.352, 6);
  // A hard step when start and end meet.
  expect(cardFadeCoverage(0.29, { start: 0.3, end: 0.3 })).toBe(0);
  expect(cardFadeCoverage(0.3, { start: 0.3, end: 0.3 })).toBe(1);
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
    // Looking along −z at a 2 m card standing at the origin, facing +z.
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 1, 6);
    camera.lookAt(0, 1, 0);
    const geometry = new THREE.PlaneGeometry(2, 2).translate(0, 1, 0);
    const frame = (material, degrees) => {
      const scene = new THREE.Scene();
      const card = new THREE.Mesh(geometry, material);
      card.rotation.y = (degrees * Math.PI) / 180;
      scene.add(card);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const lit = (pixels) => {
      let n = 0;
      for (let i = 0; i < pixels.length; i += 4) if (Math.max(pixels[i], pixels[i + 1], pixels[i + 2]) > 8) n++;
      return n;
    };
    const same = (a, b) => a.every((v, i) => v === b[i]);
    const result = {};
    for (const alphaMode of ['mask', 'alphaToCoverage']) {
      const material = (cardFade) => new LitMaterial({ baseColor: [0.3, 0.8, 0.2], alphaMode, doubleSided: true, unlit: true, cardFade });
      const [plain, fading] = [material(null), material(true)];
      result[alphaMode] = {
        facing: same(frame(fading, 0), frame(plain, 0)),
        turned: same(frame(fading, 60), frame(plain, 60)),
        plainEdgeOn: lit(frame(plain, 87)),
        fadingEdgeOn: lit(frame(fading, 87)),
        plainBetween: lit(frame(plain, 78.5)),
        fadingBetween: lit(frame(fading, 78.5)),
      };
    }
    result.error = renderer.getContext().getError();
    return result;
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
  console.warn(`card-fade.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('cards fade as they turn edge-on', async () => {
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
  for (const mode of ['mask', 'alphaToCoverage']) {
    const m = r[mode];
    expect(m.facing).toBe(true);
    expect(m.turned).toBe(true);
    expect(m.plainEdgeOn).toBeGreaterThan(0);
    expect(m.fadingEdgeOn).toBe(0);
    expect(m.fadingBetween).toBeLessThan(m.plainBetween);
  }
}, 180_000);
