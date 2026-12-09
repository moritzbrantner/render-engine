// Per-instance tint and dither fade (render-engine `Appearance`, #277), as its
// tests/instance_appearance.rs checks: `fadeKeeps` splits pixels between `t` and `t - 1` exactly,
// and in headless Chromium (SwiftShader) an InstancedMesh with `instanceFade` draws a red instance
// at 0.3 and a blue one at -0.7 on the same plane over every pixel once, about 30 % red, while
// `setColorAt` tints.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { fadeKeeps, LitMaterial } from './dist/index.js';

test('a fade and its complement keep each pixel once', () => {
  for (let k = 0; k <= 20; k++) {
    const t = Math.fround(k / 20);
    let kept = 0;
    for (let i = 0; i < 1000; i++) {
      const a = fadeKeeps(t, i / 1000);
      expect(a).not.toBe(fadeKeeps(Math.fround(t - 1), i / 1000));
      kept += a ? 1 : 0;
    }
    expect(Math.abs(kept - t * 1000)).toBeLessThanOrEqual(1);
  }
  expect(new LitMaterial({ instanceFade: true }).defines.LIT_INSTANCE_FADE).toBe('');
  expect(new LitMaterial().defines.LIT_INSTANCE_FADE).toBeUndefined();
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
    const lighting = new Lighting(luts);
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 5, 0.001);
    camera.lookAt(0, 0, 0);
    const geometry = new THREE.PlaneGeometry(20, 20).rotateX(-Math.PI / 2);
    const read = (scene) => {
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    // Two instances of one white unlit plane: red at 0.3, blue at -0.7.
    const mesh = new THREE.InstancedMesh(geometry.clone(), new LitMaterial({ unlit: true, instanceFade: true }), 2);
    mesh.setColorAt(0, new THREE.Color(1, 0, 0));
    mesh.setColorAt(1, new THREE.Color(0, 0, 1));
    mesh.geometry.setAttribute('instanceFade', new THREE.InstancedBufferAttribute(new Float32Array([0.3, -0.7]), 1));
    const scene = new THREE.Scene();
    scene.add(mesh);
    const pair = read(scene);
    let reds = 0;
    let blues = 0;
    let other = 0;
    for (let i = 0; i < W * H; i++) {
      const [r, , b] = pair.subarray(i * 4, i * 4 + 3);
      if (r > 128 && b < 128) reds++;
      else if (b > 128 && r < 128) blues++;
      else other++;
    }
    return { reds, blues, other, error: renderer.getContext().getError() };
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
  console.warn(`instance-fade.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('complementary fades cover each pixel once, tints from setColorAt', async () => {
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
  expect(r.other).toBe(0);
  expect(Math.abs(r.reds / (r.reds + r.blues) - 0.3)).toBeLessThan(0.05);
}, 180_000);
