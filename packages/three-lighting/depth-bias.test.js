// Depth bias of decal surfaces (render-engine `StandardMaterial::depth_bias`, #598), as
// render-engine's tests/depth_bias.rs checks: in headless Chromium (SwiftShader) a road cut along
// the ground's triangles z-fights with it drawn as it is and shows whole with DECAL_DEPTH_BIAS, in
// every alpha mode and under temporal anti-aliasing; a post standing on it still hides it, and the opposite bias puts it under the ground.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { DECAL_DEPTH_BIAS, LitMaterial } from './dist/index.js';

test('the bias is three\'s polygonOffset, positive nearer', () => {
  expect(new LitMaterial().polygonOffset).toBe(false);
  expect(new LitMaterial({ depthBias: { constant: 0, slopeScale: 0 } }).polygonOffset).toBe(false);
  const decal = new LitMaterial({ depthBias: DECAL_DEPTH_BIAS });
  expect([decal.polygonOffset, decal.polygonOffsetFactor, decal.polygonOffsetUnits]).toEqual([true, -1, -32]);
  expect(() => new LitMaterial({ depthBias: { constant: 0.5, slopeScale: 0 } })).toThrow();
  expect(() => new LitMaterial({ depthBias: { constant: 1, slopeScale: NaN } })).toThrow();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { DECAL_DEPTH_BIAS, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  // tests/depth_bias.rs's valley: 200 m of ground in 4 m triangles, the road cut along them.
  const START = new THREE.Vector3(1037.3, 211.7, -923.1);
  const [STEP, HALF, LENGTH, HALF_ROAD] = [4, 6, 50, 1.7];
  const height = (x, z) => 0.004 * x * x + 0.0006 * z * z + 0.03 * z + 0.05 * x;
  const triangles = () => {
    const at = (i, k) => [i * STEP, height(i * STEP, k * STEP), -k * STEP];
    const list = [];
    for (let k = 0; k < LENGTH; k++) {
      for (let i = -HALF; i < HALF; i++) {
        const [a, b, c, d] = [at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)];
        list.push([a, b, c], [a, c, d]);
      }
    }
    return list;
  };
  const clip = (polygon, side) => {
    const out = [];
    polygon.forEach((a, i) => {
      const b = polygon[(i + 1) % polygon.length];
      const [da, db] = [side(a), side(b)];
      if (da >= 0) out.push(a);
      if (da * db < 0) out.push(a.map((v, j) => v + (b[j] - v) * (da / (da - db))));
    });
    return out;
  };
  const geometry = (polygons) => {
    const positions = [];
    for (const p of polygons) for (let i = 1; i < p.length - 1; i++) positions.push(...p[0], ...p[i], ...p[i + 1]);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(positions.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(new Float32Array((positions.length / 3) * 2), 2));
    return g;
  };
  const ground = geometry(triangles());
  const road = geometry(triangles().map((t) => clip(clip(t, (p) => p[0] + HALF_ROAD), (p) => HALF_ROAD - p[0])).filter((p) => p.length > 2));
  const post = new THREE.BoxGeometry(1, 2, 1);
  const VIEWS = { along: [[0.2, 1.7, 1], [0, 1.5, -20]], down: [[1, 14, -18], [0, 0.6, -20]], afar: [[3, 160, -90], [0, 8, -100]] };

  window.run = () => {
    const SIZE = 256;
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(SIZE, SIZE, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const unlit = (baseColor, params) => new LitMaterial({ baseColor, unlit: true, ...params });
    const mesh = (g, m, at = [0, 0, 0]) => {
      const o = new THREE.Mesh(g, m);
      o.position.fromArray(at).add(START);
      return o;
    };
    // How many pixels are mostly the channel (0 red, 1 green, 2 blue).
    const count = (lighting, view, meshes, channel) => {
      const [eye, look] = VIEWS[view];
      const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1000);
      camera.position.fromArray(eye).add(START);
      camera.lookAt(new THREE.Vector3().fromArray(look).add(START));
      const scene = new THREE.Scene();
      scene.add(...meshes());
      // The ground's, so the road's edges count alike without it.
      lighting.clearColor = [1, 0, 0];
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(SIZE * SIZE * 4);
      renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, pixels);
      let n = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i + channel] > Math.max(pixels[i + ((channel + 1) % 3)], pixels[i + ((channel + 2) % 3)]) + 60) n++;
      }
      return n;
    };
    const red = () => mesh(ground, unlit([1, 0, 0]));
    const shares = (taa) => {
      const out = {};
      for (const view of Object.keys(VIEWS)) {
        for (const alphaMode of ['blend', 'opaque', 'mask', ...(taa ? [] : ['alphaToCoverage'])]) {
          const share = (depthBias) => {
            // A lighting of its own each: no temporal history from the frame before.
            const frame = (meshes) => {
              const lighting = new Lighting(luts);
              lighting.ev100 = 0;
              if (taa) lighting.temporalAntiAliasing = true;
              const n = count(lighting, view, meshes, 1);
              lighting.dispose();
              return n;
            };
            const green = () => mesh(road, unlit([0, 1, 0], { alphaMode, depthBias }));
            return frame(() => [red(), green()]) / frame(() => [green()]);
          };
          out[view + ' ' + alphaMode] = { decal: share(DECAL_DEPTH_BIAS), plain: share(null) };
        }
      }
      return out;
    };
    const lighting = new Lighting(luts);
    lighting.ev100 = 0;
    const green = (depthBias) => mesh(road, unlit([0, 1, 0], { alphaMode: 'blend', depthBias }));
    const blue = () => mesh(post, unlit([0, 0, 1]), [0, height(0, 15), -15]);
    const result = {
      multisampled: shares(false),
      temporal: shares(true),
      post: count(lighting, 'along', () => [red(), blue()], 2),
      postOnRoad: count(lighting, 'along', () => [red(), green(DECAL_DEPTH_BIAS), blue()], 2),
      away: Object.keys(VIEWS).map((view) => count(lighting, view, () => [red(), green({ constant: -32, slopeScale: -1 })], 1)),
      error: renderer.getContext().getError(),
    };
    lighting.dispose();
    renderer.dispose();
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
  console.warn(`depth-bias.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a decal shows whole on the ground it is cut from, behind what stands on it', async () => {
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
  for (const [what, { decal, plain }] of [...Object.entries(r.multisampled), ...Object.entries(r.temporal)]) {
    expect(decal, what).toBeGreaterThan(0.998);
    expect(plain, what).toBeLessThan(0.98);
  }
  expect(r.post).toBeGreaterThan(200);
  // But for a row or so at its foot, of about twenty.
  expect(r.postOnRoad).toBeGreaterThan(0.9 * r.post);
  expect(r.away).toEqual([0, 0, 0]);
}, 300_000);
