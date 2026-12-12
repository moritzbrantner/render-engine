// Parallax mapping (render-engine `StandardMaterial::depth_map`, #362), as render-engine's
// tests/parallax.rs checks: the CPU reference meets a flat field and a wall; in headless Chromium
// (SwiftShader) a depth map of the surface draws as none, a constant depth draws the texture where
// a plane that much lower shows it (both methods, a texture on uv1 carried over from uv, and the
// depth map on uv1), and the fade marches as without before its start and not at all past its end.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial, parallaxHit, parallaxedUv, parallaxFadeShare, resolveParallax } from './dist/index.js';

test('a surface hit keeps its UV and depth after one lookup, including on a grazing ray', () => {
  for (const method of ['occlusion', 'relief']) {
    for (const steps of [0, 5, 32]) {
      for (const vt of [[0.8, 0, -0.6], [1, 0, 0]]) {
        let reads = 0;
        const hit = parallaxHit(() => { reads++; return 0; }, 0.1, 64, method, steps, [0.4, 0.7], vt);
        expect(hit).toEqual([0.4, 0.7, 0]);
        expect(reads).toBe(1);
      }
    }
  }
});

test('parallax resolves only with a depth map, and checks its method', () => {
  const map = { isTexture: true };
  expect(() => new LitMaterial({ depthMap: map, parallaxMappingMethod: 'steep' })).toThrow();
  expect(new LitMaterial().parallax).toBeNull();
  expect(new LitMaterial({ parallaxDepthScale: 0.2 }).defines.LIT_DEPTH_MAP).toBeUndefined();
  expect(new LitMaterial({ depthMap: map, unlit: true }).parallax).not.toBeNull();
  const m = new LitMaterial({ depthMap: map, parallaxMappingMethod: 'relief', maxReliefMappingSearchSteps: 40, maxParallaxLayerCount: 1000 });
  expect(m.defines.LIT_DEPTH_MAP).toBe('');
  expect(m.defines.LIT_RELIEF_MAPPING).toBe('');
  expect(m.parallax.maxSteps).toBe(32);
  expect(m.parallax.maxLayerCount).toBe(256);
  const uv1 = new LitMaterial({ depthMap: map, depthMapChannel: 'uv1', parallaxFade: { start: 10, end: 5 } });
  expect(uv1.defines.LIT_DEPTH_MAP_UV1).toBe('');
  expect(uv1.defines.LIT_UV1).toBe('');
  expect(uv1.uvChannels.depthMap).toBe('uv1');
  expect(uv1.parallax.fade.end).toBeGreaterThan(10);
  expect(resolveParallax({ depthMap: map }).uniforms.parallax.value.toArray()).toEqual([0.1, 16, 0, 0]);
  expect(parallaxFadeShare(3, { start: 4, end: 8 })).toBe(1);
  expect(parallaxFadeShare(9, { start: 4, end: 8 })).toBe(0);
  expect(parallaxFadeShare(6, { start: 4, end: 8 })).toBeCloseTo(0.5);
});

test('the CPU reference meets a flat field and a wall', () => {
  const l = Math.hypot(0.3, -0.2, -0.6);
  const vt = [0.3 / l, -0.2 / l, -0.6 / l];
  const uv = [0.4, 0.7];
  const expected = [uv[0] + (0.05 * vt[0]) / Math.abs(vt[2]), uv[1] - (0.05 * vt[1]) / Math.abs(vt[2])];
  const occlusion = parallaxedUv(() => 0.5, 0.1, 16, 'occlusion', 0, uv, vt);
  expect(Math.hypot(occlusion[0] - expected[0], occlusion[1] - expected[1])).toBeLessThan(1e-9);
  const relief = parallaxedUv(() => 0.5, 0.1, 16, 'relief', 5, uv, vt);
  expect(Math.hypot(relief[0] - expected[0], relief[1] - expected[1])).toBeLessThan(0.01);
  expect(parallaxedUv(() => 0, 0.1, 16, 'occlusion', 0, uv, vt)).toEqual(uv);
  const wall = parallaxedUv((p) => (p[0] < 0.45 ? 1 : 0), 0.2, 64, 'relief', 5, uv, vt);
  expect(Math.abs(wall[0] - 0.45)).toBeLessThan(0.01);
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
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 0;
    const texture = (size, texel) => {
      const data = new Uint8Array(size * size * 4);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set(texel(x, y), (y * size + x) * 4);
      const t = new THREE.DataTexture(data, size, size);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.magFilter = t.minFilter = THREE.LinearFilter;
      t.needsUpdate = true;
      return t;
    };
    // A checker of 8 × 8 texel cells, red and green, a blue ramp along u.
    const checker = texture(64, (x, y) => {
      const on = (Math.floor(x / 8) + Math.floor(y / 8)) % 2 === 0;
      return [on ? 230 : 30, on ? 40 : 200, x * 4, 255];
    });
    const depth = (value) => texture(4, () => [value, value, value, 255]);
    // An 8 m ground, 4 m per UV unit (v along +z), uv1 twice as fine, glTF tangents along +x.
    const metresPerUv = 4;
    const ground = new THREE.PlaneGeometry(8, 8);
    ground.rotateX(-Math.PI / 2);
    const p = ground.attributes.position;
    const uv = ground.attributes.uv;
    const uv1 = new THREE.BufferAttribute(new Float32Array(p.count * 2), 2);
    const tangent = new THREE.BufferAttribute(new Float32Array(p.count * 4), 4);
    for (let i = 0; i < p.count; i++) {
      uv.setXY(i, p.getX(i) / metresPerUv, p.getZ(i) / metresPerUv);
      uv1.setXY(i, (p.getX(i) / metresPerUv) * 2 + 0.25, (p.getZ(i) / metresPerUv) * 2 + 0.25);
      tangent.setXYZW(i, 1, 0, 0, 1);
    }
    ground.setAttribute('uv1', uv1);
    ground.setAttribute('tangent', tangent);
    const camera = new THREE.PerspectiveCamera(40, W / H, 0.05, 100);
    camera.position.set(0.3, 2.2, 2.6);
    camera.lookAt(0, 0, -0.4);
    const frame = (material, y = 0) => {
      const mesh = new THREE.Mesh(ground, material);
      mesh.position.y = y;
      const scene = new THREE.Scene();
      scene.add(mesh);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    // The mean RGB difference over the middle half, which both planes cover.
    const mean = (a, b) => {
      let [sum, n] = [0, 0];
      for (let y = H / 4; y < (H * 3) / 4; y++) {
        for (let x = W / 4; x < (W * 3) / 4; x++) {
          for (let c = 0; c < 3; c++) sum += Math.abs(a[(y * W + x) * 4 + c] - b[(y * W + x) * 4 + c]);
          n += 3;
        }
      }
      return sum / n;
    };
    const shaded = (params = {}) => new LitMaterial({ baseColorTexture: checker, perceptualRoughness: 1, ...params });
    const plain = (params = {}) => new LitMaterial({ baseColorTexture: checker, ...params, unlit: true });
    const field = depth(128);
    const lowered = (scale) => -(128 / 255) * scale * metresPerUv;
    const lower = (params, plainParams = {}, scale = 0.1, metres = lowered(scale)) => {
      const parallaxed = frame(plain({ depthMap: field, parallaxDepthScale: scale, ...params }));
      const expected = frame(plain(plainParams), metres);
      return { against: mean(parallaxed, expected), moved: mean(frame(plain(plainParams)), expected) };
    };
    const surface = mean(frame(plain()), frame(plain({ depthMap: depth(0) })));
    const surfaceRelief = mean(frame(plain()), frame(plain({ depthMap: depth(0), parallaxMappingMethod: 'relief', maxReliefMappingSearchSteps: 0 })));
    const occlusion = lower({});
    const relief = lower({ parallaxMappingMethod: 'relief', maxParallaxLayerCount: 32 });
    const colourOnUv1 = lower({ baseColorChannel: 'uv1' }, { baseColorChannel: 'uv1' });
    const depthOnUv1 = lower({ depthMapChannel: 'uv1' }, {}, 0.2, lowered(0.2) / 2);
    const marched = frame(plain({ depthMap: field }));
    const before = mean(marched, frame(plain({ depthMap: field, parallaxFade: { start: 50, end: 60 } })));
    const past = mean(frame(plain()), frame(plain({ depthMap: field, parallaxFade: { start: 0.5, end: 1 } })));
    // A lit material compiles and draws too.
    const lit = frame(shaded({ depthMap: field, normalMapTexture: depth(128) }));
    return { surface, surfaceRelief, occlusion, relief, colourOnUv1, depthOnUv1, before, past, lit: lit.some((v) => v > 0), error: renderer.getContext().getError() };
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
  console.warn(`parallax.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a constant depth draws as a lower plane, on either UV set, and fades', async () => {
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
  expect(r.surface).toBe(0);
  expect(r.surfaceRelief).toBe(0);
  for (const { against, moved } of [r.occlusion, r.relief, r.colourOnUv1]) {
    expect(moved).toBeGreaterThan(20);
    expect(against).toBeLessThan(0.03 * moved);
  }
  expect(r.depthOnUv1.against).toBeLessThan(0.6);
  expect(r.before).toBe(0);
  expect(r.past).toBe(0);
  expect(r.lit).toBe(true);
}, 180_000);

test.skipIf(!browser)('GLSL and JS parallax reads follow the hit and refinement', async () => {
  const tab = await browser.newPage();
  let rows;
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    rows = await tab.evaluate(async () => {
      const THREE = await import('three');
      const { parallaxShading } = await import('/packages/three-lighting/dist/parallax.js');
      const march = parallaxShading.split('// parallax-hit-begin')[1].split('// parallax-hit-end')[0];
      const renderer = new THREE.WebGLRenderer();
      const target = new THREE.WebGLRenderTarget(3, 3);
      renderer.setRenderTarget(target);
      const geometry = new THREE.PlaneGeometry(2, 2);
      const scene = new THREE.Scene();
      const camera = new THREE.Camera();
      const counts = [];
      for (const relief of [false, true]) {
        const material = new THREE.RawShaderMaterial({
          glslVersion: THREE.GLSL3,
          defines: relief ? { LIT_RELIEF_MAPPING: '' } : {},
          vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position, 1.0); }',
          fragmentShader: `
            precision highp float;
            precision highp int;
            out vec4 result;
            vec4 parallax;
            int reads;
            float field;
            float sampleDepthMap(vec2 uv) { reads++; return field; }
            ${march}
            void main() {
              float layers = float[3](7.0, 31.0, 127.0)[int(gl_FragCoord.x)];
              parallax.z = float[3](2.0, 8.0, 32.0)[int(gl_FragCoord.y)];
              vec3 ray = vec3(0.8660254, 0.0, -0.5);
              field = 0.0;
              reads = 0;
              parallaxedUv(0.1, layers, vec2(0.4, 0.7), ray);
              float surface = float(reads);
              field = 1.0;
              reads = 0;
              parallaxedUv(0.1, layers, vec2(0.4, 0.7), ray);
              result = vec4(surface / 255.0, float(reads) / 255.0, 0.0, 1.0);
            }`,
        });
        const mesh = new THREE.Mesh(geometry, material);
        mesh.frustumCulled = false;
        scene.add(mesh);
        renderer.render(scene, camera);
        const pixels = new Uint8Array(3 * 3 * 4);
        renderer.readRenderTargetPixels(target, 0, 0, 3, 3, pixels);
        counts.push(Array.from(pixels));
        scene.remove(mesh);
        material.dispose();
      }
      geometry.dispose();
      target.dispose();
      renderer.dispose();
      return counts;
    });
  } finally {
    await tab.close();
  }
  const samples = [];
  for (const [y, steps] of [2, 8, 32].entries()) {
    for (const [x, layers] of [7, 31, 127].entries()) {
      const pixel = 4 * (3 * y + x);
      const metrics = {};
      for (const [i, method] of ['occlusion', 'relief'].entries()) {
        for (const [depth, field] of ['surface', 'deep'].entries()) {
          let reads = 0;
          parallaxHit(() => { reads++; return depth; }, 0.1, layers, method, steps, [0.4, 0.7], [0.8660254, 0, -0.5]);
          const count = rows[i][pixel + depth];
          expect(count).toBe(reads);
          metrics[field + '_' + method] = count;
        }
      }
      samples.push({ dimensions: { layers, steps }, metrics });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'parallax-glsl.jsonl'), samples.map((s) => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { layers, steps }, metrics } of samples) {
    const march = 1 + (layers + 1) / 2;
    expect(metrics).toEqual({ surface_occlusion: 1, deep_occlusion: march + 1, surface_relief: 1, deep_relief: march + steps });
  }
});
