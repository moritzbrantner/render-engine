// Baked occlusion (render-engine `BakedOcclusion`, #373): micro-shadowing and specular occlusion
// from the occlusion map. The references match render-engine's (tests/baked_occlusion.rs checks
// the same properties): an occlusion of 1 changes nothing, both terms stay in [0, 1] and finite,
// light along the normal is never darkened while grazing light in a cavity is. In headless
// Chromium (SwiftShader) a LitMaterial with it draws a map of 1 as without, a sun along the normal
// as without, and darkens a cavity under a low sun (micro-shadowing) and in the environment's
// reflections (specular occlusion), each term alone.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { BAKED_OCCLUSION_DEFAULTS, bakedSpecularOcclusion, microShadowing } from './dist/index.js';

test('an occlusion of one changes nothing', () => {
  expect(BAKED_OCCLUSION_DEFAULTS).toEqual({ microShadowing: true, specularOcclusion: true });
  for (let i = 0; i <= 100; i++) {
    const c = i / 100;
    expect(microShadowing(c, 1)).toBe(1);
    expect(microShadowing(c, 1.5)).toBe(1);
    for (let r = 0; r <= 10; r++) expect(bakedSpecularOcclusion(Math.max(c, 1e-4), 1, r / 10)).toBe(1);
  }
});

test('both terms are bounded and finite', () => {
  for (const ao of [...Array.from({ length: 1001 }, (_, i) => i / 1000), 1 - 1e-7, -0.5, 2]) {
    for (let i = -100; i <= 100; i++) {
      const c = i / 100;
      const m = microShadowing(c, ao);
      expect(Number.isFinite(m) && m >= 0 && m <= 1).toBe(true);
      for (let r = 0; r <= 10; r++) {
        const s = bakedSpecularOcclusion(Math.min(Math.max(c, 1e-4), 1), Math.min(Math.max(ao, 0), 1), r / 10);
        expect(Number.isFinite(s) && s >= 0 && s <= 1).toBe(true);
      }
    }
  }
});

test('grazing light darkens in a cavity, light along the normal never', () => {
  for (let i = 0; i <= 100; i++) {
    const ao = i / 100;
    expect(microShadowing(1, ao)).toBe(1);
    let last = 0;
    for (let k = 0; k <= 100; k++) {
      const m = microShadowing(k / 100, ao);
      expect(m).toBeGreaterThanOrEqual(last);
      last = m;
    }
  }
  const low = Math.sin((10 * Math.PI) / 180);
  expect(microShadowing(low, 0)).toBeCloseTo(low * low, 6);
  expect(microShadowing(low, 0.9)).toBeGreaterThan(0.2);
  expect(microShadowing(low, 0.9)).toBeLessThan(0.4);
  expect(microShadowing(0.4, 0.9)).toBe(1);
  expect(bakedSpecularOcclusion(0.5, 0.3, 0.2)).toBeLessThan(bakedSpecularOcclusion(0.5, 0.6, 0.2));
  expect(bakedSpecularOcclusion(0.1, 0.5, 0.05)).toBeLessThan(bakedSpecularOcclusion(0.9, 0.5, 0.05));
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadCubemap, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const [diffuse, specular] = await Promise.all([
    loadCubemap('/assets/ibl/tiergarten_diffuse.ktx2'),
    loadCubemap('/assets/ibl/tiergarten_specular.ktx2'),
  ]);
  const occlusion = (value) => {
    const t = new THREE.DataTexture(new Uint8Array(16 * 4).fill(value).map((v, i) => (i % 4 === 3 ? 255 : v)), 4, 4);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  window.run = () => {
    const [W, H] = [160, 90];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const geometry = new THREE.PlaneGeometry(60, 60, 1, 1).rotateX(-Math.PI / 2);
    const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 1000);
    camera.position.set(0, 1.7, 0);
    camera.lookAt(0, 0, -6);
    const open = occlusion(255);
    const cavity = occlusion(51);
    const frame = ({ toSun = null, point = false, environment = false, map, bakedOcclusion = null }) => {
      const lighting = new Lighting(luts);
      lighting.ev100 = 12;
      lighting.clearColor = [0.3, 0.4, 0.6];
      lighting.ambient = { color: [1, 1, 1], brightness: 200 };
      if (toSun) {
        const l = Math.hypot(...toSun);
        lighting.sun = { direction: toSun.map((v) => -v / l), color: [1, 1, 1], illuminance: 20000, shadows: null };
      }
      if (point) lighting.pointLights = [{ position: [-3, 0.3, -5], color: [1, 1, 1], intensity: 400000, range: 30, radius: 0.05, shadows: null }];
      if (environment) lighting.environment = { diffuse, specular, intensity: 2000 };
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, new LitMaterial({ baseColor: [0.5, 0.45, 0.4], perceptualRoughness: 0.3, occlusionTexture: map, bakedOcclusion })));
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const diff = (a, b) => a.reduce((n, v, i) => n + (v !== b[i] ? 1 : 0), 0);
    const brighter = (before, after) => after.reduce((n, v, i) => n + (v > before[i] + 1 ? 1 : 0), 0);
    const sum = (v) => v.reduce((s, x) => s + x, 0);
    const micro = { microShadowing: true, specularOcclusion: false };
    const spec = { microShadowing: false, specularOcclusion: true };
    const lowSun = [0.3, 0.22, -1];
    const all = { toSun: lowSun, point: true, environment: true };
    const result = {
      noMap: diff(frame({ ...all, map: null }), frame({ ...all, map: null, bakedOcclusion: true })),
      open: diff(frame({ ...all, map: open }), frame({ ...all, map: open, bakedOcclusion: true })),
      overhead: diff(frame({ toSun: [0, 1, 0], map: cavity }), frame({ toSun: [0, 1, 0], map: cavity, bakedOcclusion: micro })),
      resolved: new LitMaterial({ bakedOcclusion: true }).bakedOcclusion,
      error: 0,
    };
    for (const [name, lights, on, other] of [
      ['sun', { toSun: lowSun }, micro, spec],
      ['point', { point: true }, micro, spec],
      ['environment', { environment: true }, spec, micro],
    ]) {
      const off = frame({ ...lights, map: cavity });
      const darkened = frame({ ...lights, map: cavity, bakedOcclusion: on });
      result[name] = { before: sum(off), after: sum(darkened), brighter: brighter(off, darkened), other: diff(off, frame({ ...lights, map: cavity, bakedOcclusion: other })) };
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
  console.warn(`baked-occlusion.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a map of one draws as without; a cavity darkens grazing light and reflections, each term alone', async () => {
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
  // Without a map the material takes none; a map of 1 and light along the normal change nothing.
  expect(r.resolved).toBe(null);
  expect(r.noMap).toBe(0);
  expect(r.open).toBe(0);
  expect(r.overhead).toBe(0);
  for (const name of ['sun', 'point', 'environment']) {
    const { before, after, brighter, other } = r[name];
    expect(brighter).toBe(0);
    expect(after * 100).toBeLessThan(before * 97);
    // The other term alone leaves this light alone.
    expect(other).toBe(0);
  }
}, 180_000);
