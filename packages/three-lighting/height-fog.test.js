// Height fog and mist volumes (render-engine `height_fog`, #279): `heightFogOpticalDepth` matches
// render-engine's reference on the rays its src/height_fog.rs checks, and in headless Chromium
// (SwiftShader) a fogged unlit plane draws the colour the reference gives it, as render-engine's
// tests/height_fog.rs checks on the GPU, while fog of zero density draws exactly as without.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { heightFogFrameFields, heightFogOpticalDepth } from './dist/index.js';

const MISTY = {
  color: [0.7, 0.75, 0.8],
  density: 0.03,
  baseHeight: 2,
  falloff: 0.3,
  volumes: [
    { shape: 'sphere', center: [0.5, 4, -6], radius: 3, density: 0.25 },
    { shape: 'box', min: [-10, -1, -20], max: [10, 2.5, -10], falloff: 0.5, edge: 1.5, density: 0.2 },
  ],
};

test('heightFogOpticalDepth matches render-engine’s reference', () => {
  // The same rays as render-engine's `the_reference_matches_three_lightings`.
  expect(heightFogOpticalDepth(MISTY, [0, 12, 0], [0, 0, -15])).toBeCloseTo(0.606_946, 4);
  expect(heightFogOpticalDepth(MISTY, [0, 1, 3], [2, 0.5, -30], 20)).toBeCloseTo(1.120_247, 4);
  expect(heightFogOpticalDepth({ ...MISTY, volumes: [] }, [0, 1, 0], [0, 1, -30])).toBeCloseTo(0.9, 5);
  const fields = heightFogFrameFields(MISTY);
  expect(fields.count).toBe(2);
  expect(fields.params).toEqual([2, 0.3, 8, 1]);
  expect([...fields.mist.slice(0, 8)]).toEqual([0.5, 4, -6, 0.25, 3, 0, 0, 1]);
  expect(heightFogFrameFields(null).params[3]).toBe(0);
});

const thinBox = { shape: 'box', min: [-20, 0, -40], max: [20, 4, -10], density: 0.05 };

test('only nonempty soft-box insets contribute to a ray', () => {
  for (const [edge, y, depth] of [[0, 2, 1.5], [2, 2, 1.4], [4, 2, 0.7], [8, 2, 0], [12, 5, 0]]) {
    const fog = { volumes: [{ ...thinBox, edge }] };
    const a = [0, y, 0], b = [0, y, -50];
    expect(heightFogOpticalDepth(fog, a, b)).toBeCloseTo(depth, 8);
    expect(heightFogOpticalDepth(fog, b, a)).toBeCloseTo(depth, 8);
  }
  expect(heightFogOpticalDepth({ volumes: [{ ...thinBox, edge: 4 }] }, [0, 2, 0], [0, 2, -50], 18)).toBeCloseTo(0.175, 8);
});

test('mist integration work follows the visible insets and the eight-volume cap', async () => {
  const samples = [];
  for (const volumes of [8, 64, 512]) {
    const metrics = {};
    for (const [name, edge, y] of [['both', 2, 2], ['one', 4, 2], ['empty', 12, 5], ['miss', 2, 10]]) {
      let visited = 0, integrals = 0, slabs = 0;
      // Every slab starts by testing its x interval. The height integral only reads y.
      const min = [0, ...thinBox.min.slice(1)];
      Object.defineProperty(min, 0, { get() { slabs++; return thinBox.min[0]; } });
      const box = {
        ...thinBox, edge, min,
        get falloff() { integrals++; return 0; },
      };
      const boxes = new Proxy(Array(volumes).fill(box), {
        get(target, key) {
          if (typeof key === 'string' && /^\d+$/.test(key)) visited++;
          return Reflect.get(target, key);
        },
      });
      heightFogOpticalDepth({ volumes: boxes }, [0, y, 0], [0, y, -50]);
      metrics[name + '_integrals'] = integrals;
      if (name === 'miss') metrics.miss_slabs = slabs;
      metrics.volume_visits = (metrics.volume_visits ?? 0) + visited;
    }
    samples.push({ dimensions: { volumes }, metrics });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'mist-box-rays-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { metrics } of samples) {
    expect(metrics).toEqual({ both_integrals: 16, one_integrals: 8, empty_integrals: 0, miss_integrals: 0, miss_slabs: 8, volume_visits: 32 });
  }
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { FogFalloff, Lighting, LitMaterial, heightFogOpticalDepth, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  function plane() {
    const S = 65;
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(S, S, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 10;
    lighting.tonemapping = 'acesFitted';
    lighting.ambient = { color: [1, 1, 1], brightness: 0 };
    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 1000);
    camera.position.set(0, 12, 0);
    camera.lookAt(0, 0, -15);
    const geometry = new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2);
    const centre = (heightFog, color, distanceFog = null) => {
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, new LitMaterial({ baseColor: color, unlit: true, doubleSided: true })));
      lighting.heightFog = heightFog;
      lighting.fog = distanceFog;
      lighting.render(renderer, scene, camera, target);
      const pixel = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, (S - 1) / 2, (S - 1) / 2, 1, 1, pixel);
      return [...pixel];
    };
    return { centre, renderer };
  }
  window.run = (fog, expectedDepth) => {
    const { centre, renderer } = plane();
    const surface = [0.05, 0.4, 0.1];
    const t = Math.exp(-(expectedDepth ?? heightFogOpticalDepth(fog, [0, 12, 0], [0, 0, -15])));
    return {
      t,
      fogged: centre(fog, surface),
      reference: centre(null, surface.map((s, i) => s * t + fog.color[i] * (1 - t))),
      clear: centre({ ...fog, density: 0, volumes: [] }, surface),
      plain: centre(null, surface),
      error: renderer.getContext().getError(),
    };
  };
  window.distanceModes = () => {
    const { centre, renderer } = plane();
    const surface = [0.25, 0.4, 0.1], color = [0.7, 0.3, 0.6, 0.8];
    const distance = Math.hypot(12, 15);
    const cases = [
      [FogFalloff.linear(2, 45), (distance - 2) / 43],
      [FogFalloff.exponential(0.03), 1 - Math.exp(-distance * 0.03)],
      [FogFalloff.exponentialSquared(0.06), 1 - Math.exp(-((distance * 0.06) ** 2))],
    ];
    const pixels = cases.map(([falloff, factor]) => {
      const expected = surface.map((s, i) => s + (color[i] - s) * color[3] * factor);
      return [centre(null, surface, { color, falloff }), centre(null, expected)];
    });
    const extinction = [0.06, 0.01, 0.04], inscattering = [0.02, 0.04, 0.01];
    const falloff = FogFalloff.atmospheric(extinction, inscattering);
    const expected = surface.map((s, i) => s * (1 - (1 - Math.exp(-distance * extinction[i])) * color[3])
      + color[i] * (1 - Math.exp(-distance * inscattering[i])) * color[3]);
    pixels.push([centre(null, surface, { color, falloff }), centre(null, expected)]);
    return { pixels, error: renderer.getContext().getError() };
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
  console.warn(`height-fog.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('a fogged plane takes the reference’s colour', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate((fog) => window.run(fog), MISTY);
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.t).toBeGreaterThan(0.1);
  expect(r.t).toBeLessThan(0.9);
  r.fogged.forEach((v, i) => expect(Math.abs(v - r.reference[i])).toBeLessThanOrEqual(1));
  expect(r.clear).toEqual(r.plain);
  expect(Math.abs(r.fogged[0] - r.plain[0])).toBeGreaterThan(10);
  // The centre ray stays at x=0. Only the outer inset contains it for edge=4;
  // for edge=12 neither inset exists.
  for (const [edge, depth] of [[4, 0.025 * Math.hypot(12, 15)], [12, 0]]) {
    const fog = { color: MISTY.color, volumes: [{ ...thinBox, min: [-2, -50, -50], max: [2, 50, 50], edge }] };
    const pixel = await tab.evaluate(([f, d]) => window.run(f, d), [fog, depth]);
    expect(pixel.error).toBe(0);
    pixel.fogged.forEach((v, i) => expect(Math.abs(v - pixel.reference[i])).toBeLessThanOrEqual(1));
  }
  expect(errors).toEqual([]);
  await tab.close();
}, 180_000);

test.skipIf(!browser)('all four distance fog modes shade the plane at its camera distance', async () => {
  const tab = await browser.newPage();
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    await tab.waitForFunction(() => window.ready);
    const { pixels, error } = await tab.evaluate(() => window.distanceModes());
    expect(error).toBe(0);
    for (const [actual, reference] of pixels) {
      actual.forEach((v, i) => expect(Math.abs(v - reference[i])).toBeLessThanOrEqual(1));
    }
  } finally {
    await tab.close();
  }
}, 60_000);
