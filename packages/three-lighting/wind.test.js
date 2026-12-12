// Foliage wind (render-engine `wind`, #273): `windDisplace` matches render-engine's reference on the
// vectors its tests/wind.rs checks, and in headless Chromium (SwiftShader) a LitMaterial in the wind
// moves in the main pass and in its shadow, while in still air it draws exactly as without; weights
// from the geometry's _wind attribute (#312) move as those in the colour and keep the colour a tint.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { sampleWindVertices } from './wind-work.ts';
import { LitMaterial, windDisplace, windGust } from './dist/index.js';

test('windDisplace matches render-engine’s reference', () => {
  const wind = { direction: [0.6, 0.8], strength: 0.9, gustStrength: 0.6, gustSpacing: 25, gustSpeed: 6 };
  const tree = { sway: 0.5, height: 2, branch: 0.1, flutter: 0.04, weights: 'vertexColor' };
  const close = (a, b) => a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(1e-4));
  close(windDisplace(wind, tree, 3.25, [3.3, 2.2, -1.4], [3, 1, -2], [0, 0, 1], [0.5, 0.8, 0.25, 1]), [3.37383, 2.189593, -1.351014]);
  close(windDisplace(wind, { ...tree, weights: 'height' }, 11.5, [-4.1, 0.7, 6.2], [-4, 0, 6], [1, 0, 0], [1, 1, 1, 1]), [-4.061428, 0.729732, 6.238954]);
  // `_wind` (#312) next to a tint in the colour.
  const weights = [128, 204, 64, 0].map((b) => b / 255);
  const attribute = { ...tree, weights: 'attribute' };
  close(windDisplace(wind, attribute, 7.75, [1.2, 1.9, 0.4], [1, 0.5, 0], [0.6, 0, 0.8], [0.3, 0.6, 0.2, 1], weights), [1.251943, 1.82776, 0.464743]);
  // The same weights as in the colour, and the main bend alone without the attribute.
  expect(windDisplace(wind, attribute, 2, [1, 2, 3], [0, 0, 0], [1, 0, 0], [0.3, 0.6, 0.2, 1], weights)).toEqual(
    windDisplace(wind, tree, 2, [1, 2, 3], [0, 0, 0], [1, 0, 0], weights),
  );
  expect(windDisplace(wind, attribute, 2, [1, 2, 3], [0, 0, 0], [1, 0, 0])).toEqual(
    windDisplace(wind, { ...tree, branch: 0, flutter: 0, weights: 'height' }, 2, [1, 2, 3], [0, 0, 0], [1, 0, 0]),
  );
  // The gust field (#298), as render-engine's `wind::gust` computes it.
  close(
    [[3, -2], 3.25, [-4, 6], 11.5, [12.5, 40.25], 7, [-80, 3], 100].reduce((out, v, i, a) => (i % 2 ? out : [...out, windGust(wind, v, a[i + 1])]), []),
    [1, 0.171641, 0.910411, 0],
  );
  // Still air and the origin stay put.
  expect(windDisplace({ ...wind, strength: 0 }, tree, 1, [1, 2, 3], [0, 0, 0], [1, 0, 0], [1, 1, 1, 1])).toEqual([1, 2, 3]);
  expect(windDisplace(wind, { ...tree, weights: 'height' }, 1, [0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 1, 1])).toEqual([0, 0, 0]);
});

test('partial wind uses the default breeze and zero gust strength keeps the steady bend', () => {
  const tip = [0, 2, 0];
  const move = wind => windDisplace(wind, { sway: 1, height: 2 }, 3.25, tip, [0, 0, 0], [0, 1, 0]);
  expect(move({})).toEqual(move({ strength: 0.5 }));
  expect(move({ direction: undefined, gustStrength: undefined, gustSpacing: undefined, gustSpeed: undefined })).toEqual(move({}));
  const steady = move({ direction: [0, 1], gustStrength: 0 });
  expect(steady).toEqual(move({ direction: [0, 1], strength: 0.5, gustStrength: 0 }));
  expect(steady[2]).toBeGreaterThan(0);
  expect(move({ strength: 0 })).toEqual(tip);
  const field = windGust({ strength: 0.5 }, [3, -2], 3.25);
  expect(field).toBeGreaterThan(0);
  expect(windGust({ gustStrength: 0 }, [3, -2], 3.25)).toBe(field);
});

test('wind defines and validates', () => {
  expect(() => new LitMaterial({ wind: { weights: 'uv2' } })).toThrow();
  const m = new LitMaterial({ wind: { sway: 0.3, height: 1, weights: 'vertexColor' } });
  expect(m.defines.LIT_WIND).toBe('');
  expect(m.defines.LIT_WIND_VERTEX_COLOR).toBe('');
  const a = new LitMaterial({ wind: { weights: 'attribute' } });
  expect(a.defines.LIT_WIND_ATTRIBUTE).toBe('');
  expect(a.defines.LIT_WIND_VERTEX_COLOR).toBeUndefined();
  expect(a.defaultAttributeValues._wind).toEqual([0, 0, 0, 0]);
  expect(new LitMaterial().wind).toBeNull();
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
    lighting.ev100 = 12;
    lighting.time = 2.5;
    lighting.ambient = { color: [1, 1, 1], brightness: 300 };
    lighting.sun = { direction: [1, -0.5, 0], color: [1, 1, 1], illuminance: 20000, shadows: { numCascades: 1, minDistance: 0.1, firstCascadeFarBound: 30, maxDistance: 30, overlapProportion: 0.2, depthBias: 0.02, normalBias: 1.8 } };
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 10, 0.01);
    camera.lookAt(0, 0, 0);
    const ground = new THREE.PlaneGeometry(40, 40).rotateX(-Math.PI / 2);
    // A 4 m card standing on the ground, facing +x.
    const card = new THREE.PlaneGeometry(1, 4).rotateY(Math.PI / 2).translate(0, 2, 0);
    const plain = new LitMaterial();
    const leaves = (wind) => new LitMaterial({ baseColor: [0.2, 0.5, 0.1], doubleSided: true, wind });
    const still = leaves(null);
    const swaying = leaves({ sway: 1.5, height: 4, branch: 0.1, flutter: 0.05 });
    // From above (the card edge-on, its shadow across the view), or facing it, lit from behind the camera.
    const front = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    front.position.set(7, 2, 0);
    front.lookAt(0, 2, 0);
    const views = {
      above: { camera, sun: lighting.sun },
      front: { camera: front, sun: { ...lighting.sun, direction: [-1, -0.5, 0.3].map((v) => v / Math.hypot(1, 0.5, 0.3)) } },
    };
    const frame = (material, x, geometry = card, view = views.above) => {
      const scene = new THREE.Scene();
      const g = new THREE.Mesh(ground, plain);
      g.receiveShadow = true;
      scene.add(g);
      const c = new THREE.Mesh(geometry, material);
      c.position.x = x;
      c.castShadow = true;
      scene.add(c);
      lighting.sun = view.sun;
      lighting.render(renderer, scene, view.camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const diff = (a, b) => a.reduce((n, v, i) => n + (Math.abs(v - b[i]) > 8 ? 1 : 0), 0);
    const out = {};
    for (const x of [0, -7]) {
      lighting.wind = null;
      const reference = frame(still, x);
      const stillSwaying = diff(frame(swaying, x), reference);
      lighting.wind = { direction: [0, 1], strength: 1 };
      out[x] = { stillSwaying, windyStill: diff(frame(still, x), reference), windy: diff(frame(swaying, x), reference) };
      lighting.wind = { direction: [0, 1], gustStrength: 0 };
      const steady = frame(swaying, x);
      lighting.wind = { ...lighting.wind, strength: 0.5 };
      out[x].defaultStrengthMatches = frame(swaying, x).every((v, i) => v === steady[i]);
      out[x].steadyMotion = diff(steady, reference);
    }
    // _wind (#312): branch, flutter, phase and a spare byte per corner (top left, top right, bottom
    // left, bottom right) in their own attribute, against the same weights in the colour.
    const bytes = [255, 0, 0, 0, 255, 255, 255, 0, 0, 0, 0, 0, 0, 255, 0, 0];
    const withAttributes = (color, wind) => {
      const g = card.clone();
      if (color) g.setAttribute('color', new THREE.Float32BufferAttribute(color, 4));
      if (wind) g.setAttribute('_wind', new THREE.BufferAttribute(new Uint8Array(wind), 4, true));
      return g;
    };
    const tinted = withAttributes([1, 0.25, 0.25, 1, 1, 0.25, 0.25, 1, 1, 0.25, 0.25, 1, 1, 0.25, 0.25, 1], bytes);
    const untinted = withAttributes(null, bytes);
    const coloured = withAttributes(bytes.map((b, i) => (i % 4 === 3 ? 1 : b / 255)), null);
    const bare = withAttributes(null, null);
    const plant = (weights) => ({ sway: 0.8, height: 4, branch: 0.3, flutter: 0.2, weights });
    const grey = (wind) => new LitMaterial({ baseColor: [0.8, 0.8, 0.8], doubleSided: true, wind });
    const greyStill = grey(null);
    const attribute = grey(plant('attribute'));
    const vertexColor = grey(plant('vertexColor'));
    const mainBend = grey({ ...plant('height'), branch: 0, flutter: 0 });
    const reddish = (p) => p.reduce((n, v, i) => n + (i % 4 === 0 && v > p[i + 1] + 30 ? 1 : 0), 0);
    out.attribute = {};
    for (const [view, x] of [[views.front, 0], [views.above, -7]]) {
      lighting.wind = null;
      const stillAttribute = diff(frame(attribute, x, tinted, view), frame(greyStill, x, tinted, view));
      lighting.wind = { direction: [0, 1], strength: 1 };
      const moved = frame(attribute, x, untinted, view);
      const bent = frame(attribute, x, bare, view);
      out.attribute[x] = {
        stillAttribute,
        asVertexColor: diff(moved, frame(vertexColor, x, coloured, view)),
        mainBend: diff(bent, frame(mainBend, x, bare, view)),
        bends: diff(bent, frame(greyStill, x, bare, view)),
        branches: diff(moved, bent),
      };
    }
    out.tint = {
      attribute: reddish(frame(attribute, 0, tinted, views.front)),
      untinted: reddish(frame(attribute, 0, untinted, views.front)),
      vertexColor: reddish(frame(vertexColor, 0, tinted, views.front)),
    };
    out.error = renderer.getContext().getError();
    return out;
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
  console.warn(`wind.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('wind moves the main pass and the shadows, still air changes nothing', async () => {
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
  for (const x of [0, -7]) {
    expect(r[x].stillSwaying).toBe(0);
    expect(r[x].windyStill).toBe(0);
    expect(r[x].windy).toBeGreaterThan(200);
    expect(r[x].defaultStrengthMatches).toBe(true);
    expect(r[x].steadyMotion).toBeGreaterThan(0);
  }
  // _wind (#312): moves as the colour's weights, the main bend alone without it, the tint kept.
  for (const x of [0, -7]) {
    const a = r.attribute[x];
    expect(a.stillAttribute).toBe(0);
    expect(a.asVertexColor).toBe(0);
    expect(a.mainBend).toBe(0);
    expect(a.bends).toBeGreaterThan(50);
    expect(a.branches).toBeGreaterThan(50);
  }
  expect(r.tint.attribute).toBeGreaterThan(300);
  expect(r.tint.untinted).toBe(0);
  expect(r.tint.vertexColor).toBe(0);
}, 180_000);

test.skipIf(!browser)('GLSL foliage gust work follows the wind at each vertex', async () => {
  const tab = await browser.newPage();
  let rows;
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    rows = await sampleWindVertices(tab);
  } finally {
    await tab.close();
  }
  const samples = [];
  for (const [size, vertices] of [1, 8, 64].entries()) {
    const metrics = {};
    for (const [mode, [name, strength, gustStrength]] of [
      ['calm', 0, 0.6], ['steady', 0.5, 0], ['gusting', 0.5, 0.6],
    ].entries()) {
      const row = rows[size * 3 + mode];
      let hashes = 0;
      for (let k = 0; k < vertices; k++) {
        const origin = [k * 0.7, 0, k * -0.5];
        const world = [origin[0] + 0.1, 2, origin[2]];
        const moved = windDisplace({ strength, gustStrength }, { sway: 0.4, height: 2, flutter: 0.04 },
          3.25, world, origin, [0, 1, 0]);
        for (let axis = 0; axis < 3; axis++) {
          expect(Math.abs(row[k * 4 + axis] - (moved[axis] - world[axis]))).toBeLessThan(1e-4);
        }
        hashes += row[k * 4 + 3];
      }
      expect(hashes).toBe(mode === 2 ? 8 * vertices : 0);
      metrics[name + '_hashes'] = hashes;
    }
    samples.push({ dimensions: { vertices }, metrics });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'foliage-wind-glsl.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
}, 180_000);
