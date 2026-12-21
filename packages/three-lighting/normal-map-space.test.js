// Object-space normal maps (render-engine `NormalMapSpace::Object`, #329), as render-engine's
// tests/normal_map_space.rs checks: in headless Chromium (SwiftShader) a map of the flat normal
// draws as no map, the map's normals turn with their mesh, and a flat two-triangle plane with a
// map baked from finely bumped ground shades like the bumped ground, under a non-uniform scale too;
// and under a layered surface (#609) the map is the base its layers build on: flat it draws as
// none, baked it brings the coarse plane close to the bumped ground with the layers on.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial } from './dist/index.js';

test('normalMapSpace is checked and defines only with a normal map', () => {
  expect(() => new LitMaterial({ normalMapSpace: 'world' })).toThrow();
  expect(new LitMaterial().normalMapSpace).toBe('tangent');
  expect(new LitMaterial({ normalMapSpace: 'object' }).defines.LIT_OBJECT_NORMAL_MAP).toBeUndefined();
  const map = { isTexture: true };
  expect(new LitMaterial({ normalMapTexture: map, normalMapSpace: 'object' }).defines.LIT_OBJECT_NORMAL_MAP).toBe('');
  expect(new LitMaterial({ normalMapTexture: map }).defines.LIT_OBJECT_NORMAL_MAP).toBeUndefined();
  // Under a layered surface (#609) an object-space map stays, on its UV set; a tangent-space one falls back.
  const layered = { library: { colors: { isTexture: true } }, base: { color: 0, metresPerTile: 1 } };
  const under = new LitMaterial({ layered, normalMapTexture: map, normalMapSpace: 'object', normalMapChannel: 'uv1' });
  expect(under.defines.LIT_OBJECT_NORMAL_MAP).toBe('');
  expect(under.defines.LIT_NORMAL_MAP_UV1).toBe('');
  expect(under.uvChannels.normalMapTexture).toBe('uv1');
  expect(new LitMaterial({ layered, normalMapTexture: map }).defines.LIT_NORMAL_MAP).toBeUndefined();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, layerArray, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
    // An object-space normal map from a normal per UV (linear, ×0.5 + 0.5).
    const normalMap = (size, normal) => {
      const data = new Uint8Array(size * size * 4);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const n = normal((x + 0.5) / size, (y + 0.5) / size);
          const l = Math.hypot(...n);
          for (let c = 0; c < 3; c++) data[(y * size + x) * 4 + c] = Math.round((n[c] / l * 0.5 + 0.5) * 255);
          data[(y * size + x) * 4 + 3] = 255;
        }
      }
      const texture = new THREE.DataTexture(data, size, size);
      texture.wrapS = THREE.RepeatWrapping;
      texture.magFilter = THREE.LinearFilter;
      texture.minFilter = THREE.LinearFilter;
      texture.needsUpdate = true;
      return texture;
    };
    // A 4 m ground plane (UVs 0–1 across x and z, v along +z), no tangents.
    const ground = () => {
      const g = new THREE.PlaneGeometry(4, 4);
      g.rotateX(-Math.PI / 2);
      const uv = g.attributes.uv;
      const p = g.attributes.position;
      for (let i = 0; i < uv.count; i++) uv.setXY(i, p.getX(i) / 4 + 0.5, p.getZ(i) / 4 + 0.5);
      return g;
    };
    // A 5 cm egg crate of 0.5 m cells: height and normal.
    const bump = (x, z) => {
      const [a, k] = [0.025, (2 * Math.PI) / 0.5];
      const h = a * Math.sin(k * x) * Math.sin(k * z);
      const dx = a * k * Math.cos(k * x) * Math.sin(k * z);
      const dz = a * k * Math.sin(k * x) * Math.cos(k * z);
      return [h, [-dx, 1, -dz]];
    };
    const bumped = () => {
      const g = new THREE.PlaneGeometry(4, 4, 256, 256);
      g.rotateX(-Math.PI / 2);
      const p = g.attributes.position;
      const n = g.attributes.normal;
      for (let i = 0; i < p.count; i++) {
        const [h, normal] = bump(p.getX(i), p.getZ(i));
        const l = Math.hypot(...normal);
        p.setY(i, h);
        n.setXYZ(i, normal[0] / l, normal[1] / l, normal[2] / l);
      }
      return g;
    };
    const frame = (geometry, material, { turn = 0, scale = [1, 1, 1] } = {}) => {
      const camera = new THREE.PerspectiveCamera(40, W / H, 0.05, 100);
      const eye = new THREE.Vector3(0.4, 3.6, 2.4).applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
      camera.position.copy(eye);
      camera.lookAt(0, 0, 0);
      const sun = new THREE.Vector3(-0.6, -0.5, 0.3).normalize().applyAxisAngle(new THREE.Vector3(0, 1, 0), turn);
      lighting.sun = { direction: sun.toArray(), color: [1, 1, 1], illuminance: 20000, shadows: null };
      const mesh = new THREE.Mesh(geometry, material);
      mesh.rotation.y = turn;
      mesh.scale.set(...scale);
      const scene = new THREE.Scene();
      scene.add(mesh);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const mean = (a, b) => {
      let sum = 0;
      for (let i = 0; i < a.length; i += 4) for (let c = 0; c < 3; c++) sum += Math.abs(a[i + c] - b[i + c]);
      return sum / ((a.length / 4) * 3);
    };
    const grey = (normalMapTexture = null) =>
      new LitMaterial({ baseColor: [0.6, 0.6, 0.6], perceptualRoughness: 0.6, normalMapTexture, normalMapSpace: 'object' });
    const plane = ground();
    const plain = frame(plane, grey());
    const flat = mean(plain, frame(plane, grey(normalMap(8, () => [0, 1, 0]))));
    const ridgeMap = normalMap(64, (u) => [Math.sin(u * 6 * Math.PI) * 0.7, 1, 0]);
    const ridged = frame(plane, grey(ridgeMap));
    const ridges = mean(ridged, plain);
    const turned = mean(ridged, frame(plane, grey(ridgeMap), { turn: 1 }));
    const baked = normalMap(256, (u, v) => bump(u * 4 - 2, v * 4 - 2)[1]);
    const lod = [[1, 1, 1], [1.4, 1, 0.7]].map((scale) => {
      const reference = frame(bumped(), grey(), { scale });
      return {
        alone: mean(reference, frame(plane, grey(), { scale })),
        withMap: mean(reference, frame(plane, grey(baked), { scale })),
      };
    });
    // Under a layered surface (#609): rock with a tilted normal map, grass over it where the
    // base normal faces up, world-mapped; the object-space map is the base they build on.
    const layerTexture = (rgb, srgb) => {
      const t = new THREE.DataTexture(new Uint8Array(Array.from({ length: 16 }, () => [...rgb, 255]).flat()), 4, 4);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.magFilter = t.minFilter = THREE.LinearFilter;
      t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
      t.needsUpdate = true;
      return t;
    };
    const tilt = Math.hypot(0.5, 1);
    const library = {
      colors: layerArray([layerTexture([150, 140, 125], true), layerTexture([70, 110, 40], true)]),
      normals: layerArray([layerTexture([Math.round((0.5 / tilt / 2 + 0.5) * 255), 128, Math.round((1 / tilt / 2 + 0.5) * 255)], false)]),
    };
    const layered = (normalMapTexture = null, normalMapChannel = 'uv0') =>
      new LitMaterial({
        perceptualRoughness: 0.6,
        normalMapTexture,
        normalMapSpace: 'object',
        normalMapChannel,
        layered: {
          library,
          base: { color: 0, normal: 0, metresPerTile: 0.5 },
          overlays: [{ layer: { color: 1, metresPerTile: 0.5 }, cover: { slope: { facing: 0.93, softness: 0.04 } } }],
          masks: 'texture',
          projection: 'world',
        },
      });
    const both = ground();
    both.setAttribute('uv1', both.attributes.uv.clone());
    const layeredPlain = frame(both, layered());
    const layeredReference = frame(bumped(), layered());
    const layers = {
      flat: ['uv0', 'uv1'].map((channel) => mean(layeredPlain, frame(both, layered(normalMap(8, () => [0, 1, 0]), channel)))),
      shows: mean(layeredReference, frame(bumped(), grey())),
      alone: mean(layeredReference, layeredPlain),
      withMap: ['uv0', 'uv1'].map((channel) => mean(layeredReference, frame(both, layered(baked, channel)))),
    };
    return { flat, ridges, turned, lod, layers, error: renderer.getContext().getError() };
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
  console.warn(`normal-map-space.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('object-space maps draw flat as none, turn with their mesh and stand in for detail', async () => {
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
  expect(r.flat).toBeLessThan(0.5);
  expect(r.ridges).toBeGreaterThan(4);
  expect(r.turned).toBeLessThan(0.1 * r.ridges);
  for (const { alone, withMap } of r.lod) expect(withMap).toBeLessThan(0.2 * alone);
  // Under a layered surface (#609), on either UV set.
  for (const flat of r.layers.flat) expect(flat).toBeLessThan(0.5);
  expect(r.layers.shows).toBeGreaterThan(4);
  for (const withMap of r.layers.withMap) expect(withMap).toBeLessThan(0.2 * r.layers.alone);
}, 180_000);
