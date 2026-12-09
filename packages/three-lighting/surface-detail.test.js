// Detail normals and moss and wetness masks (render-engine `DetailNormal`, `Moss`, `Wetness`,
// #314), as its tests/surface_detail.rs checks: in headless Chromium (SwiftShader) a detail normal
// beyond its fade and wetness above its height draw exactly as without; up close the detail adds
// relief (along tangents, along the UVs' cotangent frame, world-mapped); moss settles where its
// mask allows on up-facing ground, not on a wall; wetness darkens; a map's +X tilts towards
// increasing u and its +Y towards decreasing v in all three frames (glTF's, #355).
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { detailFade, LitMaterial, MOSS_FOREST, mossWeight, resolveSurfaceDetail, surfaceMaskSource, WETNESS_SOAKED } from './dist/index.js';

test('surface detail resolves as render-engine clamps it', () => {
  const texture = { isTexture: true };
  const r = resolveSurfaceDetail({ detailNormal: { texture, uvScale: 4, fadeStart: 10, fadeEnd: 5 }, moss: true, wetness: { amount: 2, height: { level: 0, fade: 0 } } });
  expect(r.detailNormal).toEqual({ uvScale: 4, strength: 1, fadeStart: 10, fadeEnd: 10.001 });
  expect(r.defines).toEqual({ LIT_DETAIL_NORMAL: '', LIT_MOSS: '', LIT_MOSS_MASK: 0, LIT_WETNESS: '', LIT_WET_MASK: 0, LIT_WET_HEIGHT: '' });
  expect(r.uniforms.wetness.value.toArray()).toEqual([1, WETNESS_SOAKED.darkening, WETNESS_SOAKED.perceptualRoughness]);
  expect(r.uniforms.wetHeight.value.toArray()).toEqual([0, 1e-3]);
  // Off at zero strength or amount; a texture mask without the texture is none.
  const off = resolveSurfaceDetail({ detailNormal: { texture, strength: 0 }, moss: { amount: 0 }, wetness: { mask: 'texture.g' } });
  expect(off.detailNormal).toBeNull();
  expect(off.moss).toBeNull();
  expect(off.defines).toEqual({ LIT_WETNESS: '', LIT_WET_MASK: 0 });
  expect(surfaceMaskSource('texture.a', true)).toBe(4);
  expect(surfaceMaskSource('vertexColor.r', false)).toBe(5);
  expect(() => surfaceMaskSource('texture.x', true)).toThrow();
  const masked = new LitMaterial({ moss: { mask: 'texture.r' }, surfaceMaskTexture: texture });
  expect(masked.defines.LIT_SURFACE_MASK).toBe('');
  expect(masked.defines.LIT_MOSS_MASK).toBe(1);
  expect(masked.moss.color).toEqual(MOSS_FOREST.color);
  // Unlit materials take none.
  expect(new LitMaterial({ unlit: true, moss: true }).moss).toBeNull();
});

test('moss and the detail fade follow WGSL smoothstep', () => {
  expect(mossWeight(1)).toBe(1);
  expect(mossWeight(0.5)).toBe(0);
  expect(mossWeight(0.65)).toBeCloseTo(0.5, 6);
  expect(mossWeight(1, MOSS_FOREST, 0.25)).toBe(0.25);
  expect(detailFade(0)).toBe(1);
  expect(detailFade(16)).toBeCloseTo(0.5, 6);
  expect(detailFade(30)).toBe(0);
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts, WETNESS_SOAKED } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const dataTexture = (size, texel, nearest) => {
    const data = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) data.set(texel(i % size, Math.floor(i / size)), i * 4);
    const t = new THREE.DataTexture(data, size, size);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = t.minFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter;
    t.colorSpace = THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  // Ridges along u, 8 texels apart (+Y up); a mask whose red is 1 for u < 0.5.
  const ridges = dataTexture(64, (x) => {
    const s = Math.cos((2 * Math.PI * x) / 8) * 0.8;
    const l = Math.hypot(s, 1);
    return [Math.round((-s / l / 2 + 0.5) * 255), 128, Math.round((1 / l / 2 + 0.5) * 255), 255];
  });
  const halfMask = dataTexture(8, (x) => [x < 4 ? 255 : 0, 255, 0, 255], true);
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
    const ground = (tangents) => {
      // 4 m, UVs 0–1 across, facing +y.
      const g = new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
      if (tangents) g.setAttribute('tangent', new THREE.Float32BufferAttribute(new Array(4).fill([1, 0, 0, 1]).flat(), 4));
      return g;
    };
    const down = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
    down.position.set(0, 3, 0.01);
    down.lookAt(0, 0, 0);
    const front = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
    front.position.set(0, 0, 3);
    front.lookAt(0, 0, 0);
    // The engine test's ground: u along +x and v along +z, with glTF's tangent sign for them.
    const gltfGround = (tangents) => {
      const g = ground(tangents);
      const [p, uv] = [g.attributes.position, g.attributes.uv];
      for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 4 + 0.5, p.getZ(i) / 4 + 0.5);
      return g;
    };
    const frame = (geometry, material, camera = down, wall = false, sun = null) => {
      lighting.sun = { direction: sun ?? (wall ? [-0.3, -0.2, -1] : [-1, -0.5, 0.2]), color: [1, 1, 1], illuminance: 20000, shadows: null };
      const scene = new THREE.Scene();
      const mesh = new THREE.Mesh(geometry, material);
      if (wall) mesh.rotation.x = Math.PI / 2;
      scene.add(mesh);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const same = (a, b) => a.every((v, i) => v === b[i]);
    const stats = (p) => {
      let sum = 0, sq = 0;
      for (let i = 1; i < p.length; i += 4) { sum += p[i]; sq += p[i] * p[i]; }
      const n = p.length / 4;
      return { mean: sum / n, sd: Math.sqrt(Math.max(sq / n - (sum / n) ** 2, 0)) };
    };
    const meanColor = (p, from, to) => {
      const c = [0, 0, 0];
      let n = 0;
      for (let i = 0; i < p.length; i += 4) {
        const x = (i / 4) % W;
        if (x >= from && x < to) { c[0] += p[i]; c[1] += p[i + 1]; c[2] += p[i + 2]; n++; }
      }
      return c.map((v) => v / n);
    };
    const grey = (extra = {}) => new LitMaterial({ baseColor: [0.5, 0.5, 0.5], perceptualRoughness: 0.6, ...extra });
    const result = { reach: {}, relief: {} };
    for (const tangents of [true, false]) {
      const g = ground(tangents);
      const plain = frame(g, grey());
      result.reach[tangents] = {
        faded: same(frame(g, grey({ detailNormal: { texture: ridges, uvScale: 8, fadeStart: 1, fadeEnd: 2 } })), plain),
        dry: same(frame(g, grey({ wetness: { height: { level: -1, fade: 0.5 } } })), plain),
      };
    }
    const worldMapped = { sampling: { mapping: 'worldPlanar', metresPerTile: 4 } };
    for (const [name, tangents, extra] of [['tangents', true, {}], ['cotangent', false, {}], ['world', false, worldMapped]]) {
      const g = ground(tangents);
      result.relief[name] = {
        flat: stats(frame(g, grey(extra))).sd,
        detail: stats(frame(g, grey({ ...extra, detailNormal: { texture: ridges, uvScale: 4 } }))).sd,
      };
    }
    // glTF's frame (render-engine #355): a map's +X tilts towards increasing u, its +Y towards
    // decreasing v; the sun low from +x lights the first, from −z the second.
    const tilted = (sx, sy) => {
      const l = Math.hypot(sx, sy, 1);
      return dataTexture(4, () => [...[sx, sy, 1].map((c) => Math.round((c / l / 2 + 0.5) * 255)), 255]);
    };
    result.tilt = {};
    for (const [axis, sun, up, down_] of [['x', [-1, -0.5, 0], tilted(0.5, 0), tilted(-0.5, 0)], ['y', [0, -0.5, 1], tilted(0, 0.5), tilted(0, -0.5)]]) {
      for (const [name, tangents, extra] of [['tangents', true, {}], ['cotangent', false, {}], ['world', false, worldMapped]]) {
        const g = gltfGround(tangents);
        const mean = (texture) => stats(frame(g, grey(texture ? { ...extra, detailNormal: { texture, uvScale: 4 } } : extra), down, false, sun)).mean;
        result.tilt[axis + ' ' + name] = { flat: mean(null), towards: mean(up), away: mean(down_) };
      }
    }
    const g = ground(true);
    const mossy =grey({ moss: { mask: 'texture.r' }, surfaceMaskTexture: halfMask });
    const [withMoss, without] = [frame(g, mossy), frame(g, grey())];
    result.moss = [[0, W / 2 - 4], [W / 2 + 4, W]].map(([a, b]) => ({ with: meanColor(withMoss, a, b), without: meanColor(without, a, b) }));
    result.wall = { with: meanColor(frame(g, mossy, front, true), 0, W), without: meanColor(frame(g, grey(), front, true), 0, W) };
    result.wet = {
      dry: stats(without).mean,
      soaked: stats(frame(g, grey({ wetness: { ...WETNESS_SOAKED, height: { level: 0.5, fade: 0.5 } } }))).mean,
    };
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
  console.warn(`surface-detail.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('detail normals, moss and wetness on WebGL 2', async () => {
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
  for (const tangents of ['true', 'false']) {
    expect(r.reach[tangents]).toEqual({ faded: true, dry: true });
  }
  for (const name of ['tangents', 'cotangent', 'world']) {
    expect(r.relief[name].detail).toBeGreaterThan(r.relief[name].flat + 4);
  }
  for (const axis of ['x', 'y']) {
    const reference = r.tilt[`${axis} tangents`];
    for (const name of ['tangents', 'cotangent', 'world']) {
      const t = r.tilt[`${axis} ${name}`];
      expect(t.towards).toBeGreaterThan(t.flat + 8);
      expect(t.away).toBeLessThan(t.flat - 8);
      expect(Math.abs(t.towards - reference.towards)).toBeLessThan(1.5);
      expect(Math.abs(t.away - reference.away)).toBeLessThan(1.5);
    }
  }
  // One half green, the other as without (which half depends on the camera's roll).
  const greenness = (c) => c[1] - c[0];
  const [moss, bare] = greenness(r.moss[0].with) > greenness(r.moss[1].with) ? r.moss : [r.moss[1], r.moss[0]];
  expect(moss.with[1]).toBeGreaterThan(moss.with[0] + 8);
  expect(moss.with[1]).toBeGreaterThan(moss.with[2] * 1.3);
  for (let c = 0; c < 3; c++) expect(Math.abs(bare.with[c] - bare.without[c])).toBeLessThan(1);
  for (let c = 0; c < 3; c++) expect(Math.abs(r.wall.with[c] - r.wall.without[c])).toBeLessThan(1);
  expect(r.wet.soaked).toBeLessThan(r.wet.dry * 0.8);
}, 180_000);
