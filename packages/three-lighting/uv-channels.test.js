// A second UV set with a UV channel per texture (render-engine `UvChannel`, #337), as
// render-engine's tests/uv_channels.rs checks: in headless Chromium (SwiftShader) every texture on
// 'uv1' reads the geometry's `uv1`, a geometry without `uv1` reads `uv` there (Bevy's fallback), a
// masked card's shadow cuts out at its base colour's set, and a world-mapped sampling leaves the
// textures on 'uv1' alone.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { MeshStandardMaterial, Texture } from 'three';
import { LitMaterial } from './dist/index.js';

test('channels are checked and define only for bound textures', () => {
  expect(() => new LitMaterial({ normalMapChannel: 'uv2' })).toThrow();
  const map = { isTexture: true };
  expect(new LitMaterial({ occlusionChannel: 'uv1' }).defines.LIT_UV1).toBeUndefined();
  const m = new LitMaterial({ baseColorTexture: map, normalMapTexture: map, normalMapChannel: 'uv1', occlusionTexture: map, occlusionChannel: 'uv1' });
  expect(m.defines.LIT_UV1).toBe('');
  expect(m.defines.LIT_NORMAL_MAP_UV1).toBe('');
  expect(m.defines.LIT_OCCLUSION_UV1).toBe('');
  expect(m.defines.LIT_BASE_COLOR_UV1).toBeUndefined();
  expect(m.uvChannels).toEqual({ baseColorTexture: 'uv0', normalMapTexture: 'uv1', occlusionTexture: 'uv1' });
  // The surface mask only where moss or wetness reads it.
  expect(new LitMaterial({ surfaceMaskTexture: map, surfaceMaskChannel: 'uv1' }).defines.LIT_SURFACE_MASK_UV1).toBeUndefined();
  const mossy = new LitMaterial({ moss: { mask: 'texture.r' }, surfaceMaskTexture: map, surfaceMaskChannel: 'uv1' });
  expect(mossy.defines.LIT_SURFACE_MASK_UV1).toBe('');
  expect(mossy.defines.LIT_UV1).toBe('');
});

test("fromGltf reads each texture's texCoord and the extras' normalMapSpace", () => {
  const onUv1 = () => Object.assign(new Texture(), { channel: 1 });
  const gltf = new MeshStandardMaterial({ map: new Texture(), normalMap: onUv1(), aoMap: onUv1() });
  gltf.userData = { normalMapSpace: 'object' };
  const m = LitMaterial.fromGltf(gltf);
  expect(m.uvChannels).toEqual({ baseColorTexture: 'uv0', normalMapTexture: 'uv1', occlusionTexture: 'uv1' });
  expect(m.normalMapSpace).toBe('object');
  expect(LitMaterial.fromGltf(new MeshStandardMaterial({ normalMap: new Texture() })).normalMapSpace).toBe('tangent');
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  window.run = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 6000 };
    lighting.sun = { direction: [-0.6, -1, -0.4], color: [1, 1, 1], illuminance: 20000, shadows: DEFAULT_SUN_SHADOWS };
    // 8 × 8 texels in four quadrants, linear unless sRGB, repeating.
    const quadrants = (texel, srgb = false) => {
      const data = new Uint8Array(8 * 8 * 4);
      for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) data.set(texel((y >= 4) * 2 + (x >= 4)), (y * 8 + x) * 4);
      const t = new THREE.DataTexture(data, 8, 8);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.magFilter = t.minFilter = THREE.LinearFilter;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      t.needsUpdate = true;
      return t;
    };
    const colours = [[230, 60, 40, 255], [40, 200, 70, 255], [60, 90, 230, 255], [220, 210, 50, 255]];
    const texture = quadrants((q) => colours[q]);
    const mask = quadrants((q) => [[255, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [255, 0, 0, 0]][q]);
    // A 4 m plane: uv from x and z in [−2, 2] (four repeats, or once), uv1 once when asked.
    const once = (x, z) => [x / 4 + 0.5, z / 4 + 0.5];
    const tiling = (x, z) => [x, z];
    const plane = (uv, uv1 = null) => {
      const g = new THREE.PlaneGeometry(4, 4);
      g.rotateX(-Math.PI / 2);
      const p = g.attributes.position;
      const set = (f) => new THREE.BufferAttribute(new Float32Array(Array.from({ length: p.count }, (_, i) => f(p.getX(i), p.getZ(i))).flat()), 2);
      g.setAttribute('uv', set(uv));
      if (uv1) g.setAttribute('uv1', set(uv1));
      return g;
    };
    const frame = (geometry, material, card = null) => {
      const camera = new THREE.PerspectiveCamera(45, W / H, 0.05, 100);
      camera.position.set(0, 3.6, 2.6);
      camera.lookAt(0, 0, 0.2);
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, material));
      if (card) {
        const caster = new THREE.Mesh(card.geometry, card.material);
        caster.position.set(0.3, 0.8, 0);
        caster.scale.setScalar(0.4);
        scene.add(caster);
      }
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const max = (a, b) => a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])), 0);
    const base = { baseColor: [0.7, 0.7, 0.7], perceptualRoughness: 0.5 };
    const slots = (channel) => ({
      baseColor: { ...base, baseColorTexture: texture, baseColorChannel: channel },
      emissive: { ...base, emissive: [2000, 2000, 2000], emissiveTexture: texture, emissiveChannel: channel },
      metallicRoughness: { ...base, metallic: 1, perceptualRoughness: 1, metallicRoughnessTexture: texture, metallicRoughnessChannel: channel },
      occlusion: { ...base, occlusionTexture: texture, occlusionChannel: channel },
      objectNormalMap: { ...base, normalMapTexture: texture, normalMapSpace: 'object', normalMapChannel: channel },
      surfaceMask: { ...base, moss: { mask: 'texture.r' }, surfaceMaskTexture: mask, surfaceMaskChannel: channel },
    });
    const both = plane(tiling, once);
    const reference = plane(once);
    const without = plane(tiling);
    const [uv1, uv0] = [slots('uv1'), slots('uv0')];
    const out = {};
    for (const name of Object.keys(uv1)) {
      const a = frame(both, new LitMaterial(uv1[name]));
      out[name] = {
        sameUvs: max(a, frame(reference, new LitMaterial(uv0[name]))),
        tiled: max(a, frame(both, new LitMaterial(uv0[name]))),
        fallback: max(frame(without, new LitMaterial(uv1[name])), frame(without, new LitMaterial(uv0[name]))),
      };
      if (name !== 'surfaceMask') {
        const sampling = { mapping: 'worldPlanar', up: 'y', metresPerTile: 0.7 };
        out[name].sampled = max(a, frame(both, new LitMaterial({ ...uv1[name], sampling })));
      }
    }
    // A masked card whose cut-out is on uv1, casting onto the ground.
    const cut = quadrants((q) => [200, 180, 160, q === 0 || q === 3 ? 255 : 0], true);
    const card = (geometry, channel) => ({
      geometry,
      material: new LitMaterial({ baseColorTexture: cut, baseColorChannel: channel, alphaMode: 'mask' }),
    });
    const ground = new LitMaterial({ baseColor: [0.6, 0.6, 0.6] });
    const shadow = frame(reference, ground, card(both, 'uv1'));
    out.cutOut = {
      sameUvs: max(shadow, frame(reference, ground, card(reference, 'uv0'))),
      tiled: max(shadow, frame(reference, ground, card(both, 'uv0'))),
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
  console.warn(`uv-channels.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('every texture reads its UV set, falling back to uv without uv1', async () => {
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
  const { error, ...slots } = r;
  for (const [name, s] of Object.entries(slots)) {
    expect([name, s.sameUvs]).toEqual([name, 0]);
    expect([name, s.tiled > 8]).toEqual([name, true]);
    if (s.fallback !== undefined) expect([name, s.fallback]).toEqual([name, 0]);
    if (s.sampled !== undefined) expect([name, s.sampled <= 1]).toEqual([name, true]);
  }
}, 180_000);
