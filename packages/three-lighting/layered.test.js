// Layered surfaces (render-engine `LayeredSurface`, #393), as its tests/layered_surface.rs checks:
// `layerShares` gives render-engine's weights (the committed fixture tests/fixtures/layered/
// shares.json), `resolveLayered` packs them as `layered::uniform`, and in headless Chromium
// (SwiftShader) a layered plane draws the colour the reference blends by vertex masks, a mask
// texture, slope and aspect; its layers stick to the object in its frame and to the world in the
// world's; their normal maps tilt the shading normal without UVs or tangents.
import { afterAll, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { layerShares, LitMaterial, resolveLayered } from './dist/index.js';
import { kitLayeredSurface, LAYERED_CAVITY_COLOR, LAYERED_MOSS_AMOUNT, LAYERED_MOSS_WIDTH, surfaceBlock } from './dist/kits.js';

const root = resolve(import.meta.dir, '../..');
const texture = (name) => ({ isTexture: true, name });

/** The engine test's library and limestone blend at a weathering (moss threshold, cavity strength). */
const library = { limestone: { color: texture('limestone'), metresPerTile: 2 }, moss: { color: texture('moss'), metresPerTile: 2 }, soil: { color: texture('soil'), metresPerTile: 2 } };
const limestone = ([moss, cavity]) => ({
  base: library.limestone,
  overlays: [
    { layer: library.moss, cover: { mask: 'g', threshold: { start: moss, width: 0.3 }, amount: 0.9 } },
    { layer: library.soil, cover: { mask: 'r' } },
    { layer: library.moss, cover: { mask: 'b' } },
  ],
  cavity: { mask: 'a', strength: cavity, color: [0.18, 0.17, 0.16] },
});
const terrain = {
  base: library.limestone,
  overlays: [
    { layer: library.soil, cover: { mask: 'r', slope: { facing: 0.7, softness: 0.15 } } },
    null,
    { layer: library.moss, cover: { amount: 0.8, aspect: { direction: [0, -1], facing: 0.3, softness: 0.2 } } },
  ],
};

test('layerShares gives render-engine reference weights', () => {
  const { cases } = JSON.parse(readFileSync(resolve(root, 'tests/fixtures/layered/shares.json'), 'utf8'));
  expect(cases.length).toBeGreaterThan(300);
  for (const c of cases) {
    const surface = c.surface === 'limestone' ? limestone(c.weathering) : terrain;
    const s = layerShares(surface, c.mask.map((v) => v / 255), c.normal);
    for (let k = 0; k < 4; k++) expect(Math.abs(s.shares[k] - c.shares[k])).toBeLessThan(2e-6);
    expect(Math.abs(s.cavity - c.cavity)).toBeLessThan(2e-6);
  }
});

test('resolveLayered packs as render-engine layered::uniform', () => {
  const r = resolveLayered({ ...limestone([0.25, 1]), base: { ...library.limestone, normal: texture('normal') } });
  expect(r.defines).toEqual({ LIT_LAYERED: '', LIT_LAYER0: '', LIT_LAYER_NORMAL0: '', LIT_LAYER1: '', LIT_LAYER2: '', LIT_LAYER3: '' });
  // Overlays 0–2, base normal, overlay 0's threshold, the cavity; G, R, B and A.
  const [mode, masks, alias] = r.uniforms.layeredMode.value;
  // The grass overlay is the moss: read as layer 1.
  expect(alias).toBe(0 | (1 << 2) | (2 << 4) | (1 << 6));
  expect(mode).toBe(4 | 8 | 16 | 32 | (1 << 15) | (1 << 18));
  expect(masks).toBe(2 | (1 << 3) | (3 << 6) | (4 << 9));
  expect(r.uniforms.layeredTiles.value.toArray()).toEqual([0.5, 0.5, 0.5, 0.5]);
  expect(r.uniforms.layeredCover.value[0].toArray()).toEqual([0.25, 0.3, 0.9, 0]);
  expect(r.uniforms.layeredCavity.value.toArray()).toEqual([0.18, 0.17, 0.16, 1]);
  const t = resolveLayered({ ...terrain, projection: 'world', masks: 'texture' }, texture('mask'));
  expect(t.defines.LIT_LAYERED_WORLD).toBe('');
  expect(t.defines.LIT_LAYERED_MASK_TEXTURE).toBe('');
  expect(t.uniforms.layeredMode.value[0]).toBe(1 | 2 | 4 | 16 | (1 << 9) | (1 << 14));
  expect(t.uniforms.layeredAspect.value[2].toArray()).toEqual([0, -1, 0, 0]);
  // A layered LitMaterial reads none of its own maps.
  const m = new LitMaterial({ layered: limestone([0.25, 1]), baseColorTexture: texture('base'), normalMapTexture: texture('n') });
  expect(m.defines.LIT_LAYERED).toBe('');
  expect(m.defines.LIT_BASE_COLOR_TEXTURE).toBeUndefined();
  expect(m.defines.LIT_NORMAL_MAP).toBeUndefined();
  expect(m.layered).not.toBeNull();
  expect(() => resolveLayered({ base: null })).toThrow();
});

test('the layered fixture kit reads as render-engine-kits reads it', () => {
  const fixture = resolve(root, 'kits/tests/fixtures/layered-kit');
  const read = (path) => JSON.parse(readFileSync(resolve(fixture, path), 'utf8'));
  const manifest = read('manifest.json');
  const descriptor = read(manifest.assets.flatMap((a) => a.attachments).find((a) => a.name === 'fixture-descriptor').path);
  const block = surfaceBlock(descriptor);
  expect(block.material).toBe('fixture-rock-layered');
  expect(block.library).toBe('fixture.kit.surface-library');
  expect(block.channels).toEqual({ r: 'soil', g: 'moss', b: 'grass', a: 'cavity' });
  expect(surfaceBlock({ surface: { mode: 'baked' } })).toBeNull();
  // The library's glTF materials, their textures by image.
  const gltf = read(manifest.assets.find((a) => a.key === block.library).path);
  const image = (info) => (info ? texture(gltf.images[gltf.textures[info.index].source].uri.split('/').pop()) : null);
  const library = (name) => {
    const m = gltf.materials.find((x) => x.name === name);
    return m ? { color: image(m.pbrMetallicRoughness.baseColorTexture), normal: image(m.normalTexture), perceptualRoughness: m.pbrMetallicRoughness.roughnessFactor } : null;
  };
  for (const [weathering, moss, cavity] of [['light', 0.6, 0.6], ['medium', 0.25, 1], ['heavy', 0, 1.4]]) {
    const s = kitLayeredSurface(block, weathering, library);
    expect(s.base.color.name).toBe('limestone.png');
    expect(s.base.normal.name).toBe('limestone-normal.png');
    expect(s.base.metresPerTile).toBe(2.7);
    const [m, soil, grass] = s.overlays;
    expect(m.cover).toEqual({ mask: 'g', threshold: { start: moss, width: LAYERED_MOSS_WIDTH }, amount: LAYERED_MOSS_AMOUNT });
    expect([m.layer.color.name, m.layer.metresPerTile, m.layer.perceptualRoughness, m.layer.normal]).toEqual(['moss.png', 1.6, 0.9, null]);
    expect(soil.cover).toEqual({ mask: 'r' });
    expect(soil.layer.metresPerTile).toBe(2);
    expect(grass.cover).toEqual({ mask: 'b' });
    expect(grass.layer).toEqual(m.layer);
    expect(s.cavity).toEqual({ mask: 'a', strength: cavity, color: LAYERED_CAVITY_COLOR });
  }
  expect(() => kitLayeredSurface(block, 'soaked', library)).toThrow();
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, layerShares, layeredColor, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const dataTexture = (size, texel, srgb, nearest) => {
    const data = new Uint8Array(size * size * 4);
    for (let i = 0; i < size * size; i++) data.set(texel(i % size, Math.floor(i / size)), i * 4);
    const t = new THREE.DataTexture(data, size, size);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = t.minFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  const toLinear = (c) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
  const colors = [[178, 172, 160], [70, 96, 38], [110, 84, 60]];
  const [limestone, moss, soil] = colors.map((c) => ({ color: dataTexture(4, () => [...c, 255], true), metresPerTile: 2 }));
  const linear = colors.map((c) => c.map(toLinear));
  const blend = ([mossAt, cavity]) => ({
    base: limestone,
    overlays: [
      { layer: moss, cover: { mask: 'g', threshold: { start: mossAt, width: 0.3 }, amount: 0.9 } },
      { layer: soil, cover: { mask: 'r' } },
      { layer: moss, cover: { mask: 'b' } },
    ],
    cavity: { mask: 'a', strength: cavity, color: [0.18, 0.17, 0.16] },
  });
  window.run = () => {
    const [W, H] = [48, 48];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
    lighting.sun = { direction: [-1, -0.6, 0], color: [1, 1, 1], illuminance: 20000, shadows: null };
    // A 4 m plane facing +y, UVs across it, every vertex's masks 'mask' (0–255).
    const plane = (mask) => {
      const g = new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
      if (mask) g.setAttribute('_surface_mask', new THREE.Uint8BufferAttribute(new Array(g.attributes.position.count).fill(mask).flat(), 4, true));
      return g;
    };
    const camera = (eye, target = [0, 0, 0]) => {
      const c = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
      c.position.set(...eye);
      c.lookAt(...target);
      return c;
    };
    const above = camera([0, 3, 0.001]);
    const frame = (geometry, material, cam = above, matrix = null) => {
      const scene = new THREE.Scene();
      const mesh = new THREE.Mesh(geometry, material);
      if (matrix) { mesh.matrixAutoUpdate = false; mesh.matrix.copy(matrix); }
      scene.add(mesh);
      lighting.render(renderer, scene, cam, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const centre = (p) => { const i = ((H / 2) * W + W / 2) * 4; return [p[i], p[i + 1], p[i + 2]]; };
    const unlit = (extra) => new LitMaterial({ unlit: true, ...extra });
    const result = { blend: [], slope: [], projection: {}, tilt: {} };
    // Vertex masks at each weathering, then a mask texture.
    for (const weathering of [[0.6, 0.6], [0.25, 1], [0, 1.4]]) {
      for (const mask of [[0, 0, 0, 0], [0, 220, 0, 0], [90, 160, 0, 120], [0, 255, 160, 255]]) {
        const surface = blend(weathering);
        const expected = layeredColor(layerShares(surface, mask.map((v) => v / 255), [0, 1, 0]), [linear[0], linear[1], linear[2], linear[1]], [0.18, 0.17, 0.16]);
        result.blend.push({ mask, ours: centre(frame(plane(mask), unlit({ layered: surface }))), reference: centre(frame(plane(null), unlit({ baseColor: expected }))) });
      }
    }
    const maskTexture = dataTexture(4, () => [90, 200, 40, 180], false);
    const textured = { ...blend([0.25, 1]), masks: 'texture' };
    const expected = layeredColor(layerShares(textured, [90, 200, 40, 180].map((v) => v / 255), [0, 1, 0]), [linear[0], linear[1], linear[2], linear[1]], [0.18, 0.17, 0.16]);
    result.blend.push({ mask: 'texture', ours: centre(frame(plane([0, 0, 0, 0]), unlit({ layered: textured, surfaceMaskTexture: maskTexture }))), reference: centre(frame(plane(null), unlit({ baseColor: expected }))) });
    // Slope and aspect by the world normal: the plane turned towards -z.
    const terms = {
      base: limestone,
      overlays: [
        { layer: soil, cover: { mask: 'r', slope: { facing: 0.7, softness: 0.1 } } },
        { layer: moss, cover: { aspect: { direction: [0, -1], facing: 0.5, softness: 0.1 } } },
        null,
      ],
    };
    for (const angle of [0, -70, -40]) {
      const turn = new THREE.Matrix4().makeRotationX((angle * Math.PI) / 180);
      const normal = new THREE.Vector3(0, 1, 0).applyMatrix4(turn);
      const cam = camera([normal.x * 3, normal.y * 3 + 0.001, normal.z * 3]);
      const want = layeredColor(layerShares(terms, [1, 0, 0, 0], normal.toArray()), [linear[0], linear[2], linear[1], [0, 0, 0]], [1, 1, 1]);
      result.slope.push({ angle, ours: centre(frame(plane([255, 0, 0, 0]), unlit({ layered: terms }), cam, turn)), reference: centre(frame(plane(null), unlit({ baseColor: want }), cam, turn)) });
    }
    // The instance's frame moves with it; the world's does not.
    const checker = dataTexture(32, (x, y) => ((Math.floor(x / 8) + Math.floor(y / 8)) % 2 === 0 ? [230, 200, 40, 255] : [20, 60, 160, 255]), true, true);
    const shift = [0.37, 0, 0.21];
    for (const projection of ['object', 'world']) {
      const material = unlit({ layered: { base: { color: checker, metresPerTile: 1 }, projection } });
      const a = frame(plane([0, 0, 0, 0]), material);
      const b = frame(plane([0, 0, 0, 0]), material, camera([shift[0], 3, 0.001 + shift[2]], shift), new THREE.Matrix4().makeTranslation(...shift));
      let differing = 0;
      for (let i = 0; i < a.length; i += 4) if ([0, 1, 2].some((c) => Math.abs(a[i + c] - b[i + c]) > 2)) differing++;
      result.projection[projection] = differing / (W * H);
    }
    // A layer's normal map tilts the surface along its projection: towards the sun (+x) brighter.
    const grey = dataTexture(4, () => [150, 150, 150, 255], true);
    const tilted = (s) => { const l = Math.hypot(s, 1); return dataTexture(4, () => [Math.round((s / l / 2 + 0.5) * 255), 128, Math.round((1 / l / 2 + 0.5) * 255), 255], false); };
    const mean = (p) => { let s = 0; for (let i = 1; i < p.length; i += 4) s += p[i]; return s / (p.length / 4); };
    for (const projection of ['object', 'world']) {
      const lit = (normal) => mean(frame(plane([0, 255, 0, 0]), new LitMaterial({ layered: { base: { color: grey, normal, metresPerTile: 1 }, projection } })));
      result.tilt[projection] = { flat: lit(null), towards: lit(tilted(0.6)), away: lit(tilted(-0.6)) };
    }
    // With a detail normal and moss on top.
    result.detail = mean(frame(plane([90, 200, 160, 120]), new LitMaterial({ layered: blend([0.25, 1]), detailNormal: { texture: tilted(0.3), uvScale: 4 }, moss: true })));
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
  console.warn(`layered.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('layered surfaces on WebGL 2', async () => {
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
  for (const { mask, ours, reference } of [...r.blend, ...r.slope]) {
    for (let c = 0; c < 3; c++) expect(Math.abs(ours[c] - reference[c]), `${JSON.stringify(mask)}`).toBeLessThanOrEqual(2);
  }
  expect(r.projection.object).toBeLessThan(0.02);
  expect(r.projection.world).toBeGreaterThan(0.2);
  for (const projection of ['object', 'world']) {
    const t = r.tilt[projection];
    expect(t.towards).toBeGreaterThan(t.flat + 5);
    expect(t.away).toBeLessThan(t.flat - 5);
  }
  expect(r.detail).toBeGreaterThan(10);
}, 180_000);
