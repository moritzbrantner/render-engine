// Layered surfaces (render-engine `LayeredSurface`, #393, #549), as its tests/layered_surface.rs
// checks: `layerShares` gives render-engine's weights (the committed fixture
// tests/fixtures/layered/shares.json, up to eight layers over two masks), `resolveLayered` packs
// them as `layered::uniform`, and in headless Chromium (SwiftShader) a layered plane draws the
// colour the reference blends by vertex masks, mask textures, slope and aspect, with four layers
// and with eight; its layers stick to the object in its frame and to the world in the world's;
// their normal maps tilt the shading normal without UVs or tangents, the third overlay's beside a
// detail normal (#399); and a hex-tiled layer (#550) draws what a hex-sampled material draws,
// continuous across pieces in the world.
import { afterAll, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { layerShares, LitMaterial, MAX_LAYERS, MAX_OVERLAYS, resolveLayered } from './dist/index.js';
import { kitLayeredSurface, kitLayerLibrary, LAYERED_CAVITY_COLOR, LAYERED_MOSS_AMOUNT, LAYERED_MOSS_WIDTH, surfaceBlock } from './dist/kits.js';

const root = resolve(import.meta.dir, '../..');
const texture = (name) => ({ isTexture: true, name });

/** The engine test's library (limestone, moss and soil as colour layers 0–2) and limestone blend at a weathering (moss threshold, cavity strength). */
const library = { colors: texture('colors') };
const [limestoneLayer, mossLayer, soilLayer] = [0, 1, 2].map((color) => ({ color, metresPerTile: 2 }));
const limestone = ([moss, cavity]) => ({
  library,
  base: limestoneLayer,
  overlays: [
    { layer: mossLayer, cover: { mask: 'g', threshold: { start: moss, width: 0.3 }, amount: 0.9 } },
    { layer: soilLayer, cover: { mask: 'r' } },
    { layer: mossLayer, cover: { mask: 'b' } },
  ],
  cavity: { mask: 'a', strength: cavity, color: [0.18, 0.17, 0.16] },
});
const terrain = {
  library,
  base: limestoneLayer,
  overlays: [
    { layer: soilLayer, cover: { mask: 'r', slope: { facing: 0.7, softness: 0.15 } } },
    null,
    { layer: mossLayer, cover: { amount: 0.8, aspect: { direction: [0, -1], facing: 0.3, softness: 0.2 } } },
  ],
};
/** Eight layers (colour layer k each) over both masks: the engine test's `eight`. */
const eight = {
  library,
  base: { color: 0, metresPerTile: 2 },
  overlays: [
    { layer: { color: 1, metresPerTile: 2 }, cover: { mask: 'g', threshold: { start: 0.25, width: 0.3 }, amount: 0.9 } },
    { layer: { color: 2, metresPerTile: 2 }, cover: { mask: 'r' } },
    { layer: { color: 3, metresPerTile: 2 }, cover: { mask: 'b' } },
    { layer: { color: 4, metresPerTile: 2 }, cover: { mask: 'r1', slope: { facing: 0.5, softness: 0.2 } } },
    { layer: { color: 5, metresPerTile: 2 }, cover: { mask: 'g1' } },
    { layer: { color: 6, metresPerTile: 2 }, cover: { mask: 'b1', aspect: { direction: [1, 0], facing: 0.2, softness: 0.3 } } },
    { layer: { color: 7, metresPerTile: 2 }, cover: { mask: 'a1', amount: 0.7 } },
  ],
  cavity: { mask: 'a', strength: 1, color: [0.18, 0.17, 0.16] },
};

test('layerShares gives render-engine reference weights', () => {
  const { cases } = JSON.parse(readFileSync(resolve(root, 'tests/fixtures/layered/shares.json'), 'utf8'));
  expect(cases.length).toBeGreaterThan(300);
  const surfaces = { limestone: null, terrain, eight };
  expect(cases.some((c) => c.surface === 'eight')).toBe(true);
  for (const c of cases) {
    expect(c.surface in surfaces).toBe(true);
    const surface = c.surface === 'limestone' ? limestone(c.weathering) : surfaces[c.surface];
    expect(c.mask.length).toBe(8);
    const s = layerShares(surface, c.mask.map((v) => v / 255), c.normal);
    expect(s.shares.length).toBe(MAX_LAYERS);
    for (let k = 0; k < MAX_LAYERS; k++) expect(Math.abs(s.shares[k] - c.shares[k])).toBeLessThan(2e-6);
    expect(Math.abs(s.cavity - c.cavity)).toBeLessThan(2e-6);
  }
});

test('resolveLayered packs as render-engine layered::uniform', () => {
  const normals = texture('normals');
  const r = resolveLayered({ ...limestone([0.25, 1]), library: { ...library, normals }, base: { ...limestoneLayer, normal: 0 } });
  expect(r.defines).toEqual({ LIT_LAYERED: '', LIT_LAYERED_NORMALS: '' });
  expect(r.uniforms.layerColors.value).toBe(library.colors);
  expect(r.uniforms.layerNormals.value).toBe(normals);
  const [mode, masks, terms, alias] = r.uniforms.layeredMode.value;
  // Overlays 0–2, the base's normal map, the cavity.
  expect(mode).toBe((1 << 16) | (1 << 17) | (1 << 18) | (1 << 8) | 8);
  // G, R, B; the cavity's A.
  expect(masks >>> 0).toBe((2 | (1 << 4) | (3 << 8) | (4 << 28)) >>> 0);
  // Overlay 0's threshold.
  expect(terms).toBe(1 << 16);
  // The grass overlay is the moss: layer 3 read as layer 1.
  expect(alias).toBe(0o76541210);
  expect(r.uniforms.layeredLayers.value.map((v) => v.x)).toEqual([0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0]);
  expect(Array.from(r.uniforms.layeredIndex.value)).toEqual([0, 1, 2, 1, 0, 0, 0, 0]);
  expect(r.uniforms.layeredCover.value).toHaveLength(MAX_OVERLAYS);
  expect(r.uniforms.layeredCover.value[0].toArray()).toEqual([0.25, 0.3, 0.9, 0]);
  expect(r.uniforms.layeredCavity.value.toArray()).toEqual([0.18, 0.17, 0.16, 1]);
  const t = resolveLayered({ ...terrain, projection: 'world', masks: 'texture' }, texture('mask'));
  expect(t.defines.LIT_LAYERED_WORLD).toBe('');
  expect(t.defines.LIT_LAYERED_MASK_TEXTURE).toBe('');
  expect(t.uniforms.layeredMode.value[0]).toBe(1 | 2 | (1 << 16) | (1 << 18));
  expect(t.uniforms.layeredMode.value[2]).toBe(1 | (1 << 10));
  expect(t.uniforms.layeredAspect.value[2].toArray()).toEqual([0, -1, 0, 0]);
  // Eight layers: R–A1 as codes 1–8, the second mask's varying only where a cover reads it.
  const e = resolveLayered(eight);
  expect(e.defines).toEqual({ LIT_LAYERED: '', LIT_LAYERED_SECOND_MASK: '' });
  expect(e.uniforms.layeredMode.value[1] >>> 0).toBe((2 | (1 << 4) | (3 << 8) | (5 << 12) | (6 << 16) | (7 << 20) | (8 << 24) | (4 << 28)) >>> 0);
  expect(e.uniforms.layeredMode.value[3]).toBe(0o76543210);
  expect(Array.from(e.uniforms.layeredIndex.value)).toEqual([0, 1, 2, 3, 4, 5, 6, 7]);
  expect(resolveLayered(terrain).defines.LIT_LAYERED_SECOND_MASK).toBeUndefined();
  const second = resolveLayered({ ...eight, masks: 'texture', secondMask: texture('second') }, texture('mask'));
  expect(second.defines.LIT_LAYERED_SECOND_MASK_TEXTURE).toBe('');
  expect(second.defines.LIT_LAYERED_SECOND_MASK).toBeUndefined();
  expect(second.uniforms.layeredMode.value[0] & 6).toBe(6);
  // A layered LitMaterial reads none of its own maps.
  const m = new LitMaterial({ layered: limestone([0.25, 1]), baseColorTexture: texture('base'), normalMapTexture: texture('n') });
  expect(m.defines.LIT_LAYERED).toBe('');
  expect(m.defines.LIT_BASE_COLOR_TEXTURE).toBeUndefined();
  expect(m.defines.LIT_NORMAL_MAP).toBeUndefined();
  expect(m.layered).not.toBeNull();
  expect(m.defaultAttributeValues._surface_mask_1).toEqual([0, 0, 0, 0]);
  expect(() => resolveLayered({ base: null })).toThrow();
  expect(() => resolveLayered({ base: limestoneLayer })).toThrow();
  expect(() => resolveLayered({ ...eight, overlays: [...eight.overlays, eight.overlays[0]] })).toThrow();
  // A layer past the array's layers.
  expect(() => resolveLayered({ library: { colors: { isTexture: true, image: { depth: 3 } } }, base: { color: 3, metresPerTile: 1 } })).toThrow();
});

test('resolveLayered packs hex tiling as render-engine (#550)', () => {
  // render-engine's `hex_tiling_packs_per_layer`: the base and overlays 1 and 6 hex tiled.
  const plain = { color: 1, metresPerTile: 1 };
  const surface = {
    library,
    base: { ...plain, hex: {} },
    overlays: [
      { layer: plain, cover: { mask: 'r' } },
      { layer: { ...plain, hex: { scale: 0, rotation: 'flip', weight: 'height', exponent: 100, contrast: 1, skipBelow: 0.5, seed: 0xdeadbeef } }, cover: { mask: 'a1' } },
      { layer: plain, cover: { mask: 'g' } },
      null,
      null,
      null,
      { layer: { ...plain, hex: { rotation: 'none', seed: 7 } }, cover: { mask: 'b' } },
    ],
  };
  const r = resolveLayered(surface);
  expect(r.defines.LIT_LAYERED_HEX).toBe('');
  const [x, y] = r.uniforms.layeredHexMode.value;
  expect(x).toBe(1 | (1 << 2) | (1 << 7) | (256 << 2));
  expect(y).toBe((1 << 4) | (2 << 14));
  const params = r.uniforms.layeredHex.value.map((v) => v.toArray().map((c) => Math.fround(c)));
  expect(params[0]).toEqual([1, 7, Math.fround(0.6), Math.fround(1e-3)]);
  expect(params[1]).toEqual([0, 0, 0, 0]);
  expect(params[2]).toEqual([Math.fround(1e-3), 64, Math.fround(0.99), Math.fround(0.3)]);
  expect(Array.from(r.uniforms.layeredSeed.value)).toEqual([0, 0, 0xdeadbeef, 0, 0, 0, 0, 7]);
  // Layer 3 is layer 1, plain; the hex-tiled base is not their alias.
  expect(r.uniforms.layeredMode.value[3]).toBe(((0o76543210 & ~(7 << 9)) | (1 << 9)) >>> 0);
  // Without hex tiling: no define, no uniforms; an unknown rotation throws.
  const flat = resolveLayered({ library, base: plain });
  expect(flat.defines.LIT_LAYERED_HEX).toBeUndefined();
  expect(flat.uniforms.layeredHexMode).toBeUndefined();
  expect(() => resolveLayered({ library, base: { ...plain, hex: { rotation: 'spin' } } })).toThrow();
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
  const images = new Map();
  const cached = (info) => {
    const t = image(info);
    if (!t) return null;
    if (!images.has(t.name)) images.set(t.name, t);
    return images.get(t.name);
  };
  const library = (name) => {
    const m = gltf.materials.find((x) => x.name === name);
    return m ? { color: cached(m.pbrMetallicRoughness.baseColorTexture), normal: cached(m.normalTexture), perceptualRoughness: m.pbrMetallicRoughness.roughnessFactor } : null;
  };
  // The arrays as the textures they hold, by name.
  const kit = kitLayerLibrary(block, library, (textures, { srgb }) => ({ isTexture: true, layers: textures.map((t) => t.name), srgb }));
  expect(kit.library.colors).toEqual({ isTexture: true, layers: ['limestone.png', 'moss.png', 'soil.png'], srgb: true });
  expect(kit.library.normals).toEqual({ isTexture: true, layers: ['limestone-normal.png'], srgb: false });
  for (const [weathering, moss, cavity] of [['light', 0.6, 0.6], ['medium', 0.25, 1], ['heavy', 0, 1.4]]) {
    const s = kitLayeredSurface(block, weathering, kit);
    expect(s.library).toBe(kit.library);
    expect([s.base.color, s.base.normal, s.base.metresPerTile]).toEqual([0, 0, 2.7]);
    const [m, soil, grass] = s.overlays;
    expect(m.cover).toEqual({ mask: 'g', threshold: { start: moss, width: LAYERED_MOSS_WIDTH }, amount: LAYERED_MOSS_AMOUNT });
    expect([m.layer.color, m.layer.metresPerTile, m.layer.perceptualRoughness, m.layer.normal]).toEqual([1, 1.6, 0.9, null]);
    expect(soil.cover).toEqual({ mask: 'r' });
    expect([soil.layer.color, soil.layer.metresPerTile]).toEqual([2, 2]);
    expect(grass.cover).toEqual({ mask: 'b' });
    expect(grass.layer).toEqual(m.layer);
    expect(s.cavity).toEqual({ mask: 'a', strength: cavity, color: LAYERED_CAVITY_COLOR });
    // The grass overlay is the moss: read once.
    expect(resolveLayered(s).uniforms.layeredMode.value[3]).toBe(0o76541210);
  }
  expect(() => kitLayeredSurface(block, 'soaked', kit)).toThrow();
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, layerArray, layerShares, layeredColor, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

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
  const solid = (c) => dataTexture(4, () => [...c, 255], true);
  const colors = [[178, 172, 160], [70, 96, 38], [110, 84, 60]];
  // limestone, moss and soil: layers 0–2 of one colour array.
  const stone = { colors: layerArray(colors.map(solid)) };
  const [limestone, moss, soil] = [0, 1, 2].map((color) => ({ color, metresPerTile: 2 }));
  const linear = colors.map((c) => c.map(toLinear));
  const blend = ([mossAt, cavity]) => ({
    library: stone,
    base: limestone,
    overlays: [
      { layer: moss, cover: { mask: 'g', threshold: { start: mossAt, width: 0.3 }, amount: 0.9 } },
      { layer: soil, cover: { mask: 'r' } },
      { layer: moss, cover: { mask: 'b' } },
    ],
    cavity: { mask: 'a', strength: cavity, color: [0.18, 0.17, 0.16] },
  });
  // Eight layers over both masks (the engine test's \`eight\`), each a colour of its own.
  const eightColors = [[178, 172, 160], [70, 96, 38], [110, 84, 60], [200, 60, 50], [40, 160, 200], [230, 210, 120], [90, 40, 140], [250, 250, 250]];
  const eightLinear = eightColors.map((c) => c.map(toLinear));
  const layer = (color) => ({ color, metresPerTile: 2 });
  const eight = {
    library: { colors: layerArray(eightColors.map(solid)) },
    base: layer(0),
    overlays: [
      { layer: layer(1), cover: { mask: 'g', threshold: { start: 0.25, width: 0.3 }, amount: 0.9 } },
      { layer: layer(2), cover: { mask: 'r' } },
      { layer: layer(3), cover: { mask: 'b' } },
      { layer: layer(4), cover: { mask: 'r1', slope: { facing: 0.5, softness: 0.2 } } },
      { layer: layer(5), cover: { mask: 'g1' } },
      { layer: layer(6), cover: { mask: 'b1', aspect: { direction: [1, 0], facing: 0.2, softness: 0.3 } } },
      { layer: layer(7), cover: { mask: 'a1', amount: 0.7 } },
    ],
    cavity: { mask: 'a', strength: 1, color: [0.18, 0.17, 0.16] },
  };
  window.run = () => {
    const [W, H] = [48, 48];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
    lighting.sun = { direction: [-1, -0.6, 0], color: [1, 1, 1], illuminance: 20000, shadows: null };
    // A 4 m plane facing +y, UVs across it, every vertex's masks 'mask' and 'mask1' (0–255).
    const plane = (mask, mask1 = null) => {
      const g = new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
      const n = g.attributes.position.count;
      if (mask) g.setAttribute('_surface_mask', new THREE.Uint8BufferAttribute(new Array(n).fill(mask).flat(), 4, true));
      if (mask1) g.setAttribute('_surface_mask_1', new THREE.Uint8BufferAttribute(new Array(n).fill(mask1).flat(), 4, true));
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
    const result = { blend: [], slope: [], projection: {}, tilt: {}, eight: [] };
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
    // Eight layers by both vertex masks, then by two mask textures.
    for (const [mask, mask1] of [[[120, 200, 90, 60], [100, 80, 200, 120]], [[0, 0, 0, 0], [255, 0, 0, 0]], [[30, 240, 10, 0], [60, 200, 90, 30]]]) {
      const shares = layerShares(eight, [...mask, ...mask1].map((v) => v / 255), [0, 1, 0]);
      const want = layeredColor(shares, eightLinear, [0.18, 0.17, 0.16]);
      result.eight.push({ mask: [mask, mask1], shares: shares.shares, ours: centre(frame(plane(mask, mask1), unlit({ layered: eight }))), reference: centre(frame(plane(null), unlit({ baseColor: want }))) });
    }
    {
      const [mask, mask1] = [[120, 200, 90, 60], [100, 80, 200, 120]];
      const want = layeredColor(layerShares(eight, [...mask, ...mask1].map((v) => v / 255), [0, 1, 0]), eightLinear, [0.18, 0.17, 0.16]);
      const layered = { ...eight, masks: 'texture', secondMask: dataTexture(4, () => [...mask1], false) };
      result.eight.push({ mask: 'textures', ours: centre(frame(plane(null), unlit({ layered, surfaceMaskTexture: dataTexture(4, () => [...mask], false) }))), reference: centre(frame(plane(null), unlit({ baseColor: want }))) });
    }
    // Slope and aspect by the world normal: the plane turned towards -z.
    const terms = {
      library: stone,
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
    const checker = layerArray([dataTexture(32, (x, y) => ((Math.floor(x / 8) + Math.floor(y / 8)) % 2 === 0 ? [230, 200, 40, 255] : [20, 60, 160, 255]), true, true)]);
    const shift = [0.37, 0, 0.21];
    for (const projection of ['object', 'world']) {
      const material = unlit({ layered: { library: { colors: checker }, base: { color: 0, metresPerTile: 1 }, projection } });
      const a = frame(plane([0, 0, 0, 0]), material);
      const b = frame(plane([0, 0, 0, 0]), material, camera([shift[0], 3, 0.001 + shift[2]], shift), new THREE.Matrix4().makeTranslation(...shift));
      let differing = 0;
      for (let i = 0; i < a.length; i += 4) if ([0, 1, 2].some((c) => Math.abs(a[i + c] - b[i + c]) > 2)) differing++;
      result.projection[projection] = differing / (W * H);
    }
    // A layer's normal map tilts the surface along its projection: towards the sun (+x) brighter.
    const grey = layerArray([dataTexture(4, () => [150, 150, 150, 255], true)]);
    const tilted = (s) => { const l = Math.hypot(s, 1); return dataTexture(4, () => [Math.round((s / l / 2 + 0.5) * 255), 128, Math.round((1 / l / 2 + 0.5) * 255), 255], false); };
    const mean = (p) => { let s = 0; for (let i = 1; i < p.length; i += 4) s += p[i]; return s / (p.length / 4); };
    for (const projection of ['object', 'world']) {
      const lit = (normal) => mean(frame(plane([0, 255, 0, 0]), new LitMaterial({ layered: { library: { colors: grey, normals: normal ? layerArray([normal]) : null }, base: { color: 0, normal: normal ? 0 : null, metresPerTile: 1 }, projection } })));
      result.tilt[projection] = { flat: lit(null), towards: lit(tilted(0.6)), away: lit(tilted(-0.6)) };
    }
    // With a detail normal and moss on top.
    result.detail = mean(frame(plane([90, 200, 160, 120]), new LitMaterial({ layered: blend([0.25, 1]), detailNormal: { texture: tilted(0.3), uvScale: 4 }, moss: true })));
    // The third overlay's normal map (towards the sun) and a detail normal (away) both shade
    // (#399), as render-engine's gpu_third_overlay_normal_and_detail_normal_both_shade: overlays 1
    // and 2 cover nothing, the third all.
    const flatLayer = { color: 0, metresPerTile: 1 };
    const third = (overlayNormal, detail) =>
      mean(frame(plane([0, 255, 0, 0]), new LitMaterial({
        layered: {
          library: { colors: grey, normals: layerArray([tilted(0.6)]) },
          base: flatLayer,
          overlays: [{ layer: flatLayer, cover: { mask: 'r' } }, { layer: flatLayer, cover: { mask: 'b' } }, { layer: { ...flatLayer, normal: overlayNormal ? 0 : null }, cover: { mask: 'g' } }],
        },
        detailNormal: detail ? { texture: tilted(-0.8), uvScale: 1 } : null,
      })));
    result.third = { flat: third(false, false), overlay: third(true, false), detail: third(false, true), both: third(true, true) };
    result.hex = hexChecks();
    result.error = renderer.getContext().getError();
    return result;
  };

  // Hex tiling per layer (render-engine#550), as tests/layered_surface/hex.rs checks it.
  const hexChecks = () => {
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
    lighting.sun = { direction: [-1, -0.6, 0], color: [1, 1, 1], illuminance: 20000, shadows: null };
    const cam = (eye, at) => {
      const c = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
      c.position.set(...eye);
      c.lookAt(...at);
      return c;
    };
    const above = cam([0, 3, 0.001], [0, 0, 0]);
    const draw = (meshes, camera = above) => {
      const scene = new THREE.Scene();
      for (const m of meshes) scene.add(m);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const mesh = (geometry, material, at = [0, 0, 0], turn = 0) => {
      const m = new THREE.Mesh(geometry, material);
      m.position.set(...at);
      m.rotation.y = turn;
      return m;
    };
    // Up to how far apart two frames' RGB are, and how many pixels by more than 2.
    const compare = (a, b) => {
      let worst = 0;
      let differing = 0;
      for (let i = 0; i < a.length; i += 4) {
        const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]));
        worst = Math.max(worst, d);
        if (d > 2) differing++;
      }
      return { worst, differing };
    };
    const hash = (v) => { v ^= v >>> 16; v = Math.imul(v, 0x7feb352d); v ^= v >>> 15; v = Math.imul(v, 0x846ca68b); return (v ^ (v >>> 16)) >>> 0; };
    // Blocky noise as the engine test's: sRGB colour with random alpha (height), or a normal map; mipmapped.
    const noise = (size, seed, normal) => {
      const data = new Uint8Array(size * size * 4);
      for (let i = 0; i < size * size; i++) {
        const h = hash((((i % size) >> 1) * 7919 + ((i / size) >> 1) * 104729 + seed * 31) >>> 0);
        const byte = (shift) => (h >>> shift) & 255;
        if (normal) {
          const slope = (b) => (b / 255 - 0.5) * 0.9;
          const [x, y] = [slope(byte(0)), slope(byte(8))];
          const l = Math.hypot(x, y, 1);
          data.set([x / l, y / l, 1 / l].map((c) => Math.round((c * 0.5 + 0.5) * 255)).concat(255), i * 4);
        } else data.set([byte(0), byte(8), byte(16), byte(24)], i * 4);
      }
      const t = new THREE.DataTexture(data, size, size);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.magFilter = THREE.LinearFilter;
      t.minFilter = THREE.LinearMipmapLinearFilter;
      t.generateMipmaps = true;
      t.colorSpace = normal ? THREE.NoColorSpace : THREE.SRGBColorSpace;
      t.needsUpdate = true;
      return t;
    };
    const quad = (size, normal = [0, 1, 0], mask = [0, 0, 0, 0], mask1 = null) => {
      const g = new THREE.PlaneGeometry(size, size).rotateX(-Math.PI / 2);
      const n = g.attributes.position.count;
      const l = Math.hypot(...normal);
      g.setAttribute('normal', new THREE.Float32BufferAttribute(new Array(n).fill(normal.map((c) => c / l)).flat(), 3));
      g.setAttribute('_surface_mask', new THREE.Uint8BufferAttribute(new Array(n).fill(mask).flat(), 4, true));
      if (mask1) g.setAttribute('_surface_mask_1', new THREE.Uint8BufferAttribute(new Array(n).fill(mask1).flat(), 4, true));
      return g;
    };
    const TILE = 0.3;
    const tilings = [
      ['default', {}],
      ['height, flip', { weight: 'heightAlpha', rotation: 'flip', seed: 0x5eed, skipBelow: 0 }],
      ['offsets, fine', { rotation: 'none', scale: 0.6, exponent: 4, contrast: 0.7, skipBelow: 0.05, seed: 9 }],
    ];
    const out = { sampled: [], pieces: null, changed: 0, moved: {}, eight: null, keep: null };
    // A world-projected hex-tiled layer against a material sampled with the same hex tiling.
    const [color, normal] = [noise(64, 1, false), noise(32, 2, true)];
    const library = { colors: layerArray([color]), normals: layerArray([normal]) };
    const flat = quad(4);
    const slope = quad(4, [0.6, 1, 0.35]);
    for (const [name, hex] of tilings) {
      for (const [geometry, mapping, shape] of [[flat, { mapping: 'worldPlanar', up: 'y', metresPerTile: TILE }, 'planar'], [slope, { mapping: 'triplanar', metresPerTile: TILE, sharpness: 4, skipBelow: 0.05 }, 'triplanar']]) {
        for (const lit of [false, true]) {
          const layered = { library, base: { color: 0, normal: lit ? 0 : null, metresPerTile: TILE, hex }, projection: 'world', sharpness: 4, skipBelow: 0.05 };
          const ours = draw([mesh(geometry, new LitMaterial({ unlit: !lit, layered }))]);
          const reference = draw([mesh(geometry, new LitMaterial({ unlit: !lit, baseColorTexture: color, normalMapTexture: lit ? normal : null, perceptualRoughness: 0.95, sampling: { ...mapping, hex } }))]);
          out.sampled.push({ name, shape, lit, ...compare(ours, reference) });
        }
      }
    }
    // Continuous across pieces in the world; moving with the object in its frame.
    const pattern = { colors: layerArray([noise(64, 3, false)]) };
    const unlitHex = (projection, hex = {}) => new LitMaterial({ unlit: true, layered: { library: pattern, base: { color: 0, metresPerTile: TILE, hex }, projection } });
    const worldHex = unlitHex('world');
    const one = draw([mesh(quad(4), worldHex)]);
    const piece = quad(2);
    out.pieces = compare(one, draw([[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([x, z]) => mesh(piece, worldHex, [x, 0, z]))));
    out.changed = compare(one, draw([mesh(quad(4), unlitHex('world', null))])).differing;
    const shift = [0.37, 0, 0.21];
    for (const projection of ['object', 'world']) {
      const m = unlitHex(projection);
      const a = draw([mesh(quad(4), m)]);
      const b = draw([mesh(quad(4), m, shift)], cam([shift[0], 3, 0.001 + shift[2]], shift));
      out.moved[projection] = compare(a, b).differing / (W * H);
    }
    // Eight solid layers, four hex tiled: the reference blend.
    const hexEight = { ...eight, base: { ...eight.base, hex: tilings[0][1] }, overlays: eight.overlays.map((o, i) => ([2, 5, 6].includes(i) ? { ...o, layer: { ...o.layer, hex: tilings[i % 3][1] } } : o)) };
    const [ma, mb] = [[77, 89, 77, 60], [77, 77, 255, 102]];
    const want = layeredColor(layerShares(hexEight, [...ma, ...mb].map((v) => v / 255), [0, 1, 0]), eightLinear, [0.18, 0.17, 0.16]);
    const at = (p) => { const i = ((H / 2) * W + W / 2) * 4; return [p[i], p[i + 1], p[i + 2]]; };
    out.eight = { ours: at(draw([mesh(quad(4, [0, 1, 0], ma, mb), new LitMaterial({ unlit: true, layered: hexEight }))])), reference: at(draw([mesh(quad(4), new LitMaterial({ unlit: true, baseColor: want }))])) };
    // A hex-tiled overlay that covers nothing keeps the plain one's frame.
    const two = { colors: layerArray([noise(64, 4, false), noise(64, 5, false)]), normals: layerArray([noise(32, 6, true), noise(32, 7, true)]) };
    const over = { color: 1, normal: 1, metresPerTile: 0.7 * TILE };
    const frames = [];
    for (const overlay of [over, { ...over, hex: {} }]) {
      for (const projection of ['world', 'object']) {
        const layered = { library: two, base: { color: 0, normal: 0, metresPerTile: TILE }, overlays: [{ layer: overlay, cover: { mask: 'r' } }], projection };
        frames.push(Array.from(draw([mesh(quad(4, [0.3, 1, -0.2]), new LitMaterial({ layered }), [0, 0, 0], 0.5)])));
      }
    }
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    out.keep = { world: same(frames[0], frames[2]), object: same(frames[1], frames[3]), differ: !same(frames[0], frames[1]) };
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
  const args = process.env.LAYERED_FRAME_BENCH === '1'
    ? ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native']
    : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'];
  browser = await chromium.launch({ headless: true, args });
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
  for (const { mask, ours, reference } of [...r.blend, ...r.slope, ...r.eight]) {
    for (let c = 0; c < 3; c++) expect(Math.abs(ours[c] - reference[c]), `${JSON.stringify(mask)}`).toBeLessThanOrEqual(2);
  }
  // The first eight-layer case reads every layer (above the 0.002 skip).
  expect(Math.min(...r.eight[0].shares)).toBeGreaterThan(0.005);
  expect(r.projection.object).toBeLessThan(0.02);
  expect(r.projection.world).toBeGreaterThan(0.2);
  for (const projection of ['object', 'world']) {
    const t = r.tilt[projection];
    expect(t.towards).toBeGreaterThan(t.flat + 5);
    expect(t.away).toBeLessThan(t.flat - 5);
  }
  expect(r.detail).toBeGreaterThan(10);
  // The third overlay's normal and the detail normal: each its own way, together neither alone.
  const t3 = r.third;
  expect(t3.overlay, JSON.stringify(t3)).toBeGreaterThan(t3.flat + 5);
  expect(t3.detail, JSON.stringify(t3)).toBeLessThan(t3.flat - 2);
  expect(t3.both, JSON.stringify(t3)).toBeLessThan(t3.overlay - 2);
  expect(t3.both, JSON.stringify(t3)).toBeGreaterThan(t3.detail + 2);
  // Hex tiling per layer (#550): the hex-sampled material's frame, unlit and lit, planar and
  // triplanar; continuous across pieces; in the object's frame or the world's; blended by the
  // shares on every layer; a hex-tiled overlay that covers nothing keeps the frame.
  const h = r.hex;
  expect(h.error).toBe(0);
  expect(h.sampled).toHaveLength(12);
  for (const s of h.sampled) expect(s, JSON.stringify(s)).toMatchObject({ differing: 0 });
  for (const s of h.sampled) expect(s.worst, JSON.stringify(s)).toBeLessThanOrEqual(3);
  // Pieces meet on edges: a pixel or two there rasterizes differently (SwiftShader: 2 of 9216, at
  // most 3 apart); a lattice keyed per piece would change most of them.
  expect(h.pieces.differing).toBeLessThan(0.002 * 96 * 96);
  expect(h.changed).toBeGreaterThan((96 * 96) / 2);
  expect(h.moved.object).toBeLessThan(0.02);
  expect(h.moved.world).toBeGreaterThan(0.2);
  for (let c = 0; c < 3; c++) expect(Math.abs(h.eight.ours[c] - h.eight.reference[c])).toBeLessThanOrEqual(2);
  expect(h.keep).toEqual({ world: true, object: true, differ: true });
}, 180_000);

test.skipIf(!browser)('GLSL layered texture reads follow retained layers and axes', async () => {
  const cases = JSON.parse(readFileSync(resolve(root, 'tests/fixtures/layered/read-work.json'), 'utf8'));
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', e => errors.push(e.message));
  tab.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  let results;
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    results = await tab.evaluate(async cases => {
      const THREE = await import('three');
      const { layerArray, layeredShading, resolveLayered } = await import('/packages/three-lighting/dist/layered.js');
      const renderer = new THREE.WebGLRenderer();
      const target = new THREE.WebGLRenderTarget(64, 3);
      renderer.setRenderTarget(target);
      const geometry = new THREE.PlaneGeometry(2, 2);
      const tex = rgba => {
        const t = new THREE.DataTexture(new Uint8Array(rgba), 1, 1);
        t.needsUpdate = true;
        return t;
      };
      // Colour layer k a grey of its own; one normal layer.
      const sources = [32, 96, 160, 224, 48, 112, 176, 240].map(r => tex([r, r, r, 255]));
      const library = { colors: layerArray(sources), normals: layerArray([tex([230, 128, 204, 255])]) };
      const split = layeredShading.indexOf('vec4 layerNormal(');
      if (split < 0) throw new Error('missing layerNormal');
      const shading = layeredShading.slice(0, split).replaceAll('textureGrad(', 'readColor(')
        + layeredShading.slice(split).replaceAll('textureGrad(', 'readNormal(');
      const channels = ['r', 'g', 'b', 'a', 'r1', 'g1', 'b1'];
      const rows = [];
      for (const c of cases) {
        const layers = c.layers.map((source, i) => ({ color: source, normal: (c.normals & (1 << i)) ? 0 : null, metresPerTile: 1 }));
        const surface = resolveLayered({ library, base: layers[0], projection: 'world', sharpness: 1, skipBelow: 0.05,
          overlays: layers.slice(1).map((layer, i) => ({ layer, cover: { mask: channels[i] } })),
        });
        const mask = [...c.mask, 0, 0, 0, 0, 0, 0, 0, 0].slice(0, 8);
        const material = new THREE.RawShaderMaterial({
          glslVersion: THREE.GLSL3, defines: surface.defines,
          uniforms: { ...surface.uniforms, mask: { value: new THREE.Vector4(...mask.slice(0, 4)) }, mask1: { value: new THREE.Vector4(...mask.slice(4)) } },
          vertexShader: `in vec3 position; uniform vec4 mask; uniform vec4 mask1; out vec4 vSurfaceMask; out vec4 vSurfaceMask1;
            void main() { gl_Position = vec4(position,1); vSurfaceMask = mask; vSurfaceMask1 = mask1; }`,
          fragmentShader: `precision highp float; precision highp int; precision highp sampler2DArray;
            struct MaterialSample { vec4 baseColor; vec3 emissive; float metallic; float perceptualRoughness;
              float diffuseOcclusion; vec3 Nw; vec3 Nt; };
            const vec4 baseColor = vec4(1), vColor = vec4(1);
            const vec3 emissive = vec3(0); const float metallic = 0.0;
            vec3 vNormal, vWorld; int colorsRead, normalsRead; out vec4 result;
            vec4 readColor(sampler2DArray t,vec3 uv,vec2 dx,vec2 dy) { colorsRead++; return textureGrad(t,uv,dx,dy); }
            vec4 readNormal(sampler2DArray t,vec3 uv,vec2 dx,vec2 dy) { normalsRead++; return textureGrad(t,uv,dx,dy); }
            ${shading}
            void main() {
              vNormal = vec3[3](vec3(1,.01,.02),vec3(1,1,.01),vec3(1))[int(gl_FragCoord.y)];
              vWorld = vec3(gl_FragCoord.xy,0.3); colorsRead = 0; normalsRead = 0; litLayeredNormal = layeredBaseNormal();
              MaterialSample m = layeredSample();
              result = vec4(float(colorsRead)/255.0,float(normalsRead)/255.0,m.baseColor.r,m.Nt.z);
            }`,
        });
        const scene = new THREE.Scene();
        scene.add(new THREE.Mesh(geometry, material));
        renderer.render(scene, new THREE.Camera());
        const bytes = new Uint8Array(64 * 3 * 4);
        renderer.readRenderTargetPixels(target, 0, 0, 64, 3, bytes);
        rows.push(Array.from(bytes));
        material.dispose();
      }
      for (const resource of [...sources, library.colors, library.normals, geometry, target, renderer]) resource.dispose();
      return rows;
    }, cases);
  } finally {
    await tab.close();
  }
  expect(errors).toEqual([]);
  const samples = [];
  for (const axes of [1, 2, 3]) {
    for (const fragments of [1, 8, 64]) {
      const metrics = { color_reads: 0, normal_reads: 0 };
      for (const [i, c] of cases.entries()) {
        const [colors, normals, red, z] = c.expected;
        for (let x = 0; x < fragments; x++) {
          const index = 4 * (64 * (axes - 1) + x);
          const [cr, nr, r, nz] = results[i].slice(index, index + 4);
          expect([cr, nr], c.name).toEqual([colors * axes, normals * axes]);
          expect(Math.abs(r - red), c.name).toBeLessThanOrEqual(1);
          expect(Math.abs(nz - z), c.name).toBeLessThanOrEqual(1);
          metrics.color_reads += cr;
          metrics.normal_reads += nr;
        }
      }
      samples.push({ dimensions: { axes, fragments }, metrics });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'layered-reads-glsl.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
}, 180_000);

test.skipIf(!browser || process.env.LAYERED_FRAME_BENCH !== '1')('time layered shader frames', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', e => errors.push(e.message));
  tab.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    const result = await tab.evaluate(async () => {
      const { timeLayeredFrames } = await import('/packages/three-lighting/fixtures/time-layered.js');
      return timeLayeredFrames();
    });
    expect(errors).toEqual([]);
    console.log(JSON.stringify(result));
  } finally {
    await tab.close();
  }
}, 180_000);
