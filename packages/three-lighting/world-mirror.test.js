// One World for both browser lanes (render-engine#551): `WorldMirror` replays a mirrored
// render-engine World's changes (`tests/fixtures/mirror/`, written by `tests/mirror.rs`): the
// resources, materials and batches they describe, edits applied in place equal the same world
// built at once, and in headless Chromium the mirror's frame equals three-lighting's frame of the
// same content built directly (`fixtures/direct-scene.js`: one InstancedMesh per instance, as a
// page composes it by hand).
import { afterAll, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { InstancedMesh, SkinnedMesh } from 'three';
import { LitMaterial, WaterMaterial } from './dist/index.js';
import { WorldMirror, applyScene, sceneCamera } from './dist/world-mirror.js';

const root = resolve(import.meta.dir, '../..');
const fixture = (name) => ({
  commands: readFileSync(resolve(root, `tests/fixtures/mirror/${name}.json`), 'utf8'),
  data: new Uint8Array(readFileSync(resolve(root, `tests/fixtures/mirror/${name}.bin`))),
});

test('the fixture builds its resources and batches', () => {
  const changes = fixture('changes');
  const commands = JSON.parse(changes.commands);
  const mirror = new WorldMirror();
  const work = mirror.apply(changes);
  const batches = commands.filter((c) => c.op === 'batch');
  expect(mirror.batchCount).toBe(batches.length);
  expect(work.rows).toBe(18);
  expect(work.uploadBytes).toBeGreaterThan(10_000);

  const textures = commands.filter((c) => c.op === 'texture');
  const checker = mirror.texture(textures[0].id);
  expect(checker.image.width).toBe(16);
  expect(checker.mipmaps.length).toBe(5);
  expect(checker.colorSpace).toBe('srgb');
  expect(mirror.texture(textures[1].id).colorSpace).toBe('srgb-linear');

  const materials = commands.filter((c) => c.op === 'material');
  const lit = materials.filter((m) => m.lit).map((m) => mirror.material(m.id));
  expect(lit.every((m) => m instanceof LitMaterial)).toBe(true);
  const [ground, stone, glass, foliage, lamp] = lit;
  expect(ground.uniforms.baseColorTexture.value).toBe(checker);
  expect(stone.uniforms.normalMapTexture.value).toBe(mirror.texture(textures[1].id));
  expect(glass.alphaMode).toBe('blend');
  expect(foliage.alphaMode).toBe('mask');
  expect(foliage.doubleSided).toBe(true);
  expect(foliage.wind).not.toBeNull();
  expect(lamp.uniforms.emissive.value.toArray()).toEqual([4000, 3000, 1500]);
  expect(mirror.material(materials.find((m) => m.water).id)).toBeInstanceOf(WaterMaterial);
  // The layered patch (#549): its library a 2D texture array of both layers, built from level 0.
  const layered = lit.find((m) => m.layered);
  expect(layered.layered.library.colors.isDataArrayTexture).toBe(true);
  expect(layered.layered.library.colors.image.depth).toBe(2);
  expect(layered.layered.library.colors.generateMipmaps).toBe(true);
  expect(layered.layered.overlays.filter(Boolean).length).toBe(1);

  // The stones' field is an InstancedMesh per 64 m cell (it straddles x = 0 and z = 0) and the
  // mirrored stone one of its own, each
  // stone's tint; the faded one draws through the material's instanceFade variant with its proxy's
  // shadow; the spheres are one each at their place (f32 matrices).
  const objects = batches.map((b) => mirror.batch(b.id));
  const counts = Object.fromEntries(commands.filter((c) => c.op === 'count').map((c) => [c.id, c.count]));
  const field = objects.filter((o) => o.material === stone);
  expect(field.reduce((n, o) => n + o.count, 0)).toBe(10);
  expect(field.length).toBe(5);
  // The mirrored stone's batch mirrors, so three.js turns its winding.
  expect(field.filter((o) => o.matrix.determinant() < 0).length).toBe(1);
  expect(field.every((o) => o instanceof InstancedMesh)).toBe(true);
  expect(Array.from(field[0].instanceColor.array.slice(0, 3)).map((v) => Math.round(v * 100) / 100)).toEqual([1, 0.7, 0.6]);
  const faded = objects[batches.findIndex((b) => b.fade)];
  expect(faded.material.instanceFade).toBe(true);
  expect(faded.geometry.getAttribute('instanceFade').array[0]).toBe(0.5);
  expect(faded.userData.shadowGeometry[0]).toBe(mirror.geometry(batches.find((b) => b.fade).shadow.proxies[0]));
  const spheres = batches.filter((b) => b.kind === 'single').map((b) => mirror.batch(b.id));
  expect(spheres.length).toBe(2);
  expect(spheres.map((s) => s.matrix.elements[13])).toEqual([Math.fround(1.2), 1]);
  expect(spheres.every((s) => s.count === 1 && s.boundingSphere.radius > 0.8)).toBe(true);
  const water = objects[batches.findIndex((b) => !b.shadow.casts && mirror.material(b.material) instanceof WaterMaterial)];
  expect(water.userData.notShadowCaster).toBe(true);
  for (const b of batches) expect(mirror.batch(b.id).count ?? 1).toBe(counts[b.id]);
  expect(objects.some((o) => o instanceof SkinnedMesh)).toBe(false);
  mirror.dispose();
  expect(mirror.batchCount).toBe(0);
});

test('edits leave what the same world built at once has', () => {
  const edited = new WorldMirror();
  edited.apply(fixture('changes'));
  const work = edited.apply(fixture('edits'));
  expect(work.drops).toBeGreaterThan(0);
  const atOnce = new WorldMirror();
  atOnce.apply(fixture('edited'));
  const shape = (mirror) =>
    mirror.root.children
      .map((o) => {
        const count = o.count ?? 1;
        const matrices = [];
        for (let i = 0; i < count; i++) {
          const m = o.instanceMatrix ? Array.from(o.instanceMatrix.array.slice(i * 16, i * 16 + 16)) : [];
          const c = o.instanceColor ? Array.from(o.instanceColor.array.slice(i * 3, i * 3 + 3)) : [];
          const f = o.geometry.getAttribute('instanceFade')?.array[i] ?? 1;
          matrices.push(JSON.stringify([m, c, f]));
        }
        return JSON.stringify([o.material.type, o.material.alphaMode, o.geometry.getAttribute('position').count, Array.from(o.matrix.elements), matrices.sort()]);
      })
      .sort();
  expect(shape(edited)).toEqual(shape(atOnce));
  expect(edited.batchCount).toBe(atOnce.batchCount);
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, applyScene, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';
  import { directScene } from '/packages/three-lighting/fixtures/direct-scene.js';

  const luts = await loadToneMappingLuts();
  const get = async (name) => ({
    commands: await (await fetch('/tests/fixtures/mirror/' + name + '.json')).text(),
    data: new Uint8Array(await (await fetch('/tests/fixtures/mirror/' + name + '.bin')).arrayBuffer()),
  });
  const fixtures = { changes: await get('changes'), edits: await get('edits'), edited: await get('edited') };
  const sceneJson = await (await fetch('/tests/fixtures/mirror/scene.json')).text();
  const [W, H] = [192, 128];
  const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
  const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });

  // three-lighting's frame of the scene.
  const render = (scene) => {
    const s = JSON.parse(sceneJson);
    const lighting = new Lighting(luts, sceneLightingOptions(s));
    applyScene(lighting, s);
    const camera = sceneCamera(new THREE.PerspectiveCamera(), s, W / H);
    camera.far = 1000;
    camera.updateProjectionMatrix();
    lighting.render(renderer, scene, camera, target);
    const pixels = new Uint8Array(W * H * 4);
    renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
    lighting.dispose?.();
    return pixels;
  };

  const differing = (a, b) => {
    let n = 0;
    let max = 0;
    for (let i = 0; i < a.length; i += 4) {
      const d = Math.max(Math.abs(a[i] - b[i]), Math.abs(a[i + 1] - b[i + 1]), Math.abs(a[i + 2] - b[i + 2]));
      if (d > 0) n++;
      max = Math.max(max, d);
    }
    return { n, max };
  };

  window.run = () => {
    const scene = new THREE.Scene();
    const mirror = new WorldMirror();
    scene.add(mirror.root);
    mirror.apply(fixtures.changes);
    const mirrored = render(scene);
    const byHand = render(directScene(fixtures.changes).scene);
    mirror.apply(fixtures.edits);
    const edited = render(scene);
    const atOnce = new THREE.Scene();
    const fresh = new WorldMirror();
    atOnce.add(fresh.root);
    fresh.apply(fixtures.edited);
    const builtAtOnce = render(atOnce);
    // Lit: the frame is not one colour.
    const first = mirrored.subarray(0, 4);
    const varied = mirrored.some((v, i) => v !== first[i % 4]);
    return {
      varied,
      vsDirect: differing(mirrored, byHand),
      editedVsAtOnce: differing(edited, builtAtOnce),
      changedByEdits: differing(mirrored, edited).n,
      error: renderer.getContext().getError(),
    };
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
  console.warn(`world-mirror.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('the mirror draws what three-lighting draws built by hand, and edits as built at once', async () => {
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
  expect(r.varied).toBe(true);
  expect(r.vsDirect.n).toBe(0);
  expect(r.editedVsAtOnce.n).toBe(0);
  expect(r.changedByEdits).toBeGreaterThan(100);
}, 180_000);
