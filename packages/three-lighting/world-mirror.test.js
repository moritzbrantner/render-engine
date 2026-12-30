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
import { InstancedMesh, Matrix4, PerspectiveCamera, SkinnedMesh, Vector3 } from 'three';
import { GrassField, LitMaterial, ParticleEmitter, WaterMaterial } from './dist/index.js';
import { WorldMirror, applyView, sceneCamera } from './dist/world-mirror.js';

const root = resolve(import.meta.dir, '../..');
const fixture = (name) => ({
  commands: readFileSync(resolve(root, `tests/fixtures/mirror/${name}.json`), 'utf8'),
  data: new Uint8Array(readFileSync(resolve(root, `tests/fixtures/mirror/${name}.bin`))),
});

test('the fixture builds its resources and batches', () => {
  const changes = fixture('changes');
  const commands = JSON.parse(changes.commands);
  const mirror = new WorldMirror({ grass: { workers: 0 } });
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
  // Its overlay hex tiled (#550), carried to WebGL 2.
  expect(layered.layered.overlays[0].layer.hex).toMatchObject({ scale: 1, rotation: 'free', seed: 3 });
  expect(layered.layered.base.hex).toBeNull();
  expect(layered.defines.LIT_LAYERED_HEX).toBe('');

  // The stones' field is an InstancedMesh per cell (it straddles x = 0 and z = 0) and the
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

  // The grass (#551, slice 2): one field under the root, the world's species, and the scatter's
  // stones drawn by the stone mesh through its material's fading variant.
  const grassField = mirror.grass;
  expect(grassField).toBeInstanceOf(GrassField);
  expect(grassField.parent).toBe(mirror.root);
  const species = commands.find((c) => c.op === 'grassSpecies').species;
  expect(species.map((s) => s.density)).toEqual([300, 400]);
  expect(grassField.uniforms.grassSpecies.value[0].y).toBeCloseTo(species[0].width, 6);
  const scatter = grassField.getObjectByName('scatter');
  expect(scatter.children.length).toBe(1);
  expect(scatter.children[0].material.instanceFade).toBe(true);
  expect(scatter.children[0].material).toBe(faded.material);
  expect(work.uploadBytes).toBeGreaterThan(2 * 81 * 12);

  // The frame (slice 4): the environment's cube maps, the scene and the view settings.
  const env = mirror.environment;
  expect(env.diffuse.isCubeTexture).toBe(true);
  expect(env.specular.mipmaps.length).toBe(3);
  expect(env.specular.userData.mipLevels).toBe(4);
  expect(env.specular.image[2].image.width).toBe(8);
  expect(mirror.scene.time).toBe(1.5);
  expect(mirror.scene.environment.intensity).toBe(600);
  expect(mirror.view.wind.strength).toBeCloseTo(0.8, 6);
  expect(mirror.view.waterEffects).toEqual(['localFlow', 'waves', 'foam']);
  expect(mirror.view.grass.maxBlades).toBe(250_000);
  expect(mirror.view.heightFog.volumes[0].shape).toBe('sphere');
  expect(mirror.view.debandDither).toBe(true);

  // `applyView` sets Lighting's fields as named.
  const lighting = {};
  applyView(lighting, mirror.view);
  expect(lighting.wind).toBe(mirror.view.wind);
  expect(lighting.cloudShadows.scale).toBe(20);
  expect(lighting.colorGrading.global.postSaturation).toBeCloseTo(1.2, 6);
  expect(lighting.waterEffects).toEqual(['localFlow', 'waves', 'foam']);

  mirror.dispose();
  expect(mirror.batchCount).toBe(0);
  expect(mirror.grass).toBe(null);
  expect(mirror.environment).toBe(null);
});

// Grass that reacts to objects (#590): the interactors cross when they changed (render-engine's
// `grass_interactors_cross_when_they_change`) and the field keeps the last list, which `prepare`
// stamps every frame; the species' recovery and trail tint and the view's trample window cross
// with them.
test('grass interactors reach the field and stay until the next list', () => {
  const mirror = new WorldMirror({ grass: { workers: 0 } });
  const commands = JSON.parse(fixture('changes').commands);
  const species = commands.find((c) => c.op === 'grassSpecies').species;
  expect(species[0].recovery).toBeGreaterThan(0);
  expect(species[0].trailTint.length).toBe(3);
  const view = commands.find((c) => c.op === 'frame').view;
  expect(view.grass.trampleExtent).toBeGreaterThan(0);
  const ball = { start: [1, 0.4, -2], end: [1, 0.4, -2], radius: 0.5 };
  const apply = (list) => mirror.apply({ commands: JSON.stringify(list), data: new Uint8Array(0) });
  apply([{ op: 'grassSpecies', species }, { op: 'grassInteractors', interactors: [ball] }]);
  expect(mirror.grass.interactors).toEqual([ball]);
  apply([]);
  expect(mirror.grass.interactors).toEqual([ball]);
  apply([{ op: 'grassInteractors', interactors: [] }]);
  expect(mirror.grass.interactors).toEqual([]);
  expect(mirror.grass.uniforms.grassTrampleSpecies.value[0].w).toBeCloseTo(species[0].recovery, 6);
  mirror.dispose();
});

// `tests/mirror/particles.rs`: an emitter with a burst and a step, as the World's calls made them.
test("emitters replay the world's bursts and steps, and hide without particles", () => {
  const mirror = new WorldMirror();
  const changes = fixture('emitters');
  const commands = JSON.parse(changes.commands);
  mirror.apply(changes);
  const emitter = mirror.root.children.find((o) => o.isParticleEmitter);
  const texture = mirror.texture(commands[0].id);
  expect(emitter.desc.texture.texture).toBe(texture);
  const c = commands.find(({ op }) => op === 'emitter');
  // The same emitter by hand: the same particles.
  const own = new ParticleEmitter({ ...c.emitter, texture: { ...c.emitter.texture, texture } });
  own.cosmeticScale = 0.5;
  own.setTransform(new Matrix4().makeTranslation(1, 2, 3));
  own.burst(5, new Matrix4());
  own.step(commands.at(-1).dt);
  expect(own.aliveCount).toBeGreaterThan(2);
  expect(emitter.aliveCount).toBe(own.aliveCount);
  const positions = (e) => [...e.geometry.attributes.particlePosition.array.slice(0, 3 * e.aliveCount)];
  expect(positions(emitter)).toEqual(positions(own));
  expect(emitter.visible).toBe(true);
  const apply = (list) => mirror.apply({ commands: JSON.stringify(list), data: new Uint8Array(0) });
  apply([
    { ...c, emitter: { ...c.emitter, active: false } },
    { op: 'stepParticles', dt: 1, cosmeticScale: 1 },
  ]);
  expect(emitter.aliveCount).toBe(0);
  expect(emitter.visible).toBe(false);
  apply([{ op: 'dropEmitter', id: c.id }]);
  expect(emitter.parent).toBeNull();
  mirror.dispose();
});

test('a frame without a view keeps the view, and a view without grass hides the field', () => {
  const mirror = new WorldMirror({ grass: { workers: 0 } });
  mirror.apply(fixture('changes'));
  const view = mirror.view;
  mirror.apply({ commands: JSON.stringify([{ op: 'frame', scene: { ...mirror.scene, time: 9 }, view: null }]), data: new Uint8Array(0) });
  expect(mirror.view).toBe(view);
  expect(mirror.scene.time).toBe(9);
  // `prepare` hides a field the view has no grass for (no update, no camera needed).
  mirror.apply({ commands: JSON.stringify([{ op: 'frame', scene: mirror.scene, view: { ...view, grass: null } }]), data: new Uint8Array(0) });
  const lighting = { environment: null };
  const applied = [];
  const fakeLighting = new Proxy(lighting, { set: (t, k, v) => (applied.push(k), (t[k] = v), true) });
  mirror.prepare(fakeLighting, null, 128);
  expect(mirror.grass.visible).toBe(false);
  expect(applied).toContain('environment');
  expect(lighting.environment.diffuse).toBe(mirror.environment.diffuse);
  expect(lighting.environment.intensity).toBe(600);
  expect(lighting.wind.strength).toBeCloseTo(0.8, 6);
  // No environment crosses as none: Lighting's is cleared by `applyScene`.
  mirror.apply({
    commands: JSON.stringify([
      { op: 'environment', diffuse: null, specular: null },
      { op: 'frame', scene: { ...mirror.scene, environment: null }, view: null },
    ]),
    data: new Uint8Array(0),
  });
  expect(mirror.environment).toBe(null);
  mirror.prepare(fakeLighting, null, 128);
  expect(lighting.environment).toBe(null);
  mirror.dispose();
});

test('the scene camera rolls with up and draws as far as the engine, which has no far plane', () => {
  const mirror = new WorldMirror({ grass: { workers: 0 } });
  mirror.apply(fixture('changes'));
  const { eye, target } = mirror.scene.camera;
  const [level, over] = [[0, 1, 0], [0, -1, 0]].map((up) =>
    sceneCamera(new PerspectiveCamera(), { ...mirror.scene, camera: { ...mirror.scene.camera, up } }, 1.5));
  expect(level.far).toBeGreaterThan(20_000); // #690
  // Upside down the target stays in the middle, and what was right and above is left and below (#691).
  const seen = (camera, point) => new Vector3(...point).project(camera);
  expect(seen(over, target).length()).toBeCloseTo(seen(level, target).length(), 5);
  const beside = target.map((t, i) => t + (eye[i] - t) * 0.3 + [0.2, 0.3, -0.1][i]);
  const [a, b] = [seen(level, beside), seen(over, beside)];
  expect(Math.hypot(a.x, a.y)).toBeGreaterThan(0.01);
  expect(b.x).toBeCloseTo(-a.x, 5);
  expect(b.y).toBeCloseTo(-a.y, 5);
  mirror.dispose();
});

test('colour edits keep the texture and update present and future fading variants', () => {
  const changes = fixture('changes');
  const commands = JSON.parse(changes.commands);
  const batch = commands.find((c) => c.op === 'batch' && c.fade);
  const id = batch.material;
  const mirror = new WorldMirror({ grass: { workers: 0 } });
  const first = { op: 'materialColors', id, baseColor: [0.2, 0.3, 0.4], alpha: 0.6, emissive: [1, 2, 3] };
  // Before any batch or grass scatter asks for a fading variant.
  commands.splice(commands.findIndex((c) => c.op === 'material' && c.id === id) + 1, 0, first);
  mirror.apply({ commands, data: changes.data });
  const base = mirror.material(id);
  const faded = mirror.batch(batch.id).material;
  const normal = base.uniforms.normalMapTexture.value;
  expect(normal.isTexture).toBe(true);
  const check = (edit) => {
    expect(mirror.material(id)).toBe(base);
    expect(mirror.batch(batch.id).material).toBe(faded);
    for (const material of [base, faded]) {
      expect(material.uniforms.normalMapTexture.value).toBe(normal);
      expect(material.uniforms.baseColor.value.toArray()).toEqual([...edit.baseColor, edit.alpha]);
      expect(material.uniforms.emissive.value.toArray()).toEqual(edit.emissive);
    }
  };
  check(first);
  const second = { ...first, baseColor: [1, 0, 0], alpha: 1, emissive: [3, 0, 0] };
  mirror.apply({ commands: JSON.stringify([second]), data: new Uint8Array() });
  check(second);
  const water = commands.find((c) => c.op === 'material' && c.water);
  for (const invalid of [water.id, -1]) {
    expect(() => mirror.apply({ commands: [{ ...first, id: invalid }], data: new Uint8Array() })).toThrow('standard material');
  }
  mirror.dispose();
});

test('edits leave what the same world built at once has', () => {
  const grass = { workers: 0, budgetMs: Infinity };
  const edited = new WorldMirror({ grass });
  edited.apply(fixture('changes'));
  const work = edited.apply(fixture('edits'));
  expect(work.drops).toBeGreaterThan(0);
  const atOnce = new WorldMirror({ grass });
  atOnce.apply(fixture('edited'));
  // The grass: the same blades and stones for the same camera, the same frame.
  const blades = (mirror) => {
    const camera = new PerspectiveCamera(45, 1.5, 0.1, 1000);
    camera.position.set(...mirror.scene.camera.eye);
    camera.lookAt(...mirror.scene.camera.target);
    mirror.prepare({}, camera, 128);
    const w = mirror.grass.work;
    return { blades: w.blades, cached: w.cached, plants: w.scatter.plants, view: mirror.grass.view };
  };
  const placed = blades(edited);
  expect(placed.cached).toBeGreaterThan(1000);
  expect(placed.plants).toBeGreaterThan(0);
  expect(placed.view.maxBlades).toBe(400_000);
  expect(placed).toEqual(blades(atOnce));
  expect(edited.view).toEqual(atOnce.view);
  expect(edited.scene).toEqual(atOnce.scene);
  const shape = (mirror) =>
    mirror.root.children
      .filter((o) => !o.isGrassField)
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
  import { directScene, setByHand } from '/packages/three-lighting/fixtures/direct-scene.js';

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
  // The grass placed on the main thread at once, the same blades in every field.
  const grass = { workers: 0, budgetMs: Infinity };

  // three-lighting's frame of the scene, its Lighting and grass set by prepare(lighting, camera).
  const render = (scene, prepare) => {
    const s = JSON.parse(sceneJson);
    const lighting = new Lighting(luts, sceneLightingOptions(s));
    const camera = sceneCamera(new THREE.PerspectiveCamera(), s, W / H);
    camera.far = 1000;
    camera.updateProjectionMatrix();
    prepare(lighting, camera);
    lighting.render(renderer, scene, camera, target);
    const pixels = new Uint8Array(W * H * 4);
    renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
    lighting.dispose?.();
    return pixels;
  };
  const mirrorFrame = (scene, mirror) => render(scene, (lighting, camera) => mirror.prepare(lighting, camera, H));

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
    const mirror = new WorldMirror({ grass });
    scene.add(mirror.root);
    mirror.apply(fixtures.changes);
    const mirrored = mirrorFrame(scene, mirror);
    // The same content and frame composed by hand: Lighting's fields set one by one, the grass
    // field updated for the camera.
    const direct = directScene(fixtures.changes, grass);
    const byHand = render(direct.scene, (lighting, camera) => {
      const { scene: s, view } = direct.frame;
      applyScene(lighting, s);
      lighting.environment = { ...direct.environment, intensity: s.environment.intensity };
      setByHand(lighting, view);
      direct.grass.view = view.grass;
      direct.grass.update(camera, H);
    });
    // What the grass and the frame's settings add: the mirror's frame without its field, and with
    // the scene alone (no environment maps, no view settings).
    mirror.grass.visible = false;
    const withoutGrass = render(scene, (lighting) => applyScene(lighting, mirror.scene));
    mirror.grass.visible = true;
    const sceneOnly = render(scene, (lighting, camera) => {
      applyScene(lighting, mirror.scene);
      mirror.grass.update(camera, H);
    });
    mirror.apply(fixtures.edits);
    const edited = mirrorFrame(scene, mirror);
    const atOnce = new THREE.Scene();
    const fresh = new WorldMirror({ grass });
    atOnce.add(fresh.root);
    fresh.apply(fixtures.edited);
    const builtAtOnce = mirrorFrame(atOnce, fresh);
    // Retint an already drawn material, including its faded and scattered batches.
    // The full replacement on a second world must show the same flash.
    const commands = JSON.parse(fixtures.edited.commands);
    const id = commands.find((c) => c.op === 'grassScatter').species[0].levels[0].parts[0][1];
    const { lit } = commands.find((c) => c.op === 'material' && c.id === id);
    const flash = { baseColor: [1, 0.1, 0.2], alpha: 1, emissive: [5000, 0, 0] };
    mirror.apply({ commands: [{ op: 'materialColors', id, ...flash }], data: new Uint8Array() });
    fresh.apply({ commands: [{ op: 'material', id, lit: { ...lit, ...flash } }], data: new Uint8Array() });
    const flashed = mirrorFrame(scene, mirror);
    const replaced = mirrorFrame(atOnce, fresh);
    // Lit: the frame is not one colour.
    const first = mirrored.subarray(0, 4);
    const varied = mirrored.some((v, i) => v !== first[i % 4]);
    return {
      varied,
      blades: mirror.grass.work.blades,
      vsDirect: differing(mirrored, byHand),
      colorVsReplacement: differing(flashed, replaced),
      changedByColor: differing(flashed, edited).n,
      grassPixels: differing(sceneOnly, withoutGrass).n,
      settingsPixels: differing(mirrored, sceneOnly).n,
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

test.skipIf(!browser)('the mirror draws what three-lighting draws built by hand, grass and frame settings included, and edits as built at once', async () => {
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
  expect(r.colorVsReplacement.n).toBe(0);
  expect(r.changedByColor).toBeGreaterThan(0);
  expect(r.editedVsAtOnce.n).toBe(0);
  expect(r.changedByEdits).toBeGreaterThan(100);
  // The grass and the frame's settings (environment, wind, fog, clouds, grading) show.
  expect(r.blades.near).toBeGreaterThan(1000);
  expect(r.grassPixels).toBeGreaterThan(200);
  expect(r.settingsPixels).toBeGreaterThan(1000);
}, 180_000);

test('LOD, tint and transform edits invalidate only the changed instance streams', () => {
  const mirror = new WorldMirror({ grass: { workers: 0 } });
  mirror.apply(fixture('changes'));
  const mesh = mirror.batch(26);
  const streams = [mesh.instanceMatrix, mesh.instanceColor, mesh.geometry.getAttribute('instanceFade')];
  const versions = () => streams.map((a) => a.version);
  const data = new ArrayBuffer(22 * 4);
  new Uint32Array(data).set([26, 0]);
  const f = new Float32Array(data);
  for (const [i, offset] of [2, 18, 21].entries()) f.set(streams[i].array.subarray(0, streams[i].itemSize), offset);
  const apply = () => mirror.apply({ commands: [{ op: 'rows', rows: [0, 22] }], data: new Uint8Array(data) });
  const expected = versions();
  apply();
  expect(versions()).toEqual(expected);
  for (const [i, offset] of [[2, 21], [1, 19], [0, 14]]) {
    streams.forEach((a) => a.clearUpdateRanges());
    f[offset] += 0.125;
    apply();
    expected[i]++;
    expect(versions()).toEqual(expected);
    expect(streams[i].updateRanges).toEqual([{ start: 0, count: streams[i].itemSize }]);
    expect(streams[i].array[offset - [2, 18, 21][i]]).toBe(f[offset]);
  }
  mirror.dispose();
});
