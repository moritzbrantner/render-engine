// The per-frame work three.js does once per render call (re-checking geometry buffers, InstancedMesh
// matrices, skeleton bone matrices) runs once per Lighting.render frame, not once per pass, in
// headless Chromium (SwiftShader). The frame draws four sun cascades, a spot and a point light's
// six faces and the main pass twice (opaque, then blended under the sky), so per pass it would
// run a dozen times.
//
// Nor does three walk the scene graph once per pass (#168): the frame walks it once
// (`Lighting.frameWork.nodes`) and each pass hands three only the nodes that draw in it, so the
// nodes three visits in a frame follow what the passes draw, not the graph times the passes.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import {
    DEFAULT_SKY, DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, loadToneMappingLuts, POINT_LIGHT_SHADOWS, RAW_SUNLIGHT,
    SPOT_LIGHT_SHADOWS,
  } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();

  window.run = () => {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
    camera.position.set(0, 3, 8);
    camera.lookAt(0, 1, 0);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new LitMaterial());
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);
    // A two-bone skinned column.
    const geometry = new THREE.CylinderGeometry(0.3, 0.3, 2, 8, 4);
    const position = geometry.attributes.position;
    const indices = [];
    const weights = [];
    for (let i = 0; i < position.count; i++) {
      const upper = position.getY(i) > 0 ? 1 : 0;
      indices.push(upper, 0, 0, 0);
      weights.push(1, 0, 0, 0);
    }
    geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(indices, 4));
    geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weights, 4));
    const hip = new THREE.Bone();
    const chest = new THREE.Bone();
    chest.position.y = 1;
    hip.add(chest);
    const figure = new THREE.SkinnedMesh(geometry, new LitMaterial());
    figure.add(hip);
    figure.bind(new THREE.Skeleton([hip, chest]));
    figure.position.y = 1;
    scene.add(figure);
    const glass = new THREE.Mesh(new THREE.SphereGeometry(0.5), new LitMaterial({ alpha: 0.5, alphaMode: 'blend' }));
    glass.position.set(-2, 1, 0);
    scene.add(glass);
    // What a pass does not draw: a rig of 200 empty nodes, and a block far outside every view.
    const rig = new THREE.Object3D();
    scene.add(rig);
    for (let i = 0, parent = rig; i < 200; i++) {
      const node = new THREE.Object3D();
      (i % 10 === 0 ? rig : parent).add(node);
      parent = node;
    }
    // A hidden herd: nothing below a hidden node is visited (#177).
    const herd = new THREE.Object3D();
    herd.visible = false;
    for (let i = 0; i < 50; i++) herd.add(new THREE.Mesh(new THREE.BoxGeometry(), new LitMaterial()));
    scene.add(herd);
    const away = new THREE.Mesh(new THREE.BoxGeometry(), new LitMaterial());
    away.position.set(500, 1, 0);
    scene.add(away);
    // 128 posts along x, most of them outside any one shadow view.
    const posts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.2, 1, 0.2), new LitMaterial(), 128);
    for (let i = 0; i < posts.count; i++) posts.setMatrixAt(i, new THREE.Matrix4().makeTranslation((i - 64) * 3, 0.5, -3));
    scene.add(posts);
    let nodes = 0;
    scene.traverse(() => nodes++);

    const l = new Lighting(luts, { shadowMapSize: 256, pointShadowMapSize: 64 });
    l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
    l.sky = DEFAULT_SKY;
    l.spotLights = [{ position: [0, 6, 0], direction: [0, -1, 0], color: [1, 1, 1], intensity: 4000, range: 20, radius: 0, innerAngle: 0.3, outerAngle: 0.6, shadows: SPOT_LIGHT_SHADOWS }];
    l.pointLights = [{ position: [1, 2, 1], color: [1, 0.8, 0.6], intensity: 2000, range: 15, radius: 0.1, shadows: POINT_LIGHT_SHADOWS }];

    const skeleton = figure.skeleton;
    const update = skeleton.update.bind(skeleton);
    let updates = 0;
    skeleton.update = () => {
      updates++;
      update();
    };
    const render = renderer.render.bind(renderer);
    let renders = 0;
    let inScene = false;
    renderer.render = (s, c) => {
      if (s === scene) renders++;
      inScene = s === scene;
      render(s, c);
      inScene = false;
    };
    // three tests a node's layers each time a render call's walk reaches it, and again when it
    // draws it; counted for the scene's passes (the sky's and the output's each draw one quad).
    const layersTest = THREE.Layers.prototype.test;
    let visited = 0;
    THREE.Layers.prototype.test = function (layers) {
      if (inScene) visited++;
      return layersTest.call(this, layers);
    };
    const tree = () => {
      const out = [];
      scene.traverse((o) => out.push(o.id, o.parent?.id ?? 0, o.children.length));
      return out.join();
    };
    const before = tree();
    const frame = () => {
      [updates, renders, visited] = [0, 0, 0];
      l.render(renderer, scene, camera);
      return { updates, renders, visited, work: l.frameWork };
    };
    const first = frame();
    chest.rotation.z = 0.5;
    const bent = frame();
    const bones = Array.from(skeleton.boneMatrices);
    // Without the glass nothing blended is left: the blended half of the main pass is not rendered.
    glass.visible = false;
    const unblended = frame();
    glass.visible = true;
    // More local lights than the frame's uniform block had room for: it is replaced (#181).
    const few = l.pointLights;
    l.pointLights = Array.from({ length: 24 }, (_, i) => ({ position: [i - 12, 2, 1], color: [1, 1, 1], intensity: 500, range: 8, radius: 0, shadows: null }));
    frame();
    l.pointLights = few;
    frame();
    // Grow only the empty rig. Each extra node belongs to the frame walk and to no pass.
    const extra = [];
    const scaling = [];
    for (const n of [1, 32, 1024]) {
      while (extra.length < n) {
        const node = new THREE.Object3D();
        rig.add(node);
        extra.push(node);
      }
      const { work, visited, updates } = frame();
      scaling.push({ dimensions: { extra_nodes: n },
        metrics: { frame_visits: work.nodes, pass_visits: visited, skeleton_updates: updates } });
    }
    rig.remove(...extra);
    // Outside Lighting, three's own count goes on.
    const plain = renderer.info.render.frame;
    render(scene, camera);
    return { nodes, first, bent, unblended, bones, scaling, restored: tree() === before, counted: renderer.info.render.frame - plain, error: renderer.getContext().getError() };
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
  const args = process.env.TAA_RESET_BENCH === '1' || process.env.GRADING_FRAME_BENCH === '1'
    ? ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native']
    : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'];
  browser = await chromium.launch({ headless: true, args });
} catch (error) {
  if (process.env.CI) throw error;
  console.warn(`frame-work.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

// three.js looks a material's program up again (and builds its parameters and cache key) when the
// material is marked dirty or the next object it draws is of another kind. In a steady frame
// neither happens, whole meshes and per-view stand-ins with instance colours included.
test.skipIf(!browser)('a steady shadowed frame looks no program up again', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, loadToneMappingLuts, POINT_LIGHT_SHADOWS, RAW_SUNLIGHT } =
      await import('/packages/three-lighting/dist/index.js');
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 64;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
    camera.position.set(0, 3, 8);
    camera.lookAt(0, 1, 0);
    const box = new THREE.BoxGeometry(0.2, 1, 0.2);
    // Rows long enough to straddle the shadow views, beside short ones that draw whole.
    for (const [z, count, coloured, options] of [
      [-3, 128, true, {}], [-2, 128, false, {}], [-1, 4, true, {}], [0, 4, false, {}],
      [1, 128, true, { doubleSided: true }], [2, 4, true, { doubleSided: true }],
    ]) {
      const row = new THREE.InstancedMesh(box, new LitMaterial(options), count);
      for (let i = 0; i < count; i++) {
        row.setMatrixAt(i, new THREE.Matrix4().makeTranslation((i - count / 2) * 3, 0.5, z));
        if (coloured) row.setColorAt(i, new THREE.Color(1, 0.5, 0.25));
      }
      scene.add(row);
    }
    scene.add(new THREE.Mesh(box, new LitMaterial()));
    const lighting = new Lighting(await loadToneMappingLuts(), { shadowMapSize: 256, pointShadowMapSize: 64 });
    lighting.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
    lighting.pointLights = [{ position: [1, 2, 1], color: [1, 0.8, 0.6], intensity: 2000, range: 15, radius: 0.1, shadows: POINT_LIGHT_SHADOWS }];
    let lookups = 0;
    const key = THREE.Material.prototype.customProgramCacheKey;
    THREE.Material.prototype.customProgramCacheKey = function () {
      lookups++;
      return key.call(this);
    };
    const standIns = new Set();
    const direct = renderer.renderBufferDirect;
    renderer.renderBufferDirect = (...args) => {
      if (/shadow view/.test(args[4].name)) standIns.add(args[4]);
      return direct(...args);
    };
    const frames = [];
    for (let i = 0; i < 4; i++) {
      lookups = 0;
      lighting.render(renderer, scene, camera);
      frames.push(lookups);
    }
    THREE.Material.prototype.customProgramCacheKey = key;
    return { frames, standIns: standIns.size, native: 'NATIVE_DEPTH' in lighting.shadowMaterial.defines, error: renderer.getContext().getError() };
  });
  await tab.close();
  expect(result.error).toBe(0);
  expect(result.standIns).toBeGreaterThan(0);
  expect(result.native).toBe(true);
  expect(result.frames[0]).toBeGreaterThan(0);
  expect(result.frames.slice(1)).toEqual([0, 0, 0]);
}, 60_000);

test.skipIf(!browser)('instanced shadow matrices follow visible rows across edits', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { ShadowCulling } = await import('/packages/three-lighting/dist/culling.js');
    const renderer = new THREE.WebGLRenderer();
    const target = new THREE.WebGLRenderTarget(256, 24);
    renderer.setRenderTarget(target);
    const other = new THREE.WebGLRenderer();
    const otherTarget = new THREE.WebGLRenderTarget(256, 24);
    other.setRenderTarget(otherTarget);
    const gl = renderer.getContext();
    let matrices;
    let bytes = 0;
    const allocate = gl.bufferData.bind(gl);
    gl.bufferData = (...args) => {
      if (args[1] === matrices) bytes += matrices.byteLength;
      return allocate(...args);
    };
    const update = gl.bufferSubData.bind(gl);
    gl.bufferSubData = (...args) => {
      if (args[2] === matrices) bytes += (args[4] || matrices.length - (args[3] || 0)) * 4;
      return update(...args);
    };
    const scene = new THREE.Scene();
    const pixels = (cam, context) => {
      context.render(scene, cam);
      const rgba = new Uint8Array(256 * 24 * 4);
      context.readRenderTargetPixels(context.getRenderTarget(), 0, 0, 256, 24, rgba);
      return rgba;
    };
    const samples = [];
    for (const capacity of [128, 4096, 65536]) {
      for (const visible of [2, 8, 32]) {
        const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial(), capacity);
        mesh.frustumCulled = false;
        mesh.count = 128;
        const move = (id, x, y = 0) => {
          mesh.setMatrixAt(id, new THREE.Matrix4().makeTranslation(x, y, 0));
          mesh.instanceMatrix.needsUpdate = true;
        };
        for (let i = 0; i < mesh.count; i++) move(i, i * 2);
        scene.add(mesh);
        const cam = new THREE.OrthographicCamera(-1, visible * 2 - 1, 2, -2, 0.1, 10);
        cam.position.z = 3;
        cam.updateMatrixWorld();
        const culling = new ShadowCulling(mesh.material);
        let sphereBytes;
        const prepare = (context) => {
          if (sphereBytes === undefined) {
            // First begin builds the active instances' world-space sphere array.
            sphereBytes = 0;
            const FloatArray = globalThis.Float32Array;
            globalThis.Float32Array = new Proxy(FloatArray, {
              construct(target, args) {
                const array = Reflect.construct(target, args);
                sphereBytes += array.byteLength;
                return array;
              },
            });
            try { culling.begin([mesh], scene, [], context); }
            finally { globalThis.Float32Array = FloatArray; }
          } else {
            culling.begin([mesh], scene, [], context);
          }
          culling.view(0, cam);
          const standIn = culling.standIns.children[0];
          matrices = standIn.instanceMatrix.array;
          return standIn.count;
        };
        let matches = true;
        const draw = (context = renderer) => {
          const reference = pixels(cam, context);
          const count = prepare(context);
          bytes = 0;
          const actual = pixels(cam, context);
          matches &&= count === visible && actual.every((v, i) => v === reference[i])
            && actual.some((v, i) => i % 4 === 1 && v > 0);
          culling.end();
          return bytes;
        };
        const first = draw();
        const steady = draw();
        move(100, 201);
        const offscreen = draw();
        move(0, 0, 1);
        const changed = draw();
        // Queue one edit without rendering; both rows must reach the GPU at the next draw.
        move(0, 0, -1);
        prepare(renderer);
        culling.end();
        move(1, 2, 1);
        const pending = draw();
        // Both contexts have a buffer. One misses the first edit and must catch up on both.
        draw(other);
        draw();
        move(0, 0, 0.5);
        draw();
        move(1, 2, -0.5);
        draw(other);
        // The same geometry and sphere objects now have a different local centre.
        mesh.geometry.translate(-6, 0, 0);
        draw();
        samples.push({ dimensions: { capacity, visible }, metrics: { sphere_bytes: sphereBytes, first_bytes: first, steady_bytes: steady,
          offscreen_bytes: offscreen, changed_bytes: changed, pending_bytes: pending }, matches });
        scene.remove(mesh);
        mesh.dispose();
        mesh.geometry.dispose();
        mesh.material.dispose();
      }
    }
    const error = gl.getError();
    target.dispose();
    otherTarget.dispose();
    renderer.dispose();
    other.dispose();
    return { samples, error };
  });
  await tab.close();
  expect(result.error).toBe(0);
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-instanced-shadow.jsonl'),
      result.samples.map(({ dimensions, metrics }) => JSON.stringify({ dimensions, metrics })).join('\n'));
  }
  for (const { dimensions: { visible }, metrics, matches } of result.samples) {
    expect(matches).toBe(true);
    expect(metrics).toEqual({ sphere_bytes: 128 * 16, first_bytes: 64 * visible, steady_bytes: 0, offscreen_bytes: 0, changed_bytes: 64, pending_bytes: 128 });
  }
}, 60_000);

test.skipIf(!browser)('particle shading changes bind only the resources each fragment shader reads', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { Lighting, LitMaterial, loadToneMappingLuts } = await import('/packages/three-lighting/dist/index.js');
    const { ParticleEmitter, Spawner } = await import('/packages/three-lighting/dist/particles.js');
    const lighting = new Lighting(await loadToneMappingLuts());
    const renderer = new THREE.WebGLRenderer();
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
    camera.position.z = 3;
    const target = new THREE.WebGLRenderTarget(32, 32);
    const background = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new LitMaterial({ unlit: true, baseColor: [0, 0, 0] }));
    const desc = { capacity: 1, spawner: Spawner.once(1) };
    const emitter = new ParticleEmitter(desc);
    scene.add(background, emitter);
    const rows = [];
    for (const [mode, settings] of [
      ['plain', {}], ['soft', { depthFade: 1 }], ['lit soft', { lighting: { perceptualRoughness: 0.5, metallic: 0, reflectance: 0.5 }, depthFade: 1 }],
      ['soft again', { depthFade: 1 }], ['fogged', { fog: true }], ['plain again', {}],
    ]) {
      emitter.setEmitter({ ...desc, ...settings });
      emitter.setParticles([{ position: [0, 0, 0.02], size: 1, color: [1, 1, 1, 1] }]);
      lighting.render(renderer, scene, camera, target);
      const rgba = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, 16, 16, 1, 1, rgba);
      rows.push({ mode, red: rgba[0], blocks: emitter.material.uniformsGroups.length, error: renderer.getContext().getError() });
    }
    emitter.geometry.dispose();
    emitter.material.dispose();
    background.geometry.dispose();
    background.material.dispose();
    lighting.dispose();
    target.dispose();
    renderer.dispose();
    return rows;
  });
  await tab.close();
  expect(result.map(r => [r.mode, r.error])).toEqual(result.map(r => [r.mode, 0]));
  expect(result.map(r => r.blocks)).toEqual([0, 0, 1, 0, 1, 0]);
  expect(result[0].red).toBeGreaterThan(50);
  expect(result[1].red).toBeLessThan(result[0].red / 2);
  expect(result[3].red).toBe(result[1].red);
  expect(result[5].red).toBe(result[0].red);
}, 60_000);

test.skipIf(!browser)('reserved point and spot lights shade only active entries without relinking', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { Lighting, LitMaterial, loadToneMappingLuts, POINT_LIGHT_SHADOWS, SPOT_LIGHT_SHADOWS } =
      await import('/packages/three-lighting/dist/index.js');
    const renderer = new THREE.WebGLRenderer();
    const gl = renderer.getContext();
    const link = gl.linkProgram.bind(gl);
    let links = 0;
    gl.linkProgram = program => { links++; link(program); };
    const scene = new THREE.Scene();
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new LitMaterial());
    scene.add(mesh);
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
    camera.position.z = 4;
    const target = new THREE.WebGLRenderTarget(32, 32);
    const lighting = new Lighting(await loadToneMappingLuts(), { shadowMapSize: 64, pointShadowMapSize: 64 });
    const point = { position: [-1, 0, 2], color: [1, 0, 0], intensity: 4000, range: 6, radius: 0.1 };
    const spot = { ...point, position: [1, 0, 2], color: [0, 1, 0], direction: [0, 0, -1], innerAngle: 0.2, outerAngle: 0.6 };
    const frame = (points, spots, shadows = false) => {
      lighting.pointLights = Array(points).fill(point);
      lighting.spotLights = Array(spots).fill(spot);
      if (shadows) {
        lighting.pointLights.push({ ...point, shadows: POINT_LIGHT_SHADOWS });
        lighting.spotLights.push({ ...spot, shadows: SPOT_LIGHT_SHADOWS });
      }
      links = 0;
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(32 * 32 * 4);
      renderer.readRenderTargetPixels(target, 0, 0, 32, 32, pixels);
      return { pixels, links };
    };
    const sequence = [[0, 0], [1, 0], [0, 1], [3, 2], [0, 0], [4, 3], [1, 1], [0, 0, true], [2, 1, true]];
    lighting.pointLightCapacity = 3;
    lighting.spotLightCapacity = 2;
    const reserved = sequence.map(args => frame(...args));
    lighting.pointLightCapacity = lighting.spotLightCapacity = 0;
    const exact = sequence.map(args => frame(...args));
    // An oversized reservation gives way to real lights. Excess real lights still fail.
    const tooMany = gl.getParameter(gl.MAX_UNIFORM_BLOCK_SIZE) / 16;
    lighting.pointLightCapacity = tooMany;
    const fallback = frame(3, 2);
    const rejected = [];
    for (const [capacity, active] of [[-1, 0], [1.5, 0], [3, tooMany]]) {
      lighting.pointLightCapacity = capacity;
      try { frame(active, 0); } catch (error) { rejected.push(error.message); }
    }
    const delta = (a, b) => a.pixels.reduce((max, v, i) => Math.max(max, Math.abs(v - b.pixels[i])), 0);
    const error = gl.getError();
    lighting.dispose();
    mesh.geometry.dispose();
    mesh.material.dispose();
    target.dispose();
    renderer.dispose();
    return {
      links: reserved.map(r => r.links), error, rejected, fallback: delta(fallback, exact[3]),
      differences: reserved.map((r, i) => delta(r, exact[i])),
      effects: [delta(exact[0], exact[1]), delta(exact[0], exact[2]), delta(exact[3], exact[5])],
    };
  });
  await tab.close();
  expect(result.error).toBe(0);
  expect(result.effects.every(d => d > 0)).toBe(true);
  expect(result.fallback).toBe(0);
  expect(result.rejected).toEqual([expect.stringContaining('non-negative'), expect.stringContaining('non-negative'),
    expect.stringContaining('uniform block')]);
  expect(result.differences).toEqual(result.links.map(() => 0));
  expect(result.links[0]).toBeGreaterThan(0);
  expect(result.links.slice(1, 5)).toEqual([0, 0, 0, 0]);
  expect(result.links[5]).toBeGreaterThan(0); // overflow
  expect(result.links[6]).toBe(0); // reuse
  expect(result.links[8]).toBe(0); // same shadow maps
}, 60_000);

test.skipIf(!browser)('only shaded particle materials update their shaders when lights change', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async (timing) => {
    const THREE = await import('three');
    const { Lighting, loadToneMappingLuts } = await import('/packages/three-lighting/dist/index.js');
    const { ParticleEmitter, Spawner } = await import('/packages/three-lighting/dist/particles.js');
    const renderer = new THREE.WebGLRenderer();
    const lighting = new Lighting(await loadToneMappingLuts());
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 20);
    camera.position.z = 3;
    const target = new THREE.WebGLRenderTarget(32, 32);
    const lights = [{ position: [1, 2, 1], color: [1, 1, 1], intensity: 500, range: 8, radius: 0, shadows: null }];
    const samples = [];
    for (const count of [2, 16, 64]) {
      const scene = new THREE.Scene();
      const emitters = [];
      const add = settings => {
        const emitter = new ParticleEmitter({ capacity: 1, spawner: Spawner.once(1), ...settings });
        emitter.setParticles([{ size: 0.2 }]);
        scene.add(emitter);
        emitters.push(emitter);
        return emitter;
      };
      for (let i = 0; i < count; i++) add({ depthFade: i % 2 });
      const shaded = add({ lighting: { perceptualRoughness: 0.5, metallic: 0, reflectance: 0.5 } });
      const frame = points => {
        lighting.pointLights = points;
        lighting.render(renderer, scene, camera, target);
      };
      frame([]);
      const before = emitters.map(e => e.material.version);
      frame(lights);
      const unlit = emitters.slice(0, count);
      const metrics = {
        unlit_shader_updates: unlit.reduce((sum, e, i) => sum + e.material.version - before[i], 0),
        unlit_frame_blocks: unlit.reduce((sum, e) => sum + e.material.uniformsGroups.length, 0),
        shaded_shader_updates: shaded.material.version - before[count],
      };
      let submitMs;
      if (timing) {
        const trials = [];
        for (let batch = 0; batch < 12; batch++) {
          const start = performance.now();
          for (let i = 0; i < 8; i++) frame(i % 2 ? lights : []);
          const elapsed = (performance.now() - start) / 8;
          // Drain the submitted work between batches, outside the CPU timer.
          renderer.readRenderTargetPixels(target, 16, 16, 1, 1, new Uint8Array(4));
          if (batch > 0) trials.push(elapsed);
        }
        submitMs = trials.sort((a, b) => a - b)[5];
      }
      samples.push({ dimensions: { unlit_emitters: count }, metrics, submitMs });
      for (const emitter of emitters) {
        emitter.geometry.dispose();
        emitter.material.dispose();
      }
    }
    const error = renderer.getContext().getError();
    lighting.dispose();
    target.dispose();
    renderer.dispose();
    return { samples, error };
  }, process.env.PARTICLE_SHADER_BENCH === '1');
  await tab.close();
  if (process.env.PARTICLE_SHADER_BENCH === '1') console.log(JSON.stringify(result.samples));
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-particle-shading.jsonl'),
      result.samples.map(({ dimensions, metrics }) => JSON.stringify({ dimensions, metrics })).join('\n'));
  }
  expect(result.error).toBe(0);
  for (const { metrics } of result.samples) {
    expect(metrics).toEqual({ unlit_shader_updates: 0, unlit_frame_blocks: 0, shaded_shader_updates: 1 });
  }
}, 120_000);

afterAll(async () => {
  await browser?.close();
  server.stop(true);
}, 30_000);

test.skipIf(!browser)('batched shadow views upload only their own draw lists', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { ShadowCulling } = await import('/packages/three-lighting/dist/culling.js');
    const renderer = new THREE.WebGLRenderer();
    const target = new THREE.WebGLRenderTarget(128, 16);
    renderer.setRenderTarget(target);
    const gl = renderer.getContext();
    const transfer = gl.texSubImage2D.bind(gl);
    let listData;
    let bytes = 0;
    gl.texSubImage2D = (...args) => {
      if (args[8] === listData) bytes += args[4] * args[5] * listData.BYTES_PER_ELEMENT;
      return transfer(...args);
    };
    const scene = new THREE.Scene();
    const pixels = (cam) => {
      renderer.render(scene, cam);
      const rgba = new Uint8Array(128 * 16 * 4);
      renderer.readRenderTargetPixels(target, 0, 0, 128, 16, rgba);
      return rgba;
    };
    const culling = new ShadowCulling(new THREE.MeshBasicMaterial({ visible: false }));
    const samples = [];
    for (const capacity of [16, 1024, 65536]) {
      const material = new THREE.MeshBasicMaterial();
      const mesh = new THREE.BatchedMesh(capacity, 24, 36, material);
      mesh.frustumCulled = false;
      const box = new THREE.BoxGeometry();
      const geometry = mesh.addGeometry(box);
      for (let i = 0; i < 16; i++) {
        const id = mesh.addInstance(geometry);
        mesh.setMatrixAt(id, new THREE.Matrix4().makeTranslation(2 * (15 - i), 0, 0));
        mesh.setColorAt(id, new THREE.Color((id + 1) / 16, 0.3, 0.5));
      }
      scene.add(mesh);
      let rangeReads = 0;
      const range = mesh.getGeometryRangeAt.bind(mesh);
      mesh.getGeometryRangeAt = (...args) => { rangeReads++; return range(...args); };
      for (const [view, visible] of [1, 4, 9].entries()) {
        const cam = new THREE.OrthographicCamera(-1, visible * 2 - 1, 1, -1, 0.1, 10);
        cam.position.z = 3;
        cam.updateMatrixWorld();
        const reference = pixels(cam);
        rangeReads = 0;
        culling.begin([], scene, [mesh]);
        const geometryReads = rangeReads;
        culling.view(view, cam);
        const standIn = culling.standIns.children[0];
        listData = standIn._indirectTexture.image.data;
        bytes = 0;
        const actual = pixels(cam);
        const firstBytes = bytes;
        bytes = 0;
        culling.view(view, cam);
        pixels(cam);
        const steadyBytes = bytes;
        const steadyTests = culling.tests;
        culling.end();
        // Another viewport draws the original mesh after an edit, clearing three's dirty flag.
        mesh.setVisibleAt(15, false);
        const editedReference = pixels(cam);
        culling.begin([], scene, [mesh]);
        culling.view(view, cam);
        const edited = pixels(cam);
        culling.end();
        samples.push({ dimensions: { capacity, visible }, metrics: {
          list_bytes: listData.byteLength + standIn._multiDrawStarts.byteLength + standIn._multiDrawCounts.byteLength,
          upload_bytes: firstBytes, geometry_reads: geometryReads, steady_bytes: steadyBytes, steady_tests: steadyTests,
        }, matches: actual.every((v, i) => v === reference[i]),
        editMatches: edited.every((v, i) => v === editedReference[i]) && edited.some((v, i) => v !== reference[i]),
        shaded: actual.some((v, i) => i % 4 === 1 && v > 0) });
        mesh.setVisibleAt(15, true);
      }
      scene.remove(mesh);
      box.dispose();
      mesh.dispose();
      material.dispose();
    }
    const error = gl.getError();
    target.dispose();
    renderer.dispose();
    return { samples, error };
  });
  await tab.close();
  expect(result.error).toBe(0);
  const samples = result.samples.map(({ dimensions, metrics }) => ({ dimensions, metrics }));
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-batch-shadow.jsonl'),
      samples.map((s) => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { visible }, metrics, matches, editMatches, shaded } of result.samples) {
    expect({ matches, editMatches, shaded }).toEqual({ matches: true, editMatches: true, shaded: true });
    expect(metrics).toEqual({ list_bytes: 12 * visible, upload_bytes: 4 * visible, geometry_reads: 1, steady_bytes: 0, steady_tests: 0 });
  }
}, 60_000);

test.skipIf(!browser)('a frame of many passes updates each skeleton once', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.run());
  console.log(JSON.stringify({ nodes: r.nodes, first: r.first, bent: r.bent }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  // Sun cascades, the spot view, six point faces and the main pass's two draws.
  expect(r.first.renders).toBeGreaterThanOrEqual(10);
  expect(r.first.updates).toBe(1);
  // The next frame takes the moved bone.
  expect(r.bent.updates).toBe(1);
  expect(r.bones.slice(16).some((v, i) => Math.abs(v - [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1][i]) > 1e-3)).toBe(true);
  expect(r.counted).toBe(1);

  // The frame walks the graph once; three visits, per pass, the scene and what the pass draws.
  const passes = r.bent.work.passes;
  expect(r.nodes).toBeGreaterThan(200);
  // All but the hidden herd's 50 meshes.
  expect(r.bent.work.nodes).toBe(r.nodes - 50);
  expect(passes.map((p) => p.pass)).toEqual([
    'cascade 0', 'cascade 1', 'cascade 2', 'cascade 3', 'spot 0',
    ...[0, 1, 2, 3, 4, 5].map((face) => `point 0 face ${face}`),
    'main opaque', 'main blended',
  ]);
  const listed = passes.reduce((sum, p) => sum + p.objects + 1, 0);
  expect(r.bent.visited).toBeGreaterThanOrEqual(listed);
  // three tests a listed node's layers again when it draws it; a shadow view's stand-in for the
  // posts is the one node it reaches below a listed one.
  expect(r.bent.visited).toBeLessThanOrEqual(2 * (listed + passes.length));
  expect(r.bent.visited).toBeLessThan(r.nodes);
  const objects = Object.fromEntries(passes.map((p) => [p.pass, p.objects]));
  // The ground, the figure and the posts; then the glass alone. The far block is in neither.
  expect(objects['main opaque']).toBe(3);
  expect(objects['main blended']).toBe(1);
  for (const p of passes.slice(0, 11)) expect(p.objects).toBeLessThanOrEqual(5);
  // Posts straddle the views: tested one by one in the first frame, and not again while neither
  // they nor the view change.
  const tested = (frame) => frame.work.passes.reduce((sum, p) => sum + p.instances, 0);
  expect(tested(r.first)).toBeGreaterThanOrEqual(128);
  expect(tested(r.bent)).toBe(0);
  // The scene graph is the consumer's again after a frame.
  expect(r.restored).toBe(true);
  for (const { dimensions, metrics } of r.scaling) {
    expect(metrics.frame_visits).toBe(r.bent.work.nodes + dimensions.extra_nodes);
    expect(metrics.pass_visits).toBe(r.bent.visited);
    expect(metrics.skeleton_updates).toBe(1);
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-frame-walk.jsonl'),
      r.scaling.map((sample) => JSON.stringify(sample)).join('\n'));
  }
  // A pass with nothing to draw is listed, not rendered (#179).
  expect(r.unblended.work.passes.at(-1)).toEqual({ pass: 'main blended', objects: 0, instances: 0 });
  expect(r.unblended.renders).toBe(r.bent.renders - 1);
}, 180_000);

test.skipIf(!browser)('feeding a warmed particle emitter touches only its live rows', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { ParticleEmitter, Spawner } = await import('/packages/three-lighting/dist/particles.js');
    const renderer = new THREE.WebGLRenderer();
    renderer.setSize(16, 16);
    const gl = renderer.getContext();
    const scene = new THREE.Scene();
    const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 10);
    camera.position.z = 2;
    const target = new THREE.WebGLRenderTarget(16, 16);
    renderer.setRenderTarget(target);
    const pixel = new Uint8Array(4);
    const draw = () => {
      renderer.render(scene, camera);
      renderer.readRenderTargetPixels(target, 8, 8, 1, 1, pixel);
      return Array.from(pixel.subarray(0, 3));
    };
    let bytes = 0;
    const upload = gl.bufferSubData.bind(gl);
    gl.bufferSubData = (...args) => {
      const [, , data, offset = 0, count] = args;
      bytes += (count || (data.length - offset)) * data.BYTES_PER_ELEMENT;
      return upload(...args);
    };

    const samples = [];
    for (const capacity of [16, 1024, 65536]) {
      const emitter = new ParticleEmitter({ capacity, spawner: Spawner.once(0) });
      scene.add(emitter);
      emitter.setParticles([{ color: [1, 0, 0, 1] }]);
      const first = draw(); // Creates the instance buffers at their full capacity.
      let writes = 0;
      const stack = new Proxy(emitter.dead, {
        set(target, key, value) {
          writes++;
          return Reflect.set(target, key, value);
        },
      });
      emitter.dead = stack;
      for (const live of [1, 4, 16]) {
        writes = 0;
        bytes = 0;
        emitter.setParticles([]);
        const empty = draw();
        const emptyBytes = bytes;
        bytes = 0;
        emitter.setParticles(Array(live).fill({ color: [0, 1, 0, 1] }));
        const refilled = draw();
        samples.push({ dimensions: { capacity, live }, metrics: {
          stack_writes: writes, empty_upload_bytes: emptyBytes, live_upload_bytes: bytes,
        }, first, empty, refilled, reusedStack: emitter.dead === stack });
      }
      scene.remove(emitter);
      emitter.dispose();
    }
    const error = gl.getError();
    target.dispose();
    renderer.dispose();
    return { samples, error };
  });
  await tab.close();
  expect(result.error).toBe(0);
  const samples = result.samples.map(({ dimensions, metrics }) => ({ dimensions, metrics }));
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-particle-feed.jsonl'),
      samples.map((s) => JSON.stringify(s)).join('\n'));
  }
  for (const sample of result.samples) {
    expect(sample.first).toEqual([255, 0, 0]);
    expect(sample.empty).toEqual([0, 0, 0]);
    expect(sample.refilled).toEqual([0, 255, 0]);
    expect(sample.reusedStack).toBe(true);
    expect(sample.metrics).toEqual({ stack_writes: 0, empty_upload_bytes: 0, live_upload_bytes: 52 * sample.dimensions.live });
  }
}, 60_000);

test.skipIf(!browser)('TAA snapshots follow depth readers and valid reactive history', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { DEFAULT_SKY, Lighting, LitMaterial, WaterMaterial, loadToneMappingLuts } = await import('/packages/three-lighting/dist/index.js');
    const { taaCopyFragment } = await import('/packages/three-lighting/dist/taa.js');
    const { ParticleEmitter, Spawner } = await import('/packages/three-lighting/dist/particles.js');
    const luts = await loadToneMappingLuts();
    const renderer = new THREE.WebGLRenderer();
    const target = new THREE.WebGLRenderTarget();
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 10);
    camera.position.z = 3;
    const geometry = new THREE.PlaneGeometry(10, 10);
    const glass = new LitMaterial({ unlit: true, baseColor: [0.8, 0.3, 0.1], alphaMode: 'blend', alpha: 0.7 });
    const water = new WaterMaterial();
    const soft = new ParticleEmitter({
      capacity: 1, spawner: Spawner.once(1), depthFade: 0.2,
      lighting: { perceptualRoughness: 0.5, metallic: 0, reflectance: 0.5 },
    });
    soft.step(1 / 60);
    const mesh = new THREE.Mesh(geometry, glass);
    scene.add(mesh);
    let copies = 0;
    const draw = renderer.renderBufferDirect.bind(renderer);
    renderer.renderBufferDirect = (camera, scene, geometry, material, ...rest) => {
      if (material.fragmentShader === taaCopyFragment) copies++;
      return draw(camera, scene, geometry, material, ...rest);
    };
    const samples = [];
    for (const side of [32, 64, 128]) {
      target.setSize(side, side);
      const lighting = new Lighting(luts);
      lighting.temporalAntiAliasing = true;
      const frame = (phase) => {
        copies = 0;
        lighting.render(renderer, scene, camera, target);
        const error = renderer.getContext().getError();
        if (error) throw new Error(`${phase} frame at ${side}px gave WebGL error ${error}`);
        return copies;
      };
      const read = () => {
        const pixels = new Uint8Array(target.width * target.height * 4);
        renderer.readRenderTargetPixels(target, 0, 0, target.width, target.height, pixels);
        return pixels;
      };
      mesh.visible = false;
      frame('empty');
      const empty = read();
      mesh.visible = true;
      lighting.resetTemporalHistory();
      const reset = frame('reset');
      const image = read();
      const steady = frame('steady');
      const fresh = new Lighting(luts);
      fresh.temporalAntiAliasing = true;
      copies = 0;
      fresh.render(renderer, scene, camera, target);
      const first = copies;
      const firstImage = read();
      fresh.dispose();
      target.setSize(side + 1, side);
      const resized = frame('resized');
      mesh.material = water;
      lighting.resetTemporalHistory();
      const waterReset = frame('waterReset');
      mesh.material = glass;
      scene.add(soft);
      lighting.resetTemporalHistory();
      const softReset = frame('softReset');
      scene.remove(soft);
      lighting.sky = DEFAULT_SKY;
      lighting.resetTemporalHistory();
      const skyReset = frame('skyReset');
      const skySteady = frame('skySteady');
      samples.push({
        dimensions: { pixels: side * side },
        metrics: { first, reset, steady, resized, water_reset: waterReset, soft_reset: softReset, sky_reset: skyReset, sky_steady: skySteady },
        matches: image.every((v, i) => v === firstImage[i]),
        visible: image.some((v, i) => v !== empty[i]),
      });
      lighting.dispose();
    }
    const error = renderer.getContext().getError();
    geometry.dispose();
    glass.dispose();
    water.dispose();
    soft.geometry.dispose();
    soft.material.dispose();
    target.dispose();
    renderer.dispose();
    return { samples, error };
  });
  await tab.close();
  expect(result.error).toBe(0);
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-taa-snapshot.jsonl'),
      result.samples.map(({ dimensions, metrics }) => JSON.stringify({ dimensions, metrics })).join('\n'));
  }
  for (const row of result.samples) {
    expect(row.visible).toBe(true);
    expect(row.matches).toBe(true);
    expect(row.metrics).toEqual({ first: 0, reset: 0, steady: 1, resized: 0, water_reset: 1, soft_reset: 1, sky_reset: 1, sky_steady: 2 });
  }
}, 180_000);

test.skipIf(!browser || process.env.TAA_RESET_BENCH !== '1')('time WebGL frames after a temporal reset', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { Lighting, LitMaterial, loadToneMappingLuts } = await import('/packages/three-lighting/dist/index.js');
    const renderer = new THREE.WebGLRenderer();
    const gl = renderer.getContext();
    const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
    if (!timer) throw new Error('WebGL GPU timer queries are required for this benchmark');
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    const adapter = gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
    const lighting = new Lighting(await loadToneMappingLuts());
    lighting.temporalAntiAliasing = true;
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 10);
    camera.position.z = 3;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new LitMaterial({ unlit: true, alphaMode: 'blend', alpha: 0.7 }));
    scene.add(mesh);
    const target = new THREE.WebGLRenderTarget();
    const samples = [];
    for (const side of [256, 512, 1024]) {
      target.setSize(side, side);
      const frame = () => {
        lighting.resetTemporalHistory();
        lighting.render(renderer, scene, camera, target);
      };
      for (let i = 0; i < 12; i++) frame();
      const queries = [];
      for (let i = 0; i < 31; i++) {
        const query = gl.createQuery();
        gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
        frame();
        gl.endQuery(timer.TIME_ELAPSED_EXT);
        queries.push(query);
      }
      gl.flush();
      const deadline = performance.now() + 30000;
      while (!gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE)) {
        if (gl.isContextLost() || performance.now() > deadline) throw new Error('WebGL timer queries did not complete');
        await new Promise(resolve => setTimeout(resolve, 5));
      }
      if (gl.getParameter(timer.GPU_DISJOINT_EXT)) throw new Error('Disjoint WebGL timer results');
      const times = queries.map(q => gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
      for (const q of queries) gl.deleteQuery(q);
      samples.push({ side, medianGpuMs: times.sort((a, b) => a - b)[15] });
    }
    const error = gl.getError();
    lighting.dispose();
    mesh.geometry.dispose();
    mesh.material.dispose();
    target.dispose();
    renderer.dispose();
    return { adapter, samples, error };
  });
  await tab.close();
  expect(result.error).toBe(0);
  console.log(JSON.stringify(result));
}, 180_000);

test.skipIf(!browser)('white balance matrix sources follow grading changes across frames', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { Lighting, LitMaterial, loadToneMappingLuts, whiteBalance } = await import('/packages/three-lighting/dist/index.js');
    const renderer = new THREE.WebGLRenderer();
    const target = new THREE.WebGLRenderTarget(16, 16);
    const lighting = new Lighting(await loadToneMappingLuts());
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
    camera.position.z = 2;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new LitMaterial({ unlit: true, baseColor: [0.35, 0.55, 0.7] }));
    scene.add(mesh);
    const matrix = lighting.tonemapQuad.material.uniforms.gradingBalance.value;
    const copy = matrix.fromArray;
    let sources = new Set();
    matrix.fromArray = function (values, ...rest) {
      sources.add(values);
      return copy.call(this, values, ...rest);
    };
    const pixels = () => {
      const out = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, 8, 8, 1, 1, out);
      return [...out];
    };
    const frame = () => lighting.render(renderer, scene, camera, target);
    const grade = { global: { temperature: 0, tint: 0, exposure: 0 } };
    lighting.colorGrading = grade;
    let sweep = 0;
    const samples = [];
    for (const frames of [1, 4, 16]) {
      for (const grades of [1, 2, 4]) {
        sources = new Set();
        for (let i = 0; i < grades; i++) {
          grade.global.temperature = 0.004 * ++sweep;
          const expected = whiteBalance(grade);
          for (let j = 0; j < frames; j++) {
            // Callers can mutate a grade in place or replace it with an equivalent input.
            lighting.colorGrading = j % 2 ? { global: { ...grade.global } } : grade;
            matrix.elements.fill(0);
            frame();
            if (!matrix.elements.every((v, k) => v === expected[k])) throw new Error('stale balance');
          }
        }
        samples.push({ dimensions: { frames, grades }, metrics: { matrix_sources: sources.size } });
      }
    }
    lighting.colorGrading = grade;
    const initial = pixels();
    grade.global.exposure = -1;
    frame();
    const exposed = pixels();
    grade.global.tint = -0.02;
    frame();
    const tinted = pixels();
    lighting.colorGrading = null;
    frame();
    const neutral = pixels();
    mesh.material.dispose(); mesh.geometry.dispose(); target.dispose(); lighting.dispose(); renderer.dispose();
    return { samples, initial, exposed, tinted, neutral };
  });
  await tab.close();
  expect(result.initial).not.toEqual(result.exposed);
  expect(result.exposed).not.toEqual(result.tinted);
  expect(result.tinted).not.toEqual(result.neutral);
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-grading-matrix.jsonl'), result.samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const row of result.samples) expect(row.metrics.matrix_sources).toBe(row.dimensions.grades);
}, 90_000);

test.skipIf(!browser || process.env.GRADING_FRAME_BENCH !== '1')('time WebGL grading transitions', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  const result = await tab.evaluate(async () => {
    const THREE = await import('three');
    const { Lighting, LitMaterial, loadToneMappingLuts, lerpColorGrading } = await import('/packages/three-lighting/dist/index.js');
    const renderer = new THREE.WebGLRenderer();
    const gl = renderer.getContext();
    const target = new THREE.WebGLRenderTarget(128, 128);
    const lighting = new Lighting(await loadToneMappingLuts());
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
    camera.position.z = 2;
    const scene = new THREE.Scene();
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(4, 4), new LitMaterial({ unlit: true, baseColor: [0.35, 0.55, 0.7] }));
    scene.add(mesh);
    const night = { global: { exposure: -1, tint: 0.008, temperature: -0.035 }, shadows: { lift: 0.05 } };
    const results = [];
    for (const transition of [false, true]) {
      const times = [];
      for (let trial = 0; trial < 18; trial++) {
        gl.finish();
        const start = performance.now();
        for (let frame = 0; frame < 32; frame++) {
          lighting.colorGrading = lerpColorGrading(null, night, transition ? frame / 31 : 1);
          lighting.render(renderer, scene, camera, target);
        }
        gl.finish();
        if (trial >= 7) times.push((performance.now() - start) / 32);
      }
      const rgba = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, 64, 64, 1, 1, rgba);
      results.push({ transition, frameMs: times.sort((a, b) => a - b)[5], pixel: [...rgba] });
    }
    mesh.geometry.dispose(); mesh.material.dispose(); lighting.dispose(); target.dispose(); renderer.dispose();
    return results;
  });
  await tab.close();
  console.log(JSON.stringify(result));
  expect(result[0].pixel).toEqual(result[1].pixel);
  expect(result[0].pixel[1]).toBeGreaterThan(0);
}, 180_000);
