// Skinned instances of one mesh and material draw at once (skinning.ts): the mirror's crowd, each
// figure in its own pose, against the same figures as a three.js `SkinnedMesh` each, pixel for
// pixel, with sun, spot and point shadows, a mirrored figure, a blended one, shadow proxies, more
// figures than a shadow view draws whole, and the motion vectors of a figure that bends.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { SkinnedInstances, JointPalette } from './dist/index.js';

const root = resolve(import.meta.dir, '../..');

test('a palette uploads what changed, a new or crowded one whole', () => {
  const palette = new JointPalette();
  const pose = (n) => new Float32Array(n * 16).fill(n);
  const uploaded = () => {
    const ranges = palette.boneTexture.updateRanges.map(({ start, count }) => [start, count]);
    palette.boneTexture.clearUpdateRanges();
    palette.boneTexture.onUpdate(palette.boneTexture);
    return ranges;
  };
  palette.write(0, pose(3));
  expect(uploaded()).toEqual([]);
  palette.write(2, pose(2));
  expect(uploaded()).toEqual([[32, 32]]);
  // Past the texture's rows it grows, keeping what it holds.
  const first = palette.boneTexture;
  palette.write(62, pose(4));
  expect(palette.boneTexture).not.toBe(first);
  expect(uploaded()).toEqual([]);
  expect([0, 32, 62 * 16].map((i) => palette.boneMatrices[i])).toEqual([3, 2, 4]);
  // A palette across two rows is a range in each.
  palette.write(62, pose(4));
  expect(uploaded()).toEqual([[992, 32], [1024, 32]]);
  for (let i = 0; i < 1000; i++) palette.write(i % 100, pose(1));
  expect(uploaded()).toEqual([]);
  palette.write(5, pose(1));
  expect(uploaded()).toEqual([[80, 16]]);
  palette.dispose();
});

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import {
    DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, loadToneMappingLuts, POINT_LIGHT_SHADOWS, RAW_SUNLIGHT, SPOT_LIGHT_SHADOWS,
  } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror } from '/packages/three-lighting/dist/world-mirror.js';

  const luts = await loadToneMappingLuts();
  const SIZE = 256;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
  const target = new THREE.WebGLRenderTarget(SIZE, SIZE);
  const pixels = () => {
    const out = new Uint8Array(SIZE * SIZE * 4);
    renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, out);
    return out;
  };

  // A column whose upper half bends with joint 1.
  function column(width, side) {
    const g = new THREE.BoxGeometry(width, 2, width, 1, 6, 1);
    const p = g.attributes.position;
    const joints = new Uint16Array(p.count * 4);
    const weights = new Float32Array(p.count * 4);
    for (let i = 0; i < p.count; i++) {
      // A lopsided figure shows whether a mirrored one is.
      if (p.getY(i) > 0.5) p.setX(i, p.getX(i) + side);
      const upper = Math.min(1, Math.max(0, p.getY(i) + 0.5));
      joints.set([1, 0, 0, 0], i * 4);
      weights.set([upper, 1 - upper, 0, 0], i * 4);
    }
    g.setAttribute('skinIndex', new THREE.BufferAttribute(joints, 4));
    g.setAttribute('skinWeight', new THREE.BufferAttribute(weights, 4));
    g.computeVertexNormals();
    return g;
  }
  const bend = (angle) => [new THREE.Matrix4(), new THREE.Matrix4().makeRotationZ(angle)];

  // Commands and their bytes, as World::mirror_changes gives them.
  function recorder() {
    const commands = [];
    const parts = [];
    let length = 0;
    const push = (array) => {
      const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
      const at = length;
      const padded = new Uint8Array(Math.ceil(bytes.length / 4) * 4);
      padded.set(bytes);
      parts.push(padded);
      length += padded.length;
      return at;
    };
    return {
      commands,
      span: (array, width = 1) => [push(array), array.length / width],
      changes() {
        const data = new Uint8Array(length);
        let at = 0;
        for (const p of parts) (data.set(p, at), (at += p.length));
        return { commands, data };
      },
    };
  }
  const floats = (matrices) => new Float32Array(matrices.flatMap((m) => m.elements));

  function crowd(count) {
    const figures = [];
    for (let i = 0; i < count; i++) {
      const at = new THREE.Matrix4().makeTranslation((i % 12) * 1.4 - 7, 1, -Math.floor(i / 12) * 1.6);
      at.multiply(new THREE.Matrix4().makeRotationY(i));
      if (i % 5 === 1) at.multiply(new THREE.Matrix4().makeScale(-1, 1, 1));
      figures.push({ at, angle: Math.sin(i * 1.7) * 1.2, blend: i % 7 === 3, proxied: i % 4 === 2 });
    }
    return figures;
  }

  function mirrored(figures, body, proxy) {
    const r = recorder();
    const sphere = [0, 0, 0, 1.6];
    for (const [id, g] of [[1, body], [2, proxy]]) {
      r.commands.push({
        op: 'mesh', id, sphere, indices: r.span(new Uint32Array(g.index.array)),
        positions: r.span(g.attributes.position.array, 3), normals: r.span(g.attributes.normal.array, 3), uvs: r.span(g.attributes.uv.array, 2),
        joints: r.span(g.attributes.skinIndex.array, 4), weights: r.span(g.attributes.skinWeight.array, 4),
      });
    }
    r.commands.push({ op: 'material', id: 1, lit: { baseColor: [0.8, 0.5, 0.3] } });
    r.commands.push({ op: 'material', id: 2, lit: { baseColor: [0.3, 0.5, 0.8], alpha: 0.5, alphaMode: 'blend' } });
    const batches = new Map();
    const rows = [];
    figures.forEach((f, i) => {
      r.commands.push({ op: 'skin', at: i * 2, joints: r.span(floats(bend(f.angle))) });
      const flip = !f.blend && f.at.determinant() < 0;
      const key = f.blend ? 'own' + i : [f.proxied, flip].join();
      let b = batches.get(key);
      if (!b) batches.set(key, (b = { id: 10 + batches.size, f, flip, count: 0 }));
      const m = flip ? new THREE.Matrix4().makeScale(-1, 1, 1).multiply(f.at) : f.at.clone();
      m.elements[3] = i * 2;
      rows.push({ b, row: b.count++, m });
    });
    for (const { id, f, flip } of batches.values()) {
      const p = f.proxied ? 2 : null;
      r.commands.push({
        op: 'batch', id, kind: f.blend ? 'single' : 'instanced', mesh: 1, material: f.blend ? 2 : 1, skinned: true, mirrored: flip, fade: false,
        shadow: { casts: true, cascades: 4, proxies: [p, p, p, p] },
      });
    }
    const words = new Float32Array(rows.length * 22);
    const ids = new Uint32Array(words.buffer);
    rows.forEach(({ b, row, m }, i) => {
      ids.set([b.id, row], i * 22);
      words.set([...m.elements, 1, 1, 1, 1], i * 22 + 2);
    });
    r.commands.push({ op: 'rows', rows: r.span(ids) });
    for (const b of batches.values()) r.commands.push({ op: 'count', id: b.id, count: b.count, sphere: [0, 0, 0, 100], posed: [0, 0, 0, 2.5] });
    const mirror = new WorldMirror();
    mirror.apply(r.changes());
    return { root: mirror.root, batches: mirror.batchCount, mirror };
  }

  function direct(figures, body, proxy) {
    const root = new THREE.Group();
    const opaque = new LitMaterial({ baseColor: [0.8, 0.5, 0.3] });
    const blended = new LitMaterial({ baseColor: [0.3, 0.5, 0.8], alpha: 0.5, alphaMode: 'blend' });
    for (const f of figures) {
      const mesh = new THREE.SkinnedMesh(body, f.blend ? blended : opaque);
      const bones = bend(f.angle).map((m) => {
        const bone = new THREE.Bone();
        bone.matrixAutoUpdate = bone.matrixWorldAutoUpdate = false;
        bone.matrixWorld.copy(m);
        return bone;
      });
      mesh.bindMode = THREE.DetachedBindMode;
      mesh.bind(new THREE.Skeleton(bones, bones.map(() => new THREE.Matrix4())), new THREE.Matrix4());
      mesh.frustumCulled = false;
      mesh.matrixAutoUpdate = false;
      mesh.matrix.copy(f.at);
      if (f.proxied) mesh.userData.shadowGeometry = proxy;
      root.add(mesh);
    }
    return { root };
  }

  const stage = (root) => {
    const scene = new THREE.Scene();
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), new LitMaterial());
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground, root);
    return scene;
  };
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  camera.position.set(1, 5, 9);
  camera.lookAt(0, 0.5, -3);

  window.compare = (count) => {
    const figures = crowd(count);
    const body = column(0.35, 0.3);
    const proxy = column(0.5, 0.3);
    const shots = [];
    let draws = [];
    let batches = 0;
    for (const build of [mirrored, direct]) {
      const built = build(figures, body, proxy);
      batches ||= built.batches;
      const l = new Lighting(luts, { shadowMapSize: 512, pointShadowMapSize: 128 });
      l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
      l.spotLights = [{ position: [-4, 6, 3], direction: [0.4, -1, -0.5], color: [1, 0.5, 0.4], intensity: 4e6, range: 30, radius: 0, innerAngle: 0.5, outerAngle: 0.8, shadows: SPOT_LIGHT_SHADOWS }];
      l.pointLights = [{ position: [3, 3, 1], color: [0.4, 0.8, 1], intensity: 3e6, range: 20, radius: 0.1, shadows: POINT_LIGHT_SHADOWS }];
      renderer.info.autoReset = false;
      renderer.info.reset();
      const scene = stage(built.root);
      l.render(renderer, scene, camera, target);
      draws.push(renderer.info.render.calls);
      shots.push(pixels());
      l.dispose();
    }
    const [a, b] = shots;
    let changed = 0;
    let worst = 0;
    for (let i = 0; i < a.length; i++) {
      const d = Math.abs(a[i] - b[i]);
      if (d > 1) changed++;
      worst = Math.max(worst, d);
    }
    // The figures are in the picture at all: not the empty stage's.
    const l = new Lighting(luts);
    l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT };
    l.render(renderer, stage(new THREE.Group()), camera, target);
    const empty = pixels();
    const covered = a.reduce((n, v, i) => n + (Math.abs(v - empty[i]) > 8), 0);
    l.dispose();
    return { changed, worst, covered, draws, batches, error: renderer.getContext().getError() };
  };

  // Programs a crowd still links in its first frame, once prepared a step at a time.
  window.prepared = () => {
    const { root, mirror } = mirrored(crowd(20), column(0.35, 0.3), column(0.5, 0.3));
    const l = new Lighting(luts, { shadowMapSize: 256 });
    l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
    const scene = stage(root);
    const job = l.prepareSteps(renderer, scene, camera, target);
    let steps = 0;
    while (!job.step(5) && steps < 10_000) steps++;
    const before = new Set(renderer.info.programs);
    l.render(renderer, scene, camera, target);
    const linked = renderer.info.programs.filter((p) => !before.has(p)).length;
    l.dispose();
    mirror.dispose();
    return { linked, prepared: before.size, done: steps < 10_000 };
  };

  // How far the middle of a figure moved on screen when only its pose did.
  window.motion = () => {
    const figures = crowd(2).map((f) => ({ ...f, at: new THREE.Matrix4().makeTranslation(0, 0, 0), angle: 0, blend: false, proxied: false }));
    figures[0].at.makeTranslation(50, 0, 0);
    const { root, mirror } = mirrored(figures, column(1, 0), column(1, 0));
    const l = new Lighting(luts);
    l.temporalAntiAliasing = true;
    const scene = new THREE.Scene().add(root);
    const c = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
    c.position.set(0, 0.8, 4);
    c.updateMatrixWorld();
    const shift = (x) => {
      const r = recorder();
      r.commands.push({ op: 'skin', at: 2, joints: r.span(floats([new THREE.Matrix4(), new THREE.Matrix4().makeTranslation(x, 0, 0)])) });
      mirror.apply(r.changes());
    };
    const read = () => {
      const t = new THREE.WebGLRenderTarget(1, 1, { type: THREE.FloatType });
      const q = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({ uniforms: { m: { value: l.motionVectors } }, vertexShader: 'void main(){gl_Position=vec4(position.xy,0.,1.);}', fragmentShader: 'uniform sampler2D m;void main(){gl_FragColor=texture2D(m,vec2(.5));}' }));
      const s = new THREE.Scene().add(q);
      renderer.setRenderTarget(t);
      renderer.render(s, c);
      const out = new Float32Array(4);
      renderer.readRenderTargetPixels(t, 0, 0, 1, 1, out);
      renderer.setRenderTarget(null);
      return out[0];
    };
    l.render(renderer, scene, c, target);
    l.render(renderer, scene, c, target);
    const before = read();
    shift(0.1);
    l.render(renderer, scene, c, target);
    const moved = read();
    l.render(renderer, scene, c, target);
    const still = read();
    l.dispose();
    return { before, moved, still };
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
let browser;
let open;
const lane = () =>
  (open ??= (async () => {
    browser = await chromium.launch({ headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'] });
    const p = await browser.newPage();
    const errors = [];
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('console', (m) => m.type() === 'error' && !m.location().url.endsWith('/favicon.ico') && errors.push(m.text()));
    await p.goto(`http://127.0.0.1:${server.port}/`);
    await p.waitForFunction(() => window.ready, null, { timeout: 60_000 });
    return { p, errors };
  })());
afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

for (const count of [20, 130]) {
  test(`${count} figures in one draw look as ${count} SkinnedMeshes`, async () => {
    const { p, errors } = await lane();
    const r = await p.evaluate((n) => window.compare(n), count);
    expect(errors).toEqual([]);
    expect(r.error).toBe(0);
    expect(r.covered).toBeGreaterThan(10_000);
    expect(r.worst).toBeLessThanOrEqual(2);
    expect(r.changed).toBe(0);
    expect(r.draws[0] * 2).toBeLessThan(r.draws[1]);
  }, 120_000);
}

test('a pose alone moves its own figure’s motion vectors, for one frame', async () => {
  const { p, errors } = await lane();
  const r = await p.evaluate(() => window.motion());
  expect(errors).toEqual([]);
  expect(Math.abs(r.before)).toBeLessThan(1e-3);
  expect(Math.abs(r.moved)).toBeGreaterThan(0.01);
  expect(Math.abs(r.still)).toBeLessThan(1e-3);
}, 120_000);

test('a prepared crowd links nothing in its first frame', async () => {
  const { p, errors } = await lane();
  const r = await p.evaluate(() => window.prepared());
  expect(errors).toEqual([]);
  expect(r.done).toBe(true);
  expect(r.prepared).toBeGreaterThan(0);
  expect(r.linked).toBe(0);
}, 120_000);

test('SkinnedInstances is both kinds of mesh to three.js', () => {
  const m = new SkinnedInstances(undefined, undefined, 3, new JointPalette());
  expect([m.isInstancedMesh, m.isSkinnedMesh, m.count]).toEqual([true, true, 3]);
});
