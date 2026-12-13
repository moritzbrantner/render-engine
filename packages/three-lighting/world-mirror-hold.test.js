// A mirrored World's batches without stalls on WebGL 2 (render-engine#558): given the renderer,
// `WorldMirror` holds a new batch out of `root` until `prepare` has compiled its programs in the
// background (`Lighting.prepare` on the batch's own object) and uploaded what it draws within the
// per-frame budget, and a shown batch whose material is set again draws the old one until the new
// one's programs are ready; edits to shown batches' instances go up in `prepare` within the same
// budget, as the rows written or the buffers grown into (#564). In headless Chromium: no
// `Lighting.render` compiles, first uses or looks up the blocks of a program, or uploads a
// buffer, row or texture of the world; no `prepare` uploads more than the budget allows, and a
// few moved rows upload only those rows; the edited batch never leaves the frame; and once nothing
// is pending the frames equal the mirror's drawn at once, at the start and after each edit.
// Uploads compute no bounding sphere and keep their vertex arrays (#569).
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
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';

  const luts = await loadToneMappingLuts();
  // The fixture's world without what uploads in the render by design: the grass field's blades,
  // and a shown batch's mesh set again (it draws the new one from the next frame).
  const skip = (op) => op.startsWith('grass') || op === 'dropGrassTile' || op === 'setMesh';
  const get = async (name) => {
    const commands = JSON.parse(await (await fetch('/tests/fixtures/mirror/' + name + '.json')).text());
    return {
      commands: JSON.stringify(commands.filter((c) => !skip(c.op))),
      data: new Uint8Array(await (await fetch('/tests/fixtures/mirror/' + name + '.bin')).arrayBuffer()),
    };
  };
  // Instance edits beyond the fixture's (#564): rows of batches as render-engine sends them (u32
  // batch and row, then f32 matrix, tint and fade), each row a small instance on a grid near the
  // middle (moved by shift), and the batches' counts and spheres.
  const instanceEdits = (edits) => {
    const all = edits.flatMap(({ id, rows, shift = 0 }) => rows.map((row) => [id, row, shift]));
    const data = new ArrayBuffer(all.length * 22 * 4);
    const [u, f] = [new Uint32Array(data), new Float32Array(data)];
    all.forEach(([id, row, shift], r) => {
      const at = r * 22;
      u[at] = id;
      u[at + 1] = row;
      const [x, z] = [-3 + 0.4 * (row % 15) + shift, -2 + 0.4 * Math.floor(row / 15) + (id === 24 ? 0.2 : 0)];
      f.set([0.15, 0, 0, 0, 0, 0.15, 0, 0, 0, 0, 0.15, 0, x, 0.3, z, 1, 1, 1, 1, 1], at + 2);
    });
    const commands = [{ op: 'rows', rows: [0, all.length * 22] }];
    for (const { id, count } of edits) if (count !== undefined) commands.push({ op: 'count', id, count, sphere: [0, 0.3, 0, 6] });
    return { commands: JSON.stringify(commands), data: new Uint8Array(data) };
  };
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const fixtures = {
    changes: await get('changes'),
    edits: await get('edits'),
    // Two shown batches grow to 150 instances: their buffers are replaced whole, each within the
    // budget, both together beyond it.
    grow: instanceEdits([
      { id: 22, rows: range(150), count: 150 },
      { id: 24, rows: range(150), count: 150 },
    ]),
    // Three rows of one move, far apart: three runs go up.
    scatter: instanceEdits([{ id: 22, rows: [3, 70, 140], shift: 0.1 }]),
  };
  const scene = JSON.parse(await (await fetch('/tests/fixtures/mirror/scene.json')).text());
  const [W, H] = [192, 128];

  // A context of its own (programs and buffers are per renderer), its uploads counted: the bytes
  // each buffer and texture upload call hands the driver.
  const context = () => {
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    renderer.setSize(W, H, false);
    const gl = renderer.getContext();
    // world: the bytes of textures and of the buffers in arrays (the world's, not the stand-ins
    // Lighting's shadow culling draws a view's instances through).
    const counter = { bytes: 0, world: 0, arrays: new WeakSet(), firstUses: 0, blocks: 0, vaosCreated: 0, vaosDeleted: 0 };
    for (const name of ['bufferData', 'bufferSubData', 'texImage2D', 'texSubImage2D', 'texImage3D', 'texSubImage3D', 'compressedTexImage2D', 'compressedTexSubImage2D', 'compressedTexSubImage3D']) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        const view = args.find((a) => ArrayBuffer.isView(a));
        // Vertex, index and instance buffers (not the lighting's uniform block); a ranged
        // bufferSubData(target, offset, data, srcOffset, length) hands over length elements.
        const uniform = name.startsWith('buffer') && args[0] === gl.UNIFORM_BUFFER;
        if (view && !uniform) {
          const n = name === 'bufferSubData' && args.length >= 5 ? args[4] * view.BYTES_PER_ELEMENT : view.byteLength;
          counter.bytes += n;
          if (!name.startsWith('buffer') || counter.arrays.has(view)) counter.world += n;
        }
        return original(...args);
      };
    }
    // A program's first use (three reads its link's log) and its uniform blocks looked up: what
    // waits for a link (#564).
    // And vertex arrays created and deleted (#569).
    for (const [name, key] of [['getProgramInfoLog', 'firstUses'], ['getUniformBlockIndex', 'blocks'], ['createVertexArray', 'vaosCreated'], ['deleteVertexArray', 'vaosDeleted']]) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        counter[key]++;
        return original(...args);
      };
    }
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const view = new THREE.Scene();
    const lighting = new Lighting(luts, sceneLightingOptions(scene));
    const camera = sceneCamera(new THREE.PerspectiveCamera(), scene, W / H);
    camera.far = 1000;
    camera.updateProjectionMatrix();
    // Lighting's own passes and tables, compiled and uploaded by a first frame of nothing.
    lighting.render(renderer, view, camera, target);
    return { renderer, target, view, lighting, camera, counter };
  };
  const pixels = ({ renderer, target }) => {
    const out = new Uint8Array(W * H * 4);
    renderer.readRenderTargetPixels(target, 0, 0, W, H, out);
    return out;
  };
  // Bounding spheres computed (#569: a geometry's over its vertices, a batch's over its instances).
  let sphereCount = 0;
  for (const type of [THREE.BufferGeometry, THREE.InstancedMesh]) {
    const original = type.prototype.computeBoundingSphere;
    type.prototype.computeBoundingSphere = function (...args) {
      sphereCount++;
      return original.apply(this, args);
    };
  }
  const differing = (a, b) => a.reduce((n, v, i) => (i % 4 === 0 && (v !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) ? n + 1 : n), 0);

  // The mirror drawn at once: every batch from the apply that made it.
  const atOnce = (fixtureNames) => {
    const c = context();
    const mirror = new WorldMirror();
    c.view.add(mirror.root);
    const frames = fixtureNames.map((name) => {
      mirror.apply(fixtures[name]);
      mirror.prepare(c.lighting, c.camera, H);
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      return pixels(c);
    });
    return frames;
  };

  window.run = async (budget) => {
    const reference = atOnce(['changes', 'edits', 'grow', 'scatter']);
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, uploadBudget: budget });
    c.view.add(mirror.root);
    const log = [];
    const frame = async () => {
      const prepared = c.counter.bytes;
      const [vaosCreated, vaosDeleted, spheres] = [c.counter.vaosCreated, c.counter.vaosDeleted, sphereCount];
      const work = mirror.prepare(c.lighting, c.camera, H);
      const prepareWork = {
        prepareVaosCreated: c.counter.vaosCreated - vaosCreated,
        prepareVaosDeleted: c.counter.vaosDeleted - vaosDeleted,
        prepareSpheres: sphereCount - spheres,
      };
      const programs = c.renderer.info.programs.length;
      // The buffers of the batches it draws: their geometry's and their instances'.
      c.counter.arrays = new WeakSet();
      for (const o of mirror.root.children) {
        for (const a of Object.values(o.geometry.attributes)) c.counter.arrays.add(a.array);
        if (o.geometry.index) c.counter.arrays.add(o.geometry.index.array);
        if (o.isInstancedMesh) [o.instanceMatrix, o.instanceColor].forEach((a) => a && c.counter.arrays.add(a.array));
      }
      const [bytes, world, firstUses, blocks] = [c.counter.bytes, c.counter.world, c.counter.firstUses, c.counter.blocks];
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      const entry = {
        ...work,
        ...prepareWork,
        shownBatches: mirror.root.children.length,
        prepareBytes: bytes - prepared,
        renderPrograms: c.renderer.info.programs.length - programs,
        renderBytes: c.counter.world - world,
        // The shadow views' stand-ins (Lighting's culling), drawn and uploaded per view.
        renderOtherBytes: c.counter.bytes - bytes - (c.counter.world - world),
        renderFirstUses: c.counter.firstUses - firstUses,
        renderBlocks: c.counter.blocks - blocks,
      };
      log.push(entry);
      // A page's next frame comes later; here, after the programs that were compiling.
      await mirror.compiled();
      await new Promise((r) => setTimeout(r, 0));
      return entry;
    };
    const settle = async () => {
      for (let i = 0; i < 500 && (mirror.pending > 0 || log.length === 0); i++) await frame();
      await frame();
      return pixels(c);
    };

    const applied = mirror.apply(fixtures.changes);
    const firstFrames = log.length;
    const settled = await settle();
    const startFrames = log.length - firstFrames;

    // The edits set the materials of shown batches again (12 and 13): they keep drawing.
    const edited = mirror.batch(29);
    const before = edited.material;
    mirror.apply(fixtures.edits);
    const editFrom = log.length;
    const drawnDuringEdit = [];
    const watch = async () => {
      const entry = await frame();
      drawnDuringEdit.push(edited.parent === mirror.root);
      return entry;
    };
    for (let i = 0; i < 500 && (mirror.pending > 0 || log.length === editFrom); i++) await watch();
    await watch();
    const settledEdits = pixels(c);

    // Shown batches' instances edited (#564): both grow beyond the budget together, so the second
    // keeps drawing its buffers and count as they were until a later frame; then three rows move.
    mirror.apply(fixtures.grow);
    const growFrom = log.length;
    const grown = [mirror.batch(22), mirror.batch(24)];
    const before22 = grown[0].instanceMatrix;
    const growFirst = await frame();
    const countsAfterFirst = grown.map((o) => o.count);
    const pendingAfterFirst = mirror.pending;
    for (let i = 0; i < 500 && mirror.pending > 0; i++) await frame();
    await frame();
    const settledGrow = pixels(c);
    mirror.apply(fixtures.scatter);
    const scatterFrom = log.length;
    const scatterFirst = await frame();
    await frame();
    const settledScatter = pixels(c);
    return {
      log,
      editFrom,
      growFrom,
      scatterFrom,
      growFirst,
      countsAfterFirst,
      pendingAfterFirst,
      replaced: grown[0].instanceMatrix !== before22,
      capacities: grown.map((o) => o.instanceMatrix.count),
      growVsAtOnce: differing(settledGrow, reference[2]),
      changedByGrow: differing(reference[1], reference[2]),
      scatterFirst,
      scatterVsAtOnce: differing(settledScatter, reference[3]),
      changedByScatter: differing(reference[2], reference[3]),
      budget,
      applied: applied.uploadBytes,
      batches: mirror.batchCount,
      startFrames,
      startVsAtOnce: differing(settled, reference[0]),
      editsVsAtOnce: differing(settledEdits, reference[1]),
      changedByEdits: differing(reference[0], reference[1]),
      drawnDuringEdit,
      swapped: edited.material !== before,
      pending: mirror.pending,
      error: c.renderer.getContext().getError(),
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
  console.warn(`world-mirror-hold.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

// Above the fixture's largest resource (14 KB), well below what it holds.
const BUDGET = 16 * 1024;
// Bytes a row of a batch that does not fade uploads: its matrix and tint.
const ROW_BYTES = (16 + 3) * 4;

test.skipIf(!browser)('held batches draw once compiled and uploaded within the budget, and then as drawn at once', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate((budget) => window.run(budget), BUDGET);
  console.log(JSON.stringify({ ...r, log: r.log.map((e) => [e.shown, e.programs, e.uploadBytes, e.prepareBytes, e.pending, e.shownBatches, e.renderPrograms, e.renderFirstUses, e.renderBlocks, e.renderBytes, e.renderOtherBytes, e.uploads, e.prepareVaosCreated, e.prepareVaosDeleted, e.prepareSpheres]) }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  const [first] = r.log;
  // The frame that receives the batches draws none of them: their programs are compiling.
  expect(first.programs).toBeGreaterThan(0);
  expect(first.shownBatches).toBe(0);
  // No render compiles a program, uses one for the first time or looks up its uniform blocks
  // (what waits for a link, #564), or uploads a buffer, a row or a texture of the world.
  const zeros = r.log.map(() => 0);
  expect(r.log.map((e) => e.renderPrograms)).toEqual(zeros);
  expect(r.log.map((e) => e.renderFirstUses)).toEqual(zeros);
  expect(r.log.map((e) => e.renderBlocks)).toEqual(zeros);
  expect(r.log.map((e) => e.renderBytes)).toEqual(zeros);
  const start = r.log.slice(0, r.editFrom);
  // Uploads (#569) compute no bounding sphere and keep their vertex array: the buffers go up on
  // hidden stand-ins that make none, the indices on carriers sharing one, so every prepare
  // together creates one vertex array, and the startup's uploads delete none (the edits' frames
  // delete those of the batches' own geometry they replace).
  expect(r.log.map((e) => e.prepareSpheres)).toEqual(zeros);
  const startUploads = start.reduce((n, e) => n + e.uploads, 0);
  expect(startUploads).toBeGreaterThan(start.length);
  expect(start.map((e) => e.prepareVaosDeleted)).toEqual(start.map(() => 0));
  expect(r.log.reduce((n, e) => n + e.prepareVaosCreated, 0)).toBe(1);
  // Uploads spread over frames within the budget.
  const uploading = start.filter((e) => e.uploadBytes > 0);
  expect(uploading.length).toBeGreaterThan(1);
  expect(r.log.every((e) => e.uploadBytes <= BUDGET)).toBe(true);
  expect(r.log.reduce((n, e) => n + e.uploadBytes, 0)).toBeGreaterThan(r.applied);
  // Settled, the frames equal the mirror's drawn at once, before and after the edits.
  expect(r.pending).toBe(0);
  expect(r.startVsAtOnce).toBe(0);
  expect(r.changedByEdits).toBeGreaterThan(100);
  expect(r.editsVsAtOnce).toBe(0);
  // The batch whose material was set again never left the frame, and draws the new one.
  expect(r.drawnDuringEdit.every(Boolean)).toBe(true);
  expect(r.swapped).toBe(true);
  // Two shown batches grew (#564): into buffers a quarter larger than their 150 rows, each
  // replaced whole in a prepare within the budget; the second did not fit beside the first, so it
  // drew its old buffers and count a frame longer.
  expect(r.capacities).toEqual([187, 187]);
  expect(r.replaced).toBe(true);
  expect(r.growFirst.uploadBytes).toBe(187 * ROW_BYTES);
  expect(r.growFirst.prepareBytes).toBe(187 * ROW_BYTES);
  expect(r.countsAfterFirst[0]).toBe(150);
  expect(r.countsAfterFirst[1]).toBeLessThan(150);
  expect(r.pendingAfterFirst).toBe(1);
  expect(r.changedByGrow).toBeGreaterThan(100);
  expect(r.growVsAtOnce).toBe(0);
  // Three far-apart rows moved: three runs of one row went up, in the prepare, and nothing else.
  expect(r.scatterFirst.uploadBytes).toBe(3 * ROW_BYTES);
  expect(r.scatterFirst.prepareBytes).toBe(3 * ROW_BYTES);
  expect(r.scatterFirst.pending).toBe(0);
  expect(r.changedByScatter).toBeGreaterThan(0);
  expect(r.scatterVsAtOnce).toBe(0);
}, 180_000);
