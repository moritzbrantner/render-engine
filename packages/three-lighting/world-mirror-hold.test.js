// A mirrored World's batches without stalls on WebGL 2 (render-engine#558): given the renderer,
// `WorldMirror` holds a new batch out of `root` until `prepare` has compiled its programs in the
// background (`Lighting.prepare` on the batch's own object) and uploaded what it draws within the
// per-frame budget, and a shown batch whose material is set again draws the old one until the new
// one's programs are ready. In headless Chromium: no `Lighting.render` compiles a program or
// uploads a buffer or texture of the world, no `prepare` uploads more than the budget allows, the
// edited batch never leaves the frame, and once nothing is pending the frames equal the mirror's
// drawn at once, at the start and after the edits.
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
  const fixtures = { changes: await get('changes'), edits: await get('edits') };
  const scene = JSON.parse(await (await fetch('/tests/fixtures/mirror/scene.json')).text());
  const [W, H] = [192, 128];

  // A context of its own (programs and buffers are per renderer), its uploads counted: the bytes
  // each buffer and texture upload call hands the driver.
  const context = () => {
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    renderer.setSize(W, H, false);
    const gl = renderer.getContext();
    const counter = { bytes: 0 };
    for (const name of ['bufferData', 'texImage2D', 'texSubImage2D', 'texImage3D', 'texSubImage3D', 'compressedTexImage2D', 'compressedTexSubImage2D', 'compressedTexSubImage3D']) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        const view = args.find((a) => ArrayBuffer.isView(a));
        if (view) counter.bytes += view.byteLength;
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
    const reference = atOnce(['changes', 'edits']);
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, uploadBudget: budget });
    c.view.add(mirror.root);
    const log = [];
    const frame = async () => {
      const work = mirror.prepare(c.lighting, c.camera, H);
      const programs = c.renderer.info.programs.length;
      const bytes = c.counter.bytes;
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      const entry = {
        ...work,
        shownBatches: mirror.root.children.length,
        renderPrograms: c.renderer.info.programs.length - programs,
        renderBytes: c.counter.bytes - bytes,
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
    return {
      log,
      editFrom,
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

test.skipIf(!browser)('held batches draw once compiled and uploaded within the budget, and then as drawn at once', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate((budget) => window.run(budget), BUDGET);
  console.log(JSON.stringify({ ...r, log: r.log.map((e) => [e.shown, e.programs, e.uploadBytes, e.pending, e.shownBatches, e.renderPrograms, e.renderBytes]) }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  const [first] = r.log;
  // The frame that receives the batches draws none of them: their programs are compiling.
  expect(first.programs).toBeGreaterThan(0);
  expect(first.shownBatches).toBe(0);
  // No frame compiles a program in the render; none uploads a buffer or texture there but the
  // instance rows of shown batches that grew with the edits (a few hundred bytes).
  expect(r.log.map((e) => e.renderPrograms)).toEqual(r.log.map(() => 0));
  const start = r.log.slice(0, r.editFrom);
  expect(start.map((e) => e.renderBytes)).toEqual(start.map(() => 0));
  expect(r.log.slice(r.editFrom).every((e) => e.renderBytes < 1024)).toBe(true);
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
}, 180_000);
