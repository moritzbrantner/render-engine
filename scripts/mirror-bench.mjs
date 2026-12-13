// The WebGL 2 lane's per-frame JavaScript at worldgen's scale (render-engine#551, slices 2 and 4;
// #558): replays `examples/mirror_bench`'s mirrored frames (about 38 000 retained instances in
// 7 × 7 streaming 64 m chunks, a three-species grass field on each, 2048² BC7 kit maps and a 512²
// ground map a chunk, sky, sun shadows, wind and cloud shadows) in headless Chromium's WebGL 2 on
// the GPU (ANGLE on Vulkan), as a page's frame loop runs them: `WorldMirror.apply`,
// `WorldMirror.prepare` (the scene and view settings onto `Lighting`, the grass field's update and,
// holding, the held batches' compiles and uploads) and `Lighting.render`, one per animation frame
// at 1280 × 720.
//
// Reports the startup (from the first changes to the first frame that draws every batch, finished
// on the GPU: its frames and the worst), then per kind of frame (steady: the scene alone;
// streaming: a column of chunks out and in) the main thread's milliseconds of each step, and over
// every frame after the startup the worst, the frames over 50 ms and the animation-frame
// intervals.
//
//   cargo run --release --example mirror_bench -- target/mirror-bench 2400
//   bash scripts/gpu-timing.sh run -- node scripts/mirror-bench.mjs target/mirror-bench [--hold] [--budget <MiB>]
//
// `--hold` gives the mirror the renderer (#558: batches held until compiled and uploaded within
// the budget, default `MIRROR_UPLOAD_BUDGET`); without it every batch draws from the frame that
// made it. Evidence, not a gate. Time it under the lease (#349); it takes the GPU.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { chromium } from 'playwright';
import { buildThreeLighting } from '../packages/three-lighting/build.mjs';

const root = resolve(import.meta.dirname, '..');
const args = process.argv.slice(2);
const flag = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args.splice(i, 2)[1] : undefined;
};
const budgetMiB = flag('--budget');
const hold = args.includes('--hold');
const dir = resolve(args.find((a) => !a.startsWith('--')) ?? 'target/mirror-bench');
buildThreeLighting();

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.ktx2': 'application/octet-stream', '.bin': 'application/octet-stream' };
const page = String.raw`<!doctype html>
<canvas id="c" width="1280" height="720"></canvas>
<script type="importmap">{ "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';
  const { hold, budgetMiB } = JSON.parse(new URLSearchParams(location.search).get('o'));
  const [W, H] = [1280, 720];
  const bytes = async (p) => new Uint8Array(await (await fetch(p)).arrayBuffer());
  const first = { commands: await (await fetch('/bench/first.json')).text(), data: await bytes('/bench/first.bin') };
  const frames = JSON.parse(await (await fetch('/bench/frames.json')).text());
  const data = await bytes('/bench/frames.bin');
  const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('c'), antialias: false, powerPreference: 'high-performance' });
  renderer.setSize(W, H, false);
  // Every pass's draw calls of a frame (Lighting renders several).
  renderer.info.autoReset = false;
  const gl = renderer.getContext();
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const adapter = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const parallel = Boolean(gl.getExtension('KHR_parallel_shader_compile'));
  const luts = await loadToneMappingLuts();
  const view = new THREE.Scene();
  const options = hold ? { renderer, ...(budgetMiB ? { uploadBudget: Number(budgetMiB) * 1024 * 1024 } : {}) } : {};
  const mirror = new WorldMirror(options);
  view.add(mirror.root);
  const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 2000);
  const nextFrame = () => new Promise((r) => requestAnimationFrame(r));
  const aim = () => {
    sceneCamera(camera, mirror.scene, W / H);
    camera.far = 2000;
    camera.updateProjectionMatrix();
  };

  // The startup: everything crosses in the first changes; frames run until one draws every batch
  // (at once without holding), finished on the GPU.
  await nextFrame();
  const t0 = performance.now();
  const firstWork = mirror.apply(first);
  const applyMs = performance.now() - t0;
  const lighting = new Lighting(luts, sceneLightingOptions(mirror.scene));
  aim();
  const startup = [];
  let programs = 0;
  let uploads = 0;
  for (;;) {
    const a = performance.now();
    const work = mirror.prepare(lighting, camera, H);
    const before = renderer.info.programs.length;
    lighting.render(renderer, view, camera);
    const done = mirror.pending === 0;
    if (done) gl.finish();
    const ms = performance.now() - a + (startup.length === 0 ? applyMs : 0);
    programs += (work.programs ?? 0) + renderer.info.programs.length - before;
    uploads += work.uploadBytes ?? 0;
    startup.push({ ms, renderPrograms: renderer.info.programs.length - before, prepare: work });
    if (done || startup.length > 3000) break;
    await nextFrame();
  }
  const startupMs = performance.now() - t0;
  // The grass the first view needs, placed by the workers.
  let settleFrames = 0;
  const s0 = performance.now();
  while ((mirror.grass.work.pending > 0 || settleFrames === 0) && settleFrames < 600) {
    await mirror.grass.settled();
    mirror.prepare(lighting, camera, H);
    lighting.render(renderer, view, camera);
    await nextFrame();
    settleFrames++;
  }
  const settleMs = performance.now() - s0;

  // As the wasm hands them over: JSON text and bytes.
  const texts = frames.map((f) => JSON.stringify(f.commands));
  const samples = { steady: [], streaming: [], all: [] };
  let previous = await nextFrame();
  for (const [i, f] of frames.entries()) {
    const stamp = await nextFrame();
    const a = performance.now();
    const work = mirror.apply({ commands: texts[i], data: data.subarray(f.offset, f.offset + f.length) });
    const b = performance.now();
    aim();
    const prepared = mirror.prepare(lighting, camera, H);
    renderer.info.reset();
    const c = performance.now();
    const before = renderer.info.programs.length;
    lighting.render(renderer, view, camera);
    const d = performance.now();
    const g = mirror.grass.work;
    const sample = {
      apply: b - a,
      prepare: c - b,
      grass: g.ms,
      render: d - c,
      total: d - a,
      interval: stamp - previous,
      rows: work.rows,
      blades: g.blades.near + g.blades.far,
      pending: prepared.pending ?? 0,
      uploadBytes: prepared.uploadBytes ?? 0,
      renderPrograms: renderer.info.programs.length - before,
      calls: renderer.info.render.calls,
    };
    previous = stamp;
    (f.streams ? samples.streaming : samples.steady).push(sample);
    samples.all.push(sample);
  }
  const stats = (list, key) => {
    const v = list.map((s) => s[key]).sort((x, y) => x - y);
    const at = (q) => v[Math.min(v.length - 1, Math.floor(q * v.length))];
    return { p50: at(0.5), p95: at(0.95), max: v[v.length - 1] };
  };
  const summary = (list) =>
    Object.fromEntries(['apply', 'prepare', 'grass', 'render', 'total', 'interval', 'blades', 'calls', 'rows', 'pending', 'uploadBytes'].map((k) => [k, stats(list, k)]));
  const over = (list, key, ms) => list.filter((s) => s[key] > ms).length;
  window.result = {
    adapter,
    parallel,
    hold,
    budgetMiB: hold ? (budgetMiB ? Number(budgetMiB) : 16) : null,
    batches: mirror.batchCount,
    startup: {
      ms: startupMs,
      frames: startup.length,
      worstFrameMs: Math.max(...startup.map((s) => s.ms)),
      firstFrameMs: startup[0].ms,
      over50: over(startup, 'ms', 50),
      programs,
      renderPrograms: startup.reduce((n, s) => n + s.renderPrograms, 0),
      uploadBytes: uploads,
      mirroredBytes: firstWork.uploadBytes,
      applyMs,
      // Its first frames: the frame's milliseconds (the first's with the apply), and the prepare's.
      firstFrames: startup.slice(0, 4).map((s) => ({ ms: s.ms, prepareMs: s.prepare.ms ?? null, programs: s.prepare.programs ?? null, uploadBytes: s.prepare.uploadBytes ?? null })),
    },
    settle: { ms: settleMs, frames: settleFrames },
    workers: mirror.grass.work.workers,
    frames: {
      count: samples.all.length,
      worstMs: Math.max(...samples.all.map((s) => s.total)),
      over50: over(samples.all, 'total', 50),
      intervalOver50: over(samples.all, 'interval', 50),
      renderPrograms: samples.all.reduce((n, s) => n + s.renderPrograms, 0),
      // The slowest, in their steps.
      slowest: samples.all
        .map((s, i) => ({ frame: i + 1, total: s.total, apply: s.apply, prepare: s.prepare, render: s.render, uploadBytes: s.uploadBytes, renderPrograms: s.renderPrograms }))
        .sort((x, y) => y.total - x.total)
        .slice(0, 4),
    },
    steady: { frames: samples.steady.length, ...summary(samples.steady) },
    streaming: { frames: samples.streaming.length, ...summary(samples.streaming) },
    all: summary(samples.all),
    error: gl.getError(),
  };
</script>`;

const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (path === '/') return res.writeHead(200, { 'content-type': 'text/html' }).end(page);
  const file = path.startsWith('/bench/') ? join(dir, path.slice(7)) : join(root, path);
  if (!file.startsWith(root) && !file.startsWith(dir)) return res.writeHead(403).end();
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' }).end(body);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({
  headless: true,
  args: ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native'],
});
const tab = await browser.newPage();
const errors = [];
tab.on('pageerror', (e) => {
  errors.push(e.message);
  console.error(`pageerror: ${e.message}`);
});
tab.on('console', (m) => (m.type() === 'error' ? errors.push(m.text()) : console.error(m.text())));
const o = encodeURIComponent(JSON.stringify({ hold, budgetMiB: budgetMiB ?? null }));
await tab.goto(`http://127.0.0.1:${server.address().port}/?o=${o}`, { waitUntil: 'commit' });
const result = await Promise.race([
  tab.waitForFunction(() => window.result, null, { timeout: 900_000, polling: 500 }).then((r) => r.jsonValue()),
  new Promise((_, reject) => tab.on('pageerror', (e) => reject(e))),
]);
await browser.close();
server.close();
if (errors.length) console.error(errors.join('\n'));
console.log(JSON.stringify(result));
process.exit(errors.length || result.error ? 1 : 0);
