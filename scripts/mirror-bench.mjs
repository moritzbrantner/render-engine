// The WebGL 2 lane's per-frame JavaScript at worldgen's scale (render-engine#551, slices 2 and 4):
// replays `examples/mirror_bench`'s mirrored frames (about 38 000 retained instances in 7 × 7
// streaming 64 m chunks, a three-species grass field on each, sky, sun shadows, wind and cloud
// shadows) in headless Chromium's WebGL 2 on the GPU (ANGLE on Vulkan), as a page's frame loop
// runs them: `WorldMirror.apply`, `WorldMirror.prepare` (the scene and view settings onto
// `Lighting`, the grass field's update) and `Lighting.render`, one per animation frame at
// 1280 × 720. Reports per kind of frame (steady: the scene alone; streaming: a column of chunks
// out and in) the main thread's milliseconds of each step, and the first frame's.
//
//   cargo run --release --example mirror_bench -- target/mirror-bench 1300
//   bash scripts/gpu-timing.sh run -- node scripts/mirror-bench.mjs target/mirror-bench
//
// Evidence, not a gate. Time it under the lease (#349); it takes the GPU.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, resolve } from 'node:path';
import { chromium } from 'playwright';
import { buildThreeLighting } from '../packages/three-lighting/build.mjs';

const root = resolve(import.meta.dirname, '..');
const dir = resolve(process.argv[2] ?? 'target/mirror-bench');
buildThreeLighting();

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.ktx2': 'application/octet-stream', '.bin': 'application/octet-stream' };
const page = String.raw`<!doctype html>
<canvas id="c" width="1280" height="720"></canvas>
<script type="importmap">{ "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';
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
  const luts = await loadToneMappingLuts();
  const view = new THREE.Scene();
  const mirror = new WorldMirror();
  view.add(mirror.root);
  const camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 2000);
  const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

  // The first frame: everything crosses; programs compile on the first render.
  const t0 = performance.now();
  const firstWork = mirror.apply(first);
  const t1 = performance.now();
  const lighting = new Lighting(luts, sceneLightingOptions(mirror.scene));
  sceneCamera(camera, mirror.scene, W / H);
  camera.far = 2000;
  camera.updateProjectionMatrix();
  mirror.prepare(lighting, camera, H);
  const t2 = performance.now();
  lighting.render(renderer, view, camera);
  gl.finish();
  const t3 = performance.now();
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
  const samples = { steady: [], streaming: [] };
  for (const [i, f] of frames.entries()) {
    await nextFrame();
    const a = performance.now();
    const work = mirror.apply({ commands: texts[i], data: data.subarray(f.offset, f.offset + f.length) });
    const b = performance.now();
    sceneCamera(camera, mirror.scene, W / H);
    camera.far = 2000;
    camera.updateProjectionMatrix();
    mirror.prepare(lighting, camera, H);
    renderer.info.reset();
    const c = performance.now();
    lighting.render(renderer, view, camera);
    const d = performance.now();
    const g = mirror.grass.work;
    (f.streams ? samples.streaming : samples.steady).push({
      apply: b - a,
      prepare: c - b,
      grass: g.ms,
      render: d - c,
      total: d - a,
      rows: work.rows,
      blades: g.blades.near + g.blades.far,
      pending: g.pending,
      calls: renderer.info.render.calls,
    });
  }
  const stats = (list, key) => {
    const v = list.map((s) => s[key]).sort((x, y) => x - y);
    const at = (q) => v[Math.min(v.length - 1, Math.floor(q * v.length))];
    return { p50: at(0.5), p95: at(0.95), max: v[v.length - 1] };
  };
  const summary = (list) =>
    Object.fromEntries(['apply', 'prepare', 'grass', 'render', 'total', 'blades', 'calls', 'rows', 'pending'].map((k) => [k, stats(list, k)]));
  window.result = {
    adapter,
    batches: mirror.batchCount,
    first: { applyMs: t1 - t0, prepareMs: t2 - t1, renderMs: t3 - t2, uploadBytes: firstWork.uploadBytes, commands: firstWork.commands, settleMs, settleFrames },
    workers: mirror.grass.work.workers,
    steady: { frames: samples.steady.length, ...summary(samples.steady) },
    streaming: { frames: samples.streaming.length, ...summary(samples.streaming) },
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
await tab.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'commit' });
const result = await Promise.race([
  tab.waitForFunction(() => window.result, null, { timeout: 600_000, polling: 500 }).then((r) => r.jsonValue()),
  new Promise((_, reject) => tab.on('pageerror', (e) => reject(e))),
]);
await browser.close();
server.close();
if (errors.length) console.error(errors.join('\n'));
console.log(JSON.stringify(result));
process.exit(errors.length || result.error ? 1 : 0);
