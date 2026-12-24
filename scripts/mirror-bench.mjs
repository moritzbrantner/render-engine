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
// intervals. Inside `prepare` and `Lighting.render` it times the GL calls the main thread can wait
// in (#564): buffer uploads (vertex, index and instance buffers) and program work (compiles,
// links, and the first use that reads a link's log, uniforms and blocks), per frame and per call;
// and over the flight the GL buffers created and deleted and the bytes bufferData sent (#571).
//
//   cargo run --release --example mirror_bench -- target/mirror-bench 2400 [inf]
//   bash scripts/gpu-timing.sh run -- node scripts/mirror-bench.mjs target/mirror-bench [--hold | --direct] [--budget <MiB>] [--dist <dir>] [--shot <png>]
//
// `--hold` gives the mirror the renderer (#558: batches held until compiled and uploaded within
// the budget, default `MIRROR_UPLOAD_BUDGET`); without it every batch draws from the frame that
// made it. `--dist` serves another build of three-lighting (an A/B's other side) without building
// this checkout's. `--profile <file>` records a CPU profile of the flight (a `.cpuprofile`, which
// slows the frames: not for timing) and reports the main thread's milliseconds inside `prepare`
// by function (#569).
//
// `--direct` draws the same frames without a mirror, three-lighting's objects kept by hand
// (`packages/three-lighting/fixtures/direct-world.js`, #551): what the mirror's JavaScript and
// uploads cost is the difference to a run without `--hold`, which like it draws every batch at
// once. `--shot` writes the last frame, its grass placed, to compare the lanes' images.
// Evidence, not a gate. Time it under the lease (#349); it takes the GPU.
import { createServer } from 'node:http';
import { readFile, writeFile } from 'node:fs/promises';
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
// Another build of three-lighting to serve in place of this checkout's (an A/B run's other side).
const distDir = flag('--dist');
const profilePath = flag('--profile');
const shotPath = flag('--shot');
const hold = args.includes('--hold');
const direct = args.includes('--direct');
if (hold && direct) throw new Error('--direct draws every batch at once: it has nothing to --hold');
// Times every GL call (#575), to find the longest of the flight wherever it is: slows the frames.
const trace = args.includes('--trace');
const dir = resolve(args.find((a) => !a.startsWith('--')) ?? 'target/mirror-bench');
if (!distDir) buildThreeLighting();
const dist = distDir ? resolve(distDir) : null;

const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.ktx2': 'application/octet-stream', '.bin': 'application/octet-stream' };
const page = String.raw`<!doctype html>
<canvas id="c" width="1280" height="720"></canvas>
<script type="importmap">{ "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';
  import { DirectWorld, decode } from '/packages/three-lighting/fixtures/direct-world.js';
  const { hold, direct, budgetMiB, profile, trace, shot } = JSON.parse(new URLSearchParams(location.search).get('o'));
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
  // Where the main thread waits in the GL (#564): vertex, index and instance buffer uploads (not
  // uniform blocks), and program work (compiles, links, and the first use that reads a link's
  // log, uniforms and blocks), each timed and counted.
  // And vertex array work (#569): creating, deleting and setting up vertex arrays.
  // And buffer objects (#571): created and deleted, and the bytes bufferData sent (a buffer's
  // whole store, as three uploads a new one).
  // And programs linked (#575): over the flight, where (in prepare, in the render or between
  // frames, where three-lighting gives a new program its first use), and how long the first uses
  // and lookups that wait for a link took there.
  const glWork = { bufferMs: 0, bufferBytes: 0, bufferCalls: 0, programMs: 0, programCalls: 0, vertexArrayMs: 0, vertexArrayCalls: 0, vertexArraysCreated: 0, buffersCreated: 0, buffersDeleted: 0, bufferDataBytes: 0, links: 0, textureMs: 0, textureBytes: 0 };
  // Per GL call inside Lighting.render, over the startup and over the flight: milliseconds and calls.
  let inRender = false;
  let inPrepare = false;
  let phase = "startup";
  let flightFrame = 0;
  const renderCalls = { startup: {}, flight: {} };
  // The flight's longest GL calls (#575; every call with --trace, the wrapped ones otherwise):
  // the call, its milliseconds, where and in which frame.
  const longest = [];
  const keepLongest = (name, ms) => {
    if (phase !== 'flight' || ms < 2 || (longest.length >= 12 && ms <= longest[longest.length - 1].ms)) return;
    longest.push({ name, ms, where: inPrepare ? 'prepare' : inRender ? 'render' : 'between', frame: flightFrame });
    longest.sort((x, y) => y.ms - x.ms);
    longest.length = Math.min(longest.length, 12);
  };
  const wrap = (name, account) => {
    const original = gl[name].bind(gl);
    gl[name] = (...a) => {
      const t = performance.now();
      try {
        return original(...a);
      } finally {
        const ms = performance.now() - t;
        account(ms, a);
        keepLongest(name, ms);
        if (inRender) {
          const c = (renderCalls[phase][name] ??= [0, 0]);
          c[0] += ms;
          c[1]++;
        }
      }
    };
  };
  for (const name of ['bufferData', 'bufferSubData']) {
    wrap(name, (ms, a) => {
      if (a[0] !== gl.ARRAY_BUFFER && a[0] !== gl.ELEMENT_ARRAY_BUFFER) return;
      glWork.bufferMs += ms;
      glWork.bufferCalls++;
      const view = a.find((x) => ArrayBuffer.isView(x));
      // bufferSubData(target, offset, data, srcOffset, length): length elements.
      const bytes = name === 'bufferSubData' && a.length >= 5 ? a[4] * view.BYTES_PER_ELEMENT : view ? view.byteLength : 0;
      glWork.bufferBytes += bytes;
      if (name === 'bufferData') glWork.bufferDataBytes += bytes;
    });
  }
  // And texels sent (#551): textures' levels, not render targets' empty stores.
  const textureCalls = ['texImage2D', 'texSubImage2D', 'texSubImage3D', 'compressedTexImage2D', 'compressedTexSubImage2D', 'compressedTexSubImage3D'];
  for (const name of textureCalls) {
    wrap(name, (ms, a) => {
      const view = a.find((x) => ArrayBuffer.isView(x));
      if (!view) return;
      glWork.textureMs += ms;
      glWork.textureBytes += view.byteLength;
    });
  }
  wrap('createBuffer', () => glWork.buffersCreated++);
  wrap('deleteBuffer', () => glWork.buffersDeleted++);
  const programCalls = ['compileShader', 'linkProgram', 'getShaderParameter', 'getProgramParameter', 'getShaderInfoLog', 'getProgramInfoLog', 'getUniformBlockIndex', 'getActiveUniform', 'getActiveAttrib', 'getUniformLocation', 'getAttribLocation'];
  for (const name of programCalls) {
    wrap(name, (ms) => {
      glWork.programMs += ms;
      glWork.programCalls++;
      if (name === 'linkProgram') glWork.links++;
    });
  }
  for (const name of ['createVertexArray', 'deleteVertexArray', 'vertexAttribPointer', 'vertexAttribIPointer', 'vertexAttribDivisor', 'enableVertexAttribArray', 'disableVertexAttribArray']) {
    wrap(name, (ms) => {
      glWork.vertexArrayMs += ms;
      glWork.vertexArrayCalls++;
      if (name === 'createVertexArray') glWork.vertexArraysCreated++;
    });
  }
  if (trace) {
    // Every other call of the context, timed for the longest calls alone.
    const wrapped = new Set([...textureCalls, 'bufferData', 'bufferSubData', 'createBuffer', 'deleteBuffer', ...programCalls, 'createVertexArray', 'deleteVertexArray', 'vertexAttribPointer', 'vertexAttribIPointer', 'vertexAttribDivisor', 'enableVertexAttribArray', 'disableVertexAttribArray']);
    for (const name of Object.getOwnPropertyNames(WebGL2RenderingContext.prototype)) {
      if (wrapped.has(name) || name === 'constructor') continue;
      const d = Object.getOwnPropertyDescriptor(WebGL2RenderingContext.prototype, name);
      if (typeof d.value === 'function') wrap(name, () => {});
    }
  }
  const glSince = (from) => Object.fromEntries(Object.entries(glWork).map(([k, v]) => [k, v - from[k]]));
  const luts = await loadToneMappingLuts();
  const view = new THREE.Scene();
  const options = hold ? { renderer, ...(budgetMiB ? { uploadBudget: Number(budgetMiB) * 1024 * 1024 } : {}) } : {};
  const mirror = direct ? new DirectWorld() : new WorldMirror(options);
  // What the page has at hand each frame: the wasm's changes, or without a mirror its own arrays
  // (made outside the measured frame).
  const input = (changes) => (direct ? decode(changes) : changes);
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
  const firstInput = input(first);
  await nextFrame();
  const startupFrom = { ...glWork };
  const t0 = performance.now();
  const firstWork = mirror.apply(firstInput);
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
    const r0 = performance.now();
    const g1 = { ...glWork };
    inRender = true;
    lighting.render(renderer, view, camera);
    inRender = false;
    const renderMs = performance.now() - r0;
    const renderGl = glSince(g1);
    const done = mirror.pending === 0;
    if (done) gl.finish();
    const ms = performance.now() - a + (startup.length === 0 ? applyMs : 0);
    programs += (work.programs ?? 0) + renderer.info.programs.length - before;
    uploads += work.uploadBytes ?? 0;
    startup.push({ ms, renderMs, renderGl, renderPrograms: renderer.info.programs.length - before, prepare: work });
    if (done || startup.length > 3000) break;
    await nextFrame();
  }
  const startupMs = performance.now() - t0;
  const startupGl = glSince(startupFrom);
  // The grass the first view needs, placed by the workers.
  let settleFrames = 0;
  const s0 = performance.now();
  while ((mirror.grass.work.pending > 0 || settleFrames === 0) && settleFrames < 600) {
    await mirror.grass.settled();
    mirror.prepare(lighting, camera, H);
    inRender = true;
    lighting.render(renderer, view, camera);
    inRender = false;
    await nextFrame();
    settleFrames++;
  }
  const settleMs = performance.now() - s0;

  // As the wasm hands them over: JSON text and bytes.
  phase = "flight";
  const texts = frames.map((f) => JSON.stringify(f.commands));
  const samples = { steady: [], streaming: [], all: [] };
  // The frames' GPU time (#560), read once the flight is over; 0 without the extension.
  const timer = gl.getExtension("EXT_disjoint_timer_query_webgl2");
  const queries = [];
  if (profile) await window.profileMark('start');
  // The flight's GL work in all, apply included (#571: buffers deleted as batches drop).
  const flightGl = { ...glWork };
  let previous = await nextFrame();
  // GL work between frames (#575): since the last render, in the tasks before this frame.
  let lastEnd = { ...glWork };
  for (const [i, f] of frames.entries()) {
    flightFrame = i;
    const stamp = await nextFrame();
    flightFrame = i + 1;
    const betweenGl = glSince(lastEnd);
    const edits = input({ commands: texts[i], data: data.subarray(f.offset, f.offset + f.length) });
    const a = performance.now();
    const work = mirror.apply(edits);
    const b = performance.now();
    aim();
    const g0 = { ...glWork };
    inPrepare = true;
    const prepared = mirror.prepare(lighting, camera, H);
    inPrepare = false;
    renderer.info.reset();
    const c = performance.now();
    const before = renderer.info.programs.length;
    const g1 = { ...glWork };
    inRender = true;
    const query = timer && gl.createQuery();
    if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
    lighting.render(renderer, view, camera);
    if (query) gl.endQuery(timer.TIME_ELAPSED_EXT);
    queries.push(query);
    inRender = false;
    const d = performance.now();
    const prepareGl = glSince(g0);
    const renderGl = glSince(g1);
    for (const k of Object.keys(prepareGl)) prepareGl[k] -= renderGl[k];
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
      triangles: renderer.info.render.triangles,
      gpu: 0,
      renderBufferMs: renderGl.bufferMs,
      renderBufferBytes: renderGl.bufferBytes,
      renderBufferCalls: renderGl.bufferCalls,
      renderBuffersCreated: renderGl.buffersCreated,
      renderBufferDataBytes: renderGl.bufferDataBytes,
      prepareBuffersCreated: prepareGl.buffersCreated,
      prepareBufferDataBytes: prepareGl.bufferDataBytes,
      buffersDeleted: prepareGl.buffersDeleted + renderGl.buffersDeleted,
      renderProgramMs: renderGl.programMs,
      prepareBufferMs: prepareGl.bufferMs,
      prepareBufferBytes: prepareGl.bufferBytes,
      prepareProgramMs: prepareGl.programMs,
      prepareBufferCalls: prepareGl.bufferCalls,
      prepareVertexArrayMs: prepareGl.vertexArrayMs,
      prepareVertexArrayCalls: prepareGl.vertexArrayCalls,
      // Geometries whose buffers prepare uploaded (#569; a build before it counts none, but drew
      // one stand-in for each, each creating a vertex array: prepareVertexArraysCreated).
      uploads: prepared.uploads ?? 0,
      prepareVertexArraysCreated: prepareGl.vertexArraysCreated,
      // Programs linked (#575) in prepare, in the render and between frames, and the program
      // work between frames (first uses waiting for links).
      prepareLinks: prepareGl.links,
      renderLinks: renderGl.links,
      betweenLinks: betweenGl.links,
      betweenProgramMs: betweenGl.programMs,
    };
    lastEnd = { ...glWork };
    previous = stamp;
    (f.streams ? samples.streaming : samples.steady).push(sample);
    samples.all.push(sample);
  }
  const flightGlWork = glSince(flightGl);
  if (profile) await window.profileMark('stop');
  let image = null;
  if (shot) {
    // The last frame again, once its grass is placed and nothing is held.
    do {
      await mirror.grass.settled();
      mirror.prepare(lighting, camera, H);
      await nextFrame();
    } while (mirror.grass.work.pending > 0 || mirror.pending > 0);
    lighting.render(renderer, view, camera);
    image = renderer.domElement.toDataURL('image/png');
  }
  if (timer) {
    while (!gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE)) await new Promise((r) => setTimeout(r, 10));
    queries.forEach((q, i) => (samples.all[i].gpu = gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6));
  }
  const stats = (list, key) => {
    const v = list.map((s) => s[key]).sort((x, y) => x - y);
    const at = (q) => v[Math.min(v.length - 1, Math.floor(q * v.length))];
    return { p50: at(0.5), p95: at(0.95), max: v[v.length - 1], mean: v.reduce((n, x) => n + x, 0) / v.length };
  };
  const summary = (list) =>
    Object.fromEntries(['apply', 'prepare', 'grass', 'render', 'total', 'interval', 'gpu', 'blades', 'calls', 'triangles', 'rows', 'pending', 'uploadBytes', 'renderBufferMs', 'renderBufferBytes', 'renderProgramMs', 'prepareBufferMs', 'prepareProgramMs', 'prepareBufferCalls', 'prepareVertexArrayMs', 'uploads', 'prepareVertexArraysCreated'].map((k) => [k, stats(list, k)]));
  const over = (list, key, ms) => list.filter((s) => s[key] > ms).length;
  const sum = (list, key) => list.reduce((n, s) => n + s[key], 0);
  window.result = {
    adapter,
    parallel,
    lane: direct ? 'direct' : hold ? 'held' : 'mirror',
    image,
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
      // Every GL call of the startup by kind, wherever it ran (#551).
      gl: startupGl,
      // Its first frames: the frame's milliseconds (the first's with the apply), and the prepare's.
      firstFrames: startup.slice(0, 4).map((s) => ({ ms: s.ms, prepareMs: s.prepare.ms ?? null, programs: s.prepare.programs ?? null, uploadBytes: s.prepare.uploadBytes ?? null })),
      // Inside Lighting.render: buffer uploads and program work, over the startup's frames.
      render: {
        ms: startup.reduce((n, s) => n + s.renderMs, 0),
        bufferMs: startup.reduce((n, s) => n + s.renderGl.bufferMs, 0),
        bufferBytes: startup.reduce((n, s) => n + s.renderGl.bufferBytes, 0),
        programMs: startup.reduce((n, s) => n + s.renderGl.programMs, 0),
        worstPrepareMs: Math.max(...startup.map((s) => s.prepare.ms ?? 0)),
      },
    },
    settle: { ms: settleMs, frames: settleFrames },
    workers: mirror.grass.work.workers,
    frames: {
      count: samples.all.length,
      worstMs: Math.max(...samples.all.map((s) => s.total)),
      over50: over(samples.all, 'total', 50),
      intervalOver50: over(samples.all, 'interval', 50),
      renderPrograms: samples.all.reduce((n, s) => n + s.renderPrograms, 0),
      // Over the flight, inside Lighting.render and inside prepare: buffer uploads (vertex,
      // index and instance buffers) and program work, in milliseconds and bytes.
      renderBufferMs: sum(samples.all, 'renderBufferMs'),
      renderBufferBytes: sum(samples.all, 'renderBufferBytes'),
      renderBufferCalls: sum(samples.all, 'renderBufferCalls'),
      // Buffer objects (#571): created in prepare and in Lighting.render, bufferData's bytes in
      // each, deleted in either; and the render frames over 50 ms.
      renderBuffersCreated: sum(samples.all, 'renderBuffersCreated'),
      renderBufferDataBytes: sum(samples.all, 'renderBufferDataBytes'),
      prepareBuffersCreated: sum(samples.all, 'prepareBuffersCreated'),
      prepareBufferDataBytes: sum(samples.all, 'prepareBufferDataBytes'),
      buffersDeleted: sum(samples.all, 'buffersDeleted'),
      gl: flightGlWork,
      renderOver50: over(samples.all, 'render', 50),
      applyMs: sum(samples.all, 'apply'),
      renderProgramMs: sum(samples.all, 'renderProgramMs'),
      prepareBufferMs: sum(samples.all, 'prepareBufferMs'),
      prepareBufferBytes: sum(samples.all, 'prepareBufferBytes'),
      prepareProgramMs: sum(samples.all, 'prepareProgramMs'),
      prepareMs: sum(samples.all, 'prepare'),
      renderMs: sum(samples.all, 'render'),
      prepareBufferCalls: sum(samples.all, 'prepareBufferCalls'),
      prepareVertexArrayMs: sum(samples.all, 'prepareVertexArrayMs'),
      prepareVertexArrayCalls: sum(samples.all, 'prepareVertexArrayCalls'),
      prepareVertexArraysCreated: sum(samples.all, 'prepareVertexArraysCreated'),
      uploads: sum(samples.all, 'uploads'),
      // Frames whose prepare uploaded anything.
      uploadFrames: samples.all.filter((s) => s.uploadBytes > 0).length,
      // Programs linked over the flight (#575): in prepare, in the render, between frames; the
      // program work between frames (first uses waiting for links) and the frames whose
      // interval held a link; the slowest prepare with its bytes, and the most bytes one sent.
      links: { prepare: sum(samples.all, 'prepareLinks'), render: sum(samples.all, 'renderLinks'), between: sum(samples.all, 'betweenLinks') },
      betweenProgramMs: sum(samples.all, 'betweenProgramMs'),
      linkFrames: samples.all.map((s, i) => [i + 1, s.prepareLinks + s.renderLinks + s.betweenLinks, Math.round(s.interval), Math.round(s.betweenProgramMs)]).filter((x) => x[1] > 0),
      slowestPrepare: (() => {
        const i = samples.all.reduce((m, s, k) => (s.prepare > samples.all[m].prepare ? k : m), 0);
        return { frame: i + 1, ms: samples.all[i].prepare, uploadBytes: samples.all[i].uploadBytes };
      })(),
      mostUploadBytes: (() => {
        const i = samples.all.reduce((m, s, k) => (s.uploadBytes > samples.all[m].uploadBytes ? k : m), 0);
        return { frame: i + 1, uploadBytes: samples.all[i].uploadBytes, prepareMs: samples.all[i].prepare };
      })(),
      prepareOver50: over(samples.all, 'prepare', 50),
      worstIntervalMs: Math.max(...samples.all.map((s) => s.interval)),
      longest,
      // The slowest, in their steps.
      slowest: samples.all
        .map((s, i) => ({
          frame: i + 1,
          total: s.total,
          apply: s.apply,
          prepare: s.prepare,
          render: s.render,
          uploadBytes: s.uploadBytes,
          renderPrograms: s.renderPrograms,
          renderBufferMs: s.renderBufferMs,
          renderBufferBytes: s.renderBufferBytes,
          renderProgramMs: s.renderProgramMs,
          prepareBufferMs: s.prepareBufferMs,
          prepareProgramMs: s.prepareProgramMs,
        }))
        .sort((x, y) => y.total - x.total)
        .slice(0, 6),
    },
    steady: { frames: samples.steady.length, ...summary(samples.steady) },
    streaming: { frames: samples.streaming.length, ...summary(samples.streaming) },
    all: summary(samples.all),
    renderCalls,
    error: gl.getError(),
  };
</script>`;

// Cross-origin isolation: performance.now() steps by 5 µs instead of 100.
const isolated = { 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' };
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (path === '/') return res.writeHead(200, { 'content-type': 'text/html', ...isolated }).end(page);
  const distPrefix = '/packages/three-lighting/dist/';
  const file = path.startsWith('/bench/')
    ? join(dir, path.slice(7))
    : dist && path.startsWith(distPrefix)
      ? join(dist, path.slice(distPrefix.length))
      : join(root, path);
  if (!file.startsWith(root) && !file.startsWith(dir) && !(dist && file.startsWith(dist))) return res.writeHead(403).end();
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream', ...isolated }).end(body);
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
// The flight's CPU profile (#569): started and stopped by the page around the flight.
let cpuProfile = null;
if (profilePath) {
  const cdp = await tab.context().newCDPSession(tab);
  await cdp.send('Profiler.enable');
  await cdp.send('Profiler.setSamplingInterval', { interval: 200 });
  await tab.exposeFunction('profileMark', async (mark) => {
    if (mark === 'start') await cdp.send('Profiler.start');
    else cpuProfile = (await cdp.send('Profiler.stop')).profile;
  });
}
const o = encodeURIComponent(JSON.stringify({ hold, direct, budgetMiB: budgetMiB ?? null, profile: Boolean(profilePath), trace, shot: Boolean(shotPath) }));
await tab.goto(`http://127.0.0.1:${server.address().port}/?o=${o}`, { waitUntil: 'commit' });
const result = await Promise.race([
  tab.waitForFunction(() => window.result, null, { timeout: 900_000, polling: 500 }).then((r) => r.jsonValue()),
  new Promise((_, reject) => tab.on('pageerror', (e) => reject(e))),
]);
if (result.image) await writeFile(shotPath, Buffer.from(result.image.split(',')[1], 'base64'));
delete result.image;
if (cpuProfile) {
  await writeFile(profilePath, JSON.stringify(cpuProfile));
  result.profile = prepareProfile(cpuProfile);
}

/**
 * The milliseconds of the profile's samples inside `WorldMirror.prepare`, in all, and by function
 * beneath it: inclusive (each function once a sample) and self, the 25 largest inclusive.
 */
function prepareProfile({ nodes, samples, timeDeltas }) {
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const parent = new Map();
  for (const n of nodes) for (const c of n.children ?? []) parent.set(c, n.id);
  const name = (n) => `${n.callFrame.functionName || '(anonymous)'} ${n.callFrame.url.split('/').pop()}:${n.callFrame.lineNumber + 1}`;
  const isPrepare = (n) => n.callFrame.functionName === 'prepare' && n.callFrame.url.endsWith('world-mirror.js');
  const inclusive = new Map();
  const self = new Map();
  let prepareMs = 0;
  let totalMs = 0;
  // Anywhere in the flight (#571): the frame's steps and three's buffer and binding-state work.
  const focusNames = ['apply', 'prepare', 'render', 'createBuffer', 'updateBuffer', 'releaseStatesOfObject', 'releaseStatesOfGeometry', 'bufferData', 'bufferSubData'];
  const focus = new Map();
  samples.forEach((id, i) => {
    const ms = (timeDeltas[i] ?? 0) / 1000;
    totalMs += ms;
    const stack = [];
    for (let at = id; at !== undefined; at = parent.get(at)) stack.push(byId.get(at));
    const named = new Set(stack.map((n) => `${n.callFrame.functionName} ${n.callFrame.url.split('/').pop()}`));
    // Each once a sample, keyed by name and file (three's `render` and Lighting's differ).
    for (const key of named) if (focusNames.includes(key.split(' ')[0])) focus.set(key, (focus.get(key) ?? 0) + ms);
    const top = stack.findLastIndex(isPrepare);
    if (top < 0) return;
    prepareMs += ms;
    const seen = new Set();
    for (const n of stack.slice(0, top + 1)) {
      const key = name(n);
      if (seen.has(key)) continue;
      seen.add(key);
      inclusive.set(key, (inclusive.get(key) ?? 0) + ms);
    }
    const leaf = name(stack[0]);
    self.set(leaf, (self.get(leaf) ?? 0) + ms);
  });
  const round = (ms) => Math.round(ms * 10) / 10;
  const functions = [...inclusive]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 25)
    .map(([fn, ms]) => ({ fn, inclusiveMs: round(ms), selfMs: round(self.get(fn) ?? 0) }));
  const anywhere = Object.fromEntries([...focus].sort((a, b) => b[1] - a[1]).map(([fn, ms]) => [fn, round(ms)]));
  return { totalMs: round(totalMs), prepareMs: round(prepareMs), anywhere, functions };
}
await browser.close();
server.close();
if (errors.length) console.error(errors.join('\n'));
console.log(JSON.stringify(result));
process.exit(errors.length || result.error ? 1 : 0);
