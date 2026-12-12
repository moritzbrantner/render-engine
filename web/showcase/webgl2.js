// The showcase's WebGL 2 lane (render-engine#551): the same wasm builds the same shooter frames
// into a mirrored World (`ShooterMirror`, `fixture::build` as on WebGPU), and three-lighting draws
// it: each frame the page applies the world's changes to a `WorldMirror` and the frame's Scene to
// `Lighting`, then renders. No per-lane scene code: the page keeps the loop, the canvas and the UI.
//
// `time(width, height, frames)` measures the lane offscreen against the same content composed with
// three-lighting directly (`packages/three-lighting/fixtures/direct-scene.js`): per frame the
// JavaScript and wasm work on the main thread and the GPU time (EXT_disjoint_timer_query_webgl2),
// and the first frame's upload (geometry, textures, instance buffers) with its programs compiled
// beforehand.
import * as THREE from 'three';
import { Lighting, loadToneMappingLuts } from '../../packages/three-lighting/dist/index.js';
import { WorldMirror, applyScene, sceneCamera, sceneLightingOptions } from '../../packages/three-lighting/dist/world-mirror.js';
import { directScene } from '../../packages/three-lighting/fixtures/direct-scene.js';

const ROLLING = 120;

/** Starts the lane on `canvas` with the shooter frames `names[i]` → `frames[i]`. */
export async function startWebGl2(canvas, wasm, names, frames) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance' });
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const adapter = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const luts = await loadToneMappingLuts();
  const source = new wasm.ShooterMirror(names, frames);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 1000);
  let view = new THREE.Scene();
  let mirror = new WorldMirror();
  view.add(mirror.root);
  let lighting = null;
  let last = performance.now();
  let running = true;
  let drawn = 0;
  let firstFrameAt = null;
  const rolling = [];
  const ratio = () => Math.min(devicePixelRatio, 2);

  /** One frame into `target` (the canvas when null) at `width` × `height`. */
  const step = (dt, width, height, target = null) => {
    const t0 = performance.now();
    const changes = source.frame(dt, width / height);
    const t1 = performance.now();
    if (changes.rebuilt) {
      mirror.dispose();
      view = new THREE.Scene();
      mirror = new WorldMirror();
      view.add(mirror.root);
    }
    const applied = mirror.apply(changes);
    const t2 = performance.now();
    const scene = JSON.parse(changes.scene);
    lighting ??= new Lighting(luts, sceneLightingOptions(scene));
    applyScene(lighting, scene);
    sceneCamera(camera, scene, width / height);
    const t3 = performance.now();
    lighting.render(renderer, view, camera, target, width, height);
    const t4 = performance.now();
    return { wasmMs: t1 - t0, applyMs: t2 - t1, sceneMs: t3 - t2, renderMs: t4 - t3, applied, work: changes.work };
  };

  const resize = () => {
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio()));
    const h = Math.max(1, Math.round(canvas.clientHeight * ratio()));
    if (canvas.width !== w || canvas.height !== h) renderer.setSize(w, h, false);
    return [w, h];
  };

  const loop = (now) => {
    if (!running) return;
    const dt = now - last;
    last = now;
    const [w, h] = resize();
    const s = step(dt, w, h);
    if (rolling.length === ROLLING) rolling.shift();
    rolling.push([dt, s.wasmMs, s.applyMs, s.sceneMs, s.renderMs]);
    drawn++;
    firstFrameAt ??= performance.now();
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);

  const mean = (i) => rolling.reduce((n, r) => n + r[i], 0) / Math.max(1, rolling.length);
  return {
    select: (i) => source.select(i),
    set_view: (v) => source.set_view(v),
    lose_device: () => {},
    generation: () => 1,
    stop: () => {
      running = false;
    },
    render_now: () => {
      const [w, h] = resize();
      step(0, w, h);
      return true;
    },
    stats: () =>
      JSON.stringify({
        ...JSON.parse(source.stats()),
        backend: 'webgl2',
        adapter,
        width: canvas.width,
        height: canvas.height,
        frameIntervalMs: mean(0),
        wasmMs: mean(1),
        applyMs: mean(2),
        sceneMs: mean(3),
        renderMs: mean(4),
        drawn,
        firstFrameAt,
        errors: 0,
      }),
    /** The lane against three-lighting composed directly, offscreen, the loop paused. */
    time: async (width, height, count) => {
      running = false;
      const result = await timeLanes(renderer, luts, wasm, names, frames, source, width, height, count);
      running = true;
      last = performance.now();
      requestAnimationFrame(loop);
      return JSON.stringify(result);
    },
  };
}

/** The draw calls `draw()` makes (every pass of a `Lighting.render`). */
function countDraws(gl, draw) {
  const names = ['drawArrays', 'drawElements', 'drawArraysInstanced', 'drawElementsInstanced', 'drawRangeElements'];
  const saved = names.map((n) => gl[n]);
  let calls = 0;
  names.forEach((n, i) => {
    gl[n] = (...args) => {
      calls++;
      return saved[i].apply(gl, args);
    };
  });
  try {
    draw();
  } finally {
    names.forEach((n, i) => (gl[n] = saved[i]));
  }
  return calls;
}

const quantiles = (xs) => {
  const s = [...xs].sort((a, b) => a - b);
  const at = (q) => s[Math.min(s.length - 1, Math.floor(q * s.length))];
  return s.length ? { p50: at(0.5), p95: at(0.95), min: s[0] } : null;
};

/** GPU milliseconds of `draw()` per call, through EXT_disjoint_timer_query_webgl2 (null without). */
async function gpuTimes(gl, draw, n) {
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!timer) return null;
  const queries = [];
  for (let i = 0; i < n; i++) {
    const q = gl.createQuery();
    gl.beginQuery(timer.TIME_ELAPSED_EXT, q);
    draw(i);
    gl.endQuery(timer.TIME_ELAPSED_EXT);
    queries.push(q);
  }
  gl.finish();
  const times = [];
  for (const q of queries) {
    for (let tries = 0; tries < 1000 && !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE); tries++) await new Promise((r) => setTimeout(r, 2));
    if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE) && !gl.getParameter(timer.GPU_DISJOINT_EXT)) times.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
    gl.deleteQuery(q);
  }
  return quantiles(times);
}

async function timeLanes(renderer, luts, wasm, names, frames, current, width, height, count) {
  const gl = renderer.getContext();
  const target = new THREE.WebGLRenderTarget(width, height, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
  const camera = new THREE.PerspectiveCamera(50, width / height, 0.1, 1000);
  const view = JSON.parse(current.stats());
  // A fresh world at the page's frame and view: its first changes are the whole frame.
  const source = new wasm.ShooterMirror(names, frames);
  source.select(names.indexOf(view.frame));
  source.set_view(view.view.startsWith('orbit') ? String(Number(view.view.slice(5))) : view.view);
  const t0 = performance.now();
  const first = source.frame(0, width / height);
  const buildMs = performance.now() - t0;
  const scene = JSON.parse(first.scene);
  const lighting = new Lighting(luts, sceneLightingOptions(scene));
  applyScene(lighting, scene);
  sceneCamera(camera, scene, width / height);

  const lanes = {};
  for (const lane of ['mirror', 'direct']) {
    let root;
    let applyMs = 0;
    let mirror = null;
    const t1 = performance.now();
    if (lane === 'mirror') {
      mirror = new WorldMirror();
      root = new THREE.Scene();
      root.add(mirror.root);
      mirror.apply(first);
    } else {
      root = directScene(first).scene;
    }
    applyMs = performance.now() - t1;
    // Programs first, so the first frame's time is its uploads.
    await lighting.prepare(renderer, root, camera, target, width, height);
    gl.finish();
    const t2 = performance.now();
    lighting.render(renderer, root, camera, target, width, height);
    gl.finish();
    const uploadMs = performance.now() - t2;
    // Steady frames: the mirror lane takes and applies the (empty) changes and the scene each frame,
    // as the live loop does; the direct lane applies the scene.
    const cpu = [];
    for (let i = 0; i < count; i++) {
      const s = performance.now();
      if (mirror) {
        const changes = source.frame(0, width / height);
        mirror.apply(changes);
        applyScene(lighting, changes.scene);
      } else {
        applyScene(lighting, first.scene);
      }
      lighting.render(renderer, root, camera, target, width, height);
      cpu.push(performance.now() - s);
    }
    gl.finish();
    const gpu = await gpuTimes(gl, () => lighting.render(renderer, root, camera, target, width, height), Math.min(count, 120));
    lanes[lane] = {
      objects: root.children.reduce((n, o) => n + (o.children.length || 1), 0),
      drawCalls: countDraws(gl, () => lighting.render(renderer, root, camera, target, width, height)),
      buildMs: lane === 'mirror' ? buildMs + applyMs : applyMs,
      applyMs,
      uploadMs,
      cpu: quantiles(cpu),
      gpu,
      work: lane === 'mirror' ? first.work : null,
      batches: mirror?.batchCount ?? null,
    };
    mirror?.dispose();
  }
  target.dispose();
  return { width, height, frames: count, adapter: view.adapter, frame: view.frame, view: view.view, lanes };
}
