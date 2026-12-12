// The showcase page (#128): shooter frames rendered live by render-engine compiled to wasm, on
// WebGPU through render-engine-web or, without WebGPU, on WebGL 2 by three-lighting drawing the same
// mirrored World (#551, webgl2.js), behind the browser backend selection of
// packages/three-lighting/dist/backend.js. Both lanes build the frames with the same wasm and the
// same `fixture::build`; with neither it shows NoGraphicsBackendError's message.
//
// Serve the repository root and open /web/showcase/ (build first: scripts/build-web.sh).
// Query: frame=<name> (or scene=<name>), view=orbit|eye|<orbit degrees>, backend=webgpu|webgl2.
// scale=auto|<0.25–1> renders the scene at that share of the canvas (auto: picked from the live GPU
// time, #203); the HUD and the canvas keep their size.
// task=capture|time|startup|lose|resize|lifecycle|status runs one evidence step for
// oracle/webgpu-smoke/run.mjs (mode `showcase`) and leaves its result in window.smokeResult. On
// WebGL 2: capture, time (the lane against three-lighting composed directly) and status.

import { NoGraphicsBackendError, selectBackend } from '../../packages/three-lighting/dist/backend.js';

const moduleAt = performance.now();
const FRAMES = ['tick1422', 'tick1782'];
const q = new URLSearchParams(location.search);
const task = q.get('task');
const $ = (id) => document.getElementById(id);
const status = $('status');
const canvas = $('view');
if (task === 'capture' || task === 'lose') document.body.classList.add('capture');
if (task === 'lifecycle') {
  canvas.style.width = '160px';
  canvas.style.height = '90px';
}

const frame = q.get('frame') ?? q.get('scene') ?? FRAMES[0];
const names = FRAMES.includes(frame) ? FRAMES : [frame, ...FRAMES];

function onEvent(kind, json) {
  const detail = JSON.parse(json);
  if (kind === 'lost') {
    status.removeAttribute('role');
    status.textContent = `GPU device lost (${detail.reason}): creating a new one…`;
  } else if (kind === 'ready' && detail.generation > 1) {
    status.textContent = `Recovered on a new device (${detail.generation - 1} lost so far): ${detail.adapter}`;
  } else if (kind === 'failed') {
    status.setAttribute('role', 'alert');
    status.textContent = `The GPU device was lost and could not be re-created: ${detail.error}`;
  }
}

async function startWebGpu() {
  const t0 = performance.now();
  const wasm = await import('./pkg/shooter_showcase.js');
  await wasm.default();
  const t1 = performance.now();
  const frames = await Promise.all(
    names.map(async (name) => {
      const response = await fetch(new URL(`../../tests/fixtures/shooter/${name}.json`, import.meta.url));
      if (!response.ok) throw new Error(`frame ${name}: HTTP ${response.status}`);
      return response.text();
    }),
  );
  const t2 = performance.now();
  const showcase = await wasm.ShooterShowcase.start(canvas, names, frames, onEvent);
  showcase.select(names.indexOf(frame));
  showcase.set_view(q.get('view') ?? 'orbit');
  if (q.get('scale')) showcase.set_render_scale(q.get('scale'));
  return { showcase, startup: { moduleAt, wasmMs: t1 - t0, fetchMs: t2 - t1, startedAt: performance.now() } };
}

// The WebGL 2 lane (#551): the same wasm and frames, the world mirrored to three-lighting.
async function startWebGl2() {
  const t0 = performance.now();
  const [wasm, lane] = await Promise.all([import('./pkg/shooter_showcase.js'), import('./webgl2.js')]);
  await wasm.default();
  const t1 = performance.now();
  const frames = await Promise.all(
    names.map(async (name) => {
      const response = await fetch(new URL(`../../tests/fixtures/shooter/${name}.json`, import.meta.url));
      if (!response.ok) throw new Error(`frame ${name}: HTTP ${response.status}`);
      return response.text();
    }),
  );
  const t2 = performance.now();
  const showcase = await lane.startWebGl2(canvas, wasm, names, frames);
  showcase.select(names.indexOf(frame));
  showcase.set_view(q.get('view') ?? 'orbit');
  return { showcase, startup: { moduleAt, wasmMs: t1 - t0, fetchMs: t2 - t1, startedAt: performance.now() } };
}

async function runWebGl2Task(showcase) {
  await frames(3);
  const s = stats(showcase);
  const result = { task, frame, view: s.view, stats: s };
  if (task === 'capture') {
    const image = capture(showcase);
    Object.assign(result, { tag: `showcase-webgl2-${s.view}`, width: image.width, height: image.height, rgba: base64(image.rgba) });
  } else if (task === 'time') {
    const [width, height] = (q.get('size') ?? '1280x720').split('x').map(Number);
    result.timing = JSON.parse(await showcase.time(width, height, Number(q.get('frames') ?? 300)));
    result.tag = `showcase-webgl2-time-${s.view}`;
  } else {
    throw new Error(`task=${task} runs on WebGPU only`);
  }
  return result;
}

const nextFrame = () => new Promise((resolve) => requestAnimationFrame(() => resolve()));
async function frames(n) {
  for (let i = 0; i < n; i++) await nextFrame();
}
const stats = (showcase) => JSON.parse(showcase.stats());

function base64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

/** Draws a frame now and reads the canvas back in the same task. */
function capture(showcase) {
  if (!showcase.render_now()) throw new Error('no frame to capture');
  const copy = document.createElement('canvas');
  copy.width = canvas.width;
  copy.height = canvas.height;
  const ctx = copy.getContext('2d');
  ctx.drawImage(canvas, 0, 0);
  return { width: copy.width, height: copy.height, rgba: ctx.getImageData(0, 0, copy.width, copy.height).data };
}

async function lossJourney(showcase) {
  const before = capture(showcase).rgba;
  // destroy: the device's own destroy(); crash: the harness crashes the GPU process (Chromium).
  if (q.get('how') === 'crash') window.smokeCrashGpu = true;
  else showcase.lose_device();
  const deadline = performance.now() + 20_000;
  // Timers, not animation frames: a browser can stop serving animation frames after a loss
  // (Firefox 159 did, #135), and the check below must see that rather than hang.
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  while (showcase.generation() < 2 && performance.now() < deadline) await sleep(50);
  // Frames keep coming after the recovery: the page's own animation frames and the loop's
  // drawn frames, 30 of each within 10 s (the new device's first frames compile pipelines).
  const drawnAtRecovery = stats(showcase).drawn;
  const recoveredAt = performance.now();
  let animationFrames = 0;
  const count = () => {
    animationFrames++;
    if (animationFrames < 30) requestAnimationFrame(count);
  };
  requestAnimationFrame(count);
  const loopFrames = () => stats(showcase).drawn - drawnAtRecovery;
  while ((animationFrames < 30 || loopFrames() < 30) && performance.now() < recoveredAt + 10_000) await sleep(50);
  const framesAfterMs = performance.now() - recoveredAt;
  const after = stats(showcase);
  const image = capture(showcase);
  const same = image.rgba.length === before.length && image.rgba.every((v, i) => v === before[i]);
  return {
    tag: `showcase-${q.get('how') === 'crash' ? 'crash' : 'lose'}-${after.view}`,
    generation: showcase.generation(),
    losses: after.losses,
    errorsAfter: after.errors,
    status: status.textContent,
    sameImageAfterRecovery: same,
    animationFramesAfter: animationFrames,
    loopFramesAfter: after.drawn - drawnAtRecovery,
    framesAfterMs,
    width: image.width,
    height: image.height,
    rgba: image.rgba,
  };
}

async function runTask(showcase, startup) {
  await frames(3);
  const s = stats(showcase);
  const result = { task, frame, view: s.view, stats: s };
  if (task === 'capture') {
    const image = capture(showcase);
    Object.assign(result, { tag: `showcase-${s.view}`, width: image.width, height: image.height, rgba: base64(image.rgba) });
  } else if (task === 'time') {
    const [width, height] = (q.get('size') ?? '1280x720').split('x').map(Number);
    const scale = q.get('scale') ? Number(q.get('scale')) : undefined;
    result.timing = JSON.parse(await showcase.time(width, height, Number(q.get('frames') ?? 300), scale));
    result.tag = `showcase-time-${s.view}${scale ? `-scale${scale}` : ''}`;
  } else if (task === 'lifecycle') {
    // Use the display pixel ratio on a small surface, including on the software adapter.
    const ratio = Math.min(devicePixelRatio, 2);
    if (canvas.width !== 160 * ratio || canvas.height !== 90 * ratio || !s.drawn) {
      throw new Error('the production canvas did not draw at the initial dimensions');
    }
    canvas.style.width = '128px';
    canvas.style.height = '72px';
    await frames(3);
    const before = capture(showcase);
    if (before.width !== 128 * ratio || before.height !== 72 * ratio || !stats(showcase).drawn) {
      throw new Error('the production canvas did not draw at the resized dimensions');
    }
    const first = before.rgba.subarray(0, 4);
    if (!before.rgba.some((value, i) => value !== first[i % 4])) throw new Error('uniform shooter frame');

    const timing = showcase.time(32, 32, 1, 1);
    // Let the WASM future enter suspend and reach its first GPU wait.
    await new Promise(resolve => setTimeout(resolve, 0));
    if (stats(showcase).adapter) throw new Error('timing did not borrow the device');
    showcase.stop();
    await timing;
    await frames(3);
    if (stats(showcase).adapter || showcase.render_now()) throw new Error('stopped loop regained its device');

    const { showcase: restarted } = await startWebGpu();
    const restartedFrame = capture(restarted);
    if (restartedFrame.width !== before.width || restartedFrame.height !== before.height ||
        !before.rgba.every((value, i) => restartedFrame.rgba[i] === value)) {
      throw new Error('restart changed the frame');
    }
    // Reuse the device-loss journey at the same fixed view and resolution.
    const recovery = await lossJourney(restarted);
    restarted.stop();
    if (recovery.generation !== 2 || recovery.losses !== 1 || !recovery.sameImageAfterRecovery ||
        recovery.loopFramesAfter < 30 || recovery.animationFramesAfter < 30 || recovery.errorsAfter !== 0) {
      throw new Error('device recovery failed: ' + JSON.stringify({ ...recovery, rgba: undefined }));
    }
    Object.assign(result, { tag: 'showcase-lifecycle', width: before.width, height: before.height,
      recoveredFrames: recovery.loopFramesAfter, generation: recovery.generation });
  } else if (task === 'startup') {
    // From navigation start (performance's time origin), in milliseconds.
    result.startup = {
      moduleAt: startup.moduleAt,
      wasmMs: startup.wasmMs,
      fetchMs: startup.fetchMs,
      adapterMs: s.adapterMs,
      deviceMs: s.deviceMs,
      rendererMs: s.rendererMs,
      worldMs: s.worldMs,
      firstFrameAt: s.firstFrameAt,
    };
    result.tag = 'showcase-startup';
  } else if (task === 'lose') {
    const recovery = await lossJourney(showcase);
    Object.assign(result, recovery, { rgba: base64(recovery.rgba) });
  } else if (task === 'resize') {
    const sizes = [{ css: 'full', ...pick(s) }];
    for (const [w, h] of [[640, 360], [333, 517]]) {
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      await frames(3);
      sizes.push({ css: `${w}x${h}`, ...pick(stats(showcase)), canvas: `${canvas.width}x${canvas.height}` });
    }
    Object.assign(result, { tag: 'showcase-resize', devicePixelRatio: devicePixelRatio, sizes, errors: stats(showcase).errors });
  }
  return result;
}
const pick = (s) => ({ width: s.width, height: s.height });

function showWebGl2Stats(showcase) {
  const s = stats(showcase);
  const fps = s.frameIntervalMs > 0 ? (1000 / s.frameIntervalMs).toFixed(0) : '–';
  $('stats').textContent = [
    `WebGL 2 · ${s.adapter}`,
    `${s.width}×${s.height} px (devicePixelRatio ${devicePixelRatio}) · ${fps} fps`,
    `${s.frame}, ${s.view}: ${s.instances} instances in ${s.batches} batches · ${s.pointLights} point lights`,
    `CPU changes ${s.wasmMs.toFixed(3)} · apply ${s.applyMs.toFixed(3)} · scene ${s.sceneMs.toFixed(3)} · render ${s.renderMs.toFixed(3)} ms`,
  ].join('\n');
}

function showStats(showcase, backend) {
  const s = stats(showcase);
  const fps = s.frameIntervalMs > 0 ? (1000 / s.frameIntervalMs).toFixed(0) : '–';
  if (!s.adapter) {
    $('stats').textContent = `${backend} · no device (lost ${s.losses}×) · re-creating…`;
    return;
  }
  $('stats').textContent = [
    `${backend} · ${s.adapter} · device ${s.generation}`,
    `${s.width}×${s.height} px (devicePixelRatio ${devicePixelRatio}) · ${fps} fps`,
    `${s.frame}, ${s.view}: ${s.instances} instances · ${s.pointLights} point lights`,
    `CPU prepare ${s.prepareMs.toFixed(3)} · encode ${s.encodeMs.toFixed(3)} · submit ${s.submitMs.toFixed(3)} ms`,
    s.errors ? `GPU errors: ${s.errors} (${s.lastError})` : '',
  ]
    .filter(Boolean)
    .join('\n');
}

async function main() {
  const forced = q.get('backend');
  const result = { mode: 'showcase', task };
  try {
    const chosen = await selectBackend({ webgpu: startWebGpu, webgl2: startWebGl2 }, forced ? { backends: [forced] } : {});
    const { showcase, startup } = chosen.value;
    const webgl2 = chosen.backend === 'webgl2';
    window.showcase = showcase; // for the console and the harness
    status.textContent = webgl2
      ? 'Rendering with WebGL 2 (three-lighting drawing the mirrored World)'
      : 'Rendering with WebGPU (render-engine)';
    for (const [i, name] of names.entries()) $('frame').add(new Option(name, String(i), false, name === frame));
    $('frame').onchange = (e) => showcase.select(Number(e.target.value));
    $('camera').value = q.get('view') === 'eye' ? 'eye' : 'orbit';
    $('camera').onchange = (e) => showcase.set_view(e.target.value);
    $('lose').onclick = () => showcase.lose_device();
    $('lose').hidden = webgl2;
    $('controls').hidden = false;
    setInterval(() => (webgl2 ? showWebGl2Stats(showcase) : showStats(showcase, 'WebGPU')), 500);
    result.backend = chosen.backend;
    result.attempts = chosen.attempts;
    if (task && task !== 'status') Object.assign(result, await (webgl2 ? runWebGl2Task(showcase) : runTask(showcase, startup)));
  } catch (e) {
    if (!(e instanceof NoGraphicsBackendError)) throw e;
    status.setAttribute('role', 'alert');
    status.textContent = e.message;
    Object.assign(result, { backend: null, attempts: e.attempts });
  }
  result.status = status.textContent;
  window.smokeResult = result;
}

main().catch((e) => {
  status.setAttribute('role', 'alert');
  status.textContent = String(e?.message ?? e);
  window.smokeResult = { error: String(e?.stack ?? e) };
});
