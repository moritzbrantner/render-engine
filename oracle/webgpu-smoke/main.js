// Runs one oracle scenario on the engine compiled to wasm32 in the browser's WebGPU and leaves
// the result in `window.smokeResult` for run.mjs. Query: scene=<name>, mode=render|time|present|
// particles|meshes|water|grass|probe|select, frames=n, count=1 (GPU API calls and bytes per frame),
// culling=cpu|gpu and lights=clustered|per-fragment|diagnostic (render), soft=<metres>
// (particles: every emitter soft), meshes=n (meshes: n small meshes added after `frames` rendered
// frames, #116), backend=webgpu|webgl2 (select: force one), quality=low|medium|high (select:
// render at that profile, resolved on the backend's device, #202), skip=0 (water: `skip_hidden` off,
// #317; scene=lake), taa=1 (grass: temporal anti-aliasing instead of multisampling; scene=meadow).
//
// The engine reads no files: the page fetches the glTF and texture files a scenario needs
// (`asset_files`) and hands their bytes to the wasm (`provide_asset`, #129). A particle scenario
// replays Bevy's run, so the page fetches the oracle's `<scene>.bevy.json` from /out/.
//
// probe: wgpu's WebGL 2 backend under the engine (docs/webgl2-fallback.md), no WebGPU needed.
// select: the browser backend selection of packages/three-lighting/dist/backend.js: the engine on
// WebGPU, else the three.js port on WebGL 2 (the oracle's own three.js scene, from the scenario's
// export in /out/), else the error on the page.
import { NoGraphicsBackendError, selectBackend } from '/packages/three-lighting/dist/backend.js';

// Loaded on first use: the WebGL 2 fallback and the error path never need the wasm build.
const wasm = async () => {
  const module = await import('./pkg/webgpu_smoke.js');
  await module.default();
  return module;
};

const q = new URLSearchParams(location.search);

const counters = {};
function countCalls() {
  for (const type of ['GPUDevice', 'GPUQueue', 'GPUCommandEncoder', 'GPURenderPassEncoder', 'GPUComputePassEncoder', 'GPUBuffer', 'GPUTexture']) {
    const proto = window[type].prototype;
    for (const name of Object.getOwnPropertyNames(proto)) {
      const d = Object.getOwnPropertyDescriptor(proto, name);
      if (typeof d.value !== 'function' || name === 'constructor') continue;
      const original = d.value;
      proto[name] = function (...args) {
        const key = `${type}.${name}`;
        counters[key] = (counters[key] ?? 0) + 1;
        if (type === 'GPUQueue' && (name === 'writeBuffer' || name === 'writeTexture')) {
          const data = args[name === 'writeBuffer' ? 2 : 1];
          counters['bytesUploaded'] = (counters['bytesUploaded'] ?? 0) + (data?.byteLength ?? data?.length ?? 0);
        }
        return original.apply(this, args);
      };
    }
  }
}

function base64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

// Fetches the files under /assets/ the scenario reads and hands their bytes to the wasm: the
// file-free path of glTF and texture content (#129). Returns the count and bytes.
async function provideAssets(module, scene) {
  const files = module.asset_files(scene);
  const bytes = await Promise.all(
    files.map(async (f) => {
      const r = await fetch(`/assets/${f}`);
      if (!r.ok) throw new Error(`/assets/${f}: ${r.status}`);
      return new Uint8Array(await r.arrayBuffer());
    }),
  );
  files.forEach((f, i) => module.provide_asset(f, bytes[i]));
  return { count: files.length, bytes: bytes.reduce((n, b) => n + b.length, 0) };
}

async function main() {
  if (q.get('count') === '1') countCalls();
  if (q.get('mode') === 'select') {
    window.smokeResult = await select();
    return;
  }
  const t0 = performance.now();
  const module = await wasm();
  const { Smoke, probe_webgl2 } = module;
  const wasmMs = performance.now() - t0;
  if (q.get('mode') === 'probe') {
    window.probeLog = [];
    window.smokeResult = { mode: 'probe', ...(await probe_webgl2(document.getElementById('surface'))) };
    return;
  }
  const smoke = await Smoke.create();
  const info = JSON.parse(smoke.info());
  const startupMs = performance.now() - t0;
  const scene = q.get('scene');
  const mode = q.get('mode') ?? 'render';
  const result = { wasmMs, startupMs, info, mode, scene };
  const ta = performance.now();
  const files = await provideAssets(module, scene);
  if (files.count) result.assets = { ...files, fetchMs: performance.now() - ta };
  if (mode === 'particles') {
    const bevy = await (await fetch(`/out/${scene}.bevy.json`)).json();
    const soft = q.get('soft');
    const t1 = performance.now();
    const p = await smoke.particles(scene, bevy.first_spawn_update, Uint32Array.from(bevy.spawns.flat()), soft ? Number(soft) : NaN);
    result.runMs = performance.now() - t1;
    result.width = p.width;
    result.height = p.height;
    result.particles = JSON.parse(p.json);
    result.images = [
      { label: 'plate', rgba: base64(p.plate) },
      ...result.particles.labels.map((label, i) => ({ label, rgba: base64(p.capture(i)) })),
    ];
  } else if (mode === 'render' || mode === 'meshes') {
    const t1 = performance.now();
    if (q.get('count') === '1') for (const k in counters) delete counters[k];
    const f =
      mode === 'render'
        ? await smoke.render(scene, q.get('culling') ?? '', q.get('lights') ?? '')
        : await smoke.many_meshes(scene, Number(q.get('frames') ?? 30), Number(q.get('meshes') ?? 150));
    result.firstFrameMs = performance.now() - t1;
    result.timeToFirstFrameMs = performance.now() - t0;
    if (q.get('count') === '1') result.calls = { ...counters };
    result.width = f.width;
    result.height = f.height;
    result.uploadMs = f.upload_ms;
    result.prepareMs = f.prepare_ms;
    if (mode === 'render') result.diagnostics = JSON.parse(f.diagnostics);
    result.rgba = base64(f.rgba);
  } else if (mode === 'water') {
    // Water reflections with skip_hidden (#317): scene=lake, skip=0 turns it off.
    const f = await smoke.water(q.get('skip') !== '0', Number(q.get('frames') ?? 8));
    result.width = f.width;
    result.height = f.height;
    result.diagnostics = JSON.parse(f.diagnostics);
    result.rgba = base64(f.rgba);
  } else if (mode === 'grass') {
    // Grass, its scatter and its trample map: scene=meadow, taa=1 under temporal anti-aliasing.
    const f = await smoke.grass(q.get('taa') === '1', Number(q.get('frames') ?? 4));
    result.width = f.width;
    result.height = f.height;
    result.diagnostics = JSON.parse(f.diagnostics);
    result.rgba = base64(f.rgba);
  } else if (mode === 'first-draw') {
    // First draws (#322): async=1 compiles pipelines in the background, warm=1 declares the
    // dressing's materials first. Reports every frame's milliseconds and the longest.
    const f = await smoke.first_draw(q.get('async') === '1', q.get('warm') === '1');
    result.width = f.width;
    result.height = f.height;
    result.diagnostics = JSON.parse(f.diagnostics);
    result.rgba = base64(f.rgba);
  } else if (mode === 'time') {
    result.timing = JSON.parse(await smoke.time(scene, Number(q.get('frames') ?? 300)));
  } else if (mode === 'present') {
    const canvas = document.getElementById('surface');
    smoke.present(scene, canvas);
    const snapshot = document.createElement('canvas');
    snapshot.width = canvas.width;
    snapshot.height = canvas.height;
    const ctx = snapshot.getContext('2d');
    ctx.drawImage(canvas, 0, 0);
    const image = ctx.getImageData(0, 0, canvas.width, canvas.height);
    result.width = canvas.width;
    result.height = canvas.height;
    result.rgba = base64(new Uint8Array(image.data.buffer));
  }
  window.smokeResult = result;
}

async function select() {
  const scene = q.get('scene');
  const forced = q.get('backend');
  const status = document.getElementById('status');
  const result = { mode: 'select', scene };
  try {
    const chosen = await selectBackend(
      {
        webgpu: async () => {
          const module = await wasm();
          // assets=0 withholds the glTF files, so the engine fails to initialise (check-backends).
          if (q.get('assets') !== '0') await provideAssets(module, scene);
          const { Smoke } = module;
          const smoke = await Smoke.create();
          const quality = q.get('quality') ? JSON.parse(smoke.set_quality(q.get('quality'))) : undefined;
          const f = await smoke.render(scene, '', '');
          return { info: JSON.parse(smoke.info()), width: f.width, height: f.height, rgba: base64(f.rgba), quality };
        },
        webgl2: async () => {
          const { renderScenario } = await import('/oracle/three/scene.js');
          return renderScenario(`/out/${scene}`, 0, q.get('quality'));
        },
      },
      forced ? { backends: [forced] } : {},
    );
    status.textContent = `Rendering with ${chosen.backend === 'webgpu' ? 'WebGPU (render-engine)' : 'WebGL 2 (three-lighting)'}`;
    Object.assign(result, chosen.value, { backend: chosen.backend, attempts: chosen.attempts });
  } catch (e) {
    if (!(e instanceof NoGraphicsBackendError)) throw e;
    // What a user sees: the reason for each backend, on the page.
    status.setAttribute('role', 'alert');
    status.textContent = e.message;
    Object.assign(result, { backend: null, attempts: e.attempts });
  }
  result.status = status.textContent;
  return result;
}

// A wasm abort inside a GPU callback (the probe's glow panic) never settles main()'s promise.
window.addEventListener('error', (e) => {
  const errors = window.probeLog?.length ? `\nprobe log before it:\n${window.probeLog.join('\n')}` : '';
  window.smokeResult ??= { error: `uncaught: ${e.message}${errors}` };
});

main().catch((e) => {
  window.smokeResult = { error: String(e?.stack ?? e) };
});
