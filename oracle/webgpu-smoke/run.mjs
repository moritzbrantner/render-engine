// Drives the WebGPU smoke in headless Chromium, with the same Playwright the oracle's three.js
// side uses (`oracle/three/render.mjs`).
//
//   node oracle/webgpu-smoke/run.mjs <out dir> <mode> <scenario> [key=value ...]
//
// Modes: render, present, time, particles, meshes (#116), water (#317), grass, first-draw (#322), probe, select. Writes <out>/<scenario>.<tag>.rgba (or
// .png) and .json, where tag is webgpu (render, particles), select.<backend> (select: select.webgpu,
// select.webgl2 or select.null when neither started) or the mode; SMOKE_TAG overrides it. A
// particle run writes <scenario>.<capture>.<tag>.rgba per capture and the plate, and reads the
// oracle's <scenario>.bevy.json from <out>; the page reads the glTF files a scenario needs from
// the repository's assets/ (#129). Set SMOKE_FALLBACK=1 for Chromium's software
// adapter (SwiftShader), SMOKE_DEV=1 for --enable-webgpu-developer-features (unquantised
// timestamps; measurement only), SMOKE_BROWSER=firefox for Playwright's Firefox, SMOKE_DPR=n for a
// device pixel ratio of n, SMOKE_COLD=1 for an empty driver shader cache (NVIDIA's and Mesa's, in a
// temporary directory) besides the fresh profile every run has: a first visit's compiles.
//
// Mode `showcase` opens the browser showcase (web/showcase/, #128) instead, with <scenario> as the
// shooter frame and its `task=` (capture, time, live-timer, startup, lose [how=crash], resize, status); the page names
// the tag (showcase-<view>, ...).

import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox } from 'playwright';
import { buildThreeLighting } from '../../packages/three-lighting/build.mjs';

// The repository root, so the `select` mode can load packages/three-lighting, three.js and the
// oracle's three.js scene; /out/ is the output directory (the scenario exports it reads).
const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const [outDir, mode, scene, ...rest] = process.argv.slice(2);
if (!outDir || !mode || !scene) {
  console.error('usage: node oracle/webgpu-smoke/run.mjs <out dir> <mode> <scenario> [key=value ...]');
  process.exit(2);
}
const out = resolve(outDir);
mkdirSync(out, { recursive: true });
// Every page imports three-lighting's build (packages/three-lighting/dist): the backend selection.
buildThreeLighting();
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const [base, rel] = path.startsWith('/out/') ? [out, path.slice(5)] : [root, path.slice(1)];
  const file = normalize(join(base, rel));
  if (!file.startsWith(base)) {
    res.writeHead(403).end();
    return;
  }
  try {
    const body = readFileSync(file);
    res.writeHead(200, {
      'content-type': types[extname(file)] ?? 'application/octet-stream',
      // Cross-origin isolation: performance.now() at 5 µs instead of 100 µs in Chromium.
      'cross-origin-opener-policy': 'same-origin',
      'cross-origin-embedder-policy': 'require-corp',
    });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
// SMOKE_WEBGPU=0 and SMOKE_WEBGL=0 switch the APIs off, for the `select` mode's fallback and
// error paths. Without WebGPU the GL device stays the same (Vulkan on, so ANGLE does not drop to
// SwiftShader, whose sRGB stores round differently from the oracle's adapter). Chromium 159 offers a
// hardware adapter on Linux without --enable-unsafe-webgpu, and only disabling WebGPUService too
// takes it away.
const args =
  process.env.SMOKE_WEBGPU === '0'
    ? ['--enable-features=Vulkan', '--disable-features=WebGPU,WebGPUService', '--use-vulkan=native', '--ignore-gpu-blocklist', '--enable-gpu']
    : ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--ignore-gpu-blocklist', '--enable-gpu'];
if (process.env.SMOKE_WEBGL === '0') args.push('--disable-webgl');
if (process.env.SMOKE_FALLBACK === '1') args.push('--use-webgpu-adapter=swiftshader');
if (process.env.SMOKE_DEV === '1') args.push('--enable-webgpu-developer-features');
// ANGLE on Vulkan, as the oracle's three.js side runs it: without it, Chromium 159 on a hardware GPU
// (an RTX 3060 Ti, #154) starts its GPU process on SwiftShader, and WebGPU and WebGL 2 then both
// run there. SMOKE_ANGLE=gl: WebGL through ANGLE on the system's OpenGL instead (on WSL with
// GALLIUM_DRIVER=d3d12, the Windows GPU through D3D12, which no Vulkan driver reaches). WebGPU
// keeps its Vulkan adapter.
args.push(process.env.SMOKE_ANGLE === 'gl' ? '--use-angle=gl' : '--use-angle=vulkan');
// SMOKE_BROWSER=firefox: Playwright's Firefox, the same switches as prefs (WebGPU is behind
// `dom.webgpu.enabled` there; the Chromium-only switches do not apply).
const shaderCache = process.env.SMOKE_COLD === '1' ? mkdtempSync(join(tmpdir(), 'smoke-shaders-')) : null;
const env = shaderCache
  ? { ...process.env, __GL_SHADER_DISK_CACHE_PATH: shaderCache, MESA_SHADER_CACHE_DIR: shaderCache }
  : undefined;
const browser =
  process.env.SMOKE_BROWSER === 'firefox'
    ? await firefox.launch({
        headless: true,
        env,
        firefoxUserPrefs: {
          'dom.webgpu.enabled': process.env.SMOKE_WEBGPU !== '0',
          // Firefox's driver blocklist disables WebGPU on Mesa older than 25.0.4 (its bug 1979007),
          // llvmpipe included; the gate wants lavapipe, the oracle's adapter, whatever the Mesa.
          // Without a display Firefox has no WebGPU at all ("disabled by blocklist"): run it
          // under Xvfb where there is none (CI: xvfb-run).
          'gfx.webgpu.ignore-blocklist': true,
          ...(process.env.SMOKE_WEBGL === '0' ? { 'webgl.disabled': true } : {}),
        },
      })
    : await chromium.launch({ headless: true, args, env });
const page = await browser.newPage({ deviceScaleFactor: Number(process.env.SMOKE_DPR ?? 1) });
// Observe the actual WebGPU mappings for the showcase's timestamp batch regression.
const traceBatches = process.env.SMOKE_TIMING_BATCHES;
if (traceBatches) {
  await page.addInitScript((cpuOnly) => {
    if (cpuOnly) {
      const has = GPUSupportedFeatures.prototype.has;
      GPUSupportedFeatures.prototype.has = function (feature) {
        return feature !== 'timestamp-query' && has.call(this, feature);
      };
    }
    window.timingMaps = [];
    const map = GPUBuffer.prototype.mapAsync;
    GPUBuffer.prototype.mapAsync = function (mode, offset = 0, size) {
      if (this.label === 'timestamp readback' || this.label === 'warm-up fence') {
        window.timingMaps.push(size ?? this.size - offset);
      }
      return map.apply(this, arguments);
    };
  }, traceBatches === 'cpu');
}
// The live shooter uses GpuFrameTimer when scale=auto. Observe its actual buffer reads
// and recycling across animation frames independently of the offscreen timing harness.
const query = new URLSearchParams([['scene', scene], ['mode', mode], ...rest.map((kv) => kv.split('='))]);
const liveTimer = mode === 'showcase' && query.get('task') === 'live-timer';
if (liveTimer) {
  query.set('scale', 'auto');
  await page.addInitScript(() => {
    window.liveTimer = { reads: 0, unmaps: 0 };
    for (const [method, count] of [['getMappedRange', 'reads'], ['unmap', 'unmaps']]) {
      const original = GPUBuffer.prototype[method];
      GPUBuffer.prototype[method] = function (...args) {
        const value = original.apply(this, args);
        if (this.label === 'frame timer readback') window.liveTimer[count]++;
        return value;
      };
    }
  });
}
const logs = [];
page.on('console', (m) => logs.push(`${m.type()}: ${m.text()}`));
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
const t0 = Date.now();
const path = mode === 'showcase' ? '/web/showcase/index.html' : '/oracle/webgpu-smoke/index.html';
await page.goto(`http://127.0.0.1:${server.address().port}${path}?${query}`);
// The showcase's `task=lose how=crash`: a real device loss, by crashing Chromium's GPU process
// once the page asks for it.
if (mode === 'showcase' && query.get('how') === 'crash') {
  await page.waitForFunction(() => window.smokeCrashGpu || window.smokeResult, null, { polling: 100, timeout: 120_000 });
  if (await page.evaluate(() => window.smokeCrashGpu)) {
    const cdp = await browser.newBrowserCDPSession();
    await cdp.send('Browser.crashGpuProcess');
  }
}
const handle = await page
  // Polled on a timer: animation frames can stop (Firefox after a destroyed device).
  .waitForFunction(() => window.smokeResult, null, { polling: 100, timeout: Number(process.env.SMOKE_TIMEOUT_MS ?? 300_000) })
  .catch((e) => {
    console.error(`webgpu smoke: no result (${e.message})\n${logs.join('\n')}`);
    process.exit(1);
  });
const result = await handle.jsonValue();
result.navigationMs = Date.now() - t0;
result.browser = browser.version();
result.logs = logs;
if (traceBatches) result.timingMaps = await page.evaluate(() => window.timingMaps);
if (liveTimer && !result.error) {
  assert.equal(result.backend, 'webgpu');
  assert.equal(result.stats.timedGpu, true, 'this workload needs timestamp queries');
  await page.waitForFunction(() => JSON.parse(window.showcase.stats()).drawn >= 120, null, { timeout: 60_000 });
  const sample = await page.evaluate(() => ({ ...window.liveTimer, ...JSON.parse(window.showcase.stats()) }));
  assert.ok(sample.reads > 4 && sample.unmaps >= sample.reads, 'completed timestamp buffers recycled across frames');
  assert.equal(sample.errors, 0);
  result.liveTimer = sample;
}
await browser.close();
if (shaderCache) rmSync(shaderCache, { recursive: true, force: true });
server.close();
if (result.error) {
  console.error(`webgpu smoke failed: ${result.error}\n${logs.join('\n')}`);
  process.exit(1);
}
if (traceBatches) {
  const { timing, timingMaps } = result;
  assert.equal(timing.frames, Number(query.get('frames')));
  if (timing.frames === 0) {
    assert.deepEqual(timingMaps, []);
  } else {
    assert.equal(timing.frames, 65);
    assert.ok(timingMaps.length >= 3, 'at least one warm-up batch and two timed batches');
    assert.ok(timingMaps.slice(0, -2).every(bytes => bytes === 8), 'one fence word per warm-up batch');
    if (traceBatches === 'cpu') assert.equal(timing.gpuMs, null);
    const [full, last] = timingMaps.slice(-2);
    if (timing.gpuMs === null) assert.deepEqual([full, last], [8, 8]);
    else {
      assert.ok(last > 8, 'a whole frame of timestamps');
      assert.equal(full, 64 * last);
    }
  }
}
const tag =
  process.env.SMOKE_TAG ??
  result.tag ??
  (mode === 'render' || mode === 'particles' ? 'webgpu' : mode === 'select' ? `select.${result.backend}` : mode);
if (result.rgba) writeFileSync(join(out, `${scene}.${tag}.rgba`), Buffer.from(result.rgba, 'base64'));
if (result.png) writeFileSync(join(out, `${scene}.${tag}.png`), Buffer.from(result.png, 'base64'));
// Particle runs: the plate and each capture, <scenario>.<label>.<tag>.rgba.
for (const { label, rgba } of result.images ?? []) writeFileSync(join(out, `${scene}.${label}.${tag}.rgba`), Buffer.from(rgba, 'base64'));
delete result.rgba;
delete result.png;
delete result.images;
writeFileSync(join(out, `${scene}.${tag}.json`), JSON.stringify(result, null, 1));
console.log(JSON.stringify(result));
