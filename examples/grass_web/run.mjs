// Renders the grass field's evidence scene on WebGL 2 (main.js) in headless Chromium on the
// machine's GPU, compares each frame with the native `cargo run --example grass_field` frame of
// the same pose and view, and prints the GPU and main-thread cost per GrassView (#304). Evidence,
// not a gate.
//
//   cargo run --release --locked --example grass_field -- --time
//   node examples/grass_web/run.mjs
//
// Writes target/grass_field/<pose>.<view>.web.png and target/grass_field/web.json. GRASS_ANGLE=gl
// runs ANGLE on the system's OpenGL instead of Vulkan. For the placement (#333): GRASS_MODES
// (`workers,main`) picks its modes; GRASS_PACKAGE (a served path) loads another copy of
// three-lighting, an earlier commit's for a before/after (`git archive <rev>
// packages/three-lighting | tar -x -C target/base`, `ln -s ../../src target/base/src`, from #345
// on `node_modules/.bin/tsc -p target/base/packages/three-lighting`, then
// GRASS_PACKAGE=/target/base/packages/three-lighting/dist, without `/dist` for a commit before
// #345, and GRASS_MODES=main); GRASS_SHOTS=0 skips the
// frames; GRASS_LABEL names the report (`web.<label>.json`). GRASS_AA=taa renders under temporal
// anti-aliasing (#360), the frames written as `<pose>.<view>.taa.web.png`. GRASS_SCATTER=0 leaves
// out the flowers and stones scattered through the grass (#369; `grass_field -- --no-scatter`).
// After `grass_field -- --clouds` the scene has cloud shadows (#374) and the frames, native and
// web, and the native report are named `.clouds`; after `-- --lawn` the scene has a mown lawn
// (#591) seen from its own poses, named `.lawn`. GRASS_TRAMPLE=1, after `grass_field --
// --trample [--time]` (#590), renders the ball rolling through the meadow instead: its stills as
// `trample.<t>.web.png` against the native ones, and the GPU time with its trail fresh against
// the frame without a trample map, in `web.trample.json`.

import { createServer } from 'node:http';
import { readFile, writeFile } from 'node:fs/promises';
import { inflateSync } from 'node:zlib';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { buildThreeLighting } from '../../packages/three-lighting/build.mjs';

const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
// The pages load three-lighting's build (packages/three-lighting/dist).
buildThreeLighting();
const out = join(root, 'target/grass_field');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.ktx2': 'image/ktx2' };
const server = createServer(async (req, res) => {
  const file = normalize(join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname)));
  if (!file.startsWith(root)) return res.writeHead(403).end();
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream' });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await chromium.launch({
  headless: true,
  args: [
    '--enable-gpu',
    '--ignore-gpu-blocklist',
    '--enable-webgl-draft-extensions',
    '--enable-privileged-webgl-extensions',
    ...(process.env.GRASS_ANGLE === 'gl' ? ['--use-angle=gl'] : ['--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native']),
  ],
});

/** RGBA8 pixels of an 8-bit RGB or RGBA PNG. */
function pixels(buf) {
  let pos = 8;
  let w;
  let h;
  let bpp;
  const idat = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.toString('ascii', pos + 4, pos + 8);
    const data = buf.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') [w, h, bpp] = [data.readUInt32BE(0), data.readUInt32BE(4), data[9] === 6 ? 4 : 3];
    if (type === 'IDAT') idat.push(data);
    pos += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idat));
  const stride = w * bpp;
  const rows = Buffer.alloc(stride * h);
  const rgba = Buffer.alloc(w * h * 4);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? rows[y * stride + x - bpp] : 0;
      const b = y ? rows[(y - 1) * stride + x] : 0;
      const c = x >= bpp && y ? rows[(y - 1) * stride + x - bpp] : 0;
      let v = raw[y * (stride + 1) + 1 + x];
      if (f === 1) v += a;
      else if (f === 2) v += b;
      else if (f === 3) v += (a + b) >> 1;
      else if (f === 4) {
        const p = a + b - c;
        const [pa, pb, pc] = [Math.abs(p - a), Math.abs(p - b), Math.abs(p - c)];
        v += pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      }
      rows[y * stride + x] = v & 255;
    }
    for (let x = 0; x < w; x++) for (let k = 0; k < 4; k++) rgba[(y * w + x) * 4 + k] = k < bpp ? rows[y * stride + x * bpp + k] : 255;
  }
  return { w, h, rgba };
}

/** Mean max-channel difference (8-bit steps) and the share of pixels more than 8 steps apart. */
function compare(a, b) {
  const n = a.w * a.h;
  let [sum, over] = [0, 0];
  for (let i = 0; i < n * 4; i += 4) {
    let d = 0;
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(a.rgba[i + k] - b.rgba[i + k]));
    sum += d;
    if (d > 8) over++;
  }
  return { mean: sum / n, over: over / n };
}

const page = await browser.newPage();
const logs = [];
page.on('console', (m) => logs.push(`${m.type()}: ${m.text()}`));
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
const query = new URLSearchParams();
if (process.env.GRASS_PACKAGE) query.set('pkg', process.env.GRASS_PACKAGE);
if (process.env.GRASS_MODES) query.set('modes', process.env.GRASS_MODES);
if (process.env.GRASS_SHOTS === '0') query.set('shots', '0');
if (process.env.GRASS_AA) query.set('aa', process.env.GRASS_AA);
if (process.env.GRASS_SCATTER === '0') query.set('scatter', '0');
// The ball rolling through the meadow (#590) that `grass_field -- --trample` rendered: its stills
// as trample.<t>.web.png against trample.<t>.native.png, and the trample's GPU time.
const trample = process.env.GRASS_TRAMPLE === '1';
if (trample) query.set('trample', '1');
const aa = process.env.GRASS_AA === 'taa' ? '.taa' : '';
// Cloud shadows (#374) and the lawn (#591): frames of a scene `grass_field -- --clouds` or
// `-- --lawn` exported are named as natively (`.clouds`, `.lawn`); the trample's (#590) are not.
const sceneDoc = JSON.parse(await readFile(join(out, 'scene.json'), 'utf8'));
const clouds = trample ? '' : (sceneDoc.suffix ?? (sceneDoc.clouds ? '.clouds' : ''));
await page.goto(`http://127.0.0.1:${server.address().port}/examples/grass_web/index.html?${query}`);
const result = await (await page.waitForFunction(() => window.grassResult, null, { timeout: 1_800_000, polling: 1000 })).jsonValue();
const version = browser.version();
await browser.close();
server.close();
if (result.error) {
  console.error(`${result.error}\n${logs.join('\n')}`);
  process.exit(1);
}
const errors = logs.filter((l) => l.startsWith('error') || l.startsWith('pageerror'));
if (errors.length) console.error(errors.join('\n'));
const native = JSON.parse(await readFile(join(out, trample ? 'native.trample.json' : `native${clouds}.json`), 'utf8').catch(() => '[]'));
console.log(`renderer: ${result.renderer} (Chromium ${version}), timer: ${result.timer}`);
console.log('| pose | view | blades near / far (WebGL 2) | blades near / far (native) | grass GPU ms WebGL 2 (frame) | grass GPU ms native (frame) | scatter instances WebGL 2 / native | update ms | frame vs native: mean steps, > 8 steps |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- | --- |');
const shots = [];
for (const { png, ...shot } of result.shots) {
  const web = Buffer.from(png, 'base64');
  await writeFile(join(out, `${shot.pose}.${shot.view}${clouds}${aa}.web.png`), web);
  const n = native.find((e) => e.pose === shot.pose && e.view === shot.view);
  let diff = null;
  try {
    diff = compare(pixels(await readFile(join(out, `${shot.pose}.${shot.view}${clouds}.native.png`))), pixels(web));
  } catch {}
  shots.push({ ...shot, native: n ?? null, diff });
  const f = (v) => (v === null || v === undefined ? '–' : v.toFixed(2));
  console.log(
    `| ${shot.pose} | ${shot.view} | ${shot.blades.near} / ${shot.blades.far} | ${n ? `${n.near_blades} / ${n.far_blades}` : '–'} | ${f(shot.gpuMs.grass)} (${f(shot.gpuMs.frame)}) | ${f(n?.gpu_ms?.grass)} (${f(n?.gpu_ms?.frame)}) | ${shot.scatter?.instances ?? '–'} / ${n?.scatter_instances ?? '–'} | ${f(shot.cpuMs.update)} | ${diff ? `${diff.mean.toFixed(2)}, ${(100 * diff.over).toFixed(1)} %` : '–'} |`,
  );
}
if (result.trampleMs) {
  const n = native.find((e) => e.view === 'time')?.gpu_ms;
  const t = result.trampleMs;
  console.log('\n| trample (#590) | frame GPU ms, trail fresh | without a trample map | trample GPU ms | frame CPU ms fresh / without |');
  console.log('| --- | --- | --- | --- | --- |');
  console.log(`| WebGL 2 | ${t.frame} (fastest ${t.fastest?.frame}, spread ${t.spread?.frame}) | ${t.withoutTrample} (fastest ${t.fastest?.withoutTrample}, spread ${t.spread?.withoutTrample}) | ${t.trample} | ${t.cpuFrame} / ${t.cpuWithoutTrample} |`);
  if (n) console.log(`| native | ${n.frame.toFixed(3)} | ${n.without_trample.toFixed(3)} | ${n.trample.toFixed(3)} (grass pass ${n.grass_pass.toFixed(3)} / ${n.grass_pass_without_trample.toFixed(3)}) | – |`);
}
const ms = (s) => `${s.median} / ${s.p95} / ${s.max}`;
console.log('\n| mode | view | pose | cold fill: s (frames) | update ms median / p95 / max | frame CPU ms median / p95 / max |');
console.log('| --- | --- | --- | --- | --- | --- |');
for (const p of result.placement) {
  const mode = `${p.mode} (${p.workers} workers)`;
  for (const f of p.fills) {
    const fill = f.filled ? `${(f.filled.ms / 1000).toFixed(2)} (${f.filled.frames})` : 'not within 20 s';
    console.log(`| ${mode} | ${p.view} | ${f.pose} | ${fill} | ${ms(f.updateMs)} | ${ms(f.frameMs)} |`);
  }
}
console.log('\n| mode | view | move | caught up (frames) | squares waiting of in view, median / p95 (share) | update ms median / p95 / max | frame CPU ms median / p95 / max | blades kept |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- |');
for (const p of result.placement) {
  for (const m of p.moves) {
    const w = m.pending;
    console.log(
      `| ${p.mode} (${p.workers}) | ${p.view} | ${m.move} ${m.speed} m/s | ${m.caughtUp ?? 'never'} | ${w.median} / ${w.p95} of ${m.squares} (${(100 * w.share).toFixed(0)} %) | ${ms(m.updateMs)} | ${ms(m.frameMs)} | ${m.cachedBlades} |`,
    );
  }
}
const label = process.env.GRASS_LABEL ? `web.${process.env.GRASS_LABEL}.json` : trample ? 'web.trample.json' : 'web.json';
await writeFile(join(out, label), JSON.stringify({ renderer: result.renderer, chromium: version, cores: result.cores, shots, placement: result.placement, trampleMs: result.trampleMs ?? null }, null, 2));
process.exit(errors.length ? 1 : 0);
