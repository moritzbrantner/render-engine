// Renders the grass field's evidence scene on WebGL 2 (main.js) in headless Chromium on the
// machine's GPU, compares each frame with the native `cargo run --example grass_field` frame of
// the same pose and view, and prints the GPU and main-thread cost per GrassView (#304). Evidence,
// not a gate.
//
//   cargo run --release --locked --example grass_field -- --time
//   node examples/grass_web/run.mjs
//
// Writes target/grass_field/<pose>.<view>.web.png and target/grass_field/web.json. GRASS_ANGLE=gl
// runs ANGLE on the system's OpenGL instead of Vulkan.

import { createServer } from 'node:http';
import { readFile, writeFile } from 'node:fs/promises';
import { inflateSync } from 'node:zlib';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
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
await page.goto(`http://127.0.0.1:${server.address().port}/examples/grass_web/index.html`);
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
const native = JSON.parse(await readFile(join(out, 'native.json'), 'utf8').catch(() => '[]'));
console.log(`renderer: ${result.renderer} (Chromium ${version}), timer: ${result.timer}`);
console.log('| pose | view | blades near / far (WebGL 2) | blades near / far (native) | grass GPU ms WebGL 2 (frame) | grass GPU ms native (frame) | update ms | frame vs native: mean steps, > 8 steps |');
console.log('| --- | --- | --- | --- | --- | --- | --- | --- |');
const shots = [];
for (const { png, ...shot } of result.shots) {
  const web = Buffer.from(png, 'base64');
  await writeFile(join(out, `${shot.pose}.${shot.view}.web.png`), web);
  const n = native.find((e) => e.pose === shot.pose && e.view === shot.view);
  let diff = null;
  try {
    diff = compare(pixels(await readFile(join(out, `${shot.pose}.${shot.view}.native.png`))), pixels(web));
  } catch {}
  shots.push({ ...shot, native: n ?? null, diff });
  const f = (v) => (v === null || v === undefined ? '–' : v.toFixed(2));
  console.log(
    `| ${shot.pose} | ${shot.view} | ${shot.blades.near} / ${shot.blades.far} | ${n ? `${n.near_blades} / ${n.far_blades}` : '–'} | ${f(shot.gpuMs.grass)} (${f(shot.gpuMs.frame)}) | ${f(n?.gpu_ms?.grass)} (${f(n?.gpu_ms?.frame)}) | ${f(shot.cpuMs.update)} | ${diff ? `${diff.mean.toFixed(2)}, ${(100 * diff.over).toFixed(1)} %` : '–'} |`,
  );
}
console.log('\n| view | cold fill (frames at 4 ms) | update ms median / p95 / max / mean | placed blades/s | blades kept |');
console.log('| --- | --- | --- | --- | --- |');
for (const w of result.walks) {
  const u = w.updateMs;
  console.log(`| ${w.view} | ${w.framesToFill ?? '> 600'} | ${u.median} / ${u.p95} / ${u.max} / ${u.mean} | ${w.placedPerSecond} | ${w.cachedBlades} |`);
}
await writeFile(join(out, 'web.json'), JSON.stringify({ renderer: result.renderer, chromium: version, shots, walks: result.walks }, null, 2));
process.exit(errors.length ? 1 : 0);
