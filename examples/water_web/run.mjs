// Renders the water evidence shots on WebGL 2 (main.js) in headless Chromium and compares each
// with the native `cargo run --example water` image of the same shot (#200). Evidence, not a gate.
//
//   cargo run --release --locked --example water
//   node examples/water_web/run.mjs
//
// Writes target/water/<shot>.web.png. WATER_VK_ICD points ANGLE's Vulkan at an ICD (lavapipe's on
// a software adapter); WATER_ANGLE=gl runs ANGLE on the system's OpenGL instead.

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
const out = join(root, 'target/water');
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
  args:
    process.env.WATER_ANGLE === 'gl'
      ? ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=gl']
      : ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native'],
  env: { ...process.env, ...(process.env.WATER_VK_ICD ? { VK_ICD_FILENAMES: process.env.WATER_VK_ICD } : {}) },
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

const page = await browser.newPage();
const logs = [];
page.on('console', (m) => logs.push(`${m.type()}: ${m.text()}`));
page.on('pageerror', (e) => logs.push(`pageerror: ${e.message}`));
await page.goto(`http://127.0.0.1:${server.address().port}/examples/water_web/index.html`);
const result = await (await page.waitForFunction(() => window.waterResult, null, { timeout: 300_000 })).jsonValue();
await browser.close();
server.close();
if (result.error) {
  console.error(`${result.error}\n${logs.join('\n')}`);
  process.exit(1);
}
const errors = logs.filter((l) => l.startsWith('error') || l.startsWith('pageerror'));
if (errors.length) console.error(errors.join('\n'));
console.log(`renderer: ${result.renderer}`);
console.log('| shot | mean max-channel difference (steps) | pixels > 8 steps |');
console.log('| --- | --- | --- |');
for (const shot of result.shots) {
  const web = Buffer.from(shot.png, 'base64');
  await writeFile(join(out, `${shot.name}.web.png`), web);
  const native = pixels(await readFile(join(out, `${shot.name}.native.png`)));
  const ours = pixels(web);
  const n = native.w * native.h;
  let [sum, over] = [0, 0];
  for (let i = 0; i < n * 4; i += 4) {
    let d = 0;
    for (let k = 0; k < 3; k++) d = Math.max(d, Math.abs(native.rgba[i + k] - ours.rgba[i + k]));
    sum += d;
    if (d > 8) over++;
  }
  console.log(`| ${shot.name} | ${(sum / n).toFixed(2)} | ${((100 * over) / n).toFixed(2)} % |`);
}
process.exit(errors.length ? 1 : 0);
