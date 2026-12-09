// Opens web/budget/ (#204) in Playwright's Chromium or Firefox on the hardware GPU, once per
// quality profile, and prints one JSON line per profile: the WebGPU page (`index.html`, the
// engine's wasm) or the WebGL 2 page (`webgl2.html`, three-lighting). The WebGL 2 page's frames go
// to target/budget_frame/<profile>.webgl2.png.
//
//   node web/budget/run.mjs [chromium|firefox] [webgpu|webgl2] [frames]

import { createServer } from 'node:http';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox } from 'playwright';
import { buildThreeLighting } from '../../packages/three-lighting/build.mjs';

const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
// The pages load three-lighting's build (packages/three-lighting/dist).
buildThreeLighting();
const [which = 'chromium', backend = 'webgpu', frames = '300'] = process.argv.slice(2);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const file = normalize(join(root, path.endsWith('/') ? `${path}index.html` : path));
  if (!file.startsWith(root)) return res.writeHead(403).end();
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
const browser =
  which === 'firefox'
    ? await firefox.launch({
        headless: true,
        firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true, 'webgl.enable-privileged-extensions': true },
      })
    : await chromium.launch({
        headless: true,
        args: [
          '--enable-unsafe-webgpu',
          '--enable-features=Vulkan,WebGPU',
          '--use-vulkan=native',
          '--ignore-gpu-blocklist',
          '--enable-gpu',
          '--use-angle=vulkan',
          '--enable-webgpu-developer-features',
          '--enable-webgl-draft-extensions',
          '--enable-privileged-webgl-extensions',
        ],
      });
const page = backend === 'webgl2' ? 'webgl2.html' : '';
let failed = false;
for (const profile of ['low', 'medium', 'high']) {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.address().port}/web/budget/${page}?profile=${profile}&frames=${frames}`);
  await tab.waitForFunction(() => globalThis.result !== undefined, null, { timeout: 300_000 });
  const { png, ...result } = await tab.evaluate(() => globalThis.result);
  await tab.close();
  if (png) {
    mkdirSync(join(root, 'target/budget_frame'), { recursive: true });
    writeFileSync(join(root, `target/budget_frame/${profile}.webgl2.png`), Buffer.from(png, 'base64'));
  }
  failed ||= Boolean(result.error);
  console.log(JSON.stringify({ browser: which, version: browser.version(), ...result, pageErrors: errors }));
}
await browser.close();
server.close();
process.exit(failed ? 1 : 0);
