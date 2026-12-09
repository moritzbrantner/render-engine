// Opens web/materials/ (#213) in Playwright's Chromium or Firefox on the hardware GPU and prints
// the page's JSON result, with the browser and its version.
//
//   node web/materials/run.mjs [chromium|firefox] [webgpu|webgl2|gpugen|gpugen-webgl2] [frames] [query]
//
// `query` adds to the page's query string (`workload=field&anisotropy=1,4,8,16`, #262).
//
// The WebGPU page is index.html, the WebGL 2 fallback webgl2.html; `gpugen` and `gpugen-webgl2`
// are the GPU generation evaluation's pages (#214, gpu-gen.html, gpu-gen-webgl2.html). Chromium
// runs WebGPU with --enable-webgpu-developer-features (unquantised timestamps), as
// web/scale/run.mjs, and WebGL 2 on ANGLE's Vulkan, as examples/kit_web/run.mjs. Serves the
// repository root, so the kit (target/kits/procedural-materials), three (node_modules),
// three-lighting and the evaluation's reference (target/material-gpu-gen) resolve.

import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox } from 'playwright';
import { buildThreeLighting } from '../../packages/three-lighting/build.mjs';

const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
// The pages load three-lighting's build (packages/three-lighting/dist).
buildThreeLighting();
const [which = 'chromium', api = 'webgpu', frames = '300', query = ''] = process.argv.slice(2);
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
const chromiumArgs =
  api.endsWith('webgl2')
    ? ['--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native']
    : ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=vulkan', '--enable-webgpu-developer-features'];
const browser =
  which === 'firefox'
    ? await firefox.launch({ headless: true, firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true } })
    : await chromium.launch({ headless: true, args: chromiumArgs });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
const pages = { webgpu: '', webgl2: 'webgl2.html', gpugen: 'gpu-gen.html', 'gpugen-webgl2': 'gpu-gen-webgl2.html' };
if (!(api in pages)) throw new Error(`unknown page ${api}`);
await page.goto(`http://127.0.0.1:${server.address().port}/web/materials/${pages[api]}?frames=${frames}${query ? `&${query}` : ''}`);
await page.waitForFunction(() => globalThis.result !== undefined, null, { timeout: 1_800_000, polling: 1000 });
const result = await page.evaluate(() => globalThis.result);
console.log(JSON.stringify({ browser: `${which} ${browser.version()}`, ...result, page_errors: errors }));
await browser.close();
server.close();
process.exit(result.error ? 1 : 0);
