// Opens web/first-draws/ (#335) once per mode and round, each in a freshly launched Playwright
// Chromium or Firefox (a fresh profile: empty browser shader caches) with an empty NVIDIA driver
// shader cache (__GL_SHADER_DISK_CACHE_PATH), on the hardware GPU, alternating the modes. Prints
// one JSON line per run, then the longest frame per mode and anti-aliasing (`msaa`, `taa`, #371)
// over the rounds. The tickets mode reports pipeline requests and timings for each queue transition.
//
//   [GROUND=plain|layered|hex] node web/first-draws/run.mjs [chromium|firefox] [rounds] [modes,…] [msaa,taa]

import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox } from 'playwright';

const root = resolve(fileURLToPath(new URL('../..', import.meta.url)));
const [which = 'chromium', rounds = '3', list = 'first-draw,async,warm-up,async-warm-up', aaList = 'msaa'] =
  process.argv.slice(2);
const modes = list.split(',');
const variants = modes.flatMap((mode) => aaList.split(',').map((aa) => ({ mode, aa })));
const types = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  const file = normalize(join(root, path.endsWith('/') ? `${path}index.html` : path));
  if (!file.startsWith(root)) return res.writeHead(403).end();
  try {
    const body = readFileSync(file);
    res.writeHead(200, {
      'content-type': types[extname(file)] ?? 'application/octet-stream',
      'cross-origin-opener-policy': 'same-origin',
      'cross-origin-embedder-policy': 'require-corp',
    });
    res.end(body);
  } catch {
    res.writeHead(404).end();
  }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;

async function once({ mode, aa }) {
  const cache = mkdtempSync(join(process.env.FIRST_DRAWS_CACHE ?? tmpdir(), 'first-draws-'));
  const env = { ...process.env, __GL_SHADER_DISK_CACHE_PATH: cache };
  const browser =
    which === 'firefox'
      ? await firefox.launch({ headless: true, env, firefoxUserPrefs: { 'dom.webgpu.enabled': true, 'gfx.webgpu.ignore-blocklist': true } })
      : await chromium.launch({
          headless: true,
          env,
          args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--ignore-gpu-blocklist', '--enable-gpu', '--use-angle=vulkan'],
        });
  try {
    const page = await browser.newPage({ viewport: { width: 960, height: 600 } });
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await page.goto(`${origin}/web/first-draws/?mode=${mode}&aa=${aa}&ground=${process.env.GROUND ?? 'plain'}`);
    await page.waitForFunction(() => globalThis.result !== undefined, null, { timeout: 400_000 });
    const result = await page.evaluate(() => globalThis.result);
    return { browser: which, version: browser.version(), ...result, pageErrors: errors.slice(0, 5) };
  } finally {
    await browser.close();
    rmSync(cache, { recursive: true, force: true });
  }
}

const runs = [];
for (let round = 0; round < Number(rounds); round++) {
  for (const variant of variants) {
    const result = await once(variant);
    if (variant.mode === 'tickets' && !result.error && result.pageErrors.length === 0 && process.env.RENDER_WORK_DIR) {
      writeFileSync(join(process.env.RENDER_WORK_DIR, 'webgpu-pipeline-tickets.jsonl'), result.samples.map(s => JSON.stringify(s)).join('\n'));
    }
    runs.push(result);
    console.log(JSON.stringify({ round, ...result }));
  }
}
const summary = Object.fromEntries(
  variants.filter(v => v.mode !== 'tickets').map(({ mode, aa }) => {
    const of = runs.filter((r) => r.mode === mode && r.aa === aa && !r.error);
    const max = (key) => Math.max(...of.map((r) => r[key] ?? NaN));
    const values = (key) => of.map((r) => r[key]);
    return [
      `${mode} ${aa}`,
      {
        runs: of.length,
        longestFrameMs: Math.max(max('firstFrameMs'), max('longestBeforeRevealMs'), max('longestFromRevealMs')),
        firstFrameMs: values('firstFrameMs'),
        longestFromRevealMs: values('longestFromRevealMs'),
        longestLatencyMs: values('longestLatencyMs'),
        warmUpMs: values('warmUpMs'),
        kitDrawnAfterMs: values('kitDrawnAfterMs'),
      },
    ];
  }),
);
if (Object.keys(summary).length) console.log(JSON.stringify({ browser: which, summary }));
server.close();
process.exit(runs.some((r) => r.error || (r.mode === 'tickets' && r.pageErrors.length)) ? 1 : 0);
