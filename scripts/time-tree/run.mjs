// Records a scenario of a built page in Chromium and prints where its time went (tree.mjs): the
// startup, from navigation to the scenario's `ready`, and its frames after that.
//
//   heavy --gpu bash scripts/gpu-timing.sh run -- node scripts/time-tree/run.mjs <scenario.mjs> \
//     --dist <label>=<dir> [--dist <label>=<dir>] [--runs 6] [--json <file>] [--keep <dir>]
//     [--uncapped]    # frames as fast as they go, not at the display's rate
//   node scripts/time-tree/run.mjs <scenario.mjs> --from <dir>     # traces --keep kept
//
// The build keeps its names (docs/time-tree.md says how). A scenario is a module of
//   query     the page's query string
//   ready     an expression true in the page once the startup is over
//   init      optional: a function run in the page before its scripts, for a `ready` it needs
//   frames    how many animation frames to follow then (0 for none)
//   rules     tree.mjs's rules for the main thread, the engine's from rules.mjs
//   play      optional: `async (page) => …` once ready, to start a walk or a fight; the frames
//             are counted from when it returns
//
// Startup columns are the fastest, the median and the slowest run, so a second that comes and
// goes shows where it goes; frame columns are the mean frame and the slowest. Evidence, not a
// gate: tests/scenarios.rs bounds what whole frames do. Tracing slows the page a little: compare
// trees with trees.
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { availableParallelism, loadavg, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
<<<<<<< Updated upstream
import { withDistribution } from './distribution.mjs';
import { plain, readTrace, reads, table, timeTree } from './tree.mjs';
=======
import { FRAME_MARK, plain, readTrace, reads, table, timeTree } from './tree.mjs';
>>>>>>> Stashed changes

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    dist: { type: 'string', multiple: true },
    runs: { type: 'string', default: '6' },
    query: { type: 'string', default: '' },
    json: { type: 'string' },
    keep: { type: 'string' },
    from: { type: 'string' },
    uncapped: { type: 'boolean', default: false },
  },
});
const scenario = await import(pathToFileURL(resolve(positionals[0])));
const runs = Number(values.runs);

<<<<<<< Updated upstream
const GPU = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-gpu', '--disable-gpu-vsync', '--disable-frame-rate-limit'];
=======
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml' };
async function serve(dir) {
  const root = resolve(dir);
  await readFile(join(root, 'index.html'));
  const server = createServer(async (req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = normalize(join(root, path.endsWith('/') ? `${path}index.html` : path));
    if (!file.startsWith(root)) return res.writeHead(403).end();
    try {
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'max-age=3600' }).end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  return `http://127.0.0.1:${server.address().port}/`;
}

const GPU = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-gpu'];
// Uncapped, a page outruns the GPU and then waits for it inside its own draw calls: the same work
// read as 0.3 ms of encoding or 1.5. At the display's rate that wait is idle time.
if (values.uncapped) GPU.push('--disable-gpu-vsync', '--disable-frame-rate-limit');
>>>>>>> Stashed changes
const CATEGORIES = ['devtools.timeline', 'blink.user_timing', 'disabled-by-default-v8.cpu_profiler', 'v8.execute', 'toplevel', 'v8.wasm', '__metadata'];

/** Marks the start, the scenario's `ready` and the end of the frames after it. */
const MARKS = ({ ready, frames, plays, frameMark }) => {
  globalThis.timeTreePlaying = !plays;
  performance.mark('time-tree:start');
  let left = null;
  const tick = () => {
    if (left === null) {
      let done = false;
      try {
        done = Boolean((0, eval)(ready));
      } catch {
        // The page has not made what `ready` reads yet.
      }
      if (done) {
        performance.mark('time-tree:ready');
        left = frames;
      }
    } else if (globalThis.timeTreePlaying) {
      performance.mark(frameMark);
      left--;
    }
    if (left !== null && left <= 0) {
      performance.mark('time-tree:end');
      globalThis.timeTreeDone = true;
    } else requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
};

async function record(browser, url) {
  const context = browser.contexts()[0];
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  if (scenario.init) await page.addInitScript(scenario.init);
  await page.addInitScript(MARKS, { ready: scenario.ready, frames: scenario.frames ?? 0, plays: Boolean(scenario.play), frameMark: FRAME_MARK });
  const cdp = await browser.newBrowserCDPSession();
  const events = [];
  cdp.on('Tracing.dataCollected', ({ value }) => {
    for (const e of value) if (reads(e)) events.push(e);
  });
  await cdp.send('Tracing.start', { traceConfig: { includedCategories: CATEGORIES }, transferMode: 'ReportEvents' });
  await page.goto(url);
  await page.waitForFunction(scenario.ready, null, { timeout: 120_000 });
  if (scenario.play) {
    await scenario.play(page);
    await page.evaluate('void (globalThis.timeTreePlaying = true)');
  }
  await page.waitForFunction('globalThis.timeTreeDone', null, { timeout: 300_000 });
  const complete = new Promise((r) => cdp.once('Tracing.tracingComplete', r));
  await cdp.send('Tracing.end');
  await complete;
  await page.close();
  if (errors.length) throw new Error(`${url}: ${errors.join('; ')}`);
  return events;
}

const busy = (t) => t.root.ms - (t.root.children.get('waiting')?.ms ?? 0);
const share = (t) => `${t.unexplained.toFixed(1)} of ${t.root.ms.toFixed(1)} ms unexplained (${((100 * t.unexplained) / t.root.ms).toFixed(0)} %)`;
const leading = (t) => t.functions.slice(0, 8).map(([name, ms]) => `  ${ms.toFixed(1).padStart(8)}  ${name.slice(0, 150)}`).join('\n');

const median = (list, of) => list.toSorted((a, b) => of(a) - of(b))[list.length >> 1];
const results = {};
let busiest = 0;
// Traces kept before, read again: with other rules, or to look closer.
if (values.from) {
  const files = (await readdir(values.from)).filter((f) => f.endsWith('.json')).sort();
  for (const label of new Set(files.map((f) => f.replace(/-\d+\.json$/, '')))) {
    const loads = [];
    for (const f of files.filter((f) => f.replace(/-\d+\.json$/, '') === label)) loads.push(read(JSON.parse(await readFile(join(values.from, f), 'utf8'))));
    results[label] = report(label, loads);
  }
}
const profiles = await mkdtemp(join(tmpdir(), 'time-tree-'));
try {
  for (const [label, dir] of (values.dist ?? []).map((d) => d.split(/=(.*)/s))) {
    const launch = () => chromium.launchPersistentContext(join(profiles, label), {
      headless: true, args: [...GPU, '--remote-debugging-port=0'], viewport: { width: 1920, height: 1080 },
    });
    const loads = await withDistribution(dir, launch, async (context, origin) => {
      const url = `${origin}?${[scenario.query, values.query].filter(Boolean).join('&')}`;
      const browser = { contexts: () => [context], newBrowserCDPSession: () => context.browser()?.newBrowserCDPSession() ?? context.newCDPSession(context.pages()[0]) };
      // The first use of the browser's GPU process and of its caches is no part of the page.
      await context.pages()[0].evaluate(async () => {
        document.createElement('canvas').getContext('2d').fillRect(0, 0, 1, 1);
      });
      const samples = [];
      for (let run = -1; run < runs; run++) {
        const events = await record(browser, url);
        if (run < 0) continue;
        if (values.keep) {
          await mkdir(values.keep, { recursive: true });
          await writeFile(join(values.keep, `${label}-${run}.json`), JSON.stringify(events));
        }
        samples.push(read(events));
        const load = loadavg()[0];
        busiest = Math.max(busiest, load);
        console.error(`${label} ${run + 1}/${runs}: startup ${samples.at(-1).startup.root.ms.toFixed(0)} ms, load ${load.toFixed(1)}`);
      }
      return samples;
    });
    results[label] = report(label, loads);
  }
} finally {
  await rm(profiles, { recursive: true, force: true });
}
// Other processes stretch every part of a tree: a startup of 4 s took 5 to 12 at a load of 12 to 14.
if (busiest > availableParallelism() / 4) console.log(`\nBUSY MACHINE: load ${busiest.toFixed(1)}. Compare shares, not milliseconds, or record again.`);
if (values.json) await writeFile(values.json, JSON.stringify(results, null, 1));

function read(events) {
  const trace = readTrace(events);
  const [start, ready] = ['start', 'ready'].map((m) => trace.marks.get(`time-tree:${m}`));
  const tree = (from, to, options) => timeTree(trace, ready.thread, from, to, scenario.rules, options);
  const paced = { paced: !values.uncapped };
  const edges = trace.frames;
  const frames = edges.slice(1).map((to, i) => tree(edges[i], to, paced));
  return { startup: tree(start.ts, ready.ts), whole: frames.length ? tree(edges[0], edges.at(-1), paced) : null, frames };
}

function report(label, loads) {
  const by = loads.toSorted((a, b) => a.startup.root.ms - b.startup.root.ms);
  const columns = [['fastest', by[0]], ['median', by[by.length >> 1]], ['slowest', by.at(-1)]];
  console.log(`\n## ${label}: startup, ${loads.length} loads\n`);
  console.log(table(columns.map(([name, l]) => ({ label: name, root: l.startup.root })), 5));
  const slowest = by.at(-1).startup;
  console.log(`\nslowest: ${share(slowest)}, in\n${leading(slowest)}`);
  const out = { startup: Object.fromEntries(columns.map(([name, l]) => [name, plain(l.startup.root)])) };
  const flown = loads.filter((l) => l.whole);
  if (flown.length) {
    const load = median(flown, (l) => l.whole.root.ms);
    const mean = scale(load.whole, 1 / load.frames.length);
    const worst = load.frames.reduce((a, b) => (busy(b) > busy(a) ? b : a));
    console.log(`\n## ${label}: ${load.frames.length} frames\n`);
    console.log(table([{ label: 'mean frame', root: mean.root }, { label: 'slowest', root: worst.root }], 0.02, 2));
    console.log(`\nmean frame: ${share(mean)}, in\n${leading(mean)}`);
    out.frames = { mean: plain(mean.root), slowest: plain(worst.root) };
  }
  return out;
}

function scale({ root, unexplained, functions }, by) {
  const node = (n) => ({ name: n.name, ms: n.ms * by, children: new Map([...n.children].map(([k, c]) => [k, node(c)])) });
  return { root: node(root), unexplained: unexplained * by, functions: functions.map(([k, ms]) => [k, ms * by]) };
}
