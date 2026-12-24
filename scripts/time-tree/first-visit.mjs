// A page's first visit in Chromium: a fresh profile and no driver shader cache, so every pipeline
// compiles. Says when each WebGPU pipeline is first drawn or dispatched with, how long the page
// froze, and what the browser's GPU process did during the longest freezes: the compiles that
// blocked it. time-tree's run.mjs warms the caches first and sees the page's main thread only.
//
//   heavy --gpu bash scripts/gpu-timing.sh run -- node scripts/time-tree/first-visit.mjs \
//     --dist <label>=<dir> [--dist …] [--query 'renderer=webgpu'] [--rounds 5] [--seconds 15]
//     [--path <base>/]    # the page's path under each <dir>, for a build made for a sub-path
//     [--first <name>=<label regex>]… [--init <label>=<script>] [--trace] [--json <file>]
//
// `--first` names a pipeline by its label, for the summary's columns: when a frame first drew with it,
// which a freeze may hold off the screen until it ends. `--init` runs a script in one
// build's page before its own, to try a change on the real page before it is made in the engine.
// `--trace` also records the GPU process, which slows it: compare rounds without it.
// Chromium's own cache lives in the profile, NVIDIA's is switched off; other drivers may keep one.
// Evidence, not a gate.
import { readFile, writeFile } from 'node:fs/promises';
import { loadavg } from 'node:os';
import { parseArgs } from 'node:util';
import { chromium } from 'playwright';
import { withDistribution } from './distribution.mjs';

const { values } = parseArgs({
  options: {
    dist: { type: 'string', multiple: true },
    query: { type: 'string', default: '' },
    path: { type: 'string', default: '' },
    rounds: { type: 'string', default: '5' },
    seconds: { type: 'string', default: '15' },
    first: { type: 'string', multiple: true, default: [] },
    init: { type: 'string', multiple: true, default: [] },
    trace: { type: 'boolean', default: false },
    json: { type: 'string' },
  },
});
const pair = (s) => s.split(/=(.*)/s);
const GPU = ['--enable-unsafe-webgpu', '--enable-features=Vulkan,WebGPU', '--use-vulkan=native', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-gpu'];

/** Runs in the page before its scripts: pipeline creations, first uses and frames, in ms. */
const OBSERVE = () => {
  const log = (globalThis.firstVisit = { created: [], used: {}, frames: [] });
  const labels = new WeakMap();
  const patch = (type, name, make) => {
    const own = type?.prototype?.[name];
    if (own) type.prototype[name] = make(own);
  };
  for (const kind of ['Compute', 'Render']) {
    patch(globalThis.GPUDevice, `create${kind}Pipeline`, (own) => function (d) {
      const at = performance.now();
      const pipeline = own.call(this, d);
      labels.set(pipeline, `${kind}: ${d.label}`);
      log.created.push({ label: `${kind}: ${d.label}`, at, async: false });
      return pipeline;
    });
    patch(globalThis.GPUDevice, `create${kind}PipelineAsync`, (own) => function (d) {
      const entry = { label: `${kind}: ${d.label}`, at: performance.now(), async: true };
      log.created.push(entry);
      return own.call(this, d).then((pipeline) => {
        entry.ready = performance.now();
        labels.set(pipeline, entry.label);
        return pipeline;
      });
    });
    patch(globalThis[`GPU${kind}PassEncoder`], 'setPipeline', (own) => function (pipeline) {
      const label = labels.get(pipeline);
      if (label !== undefined) log.used[label] ??= performance.now();
      return own.call(this, pipeline);
    });
  }
  const tick = (at) => (log.frames.push(at), requestAnimationFrame(tick));
  requestAnimationFrame(tick);
};

async function visit(origin, init) {
  const browser = await chromium.launch({ headless: true, args: GPU, env: { ...process.env, __GL_SHADER_DISK_CACHE: '0' } });
  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('console', (m) => m.type() === 'error' && !/favicon/.test(m.location().url) && errors.push(m.text()));
    // Starting the GPU process is no part of the page.
    await page.goto(`${origin}favicon.ico`);
    await page.evaluate(() => navigator.gpu.requestAdapter());
    if (init) await page.addInitScript(init);
    await page.addInitScript(OBSERVE);
    const cdp = await browser.newBrowserCDPSession();
    const events = [];
    if (values.trace) {
      cdp.on('Tracing.dataCollected', ({ value }) => events.push(...value));
      await cdp.send('Tracing.start', { traceConfig: { includedCategories: ['gpu', 'gpu.dawn', 'disabled-by-default-gpu.dawn', 'toplevel', 'blink.user_timing', '__metadata'] }, transferMode: 'ReportEvents' });
    }
    await page.goto(`${origin}${values.path}?${values.query}`);
    await page.evaluate(() => performance.mark('first-visit'));
    const now = await page.evaluate(() => performance.now());
    await page.waitForTimeout(Math.max(0, Number(values.seconds) * 1000 - now));
    const log = await page.evaluate(() => (performance.mark('first-visit:end'), { ...firstVisit, end: performance.now() }));
    if (values.trace) {
      const complete = new Promise((r) => cdp.once('Tracing.tracingComplete', r));
      await cdp.send('Tracing.end');
      await complete;
    }
    return { ...log, errors: [...new Set(errors)].slice(0, 5), gpu: values.trace ? gpuProcess(events, log.end) : [] };
  } finally {
    await browser.close();
  }
}

/** The GPU process's main-thread slices of 20 ms or more, innermost, on the page's clock. */
function gpuProcess(events, end) {
  const mark = events.find((e) => e.name === 'first-visit:end');
  const gpu = events.find((e) => e.name === 'thread_name' && e.args.name === 'CrGpuMain');
  if (!mark || !gpu) return [];
  return events
    .filter((e) => e.ph === 'X' && e.pid === gpu.pid && e.tid === gpu.tid && e.dur >= 20_000)
    .map((e) => ({ at: (e.ts - mark.ts) / 1000 + end, ms: e.dur / 1000, name: e.name, label: e.args?.label ?? e.args?.data?.label ?? '' }))
    .sort((a, b) => a.at - b.at);
}

const freezes = ({ frames }) =>
  frames.slice(1).map((to, i) => ({ at: frames[i], ms: to - frames[i] })).sort((a, b) => b.ms - a.ms);
const firsts = values.first.map(pair).map(([name, match]) => ({ name, match: new RegExp(match) }));
const firstUse = ({ used }, { match }) =>
  Math.min(...Object.entries(used).filter(([label]) => match.test(label)).map(([, at]) => at));

const inits = Object.fromEntries(await Promise.all(values.init.map(pair).map(async ([label, file]) => [label, await readFile(file, 'utf8')])));
const builds = values.dist.map(pair);
const results = Object.fromEntries(builds.map(([label]) => [label, []]));
for (let round = 0; round < Number(values.rounds); round++) {
  for (const [label, dir] of round % 2 ? builds.toReversed() : builds) {
    const result = await withDistribution(dir, async () => ({ close: async () => {} }), (_, origin) => visit(origin, inits[label]), values.path);
    results[label].push(result);
    const longest = freezes(result)[0];
    console.error(`${label} ${round + 1}: longest freeze ${longest.ms.toFixed(0)} ms at ${(longest.at / 1000).toFixed(1)} s, ${firsts.map((f) => `${f.name} ${(firstUse(result, f) / 1000).toFixed(1)} s`).join(', ')}, load ${loadavg()[0].toFixed(0)}${result.errors.length ? `, ERRORS ${result.errors.join('; ')}` : ''}`);
  }
}
const median = (list) => list.toSorted((a, b) => a - b)[list.length >> 1];
const row = (cells) => `| ${cells.join(' | ')} |`;
console.log(row(['Build', 'Longest freeze', 'Frozen in all (over 100 ms)', ...firsts.map((f) => `First ${f.name}`)]));
console.log(row(['---', '---:', '---:', ...firsts.map(() => '---:')]));
for (const [label, runs] of Object.entries(results)) {
  const frozen = (r) => freezes(r).filter((f) => f.ms > 100).reduce((sum, f) => sum + f.ms, 0);
  console.log(row([label, `${median(runs.map((r) => freezes(r)[0].ms)).toFixed(0)} ms`, `${median(runs.map(frozen)).toFixed(0)} ms`, ...firsts.map((f) => `${(median(runs.map((r) => firstUse(r, f))) / 1000).toFixed(1)} s`)]));
}
if (values.json) await writeFile(values.json, JSON.stringify(results));
