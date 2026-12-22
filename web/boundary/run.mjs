// What a wasm game pays to hand its mirrored World (#551) to three-lighting's WorldMirror each
// frame, per kind of edit, in V8 without a GPU: the time in Rust, copying to JavaScript, and in
// `WorldMirror.apply`, the bytes that cross, and how far the wasm heap grew (it never shrinks).
// Run by scripts/web-boundary.sh; docs/wasm-boundary.md reads the numbers.
//
//   node web/boundary/run.mjs <pkg dir> [frames, default 300] [cells, default 256,inf] [--json]
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { WorldMirror } from '../../packages/three-lighting/dist/world-mirror.js';

const args = process.argv.slice(2).filter((a) => a !== '--json');
const json = process.argv.includes('--json');
const pkg = resolve(args[0]);
const frames = Number(args[1] ?? 300);
const cells = (args[2] ?? '256,inf').split(',');

/** The edits of one frame, by name (web/examples/boundary_bench/main.rs). */
const EDITS = {
  idle: 'nothing but the frame itself',
  unit: '1 instance moves',
  units: '1000 instances move',
  cloth: '1 mesh of 325 vertices deforms',
  figures: '32 skins of 64 joints pose',
  held: '32 skins of 64 joints, one pose changes',
  colors: '64 materials change colour',
  route: 'a walk: levels of detail change, chunks stream',
};

const { default: init, Boundary } = await import(pathToFileURL(`${pkg}/boundary_bench.js`));
const module = await WebAssembly.compile(await readFile(`${pkg}/boundary_bench_bg.wasm`));

const quantile = (values, q) => values.toSorted((a, b) => a - b)[Math.floor((values.length - 1) * q)];
const MIB = 2 ** 20;
const results = [];
const wasm = await init({ module_or_path: module });
for (const cell of cells) {
  const world = new Boundary(cell === 'inf' ? Infinity : Number(cell));
  const mirror = new WorldMirror();
  /** One frame: `[rust ms, copy ms, apply ms, the changes' work]`. */
  const frame = (kind, f) => {
    const t0 = performance.now();
    world.edit(kind, f);
    world.take(f);
    const t1 = performance.now();
    const changes = world.hand_over();
    const t2 = performance.now();
    mirror.apply(changes);
    return [t1 - t0, t2 - t1, performance.now() - t2, changes.work];
  };
  const heap = () => wasm.memory.buffer.byteLength / MIB;
  const [rust, copy, apply, work] = frame('idle', 0);
  results.push({
    cell,
    edit: 'load',
    what: `${world.instances()} instances, ${world.batches()} batches`,
    rust: [rust, rust],
    copy: [copy, copy],
    apply: [apply, apply],
    rows: work.rows,
    bytes: work.dataBytes + work.commandBytes,
    heapMib: heap(),
  });
  for (const [edit, what] of Object.entries(EDITS)) {
    // A kind's first frames only warm V8's tiers up.
    const warm = edit === 'route' ? 0 : 30;
    const samples = [];
    for (let f = 1; f <= frames + warm; f++) {
      const sample = frame(edit, f);
      if (f > warm) samples.push(sample);
    }
    const spread = (i) => [0.5, 0.99].map((q) => quantile(samples.map((s) => s[i]), q));
    const median = (of) => quantile(samples.map((s) => of(s[3])), 0.5);
    results.push({
      cell,
      edit,
      what,
      rust: spread(0),
      copy: spread(1),
      apply: spread(2),
      rows: median((w) => w.rows),
      bytes: median((w) => w.dataBytes + w.commandBytes),
      heapMib: heap(),
    });
  }
  mirror.dispose();
  world.free();
}

if (json) {
  console.log(JSON.stringify(results, null, 1));
} else {
  const ms = ([p50, p99]) => `${p50.toFixed(2)} / ${p99.toFixed(2)}`;
  console.log('| cell | edit | Rust p50 / p99 ms | copy ms | apply ms | rows | KB | wasm heap MiB |');
  console.log('| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |');
  for (const r of results) {
    console.log(`| ${r.cell} | ${r.edit}: ${r.what} | ${ms(r.rust)} | ${ms(r.copy)} | ${ms(r.apply)} | ${r.rows} | ${(r.bytes / 1024).toFixed(1)} | ${r.heapMib.toFixed(0)} |`);
  }
}
