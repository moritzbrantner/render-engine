import assert from 'node:assert/strict';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
<<<<<<< Updated upstream
import { withDistribution } from './distribution.mjs';
import { UNEXPLAINED, functionName, readTrace, table, timeTree } from './tree.mjs';
=======
import { FRAME_MARK, UNEXPLAINED, functionName, readTrace, table, timeTree } from './tree.mjs';
>>>>>>> Stashed changes

const MAIN = '1/10';
/** A trace whose main thread runs `stacks` (root first) for 1 ms each from t = 0. */
function trace(stacks, more = []) {
  const profile = (tid, id, startTime, list) => {
    const nodes = [{ id: 1, callFrame: { functionName: '(root)' } }];
    const ids = new Map();
    const samples = list.map((stack) => {
      let parent = 1;
      let path = '';
      for (const name of stack) {
        path += `/${name}`;
        if (!ids.has(path)) {
          ids.set(path, nodes.length + 1);
          nodes.push({ id: nodes.length + 1, parent, callFrame: { functionName: name, url: `http://x/assets/script${tid}.worker-Ab1.js` } });
        }
        parent = ids.get(path);
      }
      return parent;
    });
    return [
      { name: 'Profile', pid: 1, tid, id, ts: startTime, args: { data: { startTime } } },
      // The last sample only ends the one before.
      { name: 'ProfileChunk', pid: 1, tid: 99, id, ts: startTime + 1, args: { data: { cpuProfile: { nodes, samples: [...samples, samples.at(-1)] }, timeDeltas: [0, ...samples.map(() => 1000)] } } },
    ];
  };
  return readTrace([...profile(10, '0x1', 0, stacks), ...more.flatMap((m) => (Array.isArray(m) ? profile(...m) : [m]))]);
}
const RULES = [
  { name: 'frame', match: '^draw$', children: [{ name: 'prepare', match: 'prepare', children: [{ name: 'cull', match: 'cull' }] }, { name: 'encode', match: 'encode' }] },
  { name: 'kits', match: 'load_kits', children: [{ name: 'decode', match: 'transcode' }] },
];
const at = (root, ...path) => path.reduce((n, name) => n?.children.get(name), root)?.ms ?? 0;

test('time goes to the innermost rule, and what no rule names is unexplained', () => {
  const t = trace([
    ['draw', 'prepare', 'cull', 'dot'],
    ['draw', 'prepare', 'sort'],
    ['draw', 'encode'],
    ['draw', 'mystery'],
    ['load_kits', 'transcode'],
    ['load_kits', 'mystery'],
    ['mystery', 'inner'],
    ['(garbage collector)'],
    ['(program)'],
  ]);
  // Without the browser's events its own time has no name either.
  const { root, unexplained, functions } = timeTree(t, MAIN, 0, 9000, RULES);
  assert.equal(root.ms, 9);
  assert.deepEqual([at(root, 'frame'), at(root, 'frame', 'prepare'), at(root, 'frame', 'prepare', 'cull')], [4, 2, 1]);
  // The rest of a rule stays visible under it.
  assert.equal(at(root, 'frame', UNEXPLAINED), 1);
  assert.equal(at(root, 'kits', UNEXPLAINED), 1);
  assert.equal(at(root, UNEXPLAINED), 1);
  assert.equal(unexplained, 5);
  assert.deepEqual(functions, [['mystery', 2], ['sort', 1], ['inner', 1], ['browser: native', 1]]);
  // Every millisecond is in exactly one child.
  const whole = (n) => n.children.size === 0 || Math.abs([...n.children.values()].reduce((s, c) => s + c.ms, 0) - n.ms) < 1e-9 && [...n.children.values()].every(whole);
  assert.ok(whole(root));
});

test('idle time names what ran meanwhile', () => {
  const t = trace(
    [['(idle)'], ['(idle)'], ['(idle)'], ['draw', 'encode']],
    [
      [20, '0x2', 0, [['generate'], ['(idle)'], ['(idle)']]],
      { name: 'thread_name', pid: 1, tid: 20, args: { name: 'DedicatedWorker thread' } },
      { name: 'ResourceSendRequest', pid: 1, tid: 10, ts: 100, args: { data: { requestId: '7', url: 'http://x/kit' } } },
      { name: 'ResourceFinish', pid: 1, tid: 10, ts: 1900, args: { data: { requestId: '7' } } },
    ],
  );
  const { root, unexplained } = timeTree(t, MAIN, 0, 4000, RULES);
  assert.equal(at(root, 'waiting', 'workers: script20'), 1);
  assert.equal(at(root, 'waiting', 'network'), 1);
  assert.equal(at(root, 'waiting', UNEXPLAINED), 1);
  assert.equal(unexplained, 1);
  // At the display's rate what is left of a frame needs no explaining.
  const frame = timeTree(t, MAIN, 0, 4000, RULES, { paced: true });
  assert.equal(at(frame.root, 'waiting', 'for the next frame'), 1);
  assert.equal(frame.unexplained, 0);
});

test('native time is the browser task it falls in, and waiting between tasks', () => {
  const task = (ts, dur, src_func, name = 'ThreadControllerImpl::RunTask') => ({ name, cat: 'toplevel', ph: 'X', pid: 1, tid: 10, ts, dur, args: { src_func } });
  const t = trace(
    ['(program)', '(program)', '(program)', '(program)'].map((s) => [s]),
    [task(0, 1000, 'OnHandleReady_SimpleWatcher'), task(1000, 1000, 'Post'), task(1100, 800, undefined, 'wasm.FinishStreaming'), task(2000, 1000, 'Mystery')],
  );
  const { root, unexplained, functions } = timeTree(t, MAIN, 0, 4000, RULES);
  assert.equal(at(root, 'browser', 'receive downloads and messages'), 1);
  assert.equal(at(root, 'browser', 'compile WebAssembly'), 1);
  assert.equal(at(root, 'browser', UNEXPLAINED), 1);
  assert.equal(at(root, 'waiting', UNEXPLAINED), 1);
  assert.equal(unexplained, 2);
  assert.ok(functions.some(([name]) => name === 'browser: Mystery'));
});

test('a window is cut at its ends, and time without samples is said to be', () => {
  const t = trace([['draw', 'encode'], ['draw', 'encode'], ['draw', 'encode']]);
  assert.equal(timeTree(t, MAIN, 500, 2500, RULES).root.ms, 2);
  const { root, unexplained } = timeTree(t, MAIN, 0, 13_000, RULES);
  assert.equal(root.ms, 13);
  assert.equal(unexplained, 10);
});

test('trees print side by side', () => {
  const fast = timeTree(trace([['draw', 'encode']]), MAIN, 0, 1000, RULES);
  const slow = timeTree(trace([['draw', 'encode'], ['load_kits', 'transcode'], ['load_kits', 'transcode']]), MAIN, 0, 3000, RULES);
  const lines = table([{ label: 'fast', root: fast.root }, { label: 'slow', root: slow.root }]).split('\n');
  assert.match(lines[1], /^total +1 +3$/);
  assert.match(lines[2], /^ {2}kits +0 +2$/);
  assert.equal(functionName({ functionName: 'a[0123456789abcdef]::b::h0123456789abcdef' }), 'a::b');
});

<<<<<<< Updated upstream
test('each distribution closes its browser and local server even after a failed trace', async (t) => {
  const dir = await mkdtemp(join(tmpdir(), 'time-tree-site-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await writeFile(join(dir, 'index.html'), 'ready');
  for (const fail of [false, true]) {
    let url;
    let closed = 0;
    const context = { async close() { closed++; } };
    const recording = withDistribution(dir, async () => context, async (browser, origin) => {
      assert.equal(browser, context);
      url = origin;
      const response = await fetch(url, { headers: { connection: 'close' } });
      const body = await response.text();
      if (fail) throw new Error('trace failed');
      return body;
    });
    if (fail) await assert.rejects(recording, /trace failed/);
    else assert.equal(await recording, 'ready');
    assert.equal(closed, 1);
    await assert.rejects(fetch(url), (error) => error.cause?.code === 'ECONNREFUSED');
  }
=======
test('a frame starts at the recorder\'s mark, however many callbacks it fires', () => {
  const at = (name, ts, cat) => ({ name, cat, ph: 'I', pid: 1, tid: 10, ts });
  const mark = (ts) => at(FRAME_MARK, ts, 'blink.user_timing');
  const t = trace([['draw']], [mark(100), at('FireAnimationFrame', 110, 'devtools.timeline'), at('FireAnimationFrame', 900, 'devtools.timeline'), mark(16_100)]);
  assert.deepEqual(t.frames, [100, 16_100]);
>>>>>>> Stashed changes
});
