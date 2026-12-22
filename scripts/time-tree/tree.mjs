// A time tree of a page from a Chromium trace: where the main thread's wall-clock time went in a
// window, by a scenario's rules, with what the rules do not name kept as its own number, and
// what the page waited for while it was idle. scripts/time-tree/run.mjs records the trace;
// docs/time-tree.md reads the result.

/** Samples that are the profiler's own states, not functions. */
const IDLE = '(idle)';
const NATIVE = '(program)';
const GC = '(garbage collector)';

/** The browser's own work on a thread, by the innermost event or the task's origin. */
const BROWSER = [
  // Blink's WidgetBase::Shutdown, a second after a page is replaced: it waits for the compositor
  // and the GPU, 0.1 to 1 s here, whatever the new page does.
  ['tear down the page before', /^Shutdown$/],
  ['receive downloads and messages', /SimpleWatcher|BeginRead|NotifyResource|mojo|HandlePostMessage|^Accept$/],
  ['compile WebAssembly', /^wasm\.|compileModule|produceModuleCache/],
  ['layout, paint, frame', /BeginMainFrame|Layout|Layer|Paint|FireAnimationFrame|HitTest|GpuControl/],
  ['garbage collection', /Sweep|_GC_|GC\b|cppgc/],
  ['native part of calls', /FunctionCall|RunMicrotasks|EventDispatch|TimerFire|evaluateModule|HandleInterrupts/],
];
const TASK = /RunTask$/;
/** The events of a trace `readTrace` reads; the rest of a recording can go. */
export const reads = (e) =>
  READ.has(e.name) || (e.cat?.includes('blink.user_timing') ?? false) || (e.ph === 'X' && e.dur >= 100 && (TASK.test(e.name) || BROWSER.some(([, match]) => match.test(e.name))));
const READ = new Set(['thread_name', 'Profile', 'ProfileChunk', 'ResourceSendRequest', 'ResourceFinish']);
/** The `performance.mark` that starts each frame of the page. */
export const FRAME_MARK = 'time-tree:frame';

/** A function's name without Rust's hashes and generic shims' noise. */
export const functionName = ({ functionName: name, url = '', lineNumber = 0 }) =>
  name ? name.replace(/\[[0-9a-f]{16}\]/g, '').replace(/::h[0-9a-f]{16}$/, '') : `(anonymous ${url.split('/').pop()}:${lineNumber})`;

/**
 * A trace's threads with their samples (`{ ts, dur, stack }`, microseconds, root first), its
 * `performance.mark`s, frame starts and network requests.
 */
export function readTrace(events) {
  const names = new Map();
  const spans = new Map();
  const profiles = new Map();
  const requests = new Map();
  const marks = new Map();
  const frames = [];
  const key = (e) => `${e.pid}/${e.id}`;
  for (const e of [...events].sort((a, b) => (a.ts ?? 0) - (b.ts ?? 0))) {
    const data = e.args?.data;
    if (e.ph === 'X' && e.dur) {
      const thread = `${e.pid}/${e.tid}`;
      if (!spans.has(thread)) spans.set(thread, []);
      spans.get(thread).push({ start: e.ts, end: e.ts + e.dur, name: e.name, from: e.args?.src_func });
    }
    switch (e.name) {
      case 'thread_name':
        names.set(`${e.pid}/${e.tid}`, e.args.name);
        break;
      case 'Profile':
        profiles.set(key(e), { pid: e.pid, tid: e.tid, at: data.startTime, nodes: new Map(), samples: [] });
        break;
      case 'ProfileChunk': {
        const p = profiles.get(key(e));
        if (!p) break;
        for (const n of data.cpuProfile?.nodes ?? []) {
          p.nodes.set(n.id, { name: functionName(n.callFrame), parent: n.parent });
          p.url ??= n.callFrame.url || undefined;
        }
        (data.cpuProfile?.samples ?? []).forEach((id, i) => {
          p.at += data.timeDeltas[i];
          p.samples.push({ ts: p.at, id });
        });
        break;
      }
      case 'ResourceSendRequest':
        requests.set(`${e.pid}/${data.requestId}`, { url: data.url, start: e.ts, end: Infinity });
        break;
      case 'ResourceFinish':
        if (requests.has(`${e.pid}/${data.requestId}`)) requests.get(`${e.pid}/${data.requestId}`).end = e.ts;
        break;
      // The recorder's own mark, once a frame: a page may fire several callbacks in one.
      case FRAME_MARK:
        frames.push(e.ts);
        break;
      default:
        if (e.cat?.includes('blink.user_timing')) marks.set(e.name, { ts: e.ts, thread: `${e.pid}/${e.tid}` });
    }
  }
  const threads = [...profiles.values()].map(({ pid, tid, nodes, samples, url }) => {
    const stacks = new Map();
    const stack = (id) => {
      if (!stacks.has(id)) {
        const n = nodes.get(id);
        const above = n?.parent === undefined ? [] : stack(n.parent);
        stacks.set(id, n && n.name !== '(root)' ? [...above, n.name] : above);
      }
      return stacks.get(id);
    };
    samples.sort((a, b) => a.ts - b.ts);
    const id = `${pid}/${tid}`;
    return {
      id,
      // A worker is named by its script.
      name: /Worker/.test(names.get(id)) && url ? url.split('/').pop().replace(/[-.].*$/, '') : (names.get(id) ?? id),
      worker: /Worker/.test(names.get(id)),
      spans: spans.get(id) ?? [],
      samples: samples.map((s, i) => ({ ts: s.ts, dur: (samples[i + 1]?.ts ?? s.ts) - s.ts, stack: stack(s.id) })),
    };
  });
  return { threads, marks, frames, requests: [...requests.values()] };
}

const node = (name) => ({ name, ms: 0, children: new Map() });
const child = (parent, name) => {
  if (!parent.children.has(name)) parent.children.set(name, node(name));
  return parent.children.get(name);
};

/** What no rule names, wherever it is in the tree. */
export const UNEXPLAINED = '(unexplained)';

/**
 * The main thread's time from `from` to `to` (microseconds) as a tree of milliseconds. `rules`
 * are `{ name, match, children? }`: a stack belongs to the first rule whose `match` (a regular
 * expression) one of its functions fits, then to the first of that rule's `children` a function
 * further in fits. A stack no rule fits is unexplained, and so is time in a rule
 * that has children none of which fit.
 *
 * `paced`: the window is frames at the display's rate, where idle time is what is left of them.
 *
 * Returns `{ root, unexplained, functions }`: the tree, its unexplained milliseconds, and the
 * functions they were spent in (self time), largest first.
 */
export function timeTree(trace, thread, from, to, rules, { paced = false } = {}) {
  const compiled = compile(rules);
  const root = node('total');
  const functions = new Map();
  let unexplained = 0;
  const main = trace.threads.find((t) => t.id === thread);
  if (!main) throw new Error(`the trace has no samples of thread ${thread}`);
  const others = trace.threads.filter((t) => t.worker && t.id !== thread).map((t) => ({ name: t.name, busy: busy(t) }));
  const spend = (path, ms, missed) => {
    let at = root;
    at.ms += ms;
    for (const name of path) {
      at = child(at, name);
      at.ms += ms;
    }
    if (missed) {
      unexplained += ms;
      functions.set(missed, (functions.get(missed) ?? 0) + ms);
    }
  };
  let covered = from;
  const native = innermost(main.spans);
  const wait = (middle, ms) => {
    const running = [...new Set(others.filter((o) => within(o.busy, middle)).map((o) => o.name))].sort();
    if (running.length) spend(['waiting', `workers: ${running.join(', ')}`], ms);
    else if (trace.requests.some((r) => r.start <= middle && middle < r.end)) spend(['waiting', 'network'], ms);
    else if (paced) spend(['waiting', 'for the next frame'], ms);
    else spend(['waiting', UNEXPLAINED], ms, 'idle, no worker or request running');
  };
  for (const s of main.samples) {
    const start = Math.max(s.ts, from);
    const end = Math.min(s.ts + s.dur, to);
    if (end <= start) continue;
    covered = end;
    const ms = (end - start) / 1000;
    const leaf = s.stack.at(-1);
    const middle = (start + end) / 2;
    if (leaf === IDLE) wait(middle, ms);
    else if (leaf === NATIVE && s.stack.length === 1) {
      const on = native(middle);
      // The profiler calls a thread between two tasks native, not idle.
      if (on === null && main.spans.some((e) => TASK.test(e.name))) wait(middle, ms);
      else {
        const what = on && TASK.test(on.name) ? (on.from ?? on.name) : (on?.name ?? 'native');
        const kind = BROWSER.find(([, match]) => match.test(what));
        spend(['browser', kind?.[0] ?? UNEXPLAINED], ms, kind ? null : `browser: ${what}`);
      }
    }
    else if (leaf === GC && s.stack.length === 1) spend(['garbage collection'], ms);
    else {
      const { path, missed } = classify(s.stack, compiled);
      spend(path, ms, missed ? leaf : null);
    }
  }
  // Before the first sample and past the last the profiler saw nothing.
  const unseen = (to - from) / 1000 - root.ms;
  if (unseen > 1) spend([UNEXPLAINED], unseen, `no samples (from ${((covered - from) / 1000).toFixed(0)} ms)`);
  return { root, unexplained, functions: [...functions].sort((a, b) => b[1] - a[1]) };
}

const compile = (rules = []) =>
  rules.map((r) => ({ ...r, match: new RegExp(r.match), children: compile(r.children) }));

function classify(stack, rules) {
  const path = [];
  let from = 0;
  let level = rules;
  while (level.length) {
    let hit = null;
    for (const rule of level) {
      const at = stack.findIndex((name, i) => i >= from && rule.match.test(name));
      if (at >= 0) {
        hit = { rule, at };
        break;
      }
    }
    if (!hit) {
      path.push(UNEXPLAINED);
      return { path, missed: true };
    }
    path.push(hit.rule.name);
    from = hit.at;
    level = hit.rule.children;
  }
  return { path, missed: false };
}

/** Which of nested `spans` (by start) is the innermost at a time; the times asked for only grow. */
function innermost(spans) {
  let next = 0;
  let open = [];
  return (ts) => {
    for (; next < spans.length && spans[next].start <= ts; next++) open.push(spans[next]);
    open = open.filter((e) => e.end > ts);
    return open.at(-1) ?? null;
  };
}

/** The intervals a thread runs anything, merged over gaps under a millisecond. */
function busy(thread) {
  const runs = [];
  for (const s of thread.samples) {
    if ([IDLE, NATIVE, undefined].includes(s.stack.at(-1))) continue;
    const last = runs.at(-1);
    if (last && s.ts - last[1] < 1000) last[1] = Math.max(last[1], s.ts + s.dur);
    else runs.push([s.ts, s.ts + s.dur]);
  }
  return runs;
}

const within = (runs, ts) => {
  let [low, high] = [0, runs.length];
  while (low < high) {
    const middle = (low + high) >> 1;
    if (runs[middle][1] <= ts) low = middle + 1;
    else high = middle;
  }
  return low < runs.length && runs[low][0] <= ts;
};

/**
 * Trees side by side, one column each (`[{ label, root }]`), sorted by the last's milliseconds;
 * rows under `floor` ms in every column are summed into their parent only.
 */
export function table(columns, floor = 1, digits = 0) {
  const rows = [];
  const visit = (nodes, depth) => {
    const name = nodes.find(Boolean).name;
    rows.push([`${'  '.repeat(depth)}${name}`, ...nodes.map((n) => (n ? n.ms : 0))]);
    const names = [...new Set(nodes.flatMap((n) => (n ? [...n.children.keys()] : [])))];
    names
      .map((k) => nodes.map((n) => n?.children.get(k)))
      .filter((of) => of.some((n) => n && n.ms >= floor))
      .sort((a, b) => Math.max(...b.map((n) => n?.ms ?? 0)) - Math.max(...a.map((n) => n?.ms ?? 0)))
      .forEach((of) => visit(of, depth + 1));
  };
  visit(columns.map((c) => c.root), 0);
  const width = Math.max(...rows.map((r) => r[0].length));
  const head = `${'ms'.padEnd(width)}${columns.map((c) => c.label.padStart(12)).join('')}`;
  return [head, ...rows.map(([name, ...ms]) => name.padEnd(width) + ms.map((v) => v.toFixed(digits).padStart(12)).join(''))].join('\n');
}

/** A tree as plain objects, for JSON. */
export const plain = (n) => ({ name: n.name, ms: Number(n.ms.toFixed(3)), children: [...n.children.values()].map(plain) });
