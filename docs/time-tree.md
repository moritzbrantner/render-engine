# Performance from the whole down

An operation can be cheap in its own benchmark and still run once per tree and frame. So
performance work starts from a real page of a game and goes down, never from a function up:

1. **Record a scenario** of a game as a time tree (below).
2. **Take its largest item**, the unexplained ones included. An item that is small in every tree
   is left alone, however easy it looks.
3. **Fix it and guard it**: a count in [the work contract](../.performance/contract.json) that fails
   when the cost comes back, and a benchmark that times it.
4. **Bound the whole**: the `scene-*` operations of the contract, `tests/scenarios.rs`, count what
   one steady frame of a combined scene does, through both drawers. CI checks them.

| Level | Tool | Gate |
| --- | --- | --- |
| A game's startup or frame, in milliseconds by phase | `scripts/time-tree` | none: times depend on the machine |
| A whole frame, in counts | `tests/scenarios.rs` (`scene-forest-walk`, `scene-battle`, `scene-shooter-fight`) | CI |
| One operation, in counts | the contract's other operations | CI |
| One operation, in time | the `time_*` tests, `examples/` and `scripts/bench-*` | none |

## Recording a tree

```sh
# A build that keeps its function names: no wasm-opt, no stripping, no minifying.
CARGO_PROFILE_RELEASE_STRIP=none wasm-pack build … --no-opt
bunx vite build --minify false --outDir /tmp/named
heavy --gpu bash scripts/gpu-timing.sh run -- \
  timeout -k 6 600 node scripts/time-tree/run.mjs <scenario.mjs> --dist now=/tmp/named --runs 6
```

A scenario is a module (`run.mjs` lists its fields): `scripts/time-tree/scenarios` has the
Shooter's scripted battle and Crusader's conquest, worldgen's river route is in its own repository
(`apps/web-three/scripts/time-tree-river.mjs`). Its rules name phases by function; the engine's are
shared in `scripts/time-tree/rules.mjs`. Several `--dist` compare builds. `--keep <dir>` keeps the
traces, and `--from <dir>` reads them again with other rules.

The tree is the main thread's wall-clock time. Every millisecond is in one row:

- **A phase** by the rules, innermost last.
- **`(unexplained)`**, at each level: time no rule names. The functions it was spent in follow the
  tree. Name them in the rules, or fix them.
- **`waiting`**: the thread was idle, with what ran meanwhile: named workers, the network, or
  nothing the trace shows.
- **`browser`**: the browser's own tasks. `tear down the page before` is Chromium closing the page
  that was there, up to a second whatever the new page does.

The startup's columns are the fastest, the median and the slowest load. When they differ, compare
the rows: a row that grows alone is a cause, and all rows growing together is a busy machine. The
tool prints the load and says when it was too high to compare milliseconds.

Frames run at the display's rate. `--uncapped` runs them as fast as they go, and then a page that
outruns the GPU waits for it inside its own draw calls: the same 1 100 draws of worldgen's walk took
0.3 ms of encoding or 1.5 that way, and a build that showed its world sooner looked half as fast.
Two recordings of one build differ by up to about 18 % in a row of a frame, so read smaller
differences as none, or time them with a benchmark.

It does not see the GPU's time (`--time` of the examples, the oracle) or native builds (`perf` with
the same rules in mind). Tracing slows a page a little: compare trees with trees.

## A first visit

`run.mjs` warms the browser's caches before it records. A player's first visit has none, and there the
pipelines' compiles decide what shows when. `first-visit.mjs` opens a build in a fresh profile without
the driver's shader cache, prints the longest freeze and when named pipelines are first drawn with,
and with `--trace` keeps what the browser's GPU process did (`--json`):

```sh
heavy --gpu bash scripts/gpu-timing.sh run -- node scripts/time-tree/first-visit.mjs \
  --dist before=/tmp/before --dist after=/tmp/after --query 'renderer=webgpu&menu=off' \
  --first 'terrain=Render: lit' --first 'grass=Render: .*grass'
```

A pipeline "first drawn with" during a freeze reaches the screen when the freeze ends. `--init
<label>=<script>` runs a script in one build's page first, to try a change on the real page.

## What the first ones found

Recorded on 2026-12-22, partly on a busy machine, so as shares:

- Crusader's browser startup is one function to 60 %: `pixels`, which decodes its ground
  textures on the main thread. In workers it left the navigation the largest
  (330 of 1790 ms), then no single item. Its frame is half drawing, a sixth simulation.
- The Shooter's startup spreads: reading kits, waiting for its texture worker and the browser take
  about a fifth each. Its frame is a third simulation and a third engine.
- worldgen's longest own task while it starts was the forest going into the `World`, 0.31 s: its
  texture writes waited for the browser's GPU process. Through mapped buffers it takes 0.19 s. The
  number of writes was not the cost: 700 take 12 ms when nothing else runs.
- worldgen's walk is 3 ms of work in a frame of 16.7, a third of it the engine's `prepare`; the
  Shooter's scripted fight is 3 ms too, a third engine and a third simulation.
- worldgen's startup took 4 or 5 seconds at random. No phase of worldgen was in it: the recordings
  ran uncapped, and at the display's rate sixteen loads began within 0.4 s of each other.
- `scene-forest-walk` counted 94 000 culling tests a frame for 16 000 trees and 12 draws: an
  instance with a shadow proxy was tested on its own in every view. It is in the culling grid now
  (14 000 tests; `retained_instances`' `proxied` case).
- `scene-battle`'s first run counted every instance of a flashing material written again each
  frame: any `set_material` or `set_material_colors` did that. A look no longer touches instances
  (`material-look-edit`; `retained_instances`' `flash` case).
