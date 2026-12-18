// The grass field's evidence scene (#304) on WebGL 2: the tiles, ground, poses and lights
// `cargo run --example grass_field` exported (target/grass_field/scene.json + .bin), built as a
// web consumer would with packages/three-lighting's GrassField and rendered by its Lighting.
// Per pose and GrassView: the frame (for run.mjs to compare with the native one), its GPU time
// with and without the grass (EXT_disjoint_timer_query_webgl2) and the main thread's update. Then
// the placement (#333), per placement mode (`?modes=`: `workers`, the field's default pool, and
// `main`, the main thread within `budgetMs` 4) and view, at 60 frames a second of wall time,
// rendering every frame and yielding between frames as a browser's frame loop does: the time to
// fill each pose's view from cold, and a cold walk (5 m/s) and flight (15 m/s, 4 m up) from the
// first pose, with the squares still waiting and the main thread's milliseconds per frame.
// `?pkg=` loads another copy of three-lighting (an earlier commit's, for a before/after);
// `?shots=0` skips the frames; `?aa=taa` renders under temporal anti-aliasing (#360,
// `Lighting.temporalAntiAliasing`, settled for 64 still frames before each shot). Leaves
// `{ shots, placement, renderer }` or `{ error }` in `window.grassResult`.

import { BufferAttribute, BufferGeometry, Mesh, PerspectiveCamera, RGBAFormat, SRGBColorSpace, Scene, SphereGeometry, UnsignedByteType, WebGLRenderTarget, WebGLRenderer } from 'three';

const params = new URLSearchParams(location.search);
const pkg = params.get('pkg') ?? '/packages/three-lighting/dist';
const { DEFAULT_SKY, DEFAULT_SUN_SHADOWS, DEFAULT_WIND, GrassField, GrassView, Lighting, LitMaterial, loadToneMappingLuts } = await import(`${pkg}/index.js`);

const VIEWS = [
  ['high', GrassView.HIGH],
  ['medium', GrassView.MEDIUM],
  ['low', GrassView.LOW],
].filter(([name]) => !params.has('views') || params.get('views').split(',').includes(name));
const MODES = (params.get('modes') ?? 'workers,main').split(',');
const SHOTS = params.get('shots') !== '0';
const TAA = params.get('aa') === 'taa';
// The scatter (#369): flowers and stones through the grass, as natively; `?scatter=0` leaves them out.
const SCATTER = params.get('scatter') !== '0';
// `trample=1` (#590): the ball rolling through the meadow that `grass_field -- --trample` rendered
// (target/grass_field/trample.json), every frame stamped into the field's trample map, the stills'
// frames kept, and the GPU time with the trail fresh against the same frame once it recovered.
const TRAMPLE = params.get('trample') === '1';
// Frames a still pose renders under TAA before its shot, so the history settles.
const SETTLE = 64;
const FRAMES = 30;
const ROUNDS = 7;
const WARM_UP = 10;
// The placement runs: 60 frames a second, a fill gives up after FILL_LIMIT frames.
const FRAME_MS = 1000 / 60;
const FILL_LIMIT = 1200;
const MOVES = [
  ['walk', 5, 0],
  ['flight', 15, 4],
];
const MOVE_FRAMES = 600;

const median = (v) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : null;
};
const quantile = (v, q) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : null;
};
const round = (v, d = 3) => (v === null ? null : Math.round(v * 10 ** d) / 10 ** d);
const stats = (v) => ({ median: round(median(v)), p95: round(quantile(v, 0.95)), max: round(Math.max(...v)), mean: round(v.reduce((a, b) => a + b, 0) / v.length) });

/** Waits until `time` (performance.now()), always yielding to the event loop (worker messages). */
function until(time) {
  const wait = time - performance.now();
  if (wait > 1) return new Promise((r) => setTimeout(r, wait));
  return new Promise((r) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = r;
    channel.port2.postMessage(null);
  });
}

async function run() {
  const doc = await (await fetch('/target/grass_field/scene.json')).json();
  const bin = await (await fetch('/target/grass_field/scene.bin')).arrayBuffer();
  const { width, height } = doc;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const renderer = new WebGLRenderer({ canvas, antialias: false, alpha: false });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const rendererName = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');

  const g = doc.ground;
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(bin, g.positions, g.vertices * 3), 3));
  geometry.setAttribute('normal', new BufferAttribute(new Float32Array(bin, g.normals, g.vertices * 3), 3));
  geometry.setAttribute('color', new BufferAttribute(new Float32Array(bin, g.colors, g.vertices * 4), 4));
  geometry.setIndex(new BufferAttribute(new Uint32Array(bin, g.indices, g.count), 1));
  const scene = new Scene();
  const ground = new Mesh(geometry, new LitMaterial({ perceptualRoughness: 0.9 }));
  ground.receiveShadow = true;
  scene.add(ground);
  const tiles = doc.tiles.map((t) => {
    const n = t.samples * t.samples;
    const scatter = SCATTER && t.scatter !== null && t.scatter !== undefined ? new Uint8Array(bin, t.scatter, n * 4) : null;
    // Species 4 to 7's coverage (#591, `grass_field -- --lawn`), where they grow.
    const coverage1 = t.coverage1 !== null && t.coverage1 !== undefined ? new Uint8Array(bin, t.coverage1, n * 4) : null;
    return { ...t, heights: new Float32Array(bin, t.heights, n), coverage: new Uint8Array(bin, t.coverage, n * 4), coverage1, scatter };
  });
  // The scatter's species, their meshes and materials as the native example made them (#369).
  const geometryOf = (m) => {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(new Float32Array(bin, m.positions, m.vertices * 3), 3));
    g.setAttribute('normal', new BufferAttribute(new Float32Array(bin, m.normals, m.vertices * 3), 3));
    if (m.colors !== undefined) g.setAttribute('color', new BufferAttribute(new Float32Array(bin, m.colors, m.vertices * 4), 4));
    g.setIndex(new BufferAttribute(new Uint32Array(bin, m.indices, m.count), 1));
    return g;
  };
  const scatterSpecies = (() => {
    if (!SCATTER || !doc.scatter) return [];
    const meshes = doc.scatter.meshes.map(geometryOf);
    const materials = doc.scatter.materials.map((m) => new LitMaterial({ baseColor: m.baseColor, perceptualRoughness: m.perceptualRoughness, wind: m.wind, instanceFade: true }));
    return doc.scatter.species.map((s) => ({
      ...s,
      levels: s.levels.map((l) => ({ distance: l.distance, parts: l.parts.map(([mesh, material]) => ({ geometry: meshes[mesh], material: materials[material] })) })),
    }));
  })();
  /** A field placing in `mode`, with the scene's tiles. */
  const makeField = (mode, options = {}) => {
    const field = new GrassField({ species: doc.species, scatter: scatterSpecies, ...(mode === 'main' ? { workers: 0 } : {}), ...options });
    for (const t of tiles) field.addTile(t);
    return field;
  };

  const lighting = new Lighting(await loadToneMappingLuts());
  lighting.ev100 = doc.ev100;
  lighting.tonemapping = 'tonyMcMapface';
  lighting.sky = DEFAULT_SKY;
  lighting.ambient = { color: [1, 1, 1], brightness: 0 };
  lighting.wind = { ...DEFAULT_WIND };
  lighting.time = doc.time;
  // Cloud shadows (#374), when `grass_field -- --clouds` exported them.
  lighting.cloudShadows = doc.clouds ?? null;
  if (TAA) lighting.temporalAntiAliasing = true;
  const target = new WebGLRenderTarget(width, height, { type: UnsignedByteType, format: RGBAFormat, colorSpace: SRGBColorSpace, depthBuffer: false });
  const camera = new PerspectiveCamera((doc.fovY * 180) / Math.PI, width / height, doc.near, 10_000);
  const pose = (p) => {
    camera.position.set(...p.eye);
    camera.lookAt(...p.target);
    camera.updateMatrixWorld();
    lighting.sun = { direction: p.toSun.map((v) => -v), color: [1, 1, 1], illuminance: doc.illuminance, shadows: DEFAULT_SUN_SHADOWS };
    // A camera cut.
    lighting.resetTemporalHistory?.();
  };

  // `frames` frames of `draw`: their GPU times (ms, none when the timer is missing or disjoint)
  // and main-thread times.
  const pixel = new Uint8Array(4);
  async function timed(frames, draw) {
    const queries = [];
    const cpu = [];
    // Untimed frames first: the GPU idled while the last block's results came back.
    for (let f = 0; f < WARM_UP; f++) draw();
    for (let f = 0; f < frames; f++) {
      const query = timer && gl.createQuery();
      if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
      const t0 = performance.now();
      draw();
      cpu.push(performance.now() - t0);
      if (query) {
        gl.endQuery(timer.TIME_ELAPSED_EXT);
        queries.push(query);
      }
    }
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    const gpu = [];
    if (timer) {
      for (let tries = 0; tries < 500 && !gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE); tries++) {
        await new Promise((r) => setTimeout(r, 10));
      }
      if (!gl.getParameter(timer.GPU_DISJOINT_EXT)) {
        for (const q of queries) if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) gpu.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
      }
      for (const q of queries) gl.deleteQuery(q);
    }
    return { gpu: median(gpu), cpu: median(cpu) };
  }

  const pixels = new Uint8Array(width * height * 4);
  const image = new ImageData(width, height);
  const png = document.createElement('canvas');
  png.width = width;
  png.height = height;
  const shot = () => {
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    const row = width * 4;
    for (let y = 0; y < height; y++) image.data.set(pixels.subarray((height - 1 - y) * row, (height - y) * row), y * row);
    png.getContext('2d').putImageData(image, 0, 0);
    const url = png.toDataURL('image/png');
    return url.slice(url.indexOf(',') + 1);
  };

  if (TRAMPLE) {
    const tr = await (await fetch('/target/grass_field/trample.json')).json();
    const field = makeField(MODES[0], { budgetMs: Infinity });
    field.view = GrassView.HIGH;
    scene.add(field);
    const ball = new Mesh(new SphereGeometry(tr.radius, 32, 16), new LitMaterial({ baseColor: tr.color, perceptualRoughness: 0.4 }));
    ball.castShadow = true;
    ball.receiveShadow = true;
    scene.add(ball);
    pose(tr.pose);
    field.update(camera, height);
    for (let k = 0; k < 100 && (field.work.pending > 0 || field.work.scatter.pending > 0); k++) {
      await field.settled?.();
      field.update(camera, height);
    }
    /** Frame `[t, x, y, z]` of the sequence (or the ball gone, at `t`): the ball, the stamp, the render. */
    const draw = ([t, x, y, z], touching = true) => {
      ball.visible = touching;
      ball.position.set(x, y, z);
      field.setInteractors(touching ? [{ start: [x, y, z], radius: tr.radius }] : []);
      field.update(camera, height);
      lighting.time = tr.time + t;
      field.stamp(renderer, lighting.time);
      lighting.render(renderer, scene, camera, target);
    };
    const trampleShots = [];
    for (const f of tr.frames) {
      draw(f);
      const still = tr.stills.find((s) => Math.round(s * tr.fps) === Math.round(f[0] * tr.fps));
      if (still === undefined) continue;
      trampleShots.push({
        pose: 'trample',
        view: `t${still.toFixed(1)}`,
        png: shot(),
        blades: field.work.blades,
        trampled: field.trample !== null,
        gpuMs: { grass: null, frame: null },
        cpuMs: { update: null },
      });
    }
    // The ball in mid-meadow with its trail fresh behind it, against the same frame a minute on
    // (nothing touching: the map dropped, the blades read none), in alternating rounds.
    const mid = tr.frames.findIndex((f) => Math.round(f[0] * tr.fps) === Math.round(1.5 * tr.fps));
    const rounds = { with: [], without: [], cpu: [], cpuWithout: [] };
    for (let r = 0; r < ROUNDS; r++) {
      const shift = 100 * (r + 1);
      for (const f of tr.frames.slice(0, mid + 1)) draw([f[0] + shift, f[1], f[2], f[3]]);
      const [t, x, y, z] = tr.frames[mid];
      const a = await timed(FRAMES, () => draw([t + shift, x, y, z]));
      const b = await timed(FRAMES, () => draw([t + shift + 60, x, y, z], false));
      rounds.with.push(a.gpu);
      rounds.without.push(b.gpu);
      rounds.cpu.push(a.cpu);
      rounds.cpuWithout.push(b.cpu);
    }
    const ok = (v) => v.filter((x) => x !== null);
    const trampleMs = {
      frame: round(median(ok(rounds.with))),
      withoutTrample: round(median(ok(rounds.without))),
      trample: round(median(ok(rounds.with.map((a, i) => (a === null || rounds.without[i] === null ? null : a - rounds.without[i]))))),
      cpuFrame: round(median(rounds.cpu)),
      cpuWithoutTrample: round(median(rounds.cpuWithout)),
      // Each side's fastest round and the spread (slowest − fastest), as the shared machine's
      // timing asks.
      fastest: { frame: round(Math.min(...ok(rounds.with))), withoutTrample: round(Math.min(...ok(rounds.without))) },
      spread: { frame: round(Math.max(...ok(rounds.with)) - Math.min(...ok(rounds.with))), withoutTrample: round(Math.max(...ok(rounds.without)) - Math.min(...ok(rounds.without))) },
    };
    return { shots: trampleShots, placement: [], trampleMs, renderer: rendererName, timer: Boolean(timer), userAgent: navigator.userAgent, cores: navigator.hardwareConcurrency };
  }

  const shots = [];
  if (SHOTS) {
    const field = makeField(MODES[0], { budgetMs: Infinity });
    scene.add(field);
    for (const p of doc.poses) {
      pose(p);
      for (const [name, view] of VIEWS) {
        field.view = view;
        field.visible = true;
        // Everything in view placed (on the workers, then appended; or at once on the main thread).
        field.update(camera, height);
        for (let k = 0; k < 100 && (field.work.pending > 0 || field.work.scatter.pending > 0); k++) {
          await field.settled?.();
          field.update(camera, height);
        }
        const work = field.work;
        lighting.resetTemporalHistory?.();
        for (let f = 0; f < (TAA ? SETTLE : 1); f++) lighting.render(renderer, scene, camera, target);
        const image = shot();
        // Steady frames: the field updates (nothing left to place) and draws; with and without the
        // grass in alternating rounds, so a busy machine slows both alike.
        const rounds = { with: [], without: [], grass: [], render: [] };
        for (let r = 0; r < ROUNDS; r++) {
          const a = await timed(FRAMES, () => {
            field.update(camera, height);
            lighting.render(renderer, scene, camera, target);
          });
          field.visible = false;
          const b = await timed(FRAMES, () => lighting.render(renderer, scene, camera, target));
          field.visible = true;
          rounds.with.push(a.gpu);
          rounds.without.push(b.gpu);
          rounds.grass.push(a.gpu === null || b.gpu === null ? null : a.gpu - b.gpu);
          rounds.render.push(a.cpu);
        }
        const withGrass = { gpu: median(rounds.with.filter((v) => v !== null)), cpu: median(rounds.render) };
        const without = { gpu: median(rounds.without.filter((v) => v !== null)) };
        const grass = median(rounds.grass.filter((v) => v !== null));
        const update = await timed(FRAMES, () => field.update(camera, height));
        shots.push({
          pose: p.name,
          view: name,
          png: image,
          blades: work.blades,
          squares: work.drawn,
          cached: work.cached,
          scatter: { plants: work.scatter.plants, instances: work.scatter.instances, thin: work.scatter.thin },
          gpuMs: { frame: round(withGrass.gpu), withoutGrass: round(without.gpu), grass: round(grass) },
          cpuMs: { update: round(update.cpu), frame: round(withGrass.cpu) },
        });
      }
    }
    scene.remove(field);
    field.dispose();
  }

  // One paced frame: the field's update and the frame's render, timed on the main thread.
  const frame = (field) => {
    const t0 = performance.now();
    field.update(camera, height);
    const t1 = performance.now();
    lighting.render(renderer, scene, camera, target);
    const t2 = performance.now();
    return { update: t1 - t0, render: t2 - t1, place: field.work.placeMs, pending: field.work.pending + field.work.scatter.pending, squares: field.work.squares };
  };
  // Cold: every square freed, nothing in flight (the camera looks away while the workers finish).
  const cold = async (field) => {
    camera.position.set(0, 2000, 0);
    camera.lookAt(0, 3000, 1);
    field.update(camera, height);
    await field.settled?.();
    field.setSpecies(doc.species);
  };

  const placement = [];
  for (const mode of MODES) {
    const field = makeField(mode);
    scene.add(field);
    // The grass programs compiled (near and far blades drawn), outside the timings.
    pose(doc.poses[0]);
    for (let k = 0; k < 30; k++) {
      await field.settled?.();
      field.update(camera, height);
      lighting.render(renderer, scene, camera, target);
    }
    for (const [name, view] of VIEWS) {
      field.view = view;
      const fills = [];
      for (const p of doc.poses) {
        await cold(field);
        pose(p);
        const records = [];
        const t0 = performance.now();
        let filled = null;
        for (let f = 0; f < FILL_LIMIT && filled === null; f++) {
          await until(t0 + f * FRAME_MS);
          const r = frame(field);
          records.push(r);
          if (r.pending === 0) filled = { frames: f + 1, ms: round(performance.now() - t0, 0) };
        }
        fills.push({ pose: p.name, filled, squares: records.at(-1).squares, updateMs: stats(records.map((r) => r.update)), placeMs: stats(records.map((r) => r.place)), frameMs: stats(records.map((r) => r.update + r.render)) });
      }
      const moves = [];
      const start = doc.poses[0];
      const dir = start.target.map((v, i) => v - start.eye[i]);
      const len = Math.hypot(dir[0], dir[2]);
      for (const [move, speed, up] of MOVES) {
        await cold(field);
        pose(start);
        const records = [];
        let caughtUp = null;
        const t0 = performance.now();
        for (let f = 0; f < MOVE_FRAMES; f++) {
          await until(t0 + f * FRAME_MS);
          const s = f / 60;
          camera.position.set(start.eye[0] + (speed * s * dir[0]) / len, start.eye[1] + up, start.eye[2] + (speed * s * dir[2]) / len);
          camera.lookAt(camera.position.x + dir[0], start.target[1], camera.position.z + dir[2]);
          camera.updateMatrixWorld();
          const r = frame(field);
          records.push(r);
          if (caughtUp === null && r.pending === 0) caughtUp = f + 1;
        }
        const late = records.slice(60);
        moves.push({
          move,
          speed,
          wallS: round((performance.now() - t0) / 1000, 2),
          caughtUp,
          // After the first second: squares in view and of them still waiting, per frame.
          squares: median(late.map((r) => r.squares)),
          pending: { median: median(late.map((r) => r.pending)), p95: quantile(late.map((r) => r.pending), 0.95), share: round(late.reduce((a, r) => a + r.pending, 0) / late.reduce((a, r) => a + r.squares, 0)) },
          updateMs: stats(records.map((r) => r.update)),
          placeMs: stats(records.map((r) => r.place)),
          frameMs: stats(records.map((r) => r.update + r.render)),
          cachedBlades: field.work.cached,
        });
      }
      placement.push({ mode, workers: field.work.workers ?? 0, view: name, fills, moves });
    }
    scene.remove(field);
    field.dispose();
  }
  return { shots, placement, renderer: rendererName, timer: Boolean(timer), userAgent: navigator.userAgent, cores: navigator.hardwareConcurrency };
}

run().then(
  (r) => (window.grassResult = r),
  (e) => (window.grassResult = { error: `${e.message}\n${e.stack}` }),
);
