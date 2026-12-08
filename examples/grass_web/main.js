// The grass field's evidence scene (#304) on WebGL 2: the tiles, ground, poses and lights
// `cargo run --example grass_field` exported (target/grass_field/scene.json + .bin), built as a
// web consumer would with packages/three-lighting's GrassField and rendered by its Lighting.
// Per pose and GrassView: the frame (for run.mjs to compare with the native one), its GPU time
// with and without the grass (EXT_disjoint_timer_query_webgl2) and the main thread's update; then
// per view a cold walk across the field at 5 m/s, timing `GrassField.update` under its default
// budget. Leaves `{ shots, walks, renderer }` or `{ error }` in `window.grassResult`.

import { BufferAttribute, BufferGeometry, Mesh, PerspectiveCamera, RGBAFormat, SRGBColorSpace, Scene, UnsignedByteType, WebGLRenderTarget, WebGLRenderer } from 'three';
import { DEFAULT_SKY, DEFAULT_SUN_SHADOWS, DEFAULT_WIND, GrassField, GrassView, Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/index.js';

const VIEWS = [
  ['high', GrassView.HIGH],
  ['medium', GrassView.MEDIUM],
  ['low', GrassView.LOW],
];
const FRAMES = 30;
const ROUNDS = 7;
const WARM_UP = 10;

const median = (v) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : null;
};
const round = (v, d = 3) => (v === null ? null : Math.round(v * 10 ** d) / 10 ** d);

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
  const field = new GrassField({ species: doc.species, budgetMs: Infinity });
  for (const t of doc.tiles) {
    const n = t.samples * t.samples;
    field.addTile({ ...t, heights: new Float32Array(bin, t.heights, n), coverage: new Uint8Array(bin, t.coverage, n * 4) });
  }
  scene.add(field);

  const lighting = new Lighting(await loadToneMappingLuts());
  lighting.ev100 = doc.ev100;
  lighting.tonemapping = 'tonyMcMapface';
  lighting.sky = DEFAULT_SKY;
  lighting.ambient = { color: [1, 1, 1], brightness: 0 };
  lighting.wind = { ...DEFAULT_WIND };
  lighting.time = doc.time;
  const target = new WebGLRenderTarget(width, height, { type: UnsignedByteType, format: RGBAFormat, colorSpace: SRGBColorSpace, depthBuffer: false });
  const camera = new PerspectiveCamera((doc.fovY * 180) / Math.PI, width / height, doc.near, 10_000);
  const pose = (p) => {
    camera.position.set(...p.eye);
    camera.lookAt(...p.target);
    camera.updateMatrixWorld();
    lighting.sun = { direction: p.toSun.map((v) => -v), color: [1, 1, 1], illuminance: doc.illuminance, shadows: DEFAULT_SUN_SHADOWS };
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

  const shots = [];
  for (const p of doc.poses) {
    pose(p);
    for (const [name, view] of VIEWS) {
      field.view = view;
      field.visible = true;
      field.update(camera, height);
      const placeMs = field.work.placeMs;
      const work = field.work;
      lighting.render(renderer, scene, camera, target);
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
        placeMs: round(placeMs, 1),
        gpuMs: { frame: round(withGrass.gpu), withoutGrass: round(without.gpu), grass: round(grass) },
        cpuMs: { update: round(update.cpu), frame: round(withGrass.cpu) },
      });
    }
  }

  // A cold walk across the field at 5 m/s, 60 frames a second of field time, under the default
  // budget: how long until every square in view is placed, and what `update` costs per frame.
  const walks = [];
  const start = doc.poses[0];
  for (const [name, view] of VIEWS) {
    field.view = view;
    field.budgetMs = 4;
    field.setSpecies(doc.species);
    pose(start);
    const dir = start.target.map((v, i) => v - start.eye[i]);
    const len = Math.hypot(dir[0], dir[2]);
    const ms = [];
    let filled = null;
    let placed = 0;
    for (let f = 0; f < 600; f++) {
      const s = f / 60;
      camera.position.set(start.eye[0] + (5 * s * dir[0]) / len, start.eye[1], start.eye[2] + (5 * s * dir[2]) / len);
      camera.lookAt(camera.position.x + dir[0], start.target[1], camera.position.z + dir[2]);
      camera.updateMatrixWorld();
      field.update(camera, height);
      ms.push(field.work.ms);
      placed += field.work.placed;
      if (filled === null && field.work.pending === 0) filled = f + 1;
      if (f % 10 === 0) lighting.render(renderer, scene, camera, target);
    }
    const sorted = [...ms].sort((a, b) => a - b);
    walks.push({
      view: name,
      framesToFill: filled,
      updateMs: { median: round(median(ms)), p95: round(sorted[Math.floor(0.95 * sorted.length)]), max: round(sorted.at(-1)), mean: round(ms.reduce((a, b) => a + b) / ms.length) },
      placedPerSecond: Math.round(placed / 10),
      cachedBlades: field.work.cached,
    });
    field.budgetMs = Infinity;
  }
  return { shots, walks, renderer: rendererName, timer: Boolean(timer), userAgent: navigator.userAgent };
}

run().then(
  (r) => (window.grassResult = r),
  (e) => (window.grassResult = { error: `${e.message}\n${e.stack}` }),
);
