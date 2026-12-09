// The WebGL 2 page of scripts/budget-bench.sh (#204): examples/budget_scene/scene.rs built on
// three-lighting (keep the two equal) at one quality profile, resolved on this context and applied
// (`lightingOptions`, `applyQuality`, `applyParticleQuality`), then timed like the native
// `budget_frame`: per frame the CPU's particle step (every emitter's `step`), `Lighting.render`'s
// CPU time, its GPU time (EXT_disjoint_timer_query_webgl2, when the browser offers it) and the
// wall time with a 1-pixel read back as the fence. Leaves the result, with the frame as a PNG, in
// `window.result`. ?profile=low|medium|high&frames=300

import {
  BoxGeometry,
  Matrix4,
  Mesh,
  PerspectiveCamera,
  RGBAFormat,
  SRGBColorSpace,
  Scene,
  UnsignedByteType,
  WebGLRenderTarget,
  WebGLRenderer,
} from 'three';
import {
  DEFAULT_SUN_SHADOWS,
  Lighting,
  LitMaterial,
  POINT_LIGHT_SHADOWS,
  ParticleEmitter,
  SPOT_LIGHT_SHADOWS,
  Spawner,
  loadToneMappingLuts,
} from '/packages/three-lighting/dist/index.js';
import { applyParticleQuality, applyQuality, lightingOptions, resolveQuality, webgl2Capabilities } from '/packages/three-lighting/dist/quality.js';

// budget_scene/scene.rs's constants.
const WIDTH = 1280;
const HEIGHT = 720;
const DT = 1 / 60;
const WARM_SECONDS = 2.5;
const EMITTERS = 8;

/** budget_scene's `mote`. */
const mote = (seed) => ({
  capacity: 1200,
  spawner: Spawner.rate(500),
  seed,
  init: [
    { kind: 'positionSphere', center: [0, 0, 0], radius: 1.5, dimension: 'volume' },
    { kind: 'velocity', value: { min: [-0.3, 0.2, -0.3], max: [0.3, 0.8, 0.3] } },
    { kind: 'lifetime', value: 2 },
    { kind: 'size', value: 0.08 },
    { kind: 'color', value: [4, 3, 1.5, 0.6] },
  ],
  orient: 'cameraPlane',
  roundness: 1,
  blend: 'alpha',
  cosmetic: true,
});

const normalize = (v) => {
  const l = Math.hypot(...v);
  return v.map((x) => x / l);
};

const median = (v) => {
  const s = [...v].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : null;
};

async function main() {
  const q = new URLSearchParams(location.search);
  const profile = q.get('profile') ?? 'high';
  const frames = Number(q.get('frames') ?? 300);

  const canvas = document.createElement('canvas');
  const renderer = new WebGLRenderer({ canvas, antialias: false, alpha: false });
  renderer.setPixelRatio(1);
  renderer.setSize(WIDTH, HEIGHT, false);
  const gl = renderer.getContext();
  const quality = resolveQuality(profile, webgl2Capabilities(gl));

  const scene = new Scene();
  const material = new LitMaterial();
  const ground = new Mesh(new BoxGeometry(60, 0.1, 60), material);
  ground.position.set(0, -0.05, 0);
  scene.add(ground);
  const boxes = [1, 2, 3].map((h) => new BoxGeometry(1, h, 1));
  for (let i = 0; i < 81; i++) {
    const h = (i % 3) + 1;
    const box = new Mesh(boxes[i % 3], material);
    box.position.set((i % 9) * 3 - 12, h / 2, Math.floor(i / 9) * 3 - 12);
    scene.add(box);
  }
  const emitters = Array.from({ length: EMITTERS }, (_, i) => {
    const e = new ParticleEmitter(mote(i));
    const a = (i / EMITTERS) * 2 * Math.PI;
    e.setTransform(new Matrix4().makeTranslation(Math.cos(a) * 6, 1, Math.sin(a) * 6));
    applyParticleQuality(e, quality);
    scene.add(e);
    return e;
  });

  const camera = new PerspectiveCamera(50, WIDTH / HEIGHT, 0.1, 10_000);
  camera.position.set(0, 6, 16);
  camera.lookAt(0, 0.5, 0);
  const lighting = new Lighting(await loadToneMappingLuts(), lightingOptions(quality));
  lighting.clearColor = [0.02, 0.03, 0.05];
  lighting.ev100 = 10;
  lighting.tonemapping = 'tonyMcMapface';
  lighting.ambient = { color: [1, 1, 1], brightness: 80 };
  lighting.sun = {
    direction: normalize([-0.5, 0.35, 0.4]).map((x) => -x),
    color: [1, 0.85, 0.7],
    illuminance: 2000,
    shadows: { ...DEFAULT_SUN_SHADOWS, maxDistance: 60 },
  };
  lighting.pointLights = [
    ...Array.from({ length: 4 }, (_, i) => ({
      position: [i * 4 - 6, 2.5, i % 2 === 0 ? 2 : -2],
      color: [1, 0.7, 0.4],
      intensity: 200_000,
      range: 12,
      radius: 0,
      shadows: POINT_LIGHT_SHADOWS,
    })),
    ...Array.from({ length: 8 }, (_, i) => {
      const a = (i / 8) * 2 * Math.PI;
      return { position: [Math.cos(a) * 10, 1.5, Math.sin(a) * 10], color: [0.4, 0.6, 1], intensity: 100_000, range: 8, radius: 0, shadows: null };
    }),
  ];
  lighting.spotLights = Array.from({ length: 4 }, (_, i) => ({
    position: [i * 4 - 6, 6, -6 - i],
    direction: normalize([0, -1, 0.3]),
    color: [1, 1, 1],
    intensity: 400_000,
    range: 15,
    radius: 0,
    innerAngle: 0.3,
    outerAngle: 0.6,
    shadows: SPOT_LIGHT_SHADOWS,
  }));
  applyQuality(lighting, quality);

  const target = new WebGLRenderTarget(WIDTH, HEIGHT, { type: UnsignedByteType, format: RGBAFormat, colorSpace: SRGBColorSpace, depthBuffer: false });
  for (let i = 0; i < Math.round(WARM_SECONDS / DT); i++) for (const e of emitters) e.step(DT);
  // Compile and settle: a few untimed frames.
  const pixel = new Uint8Array(4);
  const frame = () => {
    for (const e of emitters) e.step(DT);
    lighting.render(renderer, scene, camera, target);
  };
  for (let i = 0; i < 30; i++) frame();
  renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);

  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  const queries = [];
  const [step, render, wall] = [[], [], []];
  for (let f = 0; f < frames; f++) {
    const t0 = performance.now();
    for (const e of emitters) e.step(DT);
    const t1 = performance.now();
    const query = timer && gl.createQuery();
    if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
    lighting.render(renderer, scene, camera, target);
    if (query) {
      gl.endQuery(timer.TIME_ELAPSED_EXT);
      queries.push(query);
    }
    const t2 = performance.now();
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    const t3 = performance.now();
    step.push(t1 - t0);
    render.push(t2 - t1);
    wall.push(t3 - t0);
  }
  // The timer results, once available (none if the GPU was disjoint meanwhile).
  const gpu = [];
  if (timer) {
    for (let tries = 0; tries < 200 && !gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE); tries++) {
      await new Promise((r) => setTimeout(r, 10));
    }
    if (!gl.getParameter(timer.GPU_DISJOINT_EXT)) {
      for (const q of queries) if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) gpu.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
    }
    for (const q of queries) gl.deleteQuery(q);
  }

  const pixels = new Uint8Array(WIDTH * HEIGHT * 4);
  renderer.readRenderTargetPixels(target, 0, 0, WIDTH, HEIGHT, pixels);
  const image = new ImageData(WIDTH, HEIGHT);
  const row = WIDTH * 4;
  for (let y = 0; y < HEIGHT; y++) image.data.set(pixels.subarray((HEIGHT - 1 - y) * row, (HEIGHT - y) * row), y * row);
  const out = document.createElement('canvas');
  out.width = WIDTH;
  out.height = HEIGHT;
  out.getContext('2d').putImageData(image, 0, 0);
  const url = out.toDataURL('image/png');
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const round = (v) => (v === null ? null : Math.round(v * 1000) / 1000);
  const passes = lighting.frameWork.passes.map((p) => p.pass);
  window.result = {
    backend: 'webgl2',
    adapter: debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    quality: profile,
    degradations: quality.degradations.length,
    frames,
    gpuMs: round(median(gpu)),
    stepMs: round(median(step)),
    renderMs: round(median(render)),
    wallMs: round(median(wall)),
    alive: emitters.reduce((n, e) => n + e.aliveCount, 0),
    shadowPasses: passes.filter((p) => !p.startsWith('main')).length,
    passes,
    userAgent: navigator.userAgent,
    png: url.slice(url.indexOf(',') + 1),
  };
}

main().catch((e) => {
  window.result = { error: `${e.message}\n${e.stack}` };
});
