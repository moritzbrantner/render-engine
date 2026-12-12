// Builds one exported oracle scenario with packages/three-lighting and renders it: the image
// (and, where the browser exposes GPU timer queries, an advisory GPU time) for render.mjs. The
// scenario's content arrives as a mirrored World's changes (render-engine#551), drawn by
// three-lighting's WorldMirror, and its Scene as Lighting's fields (applyScene).

import {
  Matrix4,
  PerspectiveCamera,
  RGBAFormat,
  SRGBColorSpace,
  Scene,
  UnsignedByteType,
  WebGLRenderTarget,
  WebGLRenderer,
} from 'three';
import {
  Lighting,
  ParticleEmitter,
  loadCubemap,
  loadToneMappingLuts,
} from '../../packages/three-lighting/dist/index.js';
import { applyQuality, lightingOptions, resolveQuality, webgl2Capabilities } from '../../packages/three-lighting/dist/quality.js';
import { WorldMirror, applyScene, sceneCamera, sceneLightingOptions } from '../../packages/three-lighting/dist/world-mirror.js';

/**
 * Renders the exported scenario at `base` (`<base>.three.json` + `.three.bin`) and returns
 * `{ png (base64), renderer, gpuMs }`. `timedFrames` frames are timed for the advisory GPU time
 * (render.mjs passes the oracle's count; 0 skips timing). With a `quality` profile (`'low'`,
 * `'medium'` or `'high'`, render-engine#202) it is resolved on this context and limits the
 * scenario's shadow options (`high` keeps them), and the result carries it. Also the WebGL 2
 * side of the browser backend selection (`oracle/webgpu-smoke`, docs/webgl2-fallback.md).
 */
export async function renderScenario(base, timedFrames = 0, quality = null) {
  const doc = await (await fetch(`${base}.three.json`)).json();
  const bin = await (await fetch(`${base}.three.bin`)).arrayBuffer();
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

  // The scenario's content as the engine side fills its World, mirrored (#551): three-lighting's
  // WorldMirror draws it, the frame's listed instances batched by mesh, material and cell.
  const mirror = new WorldMirror();
  mirror.apply({ commands: doc.world, data: new Uint8Array(bin) });
  const scene = new Scene();
  scene.add(mirror.root);
  const textures = doc.textureIds.map((id) => mirror.texture(id));

  const s = doc.scene;
  const camera = sceneCamera(new PerspectiveCamera(), s, width / height);
  camera.far = 10_000;
  camera.updateProjectionMatrix();

  const resolved = quality ? resolveQuality(quality, webgl2Capabilities(gl)) : null;
  const sizes = sceneLightingOptions(s);
  const lighting = new Lighting(await loadToneMappingLuts(), resolved ? lightingOptions(resolved, sizes) : sizes);
  applyScene(lighting, s);
  if (doc.colorGrading) lighting.colorGrading = doc.colorGrading;
  lighting.debandDither = Boolean(doc.debandDither);
  if (resolved) applyQuality(lighting, resolved);
  if (doc.environment) {
    const [diffuse, specular] = await Promise.all([
      loadCubemap(`/${doc.environment.diffuse}`),
      loadCubemap(`/${doc.environment.specular}`),
    ]);
    lighting.environment = { diffuse, specular, intensity: doc.environment.intensity };
  }

  // An sRGB target like Bevy's output, encoded on store by the device.
  const target = new WebGLRenderTarget(width, height, {
    type: UnsignedByteType,
    format: RGBAFormat,
    colorSpace: SRGBColorSpace,
    depthBuffer: false,
  });
  const pixels = new Uint8Array(width * height * 4);
  const image = new ImageData(width, height);
  const png = document.createElement('canvas');
  png.width = width;
  png.height = height;
  // One frame as a base64 PNG, rows top-down (GL rows run bottom-up).
  const capture = () => {
    lighting.render(renderer, scene, camera, target);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    const row = width * 4;
    for (let y = 0; y < height; y++) {
      image.data.set(pixels.subarray((height - 1 - y) * row, (height - y) * row), y * row);
    }
    png.getContext('2d').putImageData(image, 0, 0);
    const dataUrl = png.toDataURL('image/png');
    return dataUrl.slice(dataUrl.indexOf(',') + 1);
  };
  if (doc.particles) return { renderer: rendererName, ...runParticles(doc.particles, scene, textures, capture) };
  // Temporal anti-aliasing (render-engine#360): the scenario's camera path, the history started
  // over at its reset frame and the last frame captured, as the engine side renders it.
  if (doc.taa) {
    lighting.temporalAntiAliasing = doc.taa.settings;
    const last = doc.taa.path.length - 1;
    doc.taa.path.forEach((p, i) => {
      camera.position.set(...p.eye);
      camera.lookAt(...p.target);
      if (i === doc.taa.resetFrame) lighting.resetTemporalHistory();
      if (i < last) lighting.render(renderer, scene, camera, target);
    });
  }
  const frame = capture();

  // Advisory GPU time: the whole Lighting.render per frame, median of timedFrames.
  let gpuMs = null;
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (timer && timedFrames > 0) {
    const queries = [];
    for (let i = 0; i < timedFrames; i++) {
      const q = gl.createQuery();
      gl.beginQuery(timer.TIME_ELAPSED_EXT, q);
      lighting.render(renderer, scene, camera, target);
      gl.endQuery(timer.TIME_ELAPSED_EXT);
      queries.push(q);
    }
    gl.finish();
    const times = [];
    for (const q of queries) {
      for (let tries = 0; tries < 1000 && !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE); tries++) {
        await new Promise((r) => setTimeout(r, 5));
      }
      if (gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE) && !gl.getParameter(timer.GPU_DISJOINT_EXT)) {
        times.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
      }
    }
    times.sort((a, b) => a - b);
    if (times.length) gpuMs = times[Math.floor(times.length / 2)];
  }

  return { png: frame, renderer: rendererName, gpuMs, ...(resolved ? { quality: resolved } : {}) };
}

/**
 * A particle scenario's emitters on `particles.js`, driven as the oracle drives render-engine's
 * (`run_engine_particles`): added inactive, stepped until Bevy's first spawn update, then each
 * by its driver (its spawner; a burst on frame 1; consumer-fed states after every step). Returns
 * the plate (no particles yet), the captures, and per emitter and frame the spawn and alive
 * counts.
 */
function runParticles(p, scene, textures, capture) {
  const emitters = p.emitters.map((e) => {
    const texture = e.desc.texture && { ...e.desc.texture, texture: textures[e.desc.texture.texture] };
    const emitter = new ParticleEmitter({ ...e.desc, texture, active: false });
    emitter.setTransform(new Matrix4().makeTranslation(...e.translation));
    scene.add(emitter);
    return emitter;
  });
  const plate = capture();
  for (let i = 1; i < p.firstSpawnUpdate; i++) for (const e of emitters) e.step(p.dt);
  emitters.forEach((e, i) => e.setEmitter({ ...e.desc, active: p.emitters[i].driver === 'spawner' }));
  const last = Math.max(...p.captures.map((c) => c.frame));
  const spawnCounts = emitters.map(() => []);
  const alive = emitters.map(() => []);
  const captures = [];
  for (let frame = 1; frame <= last; frame++) {
    emitters.forEach((e, i) => {
      if (p.emitters[i].driver === 'trigger' && frame === 1) e.burst(p.emitters[i].burst, e.transform);
    });
    for (const e of emitters) e.step(p.dt);
    emitters.forEach((e, i) => {
      const x = p.emitters[i];
      if (x.driver === 'snapshot') e.setParticles(x.snapshot[frame - 1]);
      spawnCounts[i].push(x.driver === 'snapshot' ? x.spawns[frame - 1] : e.spawnCount);
      alive[i].push(e.aliveCount);
    });
    for (const c of p.captures) if (c.frame === frame) captures.push({ label: c.label, png: capture() });
  }
  return { plate, captures, spawnCounts, alive };
}
