// The WebGL 2 fallback page of scripts/material-bench.sh (#213): the pinned procedural-materials
// kit drawn by packages/three-lighting (LitMaterial on InstancedMesh, Lighting's passes), the
// browser backend `selectBackend` falls back to without WebGPU. The maps are transcoded to RGBA8
// by the same `basisu` as the WebGPU page and each workload's camera, lights and placements come
// from the same `examples/material_bench/scene.rs` (`web/examples/material_bench`'s `transcode`
// and `layouts`), so both browser backends draw the same content. Timed like
// `render_engine_web::timing::frame_times`: 500 ms untimed, then batches of 64 frames between
// waits, medians of the `Lighting.render` call and, with EXT_disjoint_timer_query_webgl2, of the
// GPU time. Leaves the result in `globalThis.result`. ?frames=300; ?variant= and ?workload= limit
// the run, ?anisotropy=1,4,8,16 (#262) and ?sampling=plain,macro,hex,hex_macro,specular_aa (#263, #264) time each
// texture anisotropy and material sampling mode, as the WebGPU page does.

import {
  BufferAttribute,
  BufferGeometry,
  InstancedMesh,
  Matrix4,
  PerspectiveCamera,
  RGBAFormat,
  SRGBColorSpace,
  Scene,
  UnsignedByteType,
  WebGLRenderTarget,
  WebGLRenderer,
} from 'three';
import { Lighting, LitMaterial, loadToneMappingLuts, textureFromData } from '/packages/three-lighting/dist/index.js';
import init, { files, layouts, transcode } from './pkg/material_bench.js';

const KIT = '/target/kits/procedural-materials/';
const VARIANTS = ['default', '2048-normal', '1024'];
const WARMUP_MS = 500;
const BATCH = 64;
const query = new URLSearchParams(location.search);
const frames = Number(query.get('frames') ?? 300);
const only = (key, value) => !query.has(key) || query.get(key) === value;
const LEVELS = (query.get('anisotropy') ?? '1').split(',').map(Number);
// `examples/material_bench/scene.rs`'s `set_sampling` modes, on the swatches' UVs.
const SAMPLING = { plain: null, macro: { macro: {} }, hex: { hex: {} }, hex_macro: { hex: {}, macro: {} }, specular_aa: null };
const MODES = (query.get('sampling') ?? 'plain').split(',');
for (const mode of MODES) if (!(mode in SAMPLING)) throw new Error(`unknown sampling mode ${mode}`);
const median = (v) => (v.length ? [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)] : null);
const round3 = (v) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 1000) / 1000);

async function run() {
  await init();
  const manifest = await (await fetch(`${KIT}manifest.json`)).text();
  const kit = new Map();
  await Promise.all(
    JSON.parse(files(manifest)).map(async (path) => {
      const r = await fetch(KIT + path);
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      kit.set(path, new Uint8Array(await r.arrayBuffer()));
    }),
  );

  const canvas = document.createElement('canvas');
  const renderer = new WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance' });
  renderer.setPixelRatio(1);
  renderer.info.autoReset = false;
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const adapter = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  const lighting = new Lighting(await loadToneMappingLuts());
  lighting.tonemapping = 'tonyMcMapface';
  lighting.shadowFilter = 'gaussian';
  lighting.clearColor = [0, 0, 0];
  const pixel = new Uint8Array(4);

  const transcodes = [];
  const results = [];
  for (const variant of VARIANTS) {
    if (!only('variant', variant)) continue;
    const doc = JSON.parse(layouts(kit, variant));
    const target = new WebGLRenderTarget(doc.width, doc.height, {
      type: UnsignedByteType,
      format: RGBAFormat,
      colorSpace: SRGBColorSpace,
      depthBuffer: false,
    });
    const sync = () => renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
    let transcodeMs = 0;
    let uploadMs = 0;
    const parts = doc.swatches.map((s) => {
      const g = new BufferGeometry();
      g.setAttribute('position', new BufferAttribute(new Float32Array(s.positions), 3));
      g.setAttribute('normal', new BufferAttribute(new Float32Array(s.normals), 3));
      g.setAttribute('tangent', new BufferAttribute(new Float32Array(s.tangents), 4));
      g.setAttribute('uv', new BufferAttribute(new Float32Array(s.uvs), 2));
      g.setAttribute('color', new BufferAttribute(new Float32Array(s.colors), 4));
      g.setIndex(new BufferAttribute(new Uint32Array(s.indices), 1));
      let bytes = 0;
      const maps = Object.fromEntries(
        s.maps.map((m) => {
          const t0 = performance.now();
          const [width, height, ...levels] = transcode(kit.get(m.path), m.srgb);
          transcodeMs += performance.now() - t0;
          bytes += levels.reduce((n, l) => n + l.length, 0);
          const texture = textureFromData({ width, height, srgb: m.srgb, levels });
          const t1 = performance.now();
          renderer.initTexture(texture);
          gl.finish();
          uploadMs += performance.now() - t1;
          return [m.role, texture];
        }),
      );
      // One LitMaterial per sampling mode (its modes are compile-time defines).
      const materials = new Map();
      const material = (mode) => {
        if (!materials.has(mode)) {
          materials.set(
            mode,
            new LitMaterial({
              metallic: 1,
              perceptualRoughness: 1,
              baseColorTexture: maps.baseColor,
              normalMapTexture: maps.normal,
              metallicRoughnessTexture: maps.orm,
              sampling: SAMPLING[mode],
              specularAntiAliasing: mode === 'specular_aa',
            }),
          );
        }
        return materials.get(mode);
      };
      return { geometry: g, maps, material, materials, bytes };
    });
    transcodes.push({ variant, encoding: 'rgba8', transcode_ms: round3(transcodeMs), upload_ms: round3(uploadMs) });

    const runs = doc.workloads.flatMap((w) =>
      only('workload', w.workload) ? MODES.flatMap((mode) => LEVELS.map((level) => ({ w, mode, level }))) : [],
    );
    for (const { w, mode, level } of runs) {
      for (const p of parts) {
        for (const t of Object.values(p.maps)) {
          if (t.anisotropy !== level) {
            t.anisotropy = level;
            t.needsUpdate = true;
          }
        }
      }
      const scene = new Scene();
      const byMaterial = new Map();
      for (const p of w.placements) byMaterial.set(p.material, [...(byMaterial.get(p.material) ?? []), p.matrix]);
      for (const [m, matrices] of byMaterial) {
        const mesh = new InstancedMesh(parts[m].geometry, parts[m].material(mode), matrices.length);
        matrices.forEach((matrix, i) => mesh.setMatrixAt(i, new Matrix4().fromArray(matrix)));
        mesh.frustumCulled = false;
        scene.add(mesh);
      }
      const c = w.camera;
      const camera = new PerspectiveCamera((c.fovY * 180) / Math.PI, doc.width / doc.height, c.near, 10_000);
      camera.position.set(...c.eye);
      camera.lookAt(...c.target);
      lighting.ev100 = c.ev100;
      lighting.sun = w.sun;
      lighting.sky = w.sky;
      lighting.ambient = w.ambient;
      await lighting.prepare(renderer, scene, camera, target);

      const frame = () => lighting.render(renderer, scene, camera, target);
      const warmup = performance.now();
      while (performance.now() - warmup < WARMUP_MS) {
        for (let i = 0; i < BATCH; i++) frame();
        sync();
      }
      renderer.info.reset();
      frame();
      const calls = renderer.info.render.calls;
      const cpu = [];
      const gpu = [];
      const timed = performance.now();
      while (cpu.length < frames) {
        const n = Math.min(BATCH, frames - cpu.length);
        const queries = [];
        for (let i = 0; i < n; i++) {
          const q = timer ? gl.createQuery() : null;
          if (q) gl.beginQuery(timer.TIME_ELAPSED_EXT, q);
          const t0 = performance.now();
          frame();
          cpu.push(performance.now() - t0);
          if (q) {
            gl.endQuery(timer.TIME_ELAPSED_EXT);
            queries.push(q);
          }
        }
        sync();
        for (const q of queries) {
          // Results arrive after the wait above; a few spins cover a lagging driver.
          for (let spin = 0; spin < 1000 && !gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE); spin++) await new Promise((r) => setTimeout(r, 0));
          if (!gl.getParameter(timer.GPU_DISJOINT_EXT) && gl.getQueryParameter(q, gl.QUERY_RESULT_AVAILABLE)) gpu.push(gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
          gl.deleteQuery(q);
        }
      }
      const wall = (performance.now() - timed) / frames;
      const used = w.material == null ? parts : [parts[doc.swatches.findIndex((s) => s.key === w.material)]];
      results.push({
        variant,
        encoding: 'rgba8',
        workload: w.workload,
        material: w.material,
        anisotropy: level,
        sampling: mode,
        instances: w.placements.length,
        draws: calls,
        texture_bytes: used.reduce((n, p) => n + p.bytes, 0),
        frames,
        gpu_ms: round3(median(gpu)),
        gpu_p95_ms: null,
        gpu_pass_ms: {},
        prepare_ms: null,
        encode_ms: round3(median(cpu)),
        submit_ms: null,
        wall_ms: round3(wall),
      });
      for (const mesh of [...scene.children]) mesh.dispose?.();
    }
    for (const p of parts) {
      p.geometry.dispose();
      for (const t of Object.values(p.maps)) t.dispose();
      for (const m of p.materials.values()) m.dispose();
    }
    target.dispose();
  }
  return {
    platform: 'webgl2',
    adapter,
    backend: 'WebGL2',
    device_type: null,
    driver: gl.getParameter(gl.VERSION),
    timestamps: Boolean(timer),
    adapter_compression: {
      bc: Boolean(gl.getExtension('EXT_texture_compression_bptc')),
      etc2: Boolean(gl.getExtension('WEBGL_compressed_texture_etc')),
      astc: Boolean(gl.getExtension('WEBGL_compressed_texture_astc')),
    },
    transcodes,
    results,
    skipped: VARIANTS.map((variant) => ({
      variant,
      encoding: 'bc7',
      reason: "three-lighting's textureFromData takes RGBA8 levels only",
    })),
    user_agent: navigator.userAgent,
    cross_origin_isolated: globalThis.crossOriginIsolated,
  };
}

run().then(
  (r) => {
    globalThis.result = r;
    document.getElementById('out').textContent = JSON.stringify(r, null, 2);
  },
  (e) => {
    globalThis.result = { error: `${e.message}\n${e.stack}` };
    document.getElementById('out').textContent = globalThis.result.error;
  },
);
