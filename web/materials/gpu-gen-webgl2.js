// The WebGL 2 side of the GPU generation evaluation (#214, scripts/material-gpu-gen.sh): the same
// `stone.wgsl` generator, translated to GLSL ES 3.00 by naga (`material_bench --emit-glsl` into
// target/material-gpu-gen/glsl), run as fragment passes in raw WebGL 2: generate (base colour,
// ORM, f32 height), normal, then `generateMipmap`. Timed with EXT_disjoint_timer_query_webgl2,
// read back and compared with asset-tooling's CPU output by the WebGPU page's wasm. Rendering to
// the f32 height needs EXT_color_buffer_float.

import init, { gen_cases, gen_diff, gen_fnv, gen_params } from './pkg/material_bench.js';

const KIT = '/target/kits/procedural-materials/';
const REFERENCE = '/target/material-gpu-gen/cpu/';
const GLSL = '/target/material-gpu-gen/glsl/';
const RUNS = 20;
const EVAL_RUNS = 100;
const [EVAL_W, EVAL_H] = [1280, 720];

const text = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.text();
};
const bytes = async (url) => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};
const round3 = (v) => (Number.isFinite(v) ? Math.round(v * 1000) / 1000 : null);
const median = (v) => [...v].sort((a, b) => a - b)[Math.floor((v.length - 1) / 2)];
const frame = () => new Promise((r) => setTimeout(r, 0));

function program(gl, vertex, fragment, names) {
  const shader = (type, source) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, source);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, shader(gl.VERTEX_SHADER, vertex));
  gl.attachShader(p, shader(gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  for (const block of names.uniform_blocks) gl.uniformBlockBinding(p, gl.getUniformBlockIndex(p, block), 0);
  gl.useProgram(p);
  for (const [unit, sampler] of names.samplers.entries()) gl.uniform1i(gl.getUniformLocation(p, sampler), unit);
  return p;
}

function texture(gl, size, internal, format, type, levels) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texStorage2D(gl.TEXTURE_2D, levels, internal, size, size);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, levels > 1 ? gl.LINEAR_MIPMAP_LINEAR : gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, levels > 1 ? gl.LINEAR : gl.NEAREST);
  return t;
}

function framebuffer(gl, textures) {
  const fb = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  textures.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
  gl.drawBuffers(textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error(`framebuffer incomplete: 0x${status.toString(16)}`);
  return fb;
}

// Waits for a timer query's result (milliseconds), or null when the GPU was disjoint.
async function elapsed(gl, timer, query) {
  for (;;) {
    if (gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE)) {
      const ns = gl.getQueryParameter(query, gl.QUERY_RESULT);
      gl.deleteQuery(query);
      return gl.getParameter(timer.GPU_DISJOINT_EXT) ? null : ns / 1e6;
    }
    await frame();
  }
}

async function run() {
  await init();
  const canvas = document.createElement('canvas');
  const gl = canvas.getContext('webgl2', { antialias: false, depth: false });
  if (!gl) throw new Error('no WebGL 2 context');
  if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float is missing: no f32 height target');
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  // The kit's descriptor is an attachment of its bundle.
  const manifest = JSON.parse(await text(`${KIT}manifest.json`));
  const attached = manifest.assets.flatMap((a) => a.attachments ?? []).find((a) => a.name === 'procedural-materials-descriptor');
  const descriptor = await text(KIT + attached.path);
  const names = JSON.parse(await text(`${GLSL}glsl.json`));
  const source = Object.fromEntries(
    await Promise.all(['vs_full', 'fs_generate', 'fs_normal', 'fs_evaluate'].map(async (e) => [e, await text(`${GLSL}${e}.glsl`)])),
  );

  // Compiling and linking, forced to finish by the link status.
  let t0 = performance.now();
  const generate = program(gl, source.vs_full, source.fs_generate, names.fs_generate);
  const normal = program(gl, source.vs_full, source.fs_normal, names.fs_normal);
  const evaluate = program(gl, source.vs_full, source.fs_evaluate, names.fs_evaluate);
  const pipelineMs = performance.now() - t0;
  const ubo = gl.createBuffer();
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);
  const sync = new Uint8Array(4);

  const evalTarget = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, evalTarget);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, EVAL_W, EVAL_H);
  const evalFb = framebuffer(gl, [evalTarget]);

  const results = [];
  for (const [key, size, variant] of JSON.parse(gen_cases())) {
    gl.bufferData(gl.UNIFORM_BUFFER, gen_params(descriptor, key, size), gl.STATIC_DRAW);
    const levels = Math.log2(size) + 1;
    // One generation: generate and normal passes, then the three maps' mip chains. Returns the
    // maps and, with a timer, the query around it.
    const once = (timed) => {
      const base = texture(gl, size, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, levels);
      const orm = texture(gl, size, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, levels);
      const height = texture(gl, size, gl.R32F, gl.RED, gl.FLOAT, 1);
      const nrm = texture(gl, size, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, levels);
      const genFb = framebuffer(gl, [base, orm, height]);
      const nrmFb = framebuffer(gl, [nrm]);
      const query = timed && timer ? gl.createQuery() : null;
      if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
      gl.viewport(0, 0, size, size);
      gl.bindFramebuffer(gl.FRAMEBUFFER, genFb);
      gl.useProgram(generate);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindFramebuffer(gl.FRAMEBUFFER, nrmFb);
      gl.useProgram(normal);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      for (const t of [base, nrm, orm]) {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.generateMipmap(gl.TEXTURE_2D);
      }
      if (query) gl.endQuery(timer.TIME_ELAPSED_EXT);
      // One texel read back: the generation has finished on return.
      gl.bindFramebuffer(gl.FRAMEBUFFER, genFb);
      gl.readBuffer(gl.COLOR_ATTACHMENT0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, sync);
      return { base, orm, nrm, height, genFb, nrmFb, query };
    };
    const free = (m) => {
      for (const t of [m.base, m.orm, m.nrm, m.height]) gl.deleteTexture(t);
      gl.deleteFramebuffer(m.genFb);
      gl.deleteFramebuffer(m.nrmFb);
    };
    t0 = performance.now();
    free(once(false));
    const coldMs = performance.now() - t0;
    const wall = [];
    const queries = [];
    let maps;
    for (let r = 0; r < RUNS; r += 1) {
      if (maps) free(maps);
      t0 = performance.now();
      maps = once(true);
      wall.push(performance.now() - t0);
      if (maps.query) queries.push(maps.query);
    }
    const gpu = [];
    for (const q of queries) gpu.push(await elapsed(gl, timer, q));
    const timed = gpu.filter((v) => v !== null);

    // Level 0 of each map, rows in fragment-coordinate order (the CPU's rows).
    const equivalence = {};
    const hashes = {};
    for (const [map, fb, attachment] of [
      ['baseColor', maps.genFb, 0],
      ['normal', maps.nrmFb, 0],
      ['orm', maps.genFb, 1],
    ]) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + attachment);
      const texels = new Uint8Array(size * size * 4);
      gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, texels);
      const cpu = await bytes(`${REFERENCE}${key}.${size}.${map}.rgba`);
      equivalence[map] = { generated: JSON.parse(gen_diff(texels, cpu)) };
      hashes[map] = gen_fnv(texels);
    }
    free(maps);

    // The same function per pixel.
    const evalGpu = [];
    if (timer) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, evalFb);
      gl.viewport(0, 0, EVAL_W, EVAL_H);
      gl.useProgram(evaluate);
      const qs = [];
      for (let r = 0; r < EVAL_RUNS; r += 1) {
        const q = gl.createQuery();
        gl.beginQuery(timer.TIME_ELAPSED_EXT, q);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.endQuery(timer.TIME_ELAPSED_EXT);
        qs.push(q);
      }
      for (const q of qs) {
        const ms = await elapsed(gl, timer, q);
        if (ms !== null) evalGpu.push(ms);
      }
    }
    results.push({
      material: key,
      size,
      variant,
      generated: {
        cold_ms: round3(coldMs),
        warm_ms: round3(median(wall)),
        gpu_ms: timed.length ? round3(median(timed)) : null,
        gpu_generate_ms: null,
        gpu_normal_ms: null,
        gpu_mips_ms: null,
        runs: RUNS,
        resident_bytes: 3 * Array.from({ length: levels }, (_, l) => (size >> l) ** 2 * 4).reduce((a, b) => a + b, 0),
        transient_bytes: size * size * 4,
        fnv1a64: hashes,
      },
      equivalence,
      per_pixel: { width: EVAL_W, height: EVAL_H, evaluations_per_pixel: 3, gpu_ms: evalGpu.length ? round3(median(evalGpu)) : null },
    });
  }
  return {
    platform: 'webgl2',
    adapter: debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    backend: 'Gl',
    device_type: null,
    driver: gl.getParameter(gl.VERSION),
    timestamps: Boolean(timer),
    pipeline_ms: round3(pipelineMs),
    results,
    user_agent: navigator.userAgent,
  };
}

const out = document.getElementById('out');
try {
  globalThis.result = await run();
  out.textContent = JSON.stringify(globalThis.result, null, 2);
} catch (error) {
  globalThis.result = { error: String(error) };
  out.textContent = String(error);
}
