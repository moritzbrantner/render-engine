// Temporal anti-aliasing on WebGL 2 (render-engine#360, the port of #356), as render-engine's
// `renderer::taa` tests check it: the jitter is the engine's (Bevy's Halton (2, 3) sequence from
// frame 1), and in headless Chromium (SwiftShader) the motion vectors follow the camera, a moved
// mesh, a moved instance and a moved bone as Bevy's formula says and are 0 standing still, a still
// camera's edges converge towards the 4× MSAA frame, and with it off the frame is byte-identical.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { jitterProjection, LitMaterial, resolveTemporalAntiAliasing, TAA_BEVY, TAA_DEFAULT, TAA_JITTER, taaDitherOffset, taaJitter } from './dist/index.js';

test('the jitter is render-engine’s Halton (2, 3) sequence, from frame 1', () => {
  // render-engine's `renderer::taa::HALTON`, as f32.
  const engine = [
    [0.0, 0.0],
    [0.0, -0.16666666],
    [-0.25, 0.16666669],
    [0.25, -0.3888889],
    [-0.375, -0.055555552],
    [0.125, 0.2777778],
    [-0.125, -0.2777778],
    [0.375, 0.055555582],
  ].map(([x, y]) => [Math.fround(x), Math.fround(y)]);
  expect(TAA_JITTER.map((o) => [...o])).toEqual(engine);
  // Frame 1 (Bevy's FrameCount at its first rendered frame) takes the second offset; 8 repeats.
  expect([...taaJitter(1)]).toEqual(engine[1]);
  expect([...taaJitter(8)]).toEqual(engine[0]);
  expect([...taaJitter(13)]).toEqual(engine[5]);
  expect(taaDitherOffset(1)).toBe(Math.fround(5.588238));
  expect(taaDitherOffset(65)).toBe(Math.fround(5.588238));
});

test('jitterProjection moves a perspective projection by pixels, an orthographic one by its scale', () => {
  const perspective = [1.5, 0, 0, 0, 0, 2, 0, 0, 0, 0, -1.0002, -1, 0, 0, -0.20002, 0];
  const p = jitterProjection(perspective, [0.25, -0.5], 800, 400);
  expect(p[8]).toBeCloseTo((0.25 * 2) / 800, 12);
  expect(p[9]).toBeCloseTo((-0.5 * -2) / 400, 12);
  expect(p.filter((_, i) => i !== 8 && i !== 9)).toEqual(perspective.filter((_, i) => i !== 8 && i !== 9));
  const orthographic = [0.1, 0, 0, 0, 0, 0.2, 0, 0, 0, 0, -0.01, 0, 0, 0, -1, 1];
  const o = jitterProjection(orthographic, [0.25, -0.5], 800, 400);
  expect(o[8]).toBeCloseTo(((0.25 * 2) / 800) * 0.1 * 0.5, 12);
  expect(o[9]).toBeCloseTo(((-0.5 * -2) / 400) * 0.2 * 0.5, 12);
  // The input is left alone.
  expect(perspective[8]).toBe(0);
});

test('settings resolve like render-engine’s presets', () => {
  expect(resolveTemporalAntiAliasing(null)).toBeNull();
  expect(resolveTemporalAntiAliasing(false)).toBeNull();
  expect(resolveTemporalAntiAliasing(true)).toEqual(TAA_DEFAULT);
  expect(TAA_DEFAULT).toEqual({ sharpening: 0, mipBias: -1, disocclusion: true, reactive: true });
  expect(TAA_BEVY).toEqual({ sharpening: 0, mipBias: -1, disocclusion: false, reactive: false });
  expect(resolveTemporalAntiAliasing({ sharpening: 3, reactive: false })).toEqual({ ...TAA_DEFAULT, sharpening: 1, reactive: false });
  // Off, a LitMaterial compiles as before.
  expect(new LitMaterial().defines.LIT_TAA).toBeUndefined();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  window.run = () => {
    const [W, H] = [64, 64];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const gl = renderer.getContext();
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const pixels = () => {
      const out = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, out);
      return out;
    };
    // A float texture's texel, through a framebuffer of its own.
    const texel = (texture, x, y) => {
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, renderer.properties.get(texture).__webglTexture, 0);
      const out = new Float32Array(4);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.FLOAT, out);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fb);
      renderer.resetState();
      return [out[0], out[1]];
    };
    const camera = () => {
      const c = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
      c.position.set(0, 1, 5);
      c.updateMatrixWorld();
      return c;
    };
    const plane = () => new THREE.PlaneGeometry(40, 40).translate(0, 1, 0);
    const material = new LitMaterial({ baseColor: [0.4, 0.5, 0.3] });
    const result = { motion: {} };

    // Motion vectors: two frames, something moved 0.1 m right in between, at the view's centre.
    const motion = (name, build, move) => {
      const lighting = new Lighting(luts);
      lighting.temporalAntiAliasing = true;
      const scene = new THREE.Scene();
      const c = camera();
      const state = build(scene);
      lighting.render(renderer, scene, c, target);
      move(state, c);
      c.updateMatrixWorld();
      lighting.render(renderer, scene, c, target);
      const moved = texel(lighting.motionVectors, W / 2, H / 2);
      lighting.render(renderer, scene, c, target);
      const still = texel(lighting.motionVectors, W / 2, H / 2);
      result.motion[name] = { moved, still, p00: c.projectionMatrix.elements[0] };
      lighting.dispose();
    };
    motion('camera', (s) => s.add(new THREE.Mesh(plane(), material)), (_, c) => c.position.x += 0.1);
    motion('mesh', (s) => {
      const m = new THREE.Mesh(plane(), material);
      s.add(m);
      return m;
    }, (m) => m.position.x += 0.1);
    motion('instance', (s) => {
      const m = new THREE.InstancedMesh(plane(), material, 2);
      m.setMatrixAt(0, new THREE.Matrix4());
      m.setMatrixAt(1, new THREE.Matrix4().makeTranslation(100, 0, 0));
      s.add(m);
      return m;
    }, (m) => {
      m.setMatrixAt(0, new THREE.Matrix4().makeTranslation(0.1, 0, 0));
      m.instanceMatrix.needsUpdate = true;
    });
    motion('batch', (s) => {
      const g = plane();
      const mesh = new THREE.BatchedMesh(1, g.attributes.position.count, g.index.count, material);
      const id = mesh.addInstance(mesh.addGeometry(g));
      s.add(mesh);
      return { mesh, id };
    }, ({ mesh, id }) => mesh.setMatrixAt(id, new THREE.Matrix4().makeTranslation(0.1, 0, 0)));
    motion('bone', (s) => {
      const g = plane();
      const n = g.attributes.position.count;
      g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
      g.setAttribute('skinWeight', new THREE.Float32BufferAttribute(new Float32Array(n * 4).map((_, i) => (i % 4 === 0 ? 1 : 0)), 4));
      const m = new THREE.SkinnedMesh(g, material);
      const bone = new THREE.Bone();
      m.add(bone);
      m.bind(new THREE.Skeleton([bone]));
      s.add(m);
      return bone;
    }, (bone) => bone.position.x += 0.1);

    // Convergence: a white triangle's edge on black, the camera still, against 4× MSAA.
    const edges = () => {
      const scene = new THREE.Scene();
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute([-3, -1, 0, 3, 0.2, 0, -2, 3.5, 0], 3));
      g.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
      scene.add(new THREE.Mesh(g, new LitMaterial({ baseColor: [1, 1, 1], unlit: true })));
      return scene;
    };
    const lighting = new Lighting(luts);
    lighting.clearColor = [0, 0, 0];
    const scene = edges();
    const c = camera();
    lighting.render(renderer, scene, c, target);
    const msaa = pixels();
    lighting.temporalAntiAliasing = true;
    lighting.render(renderer, scene, c, target);
    const first = pixels();
    for (let i = 0; i < 40; i++) lighting.render(renderer, scene, c, target);
    const settled = pixels();
    lighting.render(renderer, scene, c, target);
    const next = pixels();
    lighting.temporalAntiAliasing = null;
    lighting.render(renderer, scene, c, target);
    const off = pixels();
    const diff = (a, b) => {
      let s = 0;
      for (let i = 0; i < a.length; i += 4) s += Math.abs(a[i] - b[i]);
      return s / (a.length / 4);
    };
    result.converge = { first: diff(first, msaa), settled: diff(settled, msaa), still: diff(settled, next) };
    result.offIdentical = msaa.every((v, i) => v === off[i]);
    lighting.dispose();
    result.error = gl.getError();
    return result;
  };
  window.ready = true;
</script>`;

const server = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(request) {
    const path = decodeURIComponent(new URL(request.url).pathname);
    if (path === '/') return new Response(page, { headers: { 'content-type': 'text/html' } });
    const file = resolve(root, `.${path}`);
    if (!file.startsWith(`${root}/`)) return new Response(null, { status: 403 });
    const body = Bun.file(file);
    return (await body.exists()) ? new Response(body) : new Response(null, { status: 404 });
  },
});

// CI installs Chromium for this test; elsewhere it is skipped without one.
let browser = null;
try {
  browser = await chromium.launch({ headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'] });
} catch (error) {
  if (process.env.CI) throw error;
  console.warn(`taa.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('motion vectors, convergence and an unchanged frame without it', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.run());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  // Bevy's (clip − previous clip) · (0.5, −0.5) for a 0.1 m move across a plane 5 m away: the
  // camera's moves the scene left, an object's right; nothing moves the frame after.
  for (const [name, sign] of [['camera', -1], ['mesh', 1], ['instance', 1], ['batch', 1], ['bone', 1]]) {
    const m = r.motion[name];
    const want = (sign * 0.1 * m.p00) / 5 / 2;
    expect(m.moved[0]).toBeCloseTo(want, 3);
    expect(Math.abs(m.moved[1])).toBeLessThan(1e-3);
    expect(Math.abs(m.still[0])).toBeLessThan(1e-4);
    expect(Math.abs(m.still[1])).toBeLessThan(1e-4);
  }
  // A still camera's edges converge towards 4× MSAA's and hold still.
  expect(r.converge.settled).toBeLessThan(0.7 * r.converge.first);
  expect(r.converge.still).toBeLessThan(r.converge.settled);
  // Turned off, the frame is the one before it was on.
  expect(r.offIdentical).toBe(true);
}, 180_000);

test('an object the frame before did not draw starts still (render-engine #398)', async () => {
  const { TemporalPass } = await import('./dist/taa.js');
  const { InstancedMesh, Matrix4, Mesh, Vector4 } = await import('three');
  const pass = new TemporalPass(TAA_DEFAULT);
  const uniforms = {
    taaPreviousModel: { value: new Matrix4() },
    taaPreviousFlags: { value: new Vector4() },
    taaPreviousInstances: { value: null },
    taaPreviousBones: { value: null },
  };
  const material = {};
  const mesh = new Mesh();
  const instances = new InstancedMesh(undefined, undefined, 2);
  const place = (x) => {
    mesh.position.set(x, 0, 0);
    mesh.updateMatrixWorld();
    instances.setMatrixAt(1, new Matrix4().makeTranslation(x, 0, 0));
    instances.instanceMatrix.needsUpdate = true;
  };
  const draw = () => {
    pass.motion(mesh, material, uniforms);
    const model = uniforms.taaPreviousModel.value.elements[12];
    pass.motion(instances, material, uniforms);
    const moved = uniforms.taaPreviousFlags.value.x;
    const instance = uniforms.taaPreviousInstances.value.image.data[16 + 12];
    pass.end([mesh, instances]);
    return { model, moved, instance };
  };
  place(1);
  expect(draw()).toEqual({ model: 1, moved: 0, instance: 1 });
  // Drawn frame after frame, each sees where the frame before drew it.
  place(2);
  expect(draw()).toEqual({ model: 1, moved: 1, instance: 1 });
  place(3);
  expect(draw()).toEqual({ model: 2, moved: 1, instance: 2 });
  // Two frames hidden (pooled, culled) while it moves on, then shown: no frame before to move from.
  place(7);
  pass.end([]);
  pass.end([]);
  place(9);
  expect(draw()).toEqual({ model: 9, moved: 0, instance: 9 });
  place(10);
  expect(draw()).toEqual({ model: 9, moved: 1, instance: 9 });
  pass.dispose();
});

test('temporal matrix history copies one palette per change and none on repeated draws', async () => {
  const { TemporalPass, taaFrameUniforms } = await import('./dist/taa.js');
  const { InstancedBufferAttribute, InstancedMesh, ShaderMaterial } = await import('three');
  const samples = [];
  for (const matrices of [3, 257, 4097]) {
    const mesh = new InstancedMesh(undefined, undefined, matrices);
    const material = new ShaderMaterial();
    const pass = new TemporalPass(TAA_DEFAULT);
    const uniforms = taaFrameUniforms();
    const draw = () => pass.motion(mesh, material, uniforms);
    const texture = () => uniforms.taaPreviousInstances.value;
    const source = mesh.instanceMatrix.array;
    const countCopyBytes = () => {
      const set = Float32Array.prototype.set;
      let bytes = 0;
      Float32Array.prototype.set = function (values, offset) {
        bytes += values.length * Float32Array.BYTES_PER_ELEMENT;
        return set.call(this, values, offset);
      };
      try {
        draw();
        return bytes;
      } finally {
        delete Float32Array.prototype.set; // Restore the inherited TypedArray method.
      }
    };
    source.fill(1);
    draw();
    const first = texture();
    const firstVersion = first.version;
    pass.end([mesh]);
    source.fill(2);
    mesh.instanceMatrix.needsUpdate = true;
    const changed_bytes = countCopyBytes();
    expect(texture()).toBe(first);
    expect(first.version).toBe(firstVersion + 1);
    expect(first.image.data.subarray(0, source.length).every(v => v === 1)).toBe(true);
    const repeat_bytes = countCopyBytes();
    expect(first.version).toBe(firstVersion + 1);
    pass.end([mesh]);
    const unchanged_bytes = countCopyBytes();
    expect(uniforms.taaPreviousFlags.value.x).toBe(0);
    pass.end([mesh]);
    source.fill(3);
    mesh.instanceMatrix.needsUpdate = true;
    draw();
    expect(first.image.data.subarray(0, source.length).every(v => v === 2)).toBe(true);
    pass.end([mesh]);
    pass.end([]);
    source.fill(4);
    mesh.instanceMatrix.needsUpdate = true;
    draw();
    expect(uniforms.taaPreviousFlags.value.x).toBe(0);
    expect(first.image.data.subarray(0, source.length).every(v => v === 4)).toBe(true);
    pass.end([mesh]);
    // Shrinking a palette can leave the same padded texture dimensions.
    mesh.instanceMatrix = new InstancedBufferAttribute(source.slice(16).fill(5), 16);
    draw();
    expect(texture()).not.toBe(first);
    expect(uniforms.taaPreviousFlags.value.x).toBe(0);
    expect(texture().image.data[0]).toBe(5);
    samples.push({ dimensions: { matrices }, metrics: { changed_bytes, repeat_bytes, unchanged_bytes } });
    pass.dispose();
    mesh.dispose();
    material.dispose();
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-taa-matrix-history.jsonl'),
      samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { matrices }, metrics } of samples) {
    expect(metrics).toEqual({ changed_bytes: matrices * 64, repeat_bytes: 0, unchanged_bytes: 0 });
  }
});
