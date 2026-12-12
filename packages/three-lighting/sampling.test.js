// Non-repetitive sampling (render-engine `Sampling`, #263): the hash against the report's CPU
// reference (the same vectors as render-engine's tests/sampling.rs), and in headless Chromium
// (SwiftShader) the GLSL hash bit for bit against the JavaScript one, a sampled LitMaterial that
// compiles in the main and shadow passes, and offset-only hex tiling that leaves constant maps
// as plain sampling draws them.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { hash3, pcg3d, resolveSampling, samplingDefines, samplingValues } from './dist/sampling.js';

// shader-lab#42's `pcg_lab.pcg3d`.
const GOLDEN = [
  [[0, 0, 0], [0x9bafd7c6, 0xa8e88a6b, 0x3f15482c]],
  [[1, 2, 3], [0xfa9f79a6, 0x48f2f44c, 0x596f5ab1]],
  [[0xffffffff, 0, 7], [0x3cc3de4a, 0xc605f1cd, 0xa4d284e3]],
  [[0xfffffffb, 12345, 1], [0x3bcd5135, 0xf9a3a866, 0xdaacac1e]],
  [[1000, 0xfffffff9, 0x9e3779b9], [0x093eea40, 0xeab9422a, 0x1c65704a]],
];

test('pcg3d matches the report and hash3 its top 24 bits', () => {
  for (const [input, want] of GOLDEN) expect(pcg3d(...input)).toEqual(want);
  expect(hash3(-1, 0, 7)).toEqual(pcg3d(0xffffffff, 0, 7).map((h) => (h >>> 8) / 16777216));
});

test('plain sampling resolves to none; modes become defines and packed uniforms', () => {
  expect(resolveSampling(null)).toBeNull();
  expect(resolveSampling({})).toBeNull();
  expect(resolveSampling({ mapping: 'uv0' })).toBeNull();
  const s = resolveSampling({ mapping: 'triplanar', metresPerTile: 2, sharpness: 8, skipBelow: 0.05, hex: { rotation: 'flip', seed: 9 }, macro: {} });
  expect(samplingDefines(s)).toEqual({
    LIT_SAMPLING: '',
    LIT_SAMPLING_MAPPING: 2,
    LIT_SAMPLING_AXIS: 1,
    LIT_SAMPLING_WORLD: '',
    LIT_SAMPLING_HEX: '',
    LIT_SAMPLING_ROTATION: 1,
    LIT_SAMPLING_MACRO: '',
  });
  expect(samplingValues(s)).toEqual({
    params: [
      [2, 1, 7, 0.6],
      [1e-3, 8, 0.05, 9],
      [0.18, 0, 0, 0],
    ],
    seed: 9,
  });
  expect(() => resolveSampling({ mapping: 'cubic' })).toThrow(/unknown sampling mapping/);
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, loadToneMappingLuts, pcg3d, samplingShading } from '/packages/three-lighting/dist/index.js';

  // The GLSL hash against the JavaScript one: one pcg3d and one hash3 per pixel.
  window.hashes = () => {
    const SIZE = 64;
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2');
    const compile = (type, source) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, source);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const vertex = '#version 300 es\nvoid main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }';
    const fragment = '#version 300 es\nprecision highp float;\nprecision highp int;\n#define LIT_SAMPLING\n#define LIT_SAMPLING_MAPPING 0\n#define LIT_SAMPLING_AXIS 1\n'
      + samplingShading
      + 'uniform uint mode;\nlayout(location = 0) out uvec4 result;\n'
      + 'void main() {\n  uvec2 p = uvec2(gl_FragCoord.xy);\n  uvec3 v = uvec3(p.x * 2654435761u + p.y, (p.y * 40503u) ^ 0xdeadbeefu, p.x * p.y + 3u);\n'
      + '  if (mode == 0u) { result = uvec4(pcg3d(v), 0u); }\n'
      + '  else { result = uvec4(floatBitsToUint(samplingHash3(ivec2(p) - 32, v.z)), 0u); }\n}';
    const program = gl.createProgram();
    gl.attachShader(program, compile(gl.VERTEX_SHADER, vertex));
    gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fragment));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32UI, SIZE, SIZE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    gl.viewport(0, 0, SIZE, SIZE);
    gl.useProgram(program);
    const f32 = new Float32Array(1);
    const bits = new Uint32Array(f32.buffer);
    let wrong = 0;
    for (const mode of [0, 1]) {
      gl.uniform1ui(gl.getUniformLocation(program, 'mode'), mode);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      const out = new Uint32Array(SIZE * SIZE * 4);
      gl.readPixels(0, 0, SIZE, SIZE, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out);
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          const v = [(Math.imul(x, 2654435761) + y) >>> 0, (Math.imul(y, 40503) ^ 0xdeadbeef) >>> 0, (Math.imul(x, y) + 3) >>> 0];
          let want = pcg3d(...v);
          if (mode === 1) {
            want = pcg3d((x - 32) >>> 0, (y - 32) >>> 0, v[2]).map((h) => {
              f32[0] = (h >>> 8) * (1 / 16777216);
              return bits[0];
            });
          }
          const i = (y * SIZE + x) * 4;
          if (out[i] !== want[0] || out[i + 1] !== want[1] || out[i + 2] !== want[2]) wrong++;
        }
      }
    }
    return { checked: 2 * SIZE * SIZE, wrong, error: gl.getError() };
  };

  const luts = await loadToneMappingLuts();
  const constant = (rgba, srgb) => {
    const t = new THREE.DataTexture(new Uint8Array(16 * 16 * 4).map((_, i) => rgba[i % 4]), 16, 16);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearFilter;
    t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    t.needsUpdate = true;
    return t;
  };
  const pattern = () => {
    const data = new Uint8Array(16 * 16 * 4);
    for (let i = 0; i < 256; i++) data.set([(i * 37) % 256, (i * 11) % 256, 90, i % 3 ? 255 : 0], i * 4);
    const t = new THREE.DataTexture(data, 16, 16);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.SRGBColorSpace;
    t.needsUpdate = true;
    return t;
  };

  // Sampled LitMaterials on a plane under a shadowing sun: frames and GL errors.
  window.frames = () => {
    const SIZE = 96;
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(SIZE, SIZE, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const geometry = new THREE.PlaneGeometry(8, 8, 1, 1).rotateX(-Math.PI / 2);
    geometry.setAttribute('tangent', new THREE.Float32BufferAttribute(new Array(4).fill([1, 0, 0, 1]).flat(), 4));
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 2000 };
    lighting.sun = { direction: [0.5, -0.7, -0.4], color: [1, 1, 1], illuminance: 20000, shadows: DEFAULT_SUN_SHADOWS };
    const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
    camera.position.set(0.3, 3, 5);
    camera.lookAt(0, 0, -1);
    const frame = (material, canopy = null) => {
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, material));
      if (canopy) {
        const leaf = new THREE.Mesh(geometry, canopy);
        leaf.position.y = 1;
        leaf.scale.setScalar(0.4);
        scene.add(leaf);
      }
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(SIZE * SIZE * 4);
      renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, pixels);
      return pixels;
    };
    const maps = { baseColorTexture: constant([150, 120, 90, 255], true), normalMapTexture: constant([150, 110, 230, 255], false) };
    const plain = frame(new LitMaterial({ ...maps, perceptualRoughness: 0.6 }));
    const offsets = frame(new LitMaterial({ ...maps, perceptualRoughness: 0.6, sampling: { hex: { rotation: 'none', seed: 11 } } }));
    let offsetMax = 0;
    for (let i = 0; i < plain.length; i++) offsetMax = Math.max(offsetMax, Math.abs(plain[i] - offsets[i]));
    // Every mode at once, with a world-mapped cut-out casting its shadow.
    const sampled = frame(
      new LitMaterial({
        baseColorTexture: pattern(),
        normalMapTexture: maps.normalMapTexture,
        sampling: { mapping: 'worldPlanar', metresPerTile: 0.7, hex: {}, macro: {} },
      }),
      new LitMaterial({ baseColorTexture: pattern(), alphaMode: 'mask', doubleSided: true, sampling: { mapping: 'triplanar', hex: { weight: 'heightAlpha' } } }),
    );
    let changed = 0;
    for (let i = 0; i < plain.length; i++) if (Math.abs(plain[i] - sampled[i]) > 3) changed++;
    return { offsetMax, changed, pixels: plain.length, error: renderer.getContext().getError() };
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
  console.warn(`sampling.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

const open = async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  return { tab, errors };
};

test.skipIf(!browser)('the GLSL hash is the JavaScript one, bit for bit', async () => {
  const { tab, errors } = await open();
  const r = await tab.evaluate(() => window.hashes());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r).toEqual({ checked: 8192, wrong: 0, error: 0 });
}, 180_000);

test.skipIf(!browser)('sampled LitMaterials draw, and offset copies leave constant maps alone', async () => {
  const { tab, errors } = await open();
  const r = await tab.evaluate(() => window.frames());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.offsetMax).toBeLessThanOrEqual(1);
  expect(r.changed * 4).toBeGreaterThan(r.pixels);
}, 180_000);

test.skipIf(!browser)('GLSL hex projection reads only retained copies', async () => {
  const { tab, errors } = await open();
  let pixels;
  try {
    pixels = await tab.evaluate(async () => {
      const THREE = await import('three');
      const { samplingShading, samplingValues, resolveSampling } = await import('/packages/three-lighting/dist/sampling.js');
      const renderer = new THREE.WebGLRenderer();
      const target = new THREE.WebGLRenderTarget(64, 6);
      const geometry = new THREE.PlaneGeometry(2, 2);
      const tile = new THREE.DataTexture(new Uint8Array([128, 96, 255, 255]), 1, 1);
      tile.needsUpdate = true;
      const sampled = samplingValues(resolveSampling({ hex: { seed: 7 } }));
      const shader = samplingShading.replace('v = v * 1664525u', 'hashes++; v = v * 1664525u')
        .replaceAll('textureGrad(', 'countedGrad(');
      const material = new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        defines: { LIT_SAMPLING: 1, LIT_SAMPLING_MAPPING: 0, LIT_SAMPLING_HEX: 1, LIT_SAMPLING_ROTATION: 0,
          LIT_BASE_COLOR_TEXTURE: 1, LIT_NORMAL_MAP: 1, LIT_EMISSIVE_TEXTURE: 1, LIT_METALLIC_ROUGHNESS_TEXTURE: 1,
          LIT_OCCLUSION_TEXTURE: 1 },
        uniforms: { samplingParams: { value: sampled.params.map(p => new THREE.Vector4(...p)) },
          samplingSeed: { value: sampled.seed }, tile: { value: tile } },
        vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position, 1); }',
        fragmentShader: `precision highp float; precision highp int;
          uniform sampler2D tile;
          #define baseColorTexture tile
          #define emissiveTexture tile
          #define metallicRoughnessTexture tile
          #define occlusionTexture tile
          #define normalMapTexture tile
          int reads, hashes; out vec4 result;
          vec4 countedGrad(sampler2D t, vec2 uv, vec2 dx, vec2 dy) {
            reads++; return textureGrad(t, uv, dx, dy);
          }
          ${shader}
          void main() {
            hashes = 0; reads = 0;
            ivec2 id = ivec2(gl_FragCoord.xy);
            vec2 f = vec2[3](vec2(0.08,0.05), vec2(0.48,0.04), vec2(1.0/3.0))[id.y % 3];
            vec2 cell = vec2(id.x % 8 - 4, id.x / 8 - 4);
            vec2 skew = cell + (id.x % 2 == 0 ? f : 1.0 - f);
            float y = skew.y / 1.1547005;
            vec2 uv = vec2(skew.x + 0.5773503*y, y) / 3.4641016;
            SampledMaps maps = samplingProjection(uv,vec2(0.01,0),vec2(0,0.01),0,id.y < 3);
            result = vec4(float(hashes)/255.0, float(reads)/255.0, maps.base.r, 1.0);
          }`,
      });
      const scene = new THREE.Scene();
      const mesh = new THREE.Mesh(geometry, material);
      mesh.frustumCulled = false;
      scene.add(mesh);
      renderer.setRenderTarget(target);
      renderer.render(scene, new THREE.Camera());
      const bytes = new Uint8Array(64 * 6 * 4);
      renderer.readRenderTargetPixels(target, 0, 0, 64, 6, bytes);
      tile.dispose();
      material.dispose();
      geometry.dispose();
      target.dispose();
      renderer.dispose();
      return Array.from(bytes);
    });
  } finally {
    await tab.close();
  }
  expect(errors).toEqual([]);
  const samples = [];
  for (const copies of [1, 2, 3]) {
    for (const projections of [1, 8, 64]) {
      const metrics = { hashes: 0, base_reads: 0, full_reads: 0 };
      for (let x = 0; x < projections; x++) {
        const base = 4 * (64 * (copies - 1) + x);
        const full = base + 4 * 3 * 64;
        expect(pixels.slice(base, base + 3)).toEqual([copies, copies, 128]);
        expect(pixels.slice(full, full + 3)).toEqual([copies, 5 * copies, 128]);
        metrics.hashes += pixels[full];
        metrics.base_reads += pixels[base + 1];
        metrics.full_reads += pixels[full + 1];
      }
      samples.push({ dimensions: { copies, projections }, metrics });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'hex-projection-glsl.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
}, 180_000);
