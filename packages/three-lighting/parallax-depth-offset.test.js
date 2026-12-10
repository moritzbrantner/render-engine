// Pixel depth offset (render-engine `StandardMaterial::parallax_depth_offset`, #382), as
// render-engine's tests/parallax_depth_offset.rs checks: the CPU reference's hit depth is the
// field's; in headless Chromium (SwiftShader) a ground with a constant depth writes the depth of
// the plane that much lower (`gl_FragDepth`), so a quad at 95 % of that depth shows through it and
// one at 105 % does not, opaque, masked and under temporal anti-aliasing, and none does without the
// offset; over grooves the quad shows in the grooves alone; the ground alone draws the same frame
// with the offset as without; and under temporal anti-aliasing its motion is that of the relief.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial, parallaxHit } from './dist/index.js';

test('the offset resolves only where the material writes depth, and the hit depth is the field\'s', () => {
  const map = { isTexture: true };
  expect(new LitMaterial({ depthMap: map, parallaxDepthOffset: true }).defines.LIT_PARALLAX_DEPTH_OFFSET).toBe('');
  expect(new LitMaterial({ depthMap: map, parallaxDepthOffset: true }).parallax.depthOffset).toBe(true);
  expect(new LitMaterial({ depthMap: map }).defines.LIT_PARALLAX_DEPTH_OFFSET).toBeUndefined();
  expect(new LitMaterial({ parallaxDepthOffset: true }).defines.LIT_PARALLAX_DEPTH_OFFSET).toBeUndefined();
  expect(new LitMaterial({ depthMap: map, parallaxDepthOffset: true, alphaMode: 'blend' }).defines.LIT_PARALLAX_DEPTH_OFFSET).toBeUndefined();
  const l = Math.hypot(0.3, -0.2, -0.6);
  const vt = [0.3 / l, -0.2 / l, -0.6 / l];
  expect(parallaxHit(() => 0.5, 0.1, 16, 'occlusion', 0, [0.4, 0.7], vt)[2]).toBeCloseTo(0.5, 9);
  expect(Math.abs(parallaxHit(() => 0.5, 0.1, 16, 'relief', 5, [0.4, 0.7], vt)[2] - 0.5)).toBeLessThan(0.01);
  expect(parallaxHit(() => 0, 0.1, 16, 'occlusion', 0, [0.4, 0.7], vt)).toEqual([0.4, 0.7, 0]);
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
    const [W, H] = [96, 96];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const gl = renderer.getContext();
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const texture = (size, texel) => {
      const data = new Uint8Array(size * size * 4);
      for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) data.set(texel(x, y), (y * size + x) * 4);
      const t = new THREE.DataTexture(data, size, size);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.magFilter = t.minFilter = THREE.NearestFilter;
      t.needsUpdate = true;
      return t;
    };
    // An 8 m ground, 4 m per UV unit, glTF tangents along +x.
    const metresPerUv = 4;
    const depthScale = 0.1;
    const plane = (size, perUv) => {
      const g = new THREE.PlaneGeometry(size, size);
      g.rotateX(-Math.PI / 2);
      const p = g.attributes.position;
      const tangent = new THREE.BufferAttribute(new Float32Array(p.count * 4), 4);
      for (let i = 0; i < p.count; i++) {
        g.attributes.uv.setXY(i, p.getX(i) / perUv, p.getZ(i) / perUv);
        tangent.setXYZW(i, 1, 0, 0, 1);
      }
      g.setAttribute('tangent', tangent);
      return g;
    };
    const ground = plane(8, metresPerUv);
    const quad = plane(2.5, 1);
    const camera = new THREE.PerspectiveCamera(40, W / H, 0.05, 100);
    camera.position.set(0.3, 2.2, 2.6);
    camera.lookAt(0, 0, -0.4);
    const green = new LitMaterial({ baseColor: [0, 1, 0], unlit: true });
    const red = { baseColor: [1, 0, 0], unlit: true };
    const constant = texture(4, () => [128, 128, 128, 255]);
    const frame = (lighting, material, below) => {
      const scene = new THREE.Scene();
      const g = new THREE.Mesh(ground, material);
      g.position.z = -0.4;
      scene.add(g);
      if (below !== undefined) {
        const q = new THREE.Mesh(quad, green);
        q.position.set(0, -below, -0.4);
        scene.add(q);
      }
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    // The share of green pixels over the image's middle quarter, which the quad covers.
    const greenShare = (pixels) => {
      let [n, all] = [0, 0];
      for (let y = (H * 3) / 8; y < (H * 5) / 8; y++) {
        for (let x = (W * 3) / 8; x < (W * 5) / 8; x++) {
          const i = (y * W + x) * 4;
          if (pixels[i + 1] > pixels[i] + 60) n++;
          all++;
        }
      }
      return n / all;
    };
    const lowered = (128 / 255) * depthScale * metresPerUv;
    const lower = (lighting, params) => {
      const material = (offset) => new LitMaterial({ ...red, depthMap: constant, parallaxDepthScale: depthScale, parallaxDepthOffset: offset, ...params });
      return {
        above: greenShare(frame(lighting, material(true), 0.95 * lowered)),
        under: greenShare(frame(lighting, material(true), 1.05 * lowered)),
        flat: greenShare(frame(lighting, material(false), 0.5 * lowered)),
      };
    };
    const lighting = new Lighting(luts);
    lighting.ev100 = 0;
    const occlusion = lower(lighting, {});
    const relief = lower(lighting, { parallaxMappingMethod: 'relief', maxParallaxLayerCount: 32 });
    const masked = lower(lighting, { alphaMode: 'mask' });
    // Grooves along v, 0.4 m deep, between ridges at the surface; the quad halfway down.
    const grooves = texture(4, (x) => (x % 2 === 0 ? [255, 255, 255, 255] : [0, 0, 0, 255]));
    const grooved = (offset) => new LitMaterial({ ...red, depthMap: grooves, parallaxDepthScale: depthScale, maxParallaxLayerCount: 64, parallaxDepthOffset: offset });
    const groove = {
      with: greenShare(frame(lighting, grooved(true), 0.5 * depthScale * metresPerUv)),
      without: greenShare(frame(lighting, grooved(false), 0.5 * depthScale * metresPerUv)),
    };
    // Alone, the ground shades as without the offset.
    const checker = texture(16, (x, y) => ((x + y) % 2 === 0 ? [230, 40, 30, 255] : [30, 200, 60, 255]));
    const field = texture(4, (x, y) => [(x * 4 + y) * 16, 0, 0, 255]);
    const alone = (offset) => frame(lighting, new LitMaterial({ baseColorTexture: checker, unlit: true, depthMap: field, parallaxDepthOffset: offset }));
    const [a, b] = [alone(false), alone(true)];
    const sameAlone = a.every((v, i) => v === b[i]);
    lighting.dispose();

    // Temporal anti-aliasing: the offset kept, and the motion of the relief, a metre behind a
    // resting quad facing the camera, as the camera moves sideways: that of a plain quad a metre
    // further back.
    const taa = new Lighting(luts);
    taa.ev100 = 0;
    taa.temporalAntiAliasing = true;
    const underTaa = lower(taa, {});
    const texel = (t, x, y) => {
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, renderer.properties.get(t).__webglTexture, 0);
      const out = new Float32Array(4);
      gl.readPixels(x, y, 1, 1, gl.RGBA, gl.FLOAT, out);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.deleteFramebuffer(fb);
      renderer.resetState();
      return [out[0], out[1]];
    };
    const facing = new THREE.PlaneGeometry(4, 4);
    const p = facing.attributes.position;
    const tangent = new THREE.BufferAttribute(new Float32Array(p.count * 4), 4);
    for (let i = 0; i < p.count; i++) {
      facing.attributes.uv.setXY(i, p.getX(i) / 4, p.getY(i) / 4);
      tangent.setXYZW(i, 1, 0, 0, 1);
    }
    facing.setAttribute('tangent', tangent);
    const deep = texture(1, () => [255, 255, 255, 255]);
    const motion = (material, z) => {
      const l = new Lighting(luts);
      l.temporalAntiAliasing = true;
      const scene = new THREE.Scene();
      const m = new THREE.Mesh(facing, material);
      m.position.z = z;
      scene.add(m);
      const c = new THREE.PerspectiveCamera(50, W / H, 0.1, 100);
      c.position.set(0, 0, 5);
      c.updateMatrixWorld();
      l.render(renderer, scene, c, target);
      c.position.x += 0.25;
      c.position.y += 0.1;
      c.updateMatrixWorld();
      l.render(renderer, scene, c, target);
      const v = texel(l.motionVectors, W / 2, H / 2);
      l.dispose();
      return v;
    };
    // A depth scale of 0.25 at depth 1 lies a metre deep, at 4 m a UV repeat.
    const relieved = motion(new LitMaterial({ ...red, depthMap: deep, parallaxDepthScale: 0.25, parallaxDepthOffset: true }), 0);
    const behind = motion(new LitMaterial(red), -1);
    const surface = motion(new LitMaterial(red), 0);
    taa.dispose();
    return { occlusion, relief, masked, groove, sameAlone, underTaa, relieved, behind, surface, error: gl.getError() };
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
  console.warn(`parallax-depth-offset.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('the depth follows the relief: intersections, masked, TAA and its motion', async () => {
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
  for (const { above, under, flat } of [r.occlusion, r.relief, r.masked, r.underTaa]) {
    expect(above).toBeGreaterThan(0.99);
    expect(under).toBe(0);
    expect(flat).toBe(0);
  }
  expect(r.groove.with).toBeGreaterThan(0.15);
  expect(r.groove.with).toBeLessThan(0.85);
  expect(r.groove.without).toBe(0);
  expect(r.sameAlone).toBe(true);
  const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  expect(distance(r.relieved, r.behind)).toBeLessThan(0.03 * Math.hypot(...r.behind));
  expect(distance(r.surface, r.behind)).toBeGreaterThan(0.1 * Math.hypot(...r.behind));
}, 180_000);
