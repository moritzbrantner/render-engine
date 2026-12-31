// WaterMaterial (render-engine `WaterMaterial`, #200) in headless Chromium (SwiftShader): the bed
// seen through still, unlit water matches the analytical Beer–Lambert and Fresnel value (the
// same check as render-engine's tests/water.rs), the water draws in its own part of the main
// pass, casts into no shadow view, and its ripples move with `Lighting.time`; Water v2 (#229)
// switches off to the water without its effects, and slack water from the vertex colour stands
// still.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { DEFAULT_SUN_SHADOWS, Lighting, LitMaterial, WaterMaterial, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const [W, H] = [96, 64];

  window.run = () => {
    const canvas = document.createElement('canvas');
    canvas.width = W;
    canvas.height = H;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      colorSpace: THREE.SRGBColorSpace,
      depthBuffer: false,
    });
    const camera = new THREE.PerspectiveCamera(40, W / H, 0.1, 1000);
    const plane = (material, y) => {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), material);
      mesh.rotation.x = -Math.PI / 2;
      mesh.position.y = y;
      return mesh;
    };
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 0 };
    const centre = () => {
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      const i = ((H / 2) * W + W / 2) * 4;
      return [...pixels.subarray(i, i + 3)];
    };
    const frame = (scene) => {
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };

    // Still, unlit: the frame is the bed through the water.
    camera.position.set(0, 4, 3);
    camera.lookAt(0, 0, 0);
    const bedColor = [0.6, 0.5, 0.4];
    const absorption = [0.8, 0.3, 0.1];
    const depth = 0.5;
    const water = new WaterMaterial({ absorption, scattering: [0, 0, 0], rippleStrength: 0, rippleDrift: 0, refraction: 0 });
    const through = new THREE.Scene();
    through.add(plane(new LitMaterial({ baseColor: bedColor, unlit: true }), -depth));
    through.add(plane(water, 0));
    lighting.render(renderer, through, camera, target);
    const got = centre();
    const passes = lighting.frameWork.passes.map((p) => p.pass);
    const nDotV = 4 / 5;
    const path = (depth / nDotV) * (1 + nDotV);
    const fresnel = 0.02 + 0.98 * (1 - nDotV) ** 5;
    const expected = bedColor.map((c, k) => c * (1 - fresnel) * Math.exp(-absorption[k] * path));
    const analytic = new THREE.Scene();
    analytic.add(plane(new LitMaterial({ baseColor: expected, unlit: true }), -depth));
    lighting.render(renderer, analytic, camera, target);
    const want = centre();

    // A body in the air (vertexThickness), its colour's b its thickness: the bed 0.5 m further
    // makes it no thicker. A film (alpha 0) that far from what it would lie on is not drawn.
    const coloured = (material, y, colour) => {
      const mesh = plane(material, y);
      const count = mesh.geometry.attributes.position.count;
      mesh.geometry.setAttribute('color', new THREE.Float32BufferAttribute(Array.from({ length: count }, () => colour).flat(), 4));
      return mesh;
    };
    const thick = 0.05;
    const liquid = { absorption: [8, 20, 3], scattering: [0, 0, 0], rippleStrength: 0, rippleDrift: 0, refraction: 0, vertexThickness: true };
    const over = (material, colour) => {
      const s = new THREE.Scene();
      s.add(plane(new LitMaterial({ baseColor: bedColor, unlit: true }), -depth));
      if (material) s.add(coloured(material, 0, colour));
      lighting.render(renderer, s, camera, target);
      return centre();
    };
    const bodyPath = (thick / nDotV) * (1 + nDotV);
    const throughBody = bedColor.map((c, k) => c * (1 - fresnel) * Math.exp(-liquid.absorption[k] * bodyPath));
    const bodyScene = new THREE.Scene();
    bodyScene.add(plane(new LitMaterial({ baseColor: throughBody, unlit: true }), -depth));
    lighting.render(renderer, bodyScene, camera, target);
    const body = { want: centre() };
    body.got = over(new WaterMaterial(liquid), [1, 0, thick, 1]);
    body.bare = over(null);
    body.film = over(new WaterMaterial(liquid), [1, 0, thick, 0]);
    body.glowing = over(new WaterMaterial({ ...liquid, glow: [0, 20000, 0] }), [1, 0, thick, 1]);
    // A film that seethes, is marbled or shimmers, lying on its bed; none of it in the air.
    const looks = { calm: {}, bubbles: { bubbles: 0.9, bubbleSize: 0.4 }, marbling: { marbling: 1, rippleScale: 0.5 }, sheen: { sheen: 1, rippleScale: 0.5 } };
    lighting.ambient = { color: [1, 1, 1], brightness: 5000 };
    body.looks = Object.fromEntries([['films', 0], ['flying', 1]].map(([kind, air]) => [
      kind,
      Object.entries(looks).map(([, look]) => {
        const s = new THREE.Scene();
        s.add(plane(new LitMaterial({ baseColor: bedColor, unlit: true }), -thick));
        s.add(coloured(new WaterMaterial({ ...liquid, glow: [0, 8000, 0], ...look }), 0, [1, 0, thick, air]));
        return [...frame(s)];
      }).map((picture, _, all) => picture.filter((v, i) => v !== all[0][i]).length),
    ]));

    // Lit, rippling and flowing: the water casts into no cascade, and moves with time.
    lighting.sun = { direction: [0.3, -1, 0.4], color: [1, 1, 1], illuminance: 20000, shadows: DEFAULT_SUN_SHADOWS };
    lighting.ambient = { color: [1, 1, 1], brightness: 2000 };
    camera.position.set(0, 3, 6);
    camera.lookAt(0, 0, 0);
    const lit = new THREE.Scene();
    lit.add(plane(new LitMaterial({ baseColor: [0.35, 0.3, 0.25] }), -0.4));
    const cube = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new LitMaterial({ baseColor: [0.35, 0.3, 0.25] }));
    cube.position.x = 1.5;
    lit.add(cube);
    lit.add(plane(new WaterMaterial({ flow: [0.4, 0], rippleScale: 0.8, rippleStrength: 0.12 }), 0));
    lighting.time = 0;
    const early = frame(lit);
    const cascades = lighting.frameWork.passes.filter((p) => p.pass.startsWith('cascade')).map((p) => p.objects);
    lighting.time = 1.5;
    const later = frame(lit);
    let moved = 0;
    for (let i = 0; i < early.length; i += 4) {
      if (early[i] !== later[i] || early[i + 1] !== later[i + 1] || early[i + 2] !== later[i + 2]) moved++;
    }
    // Water v2 (#229): switched off, a v2 material is the material without its effects; on, it
    // differs; and where the vertex colour's current is zero the ripples stand still.
    const differing = (a, b) => {
      let n = 0;
      for (let i = 0; i < a.length; i += 4) {
        if (a[i] !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) n++;
      }
      return n;
    };
    const v1Params = { flow: [0.4, 0], rippleScale: 0.8, rippleStrength: 0.1 };
    const v2Params = { ...v1Params, waves: 0.04, waveLength: 0.3, foam: 0.8, foamDepth: 0.05, foamWidth: 0.4, caustics: 0.4, causticScale: 0.4, vertexInputs: true };
    const shore = (water, colour = [0.3, 1, 1, 1]) => {
      const s = new THREE.Scene();
      s.add(plane(new LitMaterial({ baseColor: [0.35, 0.3, 0.25] }), -0.3));
      s.add(cube.clone());
      s.add(coloured(water, 0, colour));
      return s;
    };
    lighting.time = 2.3;
    lighting.waterEffects = [];
    const v2Off = frame(shore(new WaterMaterial(v2Params)));
    const v1Off = frame(shore(new WaterMaterial(v1Params)));
    lighting.waterEffects = ['localFlow', 'waves', 'foam', 'caustics'];
    const v1On = frame(shore(new WaterMaterial(v1Params)));
    const v2On = frame(shore(new WaterMaterial(v2Params)));
    const slack = shore(new WaterMaterial({ ...v1Params, rippleStrength: 0.12, rippleDrift: 0, vertexInputs: true }), [0, 1, 1, 1]);
    lighting.time = 0.4;
    const slackEarly = frame(slack);
    lighting.time = 3.1;
    const slackLater = frame(slack);
    let slackLargest = 0;
    for (let i = 0; i < slackEarly.length; i++) slackLargest = Math.max(slackLargest, Math.abs(slackEarly[i] - slackLater[i]));
    const v2 = { offVsV1: differing(v2Off, v1Off), v1OnVsOff: differing(v1On, v1Off), onVsOff: differing(v2On, v2Off), slackLargest };
    return { got, want, body, passes, cascades, moved, v2, error: renderer.getContext().getError() };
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
  console.warn(`water.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('water transmits the bed by Beer–Lambert and Fresnel, casts no shadow and flows', async () => {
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
  expect(r.passes).toEqual(['main opaque', 'main water', 'main blended']);
  for (let k = 0; k < 3; k++) {
    expect(Math.abs(r.got[k] - r.want[k])).toBeLessThanOrEqual(2);
    expect(Math.abs(r.body.got[k] - r.body.want[k])).toBeLessThanOrEqual(2);
  }
  expect(r.body.film).toEqual(r.body.bare);
  expect(r.body.glowing[1]).toBeGreaterThan(r.body.got[1] + 10);
  for (const changed of r.body.looks.films.slice(1)) expect(changed).toBeGreaterThan(500);
  expect(r.body.looks.flying).toEqual([0, 0, 0, 0]);
  // Each cascade draws the ground and the cube, never the water.
  expect(r.cascades.length).toBeGreaterThan(0);
  for (const objects of r.cascades) expect(objects).toBeLessThanOrEqual(2);
  expect(r.moved).toBeGreaterThan((96 * 64) / 10);
  expect(r.v2.offVsV1).toBe(0);
  expect(r.v2.v1OnVsOff).toBe(0);
  expect(r.v2.onVsOff).toBeGreaterThan((96 * 64) / 10);
  expect(r.v2.slackLargest).toBeLessThanOrEqual(1);
}, 180_000);
