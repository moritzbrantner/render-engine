// Cloud shadows (render-engine `cloud_shadows`, #374), as its tests/cloud_shadows.rs checks:
// `cloudShadowVisibility` matches render-engine's reference, and in headless Chromium (SwiftShader)
// a lit plane takes the share of the sun the reference gives it; under an even overcast a lit
// plane, a translucent leaf and a GrassField dim exactly as under a dimmer sun (once, the sun
// alone); without coverage frames are unchanged.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { DEFAULT_CLOUD_SHADOWS, cloudCover, cloudShadowFrameFields, cloudShadowVisibility } from './dist/index.js';
import { QUALITY_PROFILES, applyCloudShadowQuality } from './dist/quality.js';

const TO_SUN = (() => {
  const v = [0.3, 0.8, -0.2];
  const l = Math.hypot(...v);
  return v.map((x) => x / l);
})();

test('cloudShadowVisibility matches render-engine’s reference', () => {
  // The same points as render-engine's `the_reference_matches_three_lightings`.
  const c = DEFAULT_CLOUD_SHADOWS;
  expect(cloudShadowVisibility(c, [-448, 3, -44], TO_SUN, 47)).toBeCloseTo(0.863_303, 4);
  expect(cloudShadowVisibility(c, [-60, 3, 120], TO_SUN, 47)).toBeCloseTo(0.456_489, 4);
  expect(cloudShadowVisibility(c, [716, 3, 448], TO_SUN, 47)).toBeCloseTo(0.821_68, 4);
  expect(cloudShadowVisibility(c, [1395, 3, 735], TO_SUN, 47)).toBeCloseTo(0.351_311, 4);
  // Off without coverage or shade; even under an overcast; none above the layer.
  expect(cloudShadowFrameFields({ coverage: 0 }, 3).params[3]).toBe(0);
  expect(cloudShadowFrameFields(null, 3).params[3]).toBe(0);
  expect(cloudShadowVisibility({ shade: 0 }, [10, 0, 10], TO_SUN, 1)).toBe(1);
  expect(cloudShadowVisibility({ coverage: 1, shade: 0.6 }, [10, 0, 10], TO_SUN, 1)).toBeCloseTo(0.4, 6);
  expect(cloudShadowVisibility(c, [0, 1300, 0], TO_SUN, 1)).toBe(1);
  // Continuous: a quarter metre never steps far, and the field repeats every period.
  let previous = cloudCover(c, [0, 0], 5);
  for (let i = 1; i < 4000; i++) {
    const v = cloudCover(c, [i * 0.25, i * 0.1], 5);
    expect(Math.abs(v - previous)).toBeLessThan(0.02);
    previous = v;
  }
  const tile = 32 * c.scale;
  expect(cloudCover(c, [123 + tile, 45 - tile], 2)).toBeCloseTo(cloudCover(c, [123, 45], 2), 4);
});

test('the low profile draws no cloud shadows', () => {
  expect(QUALITY_PROFILES.low.cloudShadows).toBe(false);
  const lighting = { cloudShadows: null };
  const clouds = { coverage: 0.4 };
  applyCloudShadowQuality(lighting, { settings: QUALITY_PROFILES.medium }, clouds);
  expect(lighting.cloudShadows).toBe(clouds);
  applyCloudShadowQuality(lighting, { settings: QUALITY_PROFILES.low }, clouds);
  expect(lighting.cloudShadows).toBe(null);
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { DEFAULT_CLOUD_SHADOWS, FOLIAGE_TRANSLUCENCY, GrassField, GrassSpecies, GrassView, Lighting, LitMaterial, cloudShadowVisibility, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  const toSun = [0.3, 0.8, -0.2].map((x, _, v) => x / Math.hypot(...v));
  const sun = (illuminance) => ({ direction: toSun.map((x) => -x), color: [1, 1, 1], illuminance, shadows: null });
  const TIME = 47;

  // Ground points seen at the centre of a 65 px frame: with clouds, and clear under a sun dimmed
  // by the reference's visibility there.
  window.points = () => {
    const S = 65;
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(S, S, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.tonemapping = 'acesFitted';
    lighting.ambient = { color: [1, 1, 1], brightness: 0 };
    lighting.time = TIME;
    const scene = new THREE.Scene();
    scene.add(new THREE.Mesh(new THREE.PlaneGeometry(8000, 8000).rotateX(-Math.PI / 2), new LitMaterial({ baseColor: [0.4, 0.35, 0.3], perceptualRoughness: 1 })));
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 1000);
    const centre = (p, illuminance, clouds) => {
      camera.position.set(p[0], 30, p[2] + 20);
      camera.lookAt(p[0], 0, p[2]);
      camera.updateMatrixWorld();
      lighting.sun = sun(illuminance);
      lighting.cloudShadows = clouds;
      lighting.render(renderer, scene, camera, target);
      const pixel = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, (S - 1) / 2, (S - 1) / 2, 1, 1, pixel);
      return [...pixel];
    };
    const out = [];
    for (let i = 0; i < 14; i++) {
      const p = [i * 211 - 1500, 0, i * 89 - 600];
      const v = cloudShadowVisibility(DEFAULT_CLOUD_SHADOWS, p, toSun, TIME);
      out.push({ v, shaded: centre(p, 20000, DEFAULT_CLOUD_SHADOWS), want: centre(p, 20000 * v, null) });
    }
    for (const [coverage, height, v] of [[0.5, 0, 1], [0.5, -1, 1], [1, 50, 0.625], [1.2, 100, 0.25]]) {
      const p = [0, 0, 0];
      const clouds = { coverage, height, shade: 0.75 };
      if (cloudShadowVisibility(clouds, p, toSun, TIME) !== v) throw new Error('cloud layer fade');
      out.push({ v, shaded: centre(p, 20000, clouds), want: centre(p, 20000 * v, null) });
    }
    return { out, error: renderer.getContext().getError() };
  };

  // An overcast over a lit plane, a translucent leaf, a shiny ball and a GrassField, with ambient
  // light, the moon and a point light, against a dimmer sun.
  window.overcast = async () => {
    const [W, H] = [96, 64];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 13;
    lighting.ambient = { color: [1, 1, 1], brightness: 400 };
    lighting.moon = { direction: [-0.2, -0.5, -0.4], color: [0.8, 0.85, 1], illuminance: 2000 };
    lighting.pointLights = [{ position: [-1, 2, -1], color: [1, 0.7, 0.4], intensity: 400000, range: 20, radius: 0, shadows: null }];
    lighting.clearColor = [0.3, 0.4, 0.6];
    lighting.time = TIME;
    const camera = new THREE.PerspectiveCamera(40, W / H, 0.1, 500);
    camera.position.set(0, 4, 9);
    camera.lookAt(0, 0.5, -4);
    camera.updateMatrixWorld();
    const scene = new THREE.Scene();
    scene.add(new THREE.Mesh(new THREE.PlaneGeometry(60, 60).rotateX(-Math.PI / 2), new LitMaterial({ baseColor: [0.3, 0.22, 0.12] })));
    const leaf = new THREE.Mesh(new THREE.PlaneGeometry(3, 3), new LitMaterial({ baseColor: [0.2, 0.5, 0.1], doubleSided: true, translucency: FOLIAGE_TRANSLUCENCY }));
    leaf.position.set(3, 1.6, -4);
    scene.add(leaf);
    const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 16), new LitMaterial({ baseColor: [0.7, 0.7, 0.75], perceptualRoughness: 0.3 }));
    ball.position.set(-3, 1, -4);
    scene.add(ball);
    const n = 17 * 17;
    const field = new GrassField({ species: [GrassSpecies.MEADOW], view: GrassView.HIGH, budgetMs: Infinity, workers: 0 });
    field.addTile({ origin: [-16, -10], size: 16, samples: 17, heights: new Array(n).fill(0), coverage: Array.from({ length: n }, () => [255, 0, 0, 0]), split: 'mainDiagonal' });
    scene.add(field);
    for (let k = 0; k < 50; k++) {
      field.update(camera, H);
      if (field.work.pending === 0) break;
      await field.settled();
    }
    const frame = (illuminance, clouds) => {
      lighting.sun = illuminance === null ? null : sun(illuminance);
      lighting.cloudShadows = clouds;
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const overcast = { coverage: 1, shade: 0.6 };
    const clear = frame(30000, null);
    const cloudy = frame(30000, overcast);
    const dimmer = frame(30000 * 0.4, null);
    let worst = 0;
    let changed = 0;
    for (let i = 0; i < clear.length; i++) {
      worst = Math.max(worst, Math.abs(cloudy[i] - dimmer[i]));
      if (Math.abs(cloudy[i] - clear[i]) > 10) changed++;
    }
    const same = (a, b) => a.every((v, i) => v === b[i]);
    return {
      worst,
      changed,
      total: clear.length,
      blades: field.work.blades,
      sunless: same(frame(null, overcast), frame(null, null)),
      off: same(frame(30000, { coverage: 0 }), clear),
      error: renderer.getContext().getError(),
    };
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
  console.warn(`cloud-shadows.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

async function open() {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  return { tab, errors };
}

test.skipIf(!browser)('a lit plane takes the reference’s share of the sun', async () => {
  const { tab, errors } = await open();
  const r = await tab.evaluate(() => window.points());
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  for (const p of r.out) {
    p.shaded.forEach((v, i) => expect(Math.abs(v - p.want[i]), JSON.stringify(p)).toBeLessThanOrEqual(1));
  }
  const vs = r.out.slice(0, 14).map((p) => p.v);
  expect(Math.min(...vs)).toBeLessThan(0.6);
  expect(Math.max(...vs)).toBeGreaterThan(0.99);
}, 180_000);

test.skipIf(!browser)('an overcast dims the sun once and nothing else', async () => {
  const { tab, errors } = await open();
  const r = await tab.evaluate(() => window.overcast());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.blades.near + r.blades.far).toBeGreaterThan(1000);
  expect(r.worst).toBeLessThanOrEqual(1);
  expect(r.changed).toBeGreaterThan(r.total / 3);
  expect(r.sunless).toBe(true);
  expect(r.off).toBe(true);
}, 180_000);

test.skipIf(!browser)('GLSL cloud noise work follows receivers below a partial layer', async () => {
  const { tab, errors } = await open();
  let cases;
  try {
    cases = await tab.evaluate(async () => {
      const THREE = await import('three');
      const { cloudShadowFrameFields, cloudShadowShading } = await import('/packages/three-lighting/dist/cloud-shadows.js');
      const renderer = new THREE.WebGLRenderer();
      const target = new THREE.WebGLRenderTarget(64, 1);
      const geometry = new THREE.PlaneGeometry(2, 2);
      const shader = cloudShadowShading.replace('uint v =', 'hashes++; uint v =');
      const material = new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: { cloudParams: { value: new THREE.Vector4() }, cloudCover: { value: new THREE.Vector4() } },
        vertexShader: 'in vec3 position; void main() { gl_Position = vec4(position, 1); }',
        fragmentShader: `precision highp float; precision highp int;
          uniform vec4 cloudParams, cloudCover;
          const vec4 directionToLight = vec4(0, 1, 0, 0);
          const vec4 cloudDrift[2] = vec4[2](vec4(0), vec4(0));
          int hashes; out vec4 result;
          ${shader}
          void main() {
            hashes = 0;
            float k = floor(gl_FragCoord.x);
            float visibility = cloudShadow(vec3(k * 211.0, 0.0, k * 89.0));
            result = vec4(float(hashes) / 255.0, visibility, 0, 1);
          }`,
      });
      const scene = new THREE.Scene();
      const mesh = new THREE.Mesh(geometry, material);
      mesh.frustumCulled = false;
      scene.add(mesh);
      renderer.setRenderTarget(target);
      const rows = [];
      for (const [coverage, height] of [[0.5, 100], [1, 50], [0.5, 0], [0.5, -10]]) {
        const f = cloudShadowFrameFields({ coverage, height, shade: 0.75, softness: 0.25 }, 0);
        material.uniforms.cloudParams.value.fromArray(f.params);
        material.uniforms.cloudCover.value.fromArray(f.cover);
        renderer.render(scene, new THREE.Camera());
        const bytes = new Uint8Array(64 * 4);
        renderer.readRenderTargetPixels(target, 0, 0, 64, 1, bytes);
        rows.push(Array.from(bytes));
      }
      material.dispose();
      geometry.dispose();
      target.dispose();
      renderer.dispose();
      return rows;
    });
  } finally {
    await tab.close();
  }
  expect(errors).toEqual([]);
  const samples = [];
  for (const receivers of [1, 8, 64]) {
    const metrics = {};
    for (const [c, [name, coverage, height]] of [
      ['partial', 0.5, 100], ['overcast', 1, 50], ['layer', 0.5, 0], ['above', 0.5, -10],
    ].entries()) {
      let hashes = 0;
      for (let k = 0; k < receivers; k++) {
        hashes += cases[c][4 * k];
        const expected = cloudShadowVisibility({ coverage, height, shade: 0.75, softness: 0.25 }, [k * 211, 0, k * 89], [0, 1, 0], 0);
        expect(Math.abs(cases[c][4 * k + 1] - Math.round(expected * 255))).toBeLessThanOrEqual(1);
      }
      metrics[name + '_hashes'] = hashes;
      expect(hashes).toBe(c === 0 ? 12 * receivers : 0);
    }
    samples.push({ dimensions: { receivers }, metrics });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'cloud-shadow-glsl.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
}, 180_000);
