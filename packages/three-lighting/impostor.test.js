// Octahedral impostors (render-engine `impostor::OctahedralImpostor`, #388), as render-engine's
// src/impostor.rs and tests/impostor.rs check: the frames a view blends round-trip through the
// grid and their weights move continuously; in headless Chromium (SwiftShader) the card's centre
// shows the three frames' colours by the CPU reference's weights, and an impostor baked here from
// an ellipsoid draws (and casts its shadow) like the ellipsoid itself.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';
import { LitMaterial, impostorBlend, impostorCard, impostorFrameAxes, impostorFrameDirection, impostorFrameUv, impostorGrid, impostorParallaxUv } from './dist/index.js';
import { impostorLayout } from './dist/kits.js';

const atlas = (layout, frames) => ({ layout, frames, center: [0.5, 6, -0.2], radius: 7 });

test('every frame lies at its own place on the grid', () => {
  for (const layout of ['hemi-octahedral', 'octahedral']) {
    for (const frames of [4, 5, 8, 15, 16, 31, 32]) {
      const a = atlas(layout, frames);
      for (let col = 0; col < frames; col++) {
        for (let row = 0; row < frames; row++) {
          const g = impostorGrid(a, impostorFrameDirection(a, col, row));
          expect(Math.abs(g[0] - col) + Math.abs(g[1] - row)).toBeLessThan(1e-4);
          const own = impostorBlend(a, impostorFrameDirection(a, col, row))
            .filter(([f]) => f[0] === col && f[1] === row)
            .reduce((s, [, w]) => s + w, 0);
          expect(own).toBeGreaterThan(0.9999);
        }
      }
    }
  }
});

test('the weights sum to one and move continuously; below the horizon is the horizon', () => {
  const a = atlas('hemi-octahedral', 16);
  let last = null;
  for (let i = 0; i < 2000; i++) {
    const t = (i / 2000) * 2 * Math.PI;
    const v = [Math.cos(t), 0.4 + 0.3 * Math.sin(3 * t), Math.sin(t)];
    const l = Math.hypot(...v);
    const weights = new Float64Array(256);
    let sum = 0;
    for (const [[c, r], w] of impostorBlend(a, v.map((x) => x / l))) {
      expect(w).toBeGreaterThan(-1e-6);
      weights[r * 16 + c] += w;
      sum += w;
    }
    expect(Math.abs(sum - 1)).toBeLessThan(1e-9);
    if (last) expect(weights.reduce((s, w, k) => s + Math.abs(w - last[k]), 0)).toBeLessThan(0.2);
    last = weights;
  }
  const below = impostorGrid(a, [0.6, -0.5, 0.3]);
  const level = impostorGrid(a, [0.6, 0, 0.3]);
  expect(Math.abs(below[0] - level[0]) + Math.abs(below[1] - level[1])).toBeLessThan(1e-9);
});

test('a point projects where its frame shows it, and parallax lands on the surface', () => {
  const a = atlas('octahedral', 8);
  const view = impostorFrameDirection(a, 5, 2);
  const [right, up] = impostorFrameAxes(view);
  const p = a.center.map((c, i) => c + (-right[i] + up[i]) * 0.5 * a.radius);
  const want = [(5 + 0.25) / 8, (2 + 0.25) / 8];
  const uv = impostorFrameUv(a, 5, 2, p, 32);
  expect(Math.hypot(uv[0] - want[0], uv[1] - want[1])).toBeLessThan(1e-6);
  const got = impostorParallaxUv(a, 5, 2, p.map((c, i) => c + view[i] * 50), view.map((c) => -c), 32, 2, () => 0.9);
  expect(Math.hypot(got[0] - want[0], got[1] - want[1])).toBeLessThan(1e-6);
});

test('odd atlas centres project with the baker’s polar right and up axes', () => {
  for (const layout of ['hemi-octahedral', 'octahedral']) {
    const a = { layout, frames: 5, center: [0, 0, 0], radius: 2 };
    const f = impostorFrameDirection(a, 2, 2);
    expect(f).toEqual([0, 1, 0]);
    const [right, up] = impostorFrameAxes(f);
    expect(right).toEqual([1, 0, 0]);
    expect(up[2]).toBe(-1);
    // One metre toward +X and +Z is the lower right quarter of the centre frame.
    expect(impostorFrameUv(a, 2, 2, [1, 0, 1], 32)).toEqual([0.55, 0.55]);
  }
});

test('each polar refinement reads the last hit’s UV', () => {
  const a = { layout: 'octahedral', frames: 5, center: [0, 0, 0], radius: 2, depthRange: [-0.25, 0.75] };
  let h = 0, reads = 0;
  const check = (uv) => {
    expect(uv[0]).toBeCloseTo((2.5 + (1 - 0.2 * (3 - h)) / 4) / 5, 10);
    expect(uv[1]).toBeCloseTo((2.5 + (1 + 0.1 * (3 - h)) / 4) / 5, 10);
  };
  const finalUv = impostorParallaxUv(a, 2, 2, [1, 3, 1], [-0.2, -1, 0.1], 32, 4, (uv) => {
    check(uv);
    reads++;
    const depth = uv[0] * uv[1];
    h = -0.25 + depth;
    return depth;
  });
  expect(reads).toBe(4);
  check(finalUv);
});

test('a parallax ray prepares one frame and samples depth once per step', async () => {
  const samples = [];
  for (const frames of [4, 15, 32]) {
    for (const steps of [0, 2, 16, 32]) {
      let directions = 0, depthReads = 0;
      const a = {
        ...atlas('octahedral', frames),
        get layout() { directions++; return 'octahedral'; },
      };
      const uv = impostorParallaxUv(a, 2, 1, [1, 7, 2], [0, -1, 0], 32, steps, (at) => {
        depthReads++;
        return 0.25 + at[0] * 0.5;
      });
      expect(uv.every(Number.isFinite)).toBe(true);
      samples.push({ dimensions: { frames, projections: 1 + steps }, metrics: { frame_directions: directions, depth_reads: depthReads } });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'impostor-parallax-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { projections }, metrics } of samples) {
    expect(metrics.frame_directions).toBe(1);
    expect(metrics.depth_reads).toBe(projections - 1);
  }
});

test('impostors cut out, read the layout and make a card over the sphere', () => {
  const map = { isTexture: true };
  const m = new LitMaterial({ impostor: atlas('hemi-octahedral', 16), baseColorTexture: map, normalMapTexture: map });
  expect(m.defines.LIT_IMPOSTOR).toBe('');
  expect(m.defines.LIT_ALPHA_MASK).toBe('');
  expect(m.defines.LIT_OBJECT_NORMAL_MAP).toBe('');
  expect(m.impostor.depthRange).toEqual([-7, 7]);
  expect(new LitMaterial({ impostor: atlas('octahedral', 8), alphaMode: 'alphaToCoverage' }).defines.LIT_ALPHA_TO_COVERAGE).toBe('');
  expect(() => new LitMaterial({ impostor: { ...atlas('x', 8) } })).toThrow();
  const card = impostorCard(atlas('hemi-octahedral', 16));
  card.computeBoundingSphere();
  expect(card.boundingSphere.radius).toBeGreaterThan(7 * Math.sqrt(3) - 1e-4);
  expect(impostorLayout({ schema: 'octahedral-impostor-v1', layout: 'octahedral', frames: 8, center: [0, 1, 0], radius: 2 })).toEqual({
    layout: 'octahedral',
    frames: 8,
    center: [0, 1, 0],
    radius: 2,
    depthRange: [-2, 2],
  });
  expect(impostorLayout({ schema: 'something-else' })).toBeNull();
});

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, LitMaterial, loadToneMappingLuts, impostorBlend, impostorCard, impostorFrameAxes, impostorFrameDirection } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();
  window.run = (polar) => {
    const [W, H] = [128, 128];
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: true });
    const lighting = new Lighting(luts);
    lighting.ev100 = 12;
    lighting.ambient = { color: [1, 1, 1], brightness: 1500 };
    const data = (size, texels) => {
      const t = new THREE.DataTexture(texels, size, size);
      t.magFilter = THREE.LinearFilter;
      t.minFilter = THREE.LinearFilter;
      t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;
      t.needsUpdate = true;
      return t;
    };
    const frame = (objects, eye, target3, { fov = 40, sun = null } = {}) => {
      const camera = new THREE.PerspectiveCamera(fov, W / H, 0.1, 1000);
      camera.position.set(...eye);
      camera.lookAt(...target3);
      lighting.sun = sun ? { direction: sun, color: [1, 1, 1], illuminance: 20000, shadows: { numCascades: 1, minDistance: 0.1, firstCascadeFarBound: 60, maxDistance: 60, overlapProportion: 0.2, depthBias: 0.02, normalBias: 1.8 } } : null;
      const scene = new THREE.Scene();
      for (const o of objects) scene.add(o);
      lighting.render(renderer, scene, camera, target);
      const pixels = new Uint8Array(W * H * 4);
      renderer.readRenderTargetPixels(target, 0, 0, W, H, pixels);
      return pixels;
    };
    const view = (yaw, pitch, d, t) => [t[0] + d * Math.cos(yaw) * Math.cos(pitch), t[1] + d * Math.sin(pitch), t[2] + d * Math.sin(yaw) * Math.cos(pitch)];
    const centre = (px) => { const i = ((H / 2) * W + W / 2) * 4; return [px[i], px[i + 1], px[i + 2]]; };

    // Each frame one flat colour that names it: the card's centre shows the three frames' colours by their weights.
    const frames = 8, texels = 4, size = frames * texels;
    const named = { layout: 'hemi-octahedral', frames, center: [0, 2, 0], radius: 2 };
    const name = (c, r) => [c / 7, r / 7, 0.5];
    const albedo = new Uint8Array(size * size * 4);
    const flat = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const c = name(Math.floor(x / texels), Math.floor(y / texels));
      albedo.set([...c.map((v) => Math.round(v * 255)), 255], (y * size + x) * 4);
      flat.set([128, 255, 128, 128], (y * size + x) * 4);
    }
    const coloured = new LitMaterial({ impostor: named, baseColorTexture: data(size, albedo), normalMapTexture: data(size, flat), unlit: true });
    const blends = [];
    for (const [yaw, pitch] of [[0.3, 0.2], [1.1, 0.5], [2.0, 0.9], [2.7, 0.05], [4.0, 0.35], [5.5, 1.3]]) {
      const eye = view(yaw, pitch, 12, named.center);
      const got = centre(frame([new THREE.Mesh(impostorCard(named), coloured)], eye, named.center));
      const d = eye.map((e, i) => e - named.center[i]);
      const l = Math.hypot(...d);
      const want = [0, 0, 0];
      for (const [[c, r], w] of impostorBlend(named, d.map((x) => x / l))) name(c, r).forEach((v, i) => (want[i] += v * w));
      const ball = new THREE.Mesh(new THREE.SphereGeometry(0.5), new LitMaterial({ baseColor: want, unlit: true }));
      ball.position.set(...named.center);
      blends.push({ got, expected: centre(frame([ball], eye, named.center)) });
    }

    // An ellipsoid, baked as asset-tooling bakes: per frame an orthographic view along its direction.
    const E = { c: [0.3, 3, -0.2], r: [1.3, 2.4, 0.8] };
    const albedoOf = (p) => { const q = p.map((v, i) => (v - E.c[i]) / E.r[i]); return [0.45 + 0.35 * q[0], 0.45 + 0.35 * q[1], 0.45 - 0.35 * q[2]]; };
    const normalOf = (p) => { const n = p.map((v, i) => (v - E.c[i]) / (E.r[i] * E.r[i])); const l = Math.hypot(...n); return n.map((x) => x / l); };
    const hit = (o, d) => {
      const oo = o.map((v, i) => (v - E.c[i]) / E.r[i]);
      const dd = d.map((v, i) => v / E.r[i]);
      const a = dd[0] ** 2 + dd[1] ** 2 + dd[2] ** 2, b = oo[0] * dd[0] + oo[1] * dd[1] + oo[2] * dd[2], c = oo[0] ** 2 + oo[1] ** 2 + oo[2] ** 2 - 1;
      const disc = b * b - a * c;
      return disc < 0 ? null : o.map((v, i) => v + d[i] * ((-b - Math.sqrt(disc)) / a));
    };
    const imp = { layout: polar ? 'octahedral' : 'hemi-octahedral', frames: polar ? 15 : 16, center: E.c, radius: 2.4 * 1.02 };
    const T = polar ? 64 : 32, S = imp.frames * T;
    const [aMap, nMap, dMap] = [new Uint8Array(S * S * 4), new Uint8Array(S * S * 4).fill(128), new Uint8Array(S * S * 4)];
    for (let row = 0; row < imp.frames; row++) for (let col = 0; col < imp.frames; col++) {
      const v = impostorFrameDirection(imp, col, row);
      const [right, up] = v[1] === 1 ? [[1, 0, 0], [0, 0, -1]] : impostorFrameAxes(v);
      for (let j = 0; j < T; j++) for (let i = 0; i < T; i++) {
        const s = (i + 0.5) / T, t = (j + 0.5) / T;
        const plane = imp.center.map((c, k) => c + right[k] * (2 * s - 1) * imp.radius + up[k] * (1 - 2 * t) * imp.radius);
        const p = hit(plane.map((x, k) => x + v[k] * 2 * imp.radius), v.map((x) => -x));
        const at = ((row * T + j) * S + col * T + i) * 4;
        dMap.set([0, 230, 0, 255], at);
        if (!p) continue;
        aMap.set([...albedoOf(p).map((x) => Math.round(Math.min(Math.max(x, 0), 1) * 255)), 255], at);
        const n = normalOf(p);
        const depth = 0.5 + p.reduce((sum, x, k) => sum + (x - imp.center[k]) * v[k], 0) / (2 * imp.radius);
        nMap.set([...n.map((x) => Math.round((x * 0.5 + 0.5) * 255)), Math.round(depth * 255)], at);
        dMap.set([p[1] > E.c[1] ? 255 : 0, 255, 0, 255], at);
      }
    }
    const shapeMesh = () => {
      const g = new THREE.SphereGeometry(1, 64, 48);
      const p = g.attributes.position, n = g.attributes.normal;
      const colors = new Float32Array(p.count * 4);
      for (let i = 0; i < p.count; i++) {
        const q = [p.getX(i) * E.r[0] + E.c[0], p.getY(i) * E.r[1] + E.c[1], p.getZ(i) * E.r[2] + E.c[2]];
        p.setXYZ(i, ...q);
        n.setXYZ(i, ...normalOf(q));
        colors.set([...albedoOf(q), 1], i * 4);
      }
      g.setAttribute('color', new THREE.BufferAttribute(colors, 4));
      return g;
    };
    const maps = { baseColorTexture: data(S, aMap), normalMapTexture: data(S, nMap), metallicRoughnessTexture: data(S, dMap) };
    const covered = (px, i) => Math.max(px[i], px[i + 1], px[i + 2]) > 6;
    const compare = (a, b) => {
      let both = 0, either = 0, diff = 0;
      for (let i = 0; i < a.length; i += 4) {
        const ca = covered(a, i), cb = covered(b, i);
        if (ca || cb) either++;
        if (ca && cb) { both++; for (let c = 0; c < 3; c++) diff += Math.abs(a[i + c] - b[i + c]); }
      }
      return { overlap: both / Math.max(either, 1), difference: diff / Math.max(both * 3, 1) };
    };
    const shapes = [];
    for (const unlit of [true, false]) {
      const impostorMaterial = new LitMaterial({ impostor: imp, ...maps, perceptualRoughness: 1, unlit });
      const plain = new LitMaterial({ perceptualRoughness: 0.8, unlit });
      for (const [yaw, pitch] of (polar ? [[0.6, 1.565]] : [[0.4, 0.15], [2.3, 0.6], [4.1, 1.0]])) {
        const eye = view(yaw, pitch, 40, E.c);
        const sun = unlit ? null : [-0.5, -0.8, -0.3];
        const a = frame([new THREE.Mesh(impostorCard(imp), impostorMaterial)], eye, E.c, { fov: 10, sun });
        const b = frame([new THREE.Mesh(shapeMesh(), plain)], eye, E.c, { fov: 10, sun });
        shapes.push({ unlit, yaw, pitch, ...compare(a, b) });
      }
    }
    // Its shadow on the ground, the shape itself out of view.
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(30, 30).rotateX(-Math.PI / 2), new LitMaterial());
    const sunAside = [1, -0.9, 0.2];
    const shadowOf = (o) => frame(o ? [ground, o] : [ground], [9, 12, 1], [5, 0, 0], { sun: sunAside });
    const bare = shadowOf(null);
    const castBy = (o) => {
      if (polar) {
        const toSun = new THREE.Vector3(...sunAside).normalize().negate();
        o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), toSun);
        const center = new THREE.Vector3(...E.c);
        o.position.copy(center).sub(center.clone().applyQuaternion(o.quaternion));
      }
      const img = shadowOf(o);
      const out = [];
      for (let i = 0; i < img.length; i += 4) out.push(img[i + 1] + 20 < bare[i + 1]);
      return out;
    };
    const sa = castBy(new THREE.Mesh(impostorCard(imp), new LitMaterial({ impostor: imp, ...maps })));
    const sb = castBy(new THREE.Mesh(shapeMesh(), new LitMaterial()));
    let both = 0, either = 0, shaded = 0;
    sa.forEach((x, i) => { if (x && sb[i]) both++; if (x || sb[i]) either++; if (sb[i]) shaded++; });
    return { blends, shapes, shadow: { both, either, shaded }, error: renderer.getContext().getError() };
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
  console.warn(`impostor.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

test.skipIf(!browser)('impostors blend their frames as the CPU does and draw and cast like their shape', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  for (const polar of [false, true]) {
    const r = await tab.evaluate(p => window.run(p), polar);
    console.log(JSON.stringify(r));
    expect(errors).toEqual([]);
    expect(r.error).toBe(0);
    for (const { got, expected } of r.blends) for (let c = 0; c < 3; c++) expect(Math.abs(got[c] - expected[c])).toBeLessThanOrEqual(2);
    for (const s of r.shapes) {
      expect(s.overlap).toBeGreaterThan(0.92);
      expect(s.difference).toBeLessThan(4);
    }
    expect(r.shadow.shaded).toBeGreaterThan(200);
    expect(r.shadow.both).toBeGreaterThan(0.85 * r.shadow.either);
  }
  await tab.close();
}, 300_000);
