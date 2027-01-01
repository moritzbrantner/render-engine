// Lighting.prepare (#147) in Chromium (SwiftShader) or Firefox: after it resolves, the first frame
// of the same scene creates no program and links none. Every pass is covered: the sky, sun
// cascades, spot and point-light views (with masked, double-sided and instanced casters, whose
// culled stand-ins draw without instance colours), the HDR pass with blended draws, tone mapping
// and output; and casters that draw other programs only later (#564). A control shows three's
// compileAsync leaves that frame programs to link. `prepareSteps` (#580) does the same in steps,
// uploads the scene's buffers and textures ahead too, and prepares the scene as it was when it
// began while other content takes its place between steps.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium, firefox } from 'playwright';

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import {
    DEFAULT_SKY, DEFAULT_SUN_SHADOWS, FogFalloff, Lighting, LitMaterial, loadToneMappingLuts,
    POINT_LIGHT_SHADOWS, RAW_SUNLIGHT, SPOT_LIGHT_SHADOWS,
  } from '/packages/three-lighting/dist/index.js';

  const luts = await loadToneMappingLuts();

  function world() {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
    camera.position.set(0, 5, 15);
    camera.lookAt(0, 0, 0);
    // Lights of three's own, which LitMaterials ignore: three counts them into every program's key, and the
    // shadow views draw without them (PassLists).
    scene.add(new THREE.HemisphereLight(), new THREE.DirectionalLight());
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new LitMaterial({ baseColor: [0.5, 0.5, 0.5] }));
    ground.rotation.x = -Math.PI / 2;
    scene.add(ground);
    const box = new THREE.BoxGeometry(1, 1, 1);
    scene.add(new THREE.Mesh(box, new LitMaterial({ baseColor: [0.8, 0.2, 0.1], metallic: 1 })));
    const texture = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255]), 2, 2);
    texture.needsUpdate = true;
    const leaves = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new LitMaterial({ baseColorTexture: texture, alphaMode: 'mask', doubleSided: true }));
    leaves.position.set(2, 1, 0);
    scene.add(leaves);
    const glass = new THREE.Mesh(new THREE.SphereGeometry(0.5), new LitMaterial({ alpha: 0.5, alphaMode: 'blend' }));
    glass.position.set(-2, 1, 0);
    scene.add(glass);
    // A row of instances straddling every shadow view: they draw through culled stand-ins.
    const row = new THREE.InstancedMesh(box, new LitMaterial(), 200);
    for (let i = 0; i < 200; i++) {
      row.setMatrixAt(i, new THREE.Matrix4().makeTranslation(-300 + 3 * i, 0.5, -3));
      row.setColorAt(i, new THREE.Color(i / 200, 0.5, 0.5));
    }
    scene.add(row);
    return { scene, camera, texture };
  }

  function lighting() {
    const l = new Lighting(luts, { shadowMapSize: 256, pointShadowMapSize: 64 });
    l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
    l.sky = DEFAULT_SKY;
    l.fog = { color: [0.5, 0.6, 0.7, 1], falloff: FogFalloff.fromVisibility(200) };
    l.spotLights = [{ position: [0, 6, 0], direction: [0, -1, 0], color: [1, 1, 1], intensity: 4000, range: 20, radius: 0, innerAngle: 0.3, outerAngle: 0.6, shadows: SPOT_LIGHT_SHADOWS }];
    l.pointLights = [{ position: [1, 2, 1], color: [1, 0.8, 0.6], intensity: 2000, range: 15, radius: 0.1, shadows: POINT_LIGHT_SHADOWS }];
    return l;
  }

  function counted() {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 128;
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false });
    const gl = renderer.getContext();
    const counts = { links: 0, firstUses: 0, blocks: 0 };
    const shadowLookups = [];
    const getExtension = gl.getExtension.bind(gl);
    gl.getExtension = name => {
      if (name === 'EXT_clip_control' || name === 'EXT_depth_clamp') shadowLookups.push(counts.links);
      return getExtension(name);
    };
    // Links, first uses (three reads a program's link log then) and uniform block lookups: each
    // waits for a link (#564).
    for (const [name, key] of [['linkProgram', 'links'], ['getProgramInfoLog', 'firstUses'], ['getUniformBlockIndex', 'blocks']]) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        counts[key]++;
        return original(...args);
      };
    }
    // Programs one call creates, and the links, first uses and block lookups it makes.
    const during = (f) => {
      const before = { programs: renderer.info.programs.length, ...counts };
      f();
      return {
        programs: renderer.info.programs.length - before.programs,
        links: counts.links - before.links,
        firstUses: counts.firstUses - before.firstUses,
        blocks: counts.blocks - before.blocks,
      };
    };
    return { renderer, during, shadowLookups };
  }

  window.run = async () => {
    const { renderer, during, shadowLookups } = counted();
    const { scene, camera } = world();
    const l = lighting();
    const prepared = await l.prepare(renderer, scene, camera);
    const first = during(() => l.render(renderer, scene, camera));
    // A light more changes the lit materials' defines: prepare again before that frame.
    l.pointLights = [...l.pointLights, { position: [-3, 1, 2], color: [0.6, 0.8, 1], intensity: 800, range: 8, radius: 0, shadows: null }];
    const reprepared = await l.prepare(renderer, scene, camera);
    const afterChange = during(() => l.render(renderer, scene, camera));

    // The control: three's own compileAsync over the same kind of scene.
    const control = counted();
    const other = world();
    await control.renderer.compileAsync(other.scene, other.camera);
    const controlFirst = control.during(() => lighting().render(control.renderer, other.scene, other.camera));

    // A lost context (a GPU process restarting) draws and compiles nothing, without throwing (#198).
    const lost = counted();
    lost.renderer.getContext().getExtension('WEBGL_lose_context').loseContext();
    const dark = world();
    const lostLighting = lighting();
    lostLighting.render(lost.renderer, dark.scene, dark.camera);
    const lostPrepared = await lostLighting.prepare(lost.renderer, dark.scene, dark.camera);

    return {
      parallel: renderer.extensions.has('KHR_parallel_shader_compile'),
      error: renderer.getContext().getError(),
      prepared, first, reprepared, afterChange, controlFirst, lostPrepared, shadowLookups,
    };
  };

  // #322: materials a game declares before any object draws with them (detail, moss, wetness,
  // cut-out and blended, one instanced), then drawn on real meshes that arrive later.
  function dressing() {
    const data = new THREE.DataTexture(new Uint8Array(16).fill(200), 2, 2);
    data.needsUpdate = true;
    return [
      new LitMaterial({
        detailNormal: { texture: data, uvScale: 4 },
        moss: { mask: 'texture.r' },
        wetness: { mask: 'texture.g', height: { level: 0.25, fade: 0.3 } },
        surfaceMaskTexture: data,
      }),
      new LitMaterial({ baseColorTexture: data, alphaMode: 'mask', doubleSided: true, moss: true }),
      new LitMaterial({ alpha: 0.5, alphaMode: 'blend', wetness: true }),
      { material: new LitMaterial({ detailNormal: { texture: data } }), instanced: true },
    ];
  }

  function dress(scene, declared) {
    declared.forEach((entry, i) => {
      const material = entry.isMaterial ? entry : entry.material;
      const box = new THREE.BoxGeometry(1, 1, 1);
      const mesh = entry.isMaterial ? new THREE.Mesh(box, material) : new THREE.InstancedMesh(box, material, 4);
      if (mesh.isInstancedMesh) for (let k = 0; k < 4; k++) mesh.setMatrixAt(k, new THREE.Matrix4().makeTranslation(k, 0, 0));
      mesh.position.set(-3 + 2 * i, 0.5, 2);
      scene.add(mesh);
    });
  }

  window.runMaterials = async () => {
    const { renderer, during } = counted();
    const { scene, camera } = world();
    const l = lighting();
    await l.prepare(renderer, scene, camera);
    const declared = dressing();
    const prepared = await l.prepareMaterials(renderer, declared, camera);
    dress(scene, declared);
    const first = during(() => l.render(renderer, scene, camera));
    // The control: the same dressing arriving undeclared compiles on its first frame.
    const control = counted();
    const other = world();
    const controlLighting = lighting();
    await controlLighting.prepare(control.renderer, other.scene, other.camera);
    dress(other.scene, dressing());
    const controlFirst = control.during(() => controlLighting.render(control.renderer, other.scene, other.camera));
    return { error: renderer.getContext().getError(), prepared, first, controlFirst };
  };

  // #564: what a caster draws with only later. A tinted instanced caster with few instances
  // (drawn whole in each shadow view) grows past the culling's threshold and then draws through
  // stand-ins without its tint; from the second cascade on it casts a shell without normals (its
  // own program). Both were first compiled by the frame that drew them.
  window.runLater = async () => {
    const { renderer, during } = counted();
    const { scene, camera } = world();
    const texture = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255]), 2, 2);
    texture.needsUpdate = true;
    const crown = new THREE.SphereGeometry(0.8, 12, 8);
    const shell = new THREE.SphereGeometry(0.8, 6, 4);
    shell.deleteAttribute('normal');
    const trees = new THREE.InstancedMesh(crown, new LitMaterial({ baseColorTexture: texture, alphaMode: 'mask', doubleSided: true }), 300);
    trees.userData.shadowGeometry = [null, shell, shell, shell];
    const place = (n) => {
      for (let i = 0; i < n; i++) {
        trees.setMatrixAt(i, new THREE.Matrix4().makeTranslation(-150 + i, 2, 6 - (i % 7) * 4));
        trees.setColorAt(i, new THREE.Color(0.4, 0.6 + (i % 3) * 0.1, 0.3));
      }
      trees.count = n;
      trees.instanceMatrix.needsUpdate = true;
      trees.instanceColor.needsUpdate = true;
    };
    place(8);
    scene.add(trees);
    const l = lighting();
    const prepared = await l.prepare(renderer, scene, camera);
    const small = during(() => l.render(renderer, scene, camera));
    place(300);
    const grown = during(() => l.render(renderer, scene, camera));
    return { error: renderer.getContext().getError(), prepared, small, grown };
  };
  // #580: the same world prepared in small steps, with a stand-in scene in its place between
  // them; then its first frame. Counts the buffer and texture uploads that frame makes beside
  // what counted() counts, against a frame after prepare (which uploads nothing ahead).
  function uploadsCounted(c) {
    const gl = c.renderer.getContext();
    const uploads = { buffers: 0, textures: 0 };
    for (const [name, key] of [['bufferData', 'buffers'], ['texImage2D', 'textures'], ['texSubImage2D', 'textures'], ['texStorage2D', 'textures'], ['texImage3D', 'textures'], ['texStorage3D', 'textures']]) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        uploads[key]++;
        return original(...args);
      };
    }
    return (f) => {
      const before = { ...uploads };
      const counts = c.during(f);
      return { ...counts, buffers: uploads.buffers - before.buffers, textures: uploads.textures - before.textures };
    };
  }

  // #636: count actual sun-sized depth allocations, including any moved to a
  // first draw after preparation. Keep drawing without shadows between steps.
  window.runCascades = async () => {
    const { renderer, during } = counted();
    const gl = renderer.getContext();
    const { scene, camera } = world();
    const l = new Lighting(luts, { shadowMapSize: 256 });
    const set = n => {
      l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT,
        shadows: n ? { ...DEFAULT_SUN_SHADOWS, numCascades: n } : null };
    };
    let maps = 0;
    let placeholders = 0;
    for (const method of ['texImage2D', 'texStorage2D']) {
      const allocate = gl[method].bind(gl);
      gl[method] = (...args) => {
        if (args[2] === gl.DEPTH_COMPONENT32F) {
          if (args[3] === 256 && args[4] === 256) maps++;
          if (args[3] === 1 && args[4] === 1) placeholders++;
        }
        return allocate(...args);
      };
    }
    const counts = [];
    let lateLinks = 0;
    const images = new Map();
    const draw = n => {
      set(n);
      const { links } = during(() => l.render(renderer, scene, camera));
      if (images.size) lateLinks += links;
      counts.push(maps);
      const pixels = new Uint8Array(128 * 128 * 4);
      gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      if (images.has(n) && pixels.some((v, i) => v !== images.get(n)[i])) {
        throw new Error('Changed image after switching back to ' + n + ' cascades');
      }
      images.set(n, pixels);
    };
    draw(0);
    set(2);
    await l.prepare(renderer, scene, camera);
    counts.push(maps);
    draw(2);
    draw(0);
    set(4);
    const job = l.prepareSteps(renderer, scene, camera, null, undefined, undefined, { upload: false });
    // Charge a full step for each new target, even on a fast driver.
    const target = new THREE.WebGLRenderTarget(32, 32);
    renderer.setRenderTarget(target);
    const framebuffer = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    performance.now = () => maps;
    job.step(1);
    delete performance.now;
    const firstStep = { maps, restored: gl.getParameter(gl.FRAMEBUFFER_BINDING) === framebuffer };
    renderer.setRenderTarget(null);
    target.dispose();
    draw(0);
    set(4);
    while (!job.step(1)) {
      set(0);
      l.render(renderer, scene, camera);
      await new Promise(resolve => setTimeout(resolve, 0));
      set(4);
    }
    counts.push(maps);
    draw(4);
    draw(2);
    draw(0);
    const changed = images.get(4).some((v, i) => v !== images.get(0)[i]);
    l.dispose();
    return { counts, changed, firstStep, lateLinks, placeholders, error: gl.getError() };
  };

  // A preset change on a loaded scene needs programs only. Charge one whole
  // step per new program so a fast driver cannot hide a batch of sky links.
  window.runSkySteps = async () => {
    const { renderer, during, shadowLookups } = counted();
    const l = lighting();
    const { scene, camera } = world();
    const has = renderer.extensions.has.bind(renderer.extensions);
    renderer.extensions.has = name => name !== 'KHR_parallel_shader_compile' && has(name);
    const steps = l.prepareSteps(renderer, scene, camera, null, undefined, undefined, { upload: false });
    const target = new THREE.WebGLRenderTarget(32, 32);
    renderer.setRenderTarget(target);
    const gl = renderer.getContext();
    const link = gl.linkProgram;
    let now = 0;
    gl.linkProgram = program => { now++; link(program); };
    performance.now = () => now;
    const batches = [];
    const targets = [];
    while (steps.work.runs === 0 && steps.phase === 'programs' && batches.length < 20) {
      const counts = during(() => steps.step(1));
      batches.push(counts.links);
      targets.push(renderer.getRenderTarget() === target);
    }
    delete performance.now;
    gl.linkProgram = link;
    // Without parallel linking, a first use can block on all programs just submitted.
    // A link may return immediately but stall the next draw. Even with time left
    // in the step, don't enqueue every material before giving the page a turn.
    let materialBatches = 0;
    while (steps.phase === 'programs') {
      if (during(() => steps.step(10000)).links) materialBatches++;
    }
    const earlyUses = steps.work.firstUses;
    // Entry can overtake background preparation after it issued the links.
    // The foreground job must finish the pending first uses before drawing.
    const entry = l.prepareSteps(renderer, scene, camera, null, undefined, undefined, { upload: false });
    while (!entry.step(4)) await new Promise(resolve => setTimeout(resolve, 0));
    const first = during(() => l.render(renderer, scene, camera));
    while (!steps.step(4)) await new Promise(resolve => setTimeout(resolve, 0));
    return { batches, materialBatches, targets, first, shadowLookups, earlyUses, work: steps.work, error: gl.getError() };
  };

  window.runWarmSky = async () => {
    const { renderer } = counted();
    const gl = renderer.getContext();
    const { scene, camera } = world();
    const l = new Lighting(luts, { shadowMapSize: 256 });
    l.sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT };
    l.sky = DEFAULT_SKY;
    const job = l.prepareSteps(renderer, scene, camera, null, undefined, undefined, { upload: false, warmSky: true });
    const target = new THREE.WebGLRenderTarget(32, 32);
    let steps = 0;
    while (!job.done) {
      if (job.phase === 'sky') {
        renderer.setRenderTarget(target);
        const bound = gl.getParameter(gl.FRAMEBUFFER_BINDING);
        job.step(0);
        if (gl.getParameter(gl.FRAMEBUFFER_BINDING) !== bound || !renderer.autoClear) {
          throw new Error('Sky preparation changed the caller’s render state');
        }
        renderer.setRenderTarget(null);
        if (++steps > 200) throw new Error('Sky preparation made no progress');
        if (steps === 2) {
          // A frame of the old preset while the environment is incomplete.
          l.sky = null;
          l.render(renderer, scene, camera);
          l.sky = DEFAULT_SKY;
        }
      } else {
        job.step(5);
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }
    const pixels = lighting => {
      lighting.render(renderer, scene, camera);
      const data = new Uint8Array(128 * 128 * 4);
      gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, data);
      return data;
    };
    const filtered = l.skyPasses.environmentFilters;
    const passes = l.skyPasses.lutPasses;
    const warm = pixels(l);
    const cold = new Lighting(luts, { shadowMapSize: 256 });
    cold.sun = l.sun;
    cold.sky = l.sky;
    const reference = pixels(cold);
    const same = warm.every((v, i) => v === reference[i]);
    const result = { error: gl.getError(), same, steps, filtered, passes,
      filtersAfter: l.skyPasses.environmentFilters, passesAfter: l.skyPasses.lutPasses };
    target.dispose();
    cold.dispose();
    l.dispose();
    return result;
  };

  window.runCasterSteps = async () => {
    const c = counted();
    const { renderer } = c;
    const gl = renderer.getContext();
    const during = uploadsCounted(c);
    const target = new THREE.WebGLRenderTarget(16, 16);
    const run = async (warmSun, count) => {
      const { scene, camera } = world();
      const [ground, box] = scene.children;
      ground.add(box);
      const material = box.material;
      const geometry = box.geometry;
      box.userData.shadowGeometry = [null, new THREE.BoxGeometry(1, 1, 1)];
      const l = new Lighting(luts, { shadowMapSize: 256 });
      const sun = { direction: [0.4, -1, 0.3], color: [1, 1, 1], illuminance: RAW_SUNLIGHT, shadows: DEFAULT_SUN_SHADOWS };
      const shadows = count ? { ...sun.shadows, numCascades: count } : null;
      l.sun = { ...sun, shadows: null };
      const pixels = () => {
        l.render(renderer, scene, camera);
        const data = new Uint8Array(128 * 128 * 4);
        gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, data);
        return data;
      };
      const before = pixels();
      l.sun.shadows = shadows;
      const job = l.prepareSteps(renderer, scene, camera, null, undefined, undefined, { upload: false, warmSun });
      let views = 0;
      let buffers = 0;
      while (!job.done) {
        if (job.phase === 'sun') {
          renderer.setRenderTarget(target);
          const framebuffer = gl.getParameter(gl.FRAMEBUFFER_BINDING);
          const work = during(() => job.step(0));
          if (gl.getParameter(gl.FRAMEBUFFER_BINDING) !== framebuffer || !renderer.autoClear ||
              !scene.matrixWorldAutoUpdate || ground.children[0] !== box || box.geometry !== geometry ||
              box.material !== material || work.links) throw new Error('Sun step leaked state or linked a program');
          renderer.setRenderTarget(null);
          buffers += work.buffers;
          views++;
          l.sun.shadows = null;
          if (!pixels().every((v, i) => v === before[i])) throw new Error('Sun preparation changed the unshadowed frame');
          l.sun.shadows = shadows;
        } else {
          job.step(5);
          await new Promise(resolve => setTimeout(resolve, 0));
        }
      }
      // Move a caster after preparation. The first draw must use the current scene.
      box.position.set(1, 0, 1);
      let image;
      const first = during(() => { image = pixels(); });
      if (views) {
        // Start another preparation while these maps are in use. Abandon it after
        // one cascade with a different scene. The next frame keeps the old maps.
        l.cascadeUpdateIntervals = [60, 60];
        const kept = pixels();
        const empty = new THREE.Scene();
        const cancelled = l.prepareSteps(renderer, empty, camera, null, undefined, undefined, { warmSun: true });
        while (cancelled.phase !== 'sun' && !cancelled.done) {
          cancelled.step(5);
          await new Promise(resolve => setTimeout(resolve, 0));
        }
        if (cancelled.step(0)) throw new Error('Expected to yield after the first cascade');
        if (!pixels().every((v, i) => v === kept[i]) || l.frameWork.passes.some(p => p.pass.startsWith('cascade'))) {
          throw new Error('Partial preparation invalidated the displayed shadows');
        }
      }
      l.dispose();
      return { image, work: { views, buffers, first } };
    };
    const cold = await run(false, 2);
    const warm = await run(true, 2);
    const off = await run(true, 0);
    target.dispose();
    return { same: cold.image.every((v, i) => v === warm.image[i]),
      changed: warm.image.some((v, i) => v !== off.image[i]), error: gl.getError(),
      cold: cold.work, warm: warm.work, off: off.work };
  };

  window.runSteps = async () => {
    const c = counted();
    const during = uploadsCounted(c);
    const { scene, camera, texture } = world();
    const l = lighting();
    const steps = l.prepareSteps(c.renderer, scene, camera);
    // Something else takes the scene's place while it prepares.
    const children = scene.children.splice(0);
    scene.add(new THREE.Mesh(new THREE.TorusGeometry(1, 0.2), new LitMaterial({ baseColor: [0, 1, 0] })));
    const phases = [];
    while (!steps.step(1)) {
      if (phases[phases.length - 1] !== steps.phase) phases.push(steps.phase);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    scene.clear();
    scene.add(...children);
    const textureUp = c.renderer.properties.get(texture).__version === texture.version;
    const first = during(() => l.render(c.renderer, scene, camera));

    const control = counted();
    const controlDuring = uploadsCounted(control);
    const other = world();
    const controlLighting = lighting();
    await controlLighting.prepare(control.renderer, other.scene, other.camera);
    const controlFirst = controlDuring(() => controlLighting.render(control.renderer, other.scene, other.camera));
    return { error: c.renderer.getContext().getError(), work: steps.work, phases, textureUp, first, controlFirst };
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

// The browser job also exercises the synchronous WebGL path in Firefox under Xvfb.
const useFirefox = process.env.SMOKE_BROWSER === 'firefox';
let browser = null;
try {
  browser = useFirefox
    ? await firefox.launch({ headless: false })
    : await chromium.launch({ headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'] });
} catch (error) {
  if (process.env.CI || useFirefox) throw error;
  console.warn(`prepare.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

// Closing two tabs' GPU contexts can outlast the default 5 s hook on a loaded machine.
afterAll(async () => {
  await browser?.close();
  server.stop(true);
}, 30_000);

// A frame that creates no program and links, first uses or looks up the blocks of none.
const NOTHING = { programs: 0, links: 0, firstUses: 0, blocks: 0 };

test.skipIf(!browser)('after Lighting.prepare the first frame creates and links no program', async () => {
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
  expect(r.prepared).toBeGreaterThan(0);
  expect(r.first).toEqual(NOTHING);
  expect(r.reprepared).toBeGreaterThan(0);
  expect(r.afterChange).toEqual(NOTHING);
  // three's compileAsync compiles variants the frame does not draw: the frame links its own.
  expect(r.controlFirst.programs).toBeGreaterThan(0);
  expect(r.lostPrepared).toBe(0);
  expect(r.shadowLookups).toEqual([0, 0]);
}, 180_000);

test.skipIf(!browser)('after Lighting.prepareMaterials declared materials arriving later compile nothing (#322)', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.runMaterials());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.prepared).toBeGreaterThan(0);
  expect(r.first).toEqual(NOTHING);
  expect(r.controlFirst.programs).toBeGreaterThan(0);
  await tab.close();
}, 180_000);

test.skipIf(!browser)('after Lighting.prepare a caster that grows or casts a proxy compiles nothing later (#564)', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.runLater());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.prepared).toBeGreaterThan(0);
  expect(r.small).toEqual(NOTHING);
  expect(r.grown).toEqual(NOTHING);
  await tab.close();
}, 180_000);

test.skipIf(!browser)('only active sun cascades allocate maps, ahead of the prepared draw (#636)', async () => {
  const tab = await browser.newPage();
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    await tab.waitForFunction(() => window.ready);
    const r = await tab.evaluate(() => window.runCascades());
    expect(r.error).toBe(0);
    expect(r.changed).toBe(true);
    expect(r.lateLinks).toBe(0);
    expect(r.placeholders).toBe(1);
    expect(r.counts).toEqual([0, 2, 2, 2, 3, 4, 4, 4, 4]);
    expect(r.firstStep).toEqual({ maps: 3, restored: true });
  } finally {
    await tab.close();
  }
}, 60_000);

test.skipIf(!browser)('preparing a sky can yield between programs without uploading the scene (#624)', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready);
  const r = await tab.evaluate(() => window.runSkySteps());
  await tab.close();
  expect(r.error).toBe(0);
  expect(r.batches.length).toBeGreaterThan(2);
  // Only the final run (tone mapping and output) can compile several programs.
  expect(r.batches.slice(0, -1).every(n => n === 1)).toBe(true);
  expect(r.targets.slice(0, -1).every(Boolean)).toBe(true);
  expect(r.shadowLookups).toEqual([0, 0]);
  expect(r.earlyUses).toBe(0);
  expect(r.materialBatches).toBeGreaterThan(1);
  expect(r.work.uploadBytes).toBe(0);
  expect(r.first).toEqual(NOTHING);
}, 60_000);

test.skipIf(!browser)('sky warm-up prepares the same pixels across disabled draws (#638)', async () => {
  const tab = await browser.newPage();
  try {
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    await tab.waitForFunction(() => window.ready);
    const r = await tab.evaluate(() => window.runWarmSky());
    expect(r.error).toBe(0);
    expect(r.steps).toBeGreaterThan(2);
    expect(r.same).toBe(true);
    expect(r.filtered).toBe(1);
    expect(r.filtersAfter).toBe(1);
    expect(r.passes).toBeGreaterThan(0);
    expect(r.passesAfter).toBe(r.passes);
  } finally {
    await tab.close();
  }
}, 60_000);

test.skipIf(!browser)('Lighting.prepareSteps prepares in steps, uploads ahead and keeps the scene it began with (#580)', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.runSteps());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  // Many steps, through every phase, with a stand-in scene in its place.
  expect(r.work.steps).toBeGreaterThan(3);
  expect(r.phases[0]).toBe('programs');
  expect(r.phases).toContain('uploads');
  expect(r.work.programs).toBeGreaterThan(0);
  expect(r.work.firstUses).toBeGreaterThan(0);
  expect(r.work.geometries).toBeGreaterThan(0);
  expect(r.work.uploadBytes).toBeGreaterThan(0);
  expect(r.textureUp).toBe(true);
  // The frame compiles and links nothing, and uploads less than the frame after `prepare`: what
  // it still uploads is the lighting's own per-frame data (its frame block, culled instances).
  expect({ programs: r.first.programs, links: r.first.links, firstUses: r.first.firstUses, blocks: r.first.blocks }).toEqual(NOTHING);
  expect(r.first.buffers).toBeLessThan(r.controlFirst.buffers);
  expect(r.first.textures).toBeLessThan(r.controlFirst.textures);
  await tab.close();
}, 180_000);

test.skipIf(!browser)('sun caster preparation moves uploads ahead of the first shadowed frame (#640)', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('console', m => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.runCasterSteps());
  console.log(JSON.stringify(r));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.same && r.changed).toBe(true);
  expect(r.cold.views).toBe(0);
  expect(r.off.views).toBe(0);
  expect(r.warm.views).toBe(2);
  expect(r.warm.buffers).toBeGreaterThan(0);
  expect(r.warm.first.buffers).toBeLessThan(r.cold.first.buffers);
  expect(r.warm.first.links).toBe(0);
}, 180_000);
