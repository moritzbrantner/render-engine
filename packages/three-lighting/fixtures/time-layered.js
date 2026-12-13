import * as THREE from 'three';
import { Lighting, LitMaterial, layerArray, loadToneMappingLuts } from '../dist/index.js';

// Time production frames with resident textures. Wait for timer results outside the queries.
export async function timeLayeredFrames() {
  const renderer = new THREE.WebGLRenderer();
  renderer.setSize(768, 768);
  const target = new THREE.WebGLRenderTarget(768, 768);
  const gl = renderer.getContext();
  const timer = gl.getExtension('EXT_disjoint_timer_query_webgl2');
  if (!timer) throw new Error('Layered frame timing requires WebGL GPU timer queries');
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const adapter = gl.getParameter(debug?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  const lighting = new Lighting(await loadToneMappingLuts());
  lighting.ev100 = 12;
  lighting.sun = { direction: [-1, -0.6, 0], color: [1, 1, 1], illuminance: 20000, shadows: null };
  lighting.ambient = { color: [1, 1, 1], brightness: 1000 };
  const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
  camera.position.set(0, 3, 0.001);
  camera.lookAt(0, 0, 0);
  const tex = rgb => {
    const t = new THREE.DataTexture(new Uint8Array([...rgb, 255]), 1, 1);
    t.needsUpdate = true;
    return t;
  };
  // Colour layers 0–7 of one array (the first four the four-layer cases'), one normal map.
  const sources = [[160,160,160],[70,96,38],[110,84,60],[70,96,38],[200,60,50],[40,160,200],[230,210,120],[90,40,140]].map(rgb => {
    const color = tex(rgb);
    color.colorSpace = THREE.SRGBColorSpace;
    return color;
  });
  const normalSource = tex([193, 128, 237]);
  const library = { colors: layerArray(sources), normals: layerArray([normalSource]) };
  const layers = sources.map((_, color) => ({ color, normal: 0, metresPerTile: 1 }));
  const masks = ['r', 'g', 'b', 'r1', 'g1', 'b1', 'a1'];
  const samples = [];
  for (const axes of [1, 3]) {
    const geometry = new THREE.PlaneGeometry(4, 4).rotateX(-Math.PI / 2);
    const count = geometry.attributes.position.count;
    geometry.setAttribute('_surface_mask', new THREE.Uint8BufferAttribute(new Uint8Array(4 * count).fill(128), 4, true));
    geometry.setAttribute('_surface_mask_1', new THREE.Uint8BufferAttribute(new Uint8Array(4 * count).fill(128), 4, true));
    if (axes === 3) geometry.attributes.normal.array.fill(1 / Math.sqrt(3));
    let distinctPixels;
    // The base alone, four layers (distinct, and with an overlay the same as another), eight, and
    // four hex tiled (#550), height-weighted with a seed each, as worldgen's ground (#563).
    for (const name of ['base', 'distinct', 'shared', 'eight', 'distinct-hex']) {
      const overlays = name === 'eight' ? 7 : 3;
      const hexed = (layer, k) => (name === 'distinct-hex' ? { ...layer, hex: { weight: 'height', seed: k + 1 } } : layer);
      const surface = name === 'base' ? { library, base: { ...layers[0], normal: null } } : {
        library, base: hexed(layers[0], 0), overlays: masks.slice(0, overlays).map((mask, i) => ({
          layer: hexed(layers[name === 'shared' && i === 2 ? 1 : i + 1], i + 1), cover: { mask: overlays === 3 ? ['r', 'g', 'b'][i] : mask },
        })),
      };
      const material = new LitMaterial({ layered: surface });
      const scene = new THREE.Scene();
      scene.add(new THREE.Mesh(geometry, material));
      const draw = () => lighting.render(renderer, scene, camera, target);
      // The first draw compiles and links the material's programs; reading a pixel waits for it.
      const compileStart = performance.now();
      draw();
      renderer.readRenderTargetPixels(target, 0, 0, 1, 1, new Uint8Array(4));
      const compileMs = performance.now() - compileStart;
      for (let i = 0; i < 11; i++) draw();
      const queries = [];
      for (let i = 0; i < 31; i++) {
        const query = gl.createQuery();
        gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
        draw();
        gl.endQuery(timer.TIME_ELAPSED_EXT);
        queries.push(query);
      }
      const pixels = new Uint8Array(target.width * target.height * 4);
      renderer.readRenderTargetPixels(target, 0, 0, target.width, target.height, pixels);
      if (!pixels.some((c, i) => i % 4 === 0 && c > 4)) throw new Error('Empty layered frame');
      if (name === 'distinct') distinctPixels = pixels;
      if (name === 'shared' && pixels.some((c, i) => Math.abs(c - distinctPixels[i]) > 2)) {
        throw new Error('Sharing an identical layer changed the frame');
      }
      const deadline = performance.now() + 30000;
      while (!gl.getQueryParameter(queries.at(-1), gl.QUERY_RESULT_AVAILABLE)) {
        if (gl.isContextLost() || performance.now() > deadline) throw new Error('Layered timer queries did not complete');
        await new Promise(resolve => setTimeout(resolve, 5));
      }
      if (gl.getParameter(timer.GPU_DISJOINT_EXT)) throw new Error('Disjoint layered timer results');
      const times = queries.map(q => gl.getQueryParameter(q, gl.QUERY_RESULT) / 1e6);
      for (const q of queries) gl.deleteQuery(q);
      samples.push({ axes, material: name, gpuMs: times.sort((a, b) => a - b)[15], compileMs });
      material.dispose();
    }
    geometry.dispose();
  }
  for (const t of [...sources, normalSource, library.colors, library.normals]) t.dispose();
  lighting.dispose();
  target.dispose();
  renderer.dispose();
  return { adapter, samples };
}
