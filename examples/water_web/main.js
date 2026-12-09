// The water evidence scenes (#200) on WebGL 2: the meshes, gravel texture, materials and shots
// `cargo run --example water` exported (target/water/scenes.json + .bin), built the way a web
// consumer would with packages/three-lighting's LitMaterial and WaterMaterial and rendered by
// its Lighting. Leaves `{ shots: [{ name, png (base64) }], renderer }` or `{ error }` in
// `window.waterResult` for run.mjs.

import {
  BufferAttribute,
  BufferGeometry,
  Mesh,
  PerspectiveCamera,
  RGBAFormat,
  SRGBColorSpace,
  Scene,
  UnsignedByteType,
  WebGLRenderTarget,
  WebGLRenderer,
} from 'three';
import { Lighting, LitMaterial, WaterMaterial, loadToneMappingLuts, textureFromData } from '/packages/three-lighting/dist/index.js';

async function run() {
  const doc = await (await fetch('/target/water/scenes.json')).json();
  const bin = await (await fetch('/target/water/scenes.bin')).arrayBuffer();
  const { width, height } = doc;
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const renderer = new WebGLRenderer({ canvas, antialias: false, alpha: false });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  const gl = renderer.getContext();
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const rendererName = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);

  const f32 = (r) => new Float32Array(bin, r.offset, r.count);
  const geometries = doc.meshes.map((m) => {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(f32(m.positions), 3));
    g.setAttribute('normal', new BufferAttribute(f32(m.normals), 3));
    if (m.uvs) g.setAttribute('uv', new BufferAttribute(f32(m.uvs), 2));
    if (m.colors) g.setAttribute('color', new BufferAttribute(f32(m.colors), 4));
    g.setIndex(new BufferAttribute(new Uint32Array(bin, m.indices.offset, m.indices.count), 1));
    return g;
  });
  const t = doc.texture;
  const gravel = textureFromData({
    width: t.width,
    height: t.height,
    srgb: t.srgb,
    levels: t.levels.map((l) => new Uint8Array(bin, l.offset, l.length)),
  });
  const materials = doc.materials.map((m) => {
    if (m.kind === 'water') {
      const { kind, ...water } = m;
      return new WaterMaterial(water);
    }
    return new LitMaterial({
      baseColor: m.baseColor,
      perceptualRoughness: m.perceptualRoughness,
      baseColorTexture: m.baseColorTexture === null ? null : gravel,
    });
  });
  const scenes = Object.fromEntries(
    Object.entries(doc.scenes).map(([name, objects]) => {
      const scene = new Scene();
      for (const o of objects) {
        const mesh = new Mesh(geometries[o.mesh], materials[o.material]);
        mesh.matrixAutoUpdate = false;
        mesh.matrix.fromArray(o.matrix);
        scene.add(mesh);
      }
      return [name, scene];
    }),
  );

  const lighting = new Lighting(await loadToneMappingLuts());
  lighting.tonemapping = 'tonyMcMapface';
  lighting.shadowFilter = 'gaussian';
  lighting.clearColor = [0, 0, 0];
  const target = new WebGLRenderTarget(width, height, {
    type: UnsignedByteType,
    format: RGBAFormat,
    colorSpace: SRGBColorSpace,
    depthBuffer: false,
  });
  const pixels = new Uint8Array(width * height * 4);
  const image = new ImageData(width, height);
  const png = document.createElement('canvas');
  png.width = width;
  png.height = height;
  const shots = [];
  for (const shot of doc.shots) {
    const c = shot.camera;
    const camera = new PerspectiveCamera((c.fovY * 180) / Math.PI, width / height, c.near, 10_000);
    camera.position.set(...c.eye);
    camera.lookAt(...c.target);
    lighting.ev100 = c.ev100;
    lighting.sun = shot.sun;
    lighting.sky = shot.sky;
    lighting.ambient = shot.ambient;
    lighting.time = shot.time;
    lighting.render(renderer, scenes[shot.scene], camera, target);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, pixels);
    const row = width * 4;
    for (let y = 0; y < height; y++) image.data.set(pixels.subarray((height - 1 - y) * row, (height - y) * row), y * row);
    png.getContext('2d').putImageData(image, 0, 0);
    const url = png.toDataURL('image/png');
    shots.push({ name: shot.name, png: url.slice(url.indexOf(',') + 1) });
  }
  return { shots, renderer: rendererName };
}

run().then(
  (r) => (window.waterResult = r),
  (e) => (window.waterResult = { error: `${e.message}\n${e.stack}` }),
);
