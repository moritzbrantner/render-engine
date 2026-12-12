// A mirrored World's first changes (render-engine#551) composed with three-lighting directly, as a
// page builds its scene by hand: a geometry per mesh, a texture per texture, a LitMaterial (or
// WaterMaterial) per material and fade, and one InstancedMesh per instance at its place. The
// reference `WorldMirror`'s frames and costs are compared with (`world-mirror.test.js`, the
// showcase's WebGL 2 `task=time`). Batches of the mirror, skins and later edits are not read.
// The grass (#551, slice 2) is a `GrassField` built from its species, scatter and tiles, the
// frame's environment two cube maps from `cubemapFromImage`, and its view settings come back for
// the page to set on `Lighting` by hand (`setByHand`).
import * as THREE from 'three';
import { GrassField, LitMaterial, WaterMaterial, cubemapFromImage, layerArray, textureFromData } from '../dist/index.js';

/** `lighting`'s fields of a mirror frame's `view`, set by hand as a page without the mirror sets them. */
export function setByHand(lighting, view) {
  lighting.wind = view.wind;
  lighting.waterEffects = view.waterEffects;
  lighting.heightFog = view.heightFog;
  lighting.cloudShadows = view.cloudShadows;
  lighting.colorGrading = view.colorGrading;
  lighting.debandDither = view.debandDither;
}

/**
 * `{ scene, objects, grass, environment, frame }` for `changes` (`{ commands, data }`): `grass`
 * a `GrassField` (made with `grassOptions`) or null, `environment` `{ diffuse, specular }` or
 * null, `frame` the last `{ scene, view }`.
 */
export function directScene({ commands, data }, grassOptions = { workers: 0, budgetMs: Infinity }) {
  const list = typeof commands === 'string' ? JSON.parse(commands) : commands;
  const bytes = data.byteOffset % 4 === 0 ? data : data.slice();
  const f32 = ([o, n], w) => new Float32Array(bytes.buffer, bytes.byteOffset + o, n * w).slice();
  const meshes = new Map();
  const textures = new Map();
  const params = new Map();
  const materials = new Map();
  const batches = new Map();
  const scene = new THREE.Scene();
  const material = (id, fade) => {
    const key = `${id}:${fade}`;
    if (!materials.has(key)) {
      const p = params.get(id);
      materials.set(key, p.water ? new WaterMaterial(p.water) : new LitMaterial({ ...p.lit, instanceFade: fade }));
    }
    return materials.get(key);
  };
  const resolve = (v) =>
    Array.isArray(v)
      ? v.map(resolve)
      : v && typeof v === 'object'
        ? '$texture' in v
          ? textures.get(v.$texture)
          : Object.fromEntries(Object.entries(v).map(([k, x]) => [k, resolve(x)]))
        : v;
  let objects = 0;
  let grass = null;
  let environment = null;
  let frame = null;
  // The field joins the scene with the first grass command, where the mirror's does.
  const field = () => {
    if (!grass) {
      grass = new GrassField(grassOptions);
      scene.add(grass);
    }
    return grass;
  };
  for (const c of list) {
    if (c.op === 'mesh') {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(f32(c.positions, 3), 3));
      if (c.normals) g.setAttribute('normal', new THREE.BufferAttribute(f32(c.normals, 3), 3));
      if (c.uvs) g.setAttribute('uv', new THREE.BufferAttribute(f32(c.uvs, 2), 2));
      if (c.uvs1) g.setAttribute('uv1', new THREE.BufferAttribute(f32(c.uvs1, 2), 2));
      if (c.tangents) g.setAttribute('tangent', new THREE.BufferAttribute(f32(c.tangents, 4), 4));
      if (c.colors) g.setAttribute('color', new THREE.BufferAttribute(f32(c.colors, 4), 4));
      if (c.wind) g.setAttribute('_wind', new THREE.BufferAttribute(bytes.slice(c.wind[0], c.wind[0] + c.wind[1] * 4), 4, true));
      if (c.surfaceMask) g.setAttribute('_surface_mask', new THREE.BufferAttribute(bytes.slice(c.surfaceMask[0], c.surfaceMask[0] + c.surfaceMask[1] * 4), 4, true));
      if (c.surfaceMask1) g.setAttribute('_surface_mask_1', new THREE.BufferAttribute(bytes.slice(c.surfaceMask1[0], c.surfaceMask1[0] + c.surfaceMask1[1] * 4), 4, true));
      const [o, n] = c.indices;
      g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes.buffer, bytes.byteOffset + o, n).slice(), 1));
      meshes.set(c.id, g);
    } else if (c.op === 'texture' && c.layers > 1) {
      // A layered surface's library: its layers as layerArray builds one, mips by WebGL.
      const layers = Array.from({ length: c.layers }, (_, i) => {
        const n = c.width * c.height * 4;
        const [o] = c.levels[0];
        return textureFromData({ width: c.width, height: c.height, srgb: c.format.endsWith('srgb'), levels: [bytes.slice(o + i * n, o + (i + 1) * n)], sampler: c.sampler });
      });
      // A page's layer textures carry their mips: the array filters through mips WebGL builds.
      if (c.mipmapped) for (const t of layers) t.minFilter = THREE.LinearMipmapLinearFilter;
      textures.set(c.id, layerArray(layers, { srgb: c.format.endsWith('srgb') }));
    } else if (c.op === 'texture') {
      textures.set(
        c.id,
        textureFromData({
          width: c.width,
          height: c.height,
          srgb: c.format.endsWith('srgb'),
          levels: c.levels.map(([o, n]) => bytes.slice(o, o + n)),
          sampler: c.sampler,
        }),
      );
    } else if (c.op === 'material') {
      params.set(c.id, c.water ? { water: c.water } : { lit: resolve(c.lit) });
      // Made as it arrives, as a page makes its materials: three.js sorts opaque draws by
      // material id, so blades rooted on the ground draw after it as in the mirror.
      material(c.id, false);
    } else if (c.op === 'batch') {
      batches.set(c.id, c);
    } else if (c.op === 'rows') {
      const words = new Uint32Array(bytes.buffer, bytes.byteOffset + c.rows[0], c.rows[1]);
      const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
      for (let at = 0; at < words.length; at += 22) {
        const b = batches.get(words[at]);
        let geometry = meshes.get(b.mesh);
        if (b.fade) {
          geometry = geometry.clone();
          geometry.setAttribute('instanceFade', new THREE.InstancedBufferAttribute(new Float32Array([floats[at + 21]]), 1));
        }
        const mesh = new THREE.InstancedMesh(geometry, material(b.material, b.fade), 1);
        mesh.setColorAt(0, new THREE.Color(floats[at + 18], floats[at + 19], floats[at + 20]));
        mesh.matrixAutoUpdate = false;
        mesh.matrix.fromArray(floats, at + 2);
        // A mirrored batch's rows are in its mirroring object's frame.
        if (b.mirrored) mesh.matrix.premultiply(new THREE.Matrix4().makeScale(-1, 1, 1));
        mesh.userData.notShadowCaster = !b.shadow.casts;
        if (b.shadow.cascades < 4) mesh.userData.shadowCascades = b.shadow.cascades;
        if (b.shadow.proxies[0] != null) mesh.userData.shadowGeometry = meshes.get(b.shadow.proxies[0]);
        scene.add(mesh);
        objects++;
      }
    } else if (c.op === 'grassSpecies') {
      field();
      grass.setSpecies(c.species);
    } else if (c.op === 'grassScatter') {
      field();
      grass.setScatter(
        c.species.map((s) => ({
          ...s,
          levels: s.levels.map((l) => ({
            distance: l.distance,
            parts: l.parts.map(([mesh, m]) => ({ geometry: meshes.get(mesh), material: material(m, true) })),
          })),
        })),
      );
    } else if (c.op === 'grassTile') {
      field();
      grass.addTile({
        origin: c.origin,
        size: c.size,
        samples: c.samples,
        heights: f32(c.heights, 1),
        coverage: bytes.slice(c.coverage[0], c.coverage[0] + c.coverage[1] * 4),
        scatter: c.scatter ? bytes.slice(c.scatter[0], c.scatter[0] + c.scatter[1] * 4) : null,
        split: c.split,
      });
    } else if (c.op === 'environment' && c.diffuse) {
      const cube = (m) =>
        cubemapFromImage({
          vkFormat: m.format === 'rgb9e5ufloat' ? 123 : 97,
          faceCount: 6,
          levels: m.levels.map(([o, n], i) => {
            const side = Math.max(1, m.size >> i);
            const face = n / 6;
            const faces = Array.from({ length: 6 }, (_, f) => {
              const slice = bytes.slice(o + f * face, o + (f + 1) * face);
              return m.format === 'rgb9e5ufloat' ? new Uint32Array(slice.buffer) : new Uint16Array(slice.buffer);
            });
            return { width: side, height: side, depth: 1, faces };
          }),
        });
      environment = { diffuse: cube(c.diffuse), specular: cube(c.specular) };
    } else if (c.op === 'frame') {
      frame = { scene: c.scene, view: c.view };
    }
  }
  return { scene, objects, grass, environment, frame };
}
