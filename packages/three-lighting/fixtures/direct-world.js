// The streamed world of `examples/mirror_bench` composed with three-lighting directly (#551), as a
// page without a `WorldMirror` keeps it by hand: the baseline `scripts/mirror-bench.mjs --direct`
// measures the mirror's per-frame JavaScript and uploads against. It draws the same objects as the
// mirror drawing at once (an InstancedMesh per batch, three-lighting's materials, one GrassField),
// so what differs is the mirror's own work: parsing the commands, copying their bytes out and
// keeping handles.
//
// `decode` turns a frame's changes into what such a page has at hand (its own typed arrays and
// parameter objects) and is not part of the page's work: call it outside the measured region. The
// page's own scene logic (which chunk, level of detail and row an instance is in) is not measured
// either, as the mirror's is Rust's. Only what `mirror_bench` records is handled: no skins,
// texture arrays, water, scatter or environment.
import * as THREE from 'three';
import { GrassField, LitMaterial, applySampler, textureFromData } from '../dist/index.js';
import { applyScene, applyView } from '../dist/world-mirror.js';

const ROW_WORDS = 22;
const MAX_CASCADES = 4;
/** Edited rows at most this far apart go up in one range. */
const ROW_GAP = 16;

/** The changes' commands with every span replaced by an array of its own. */
export function decode({ commands, data }) {
  const list = typeof commands === 'string' ? JSON.parse(commands) : commands;
  const bytes = data.slice();
  const u8 = ([o, n], width = 1) => bytes.slice(o, o + n * width);
  const f32 = ([o, n], width) => new Float32Array(bytes.buffer, o, n * width).slice();
  const u32 = ([o, n]) => new Uint32Array(bytes.buffer, o, n).slice();
  return list.map((c) => {
    switch (c.op) {
      case 'mesh': {
        if (c.joints || c.weights) throw new Error('direct-world: skinned meshes are not handled');
        const attributes = [['position', f32(c.positions, 3), 3, false]];
        for (const [field, name, width] of [
          ['normals', 'normal', 3],
          ['uvs', 'uv', 2],
          ['uvs1', 'uv1', 2],
          ['tangents', 'tangent', 4],
          ['colors', 'color', 4],
        ]) {
          if (c[field]) attributes.push([name, f32(c[field], width), width, false]);
        }
        for (const [field, name] of [
          ['wind', '_wind'],
          ['surfaceMask', '_surface_mask'],
          ['surfaceMask1', '_surface_mask_1'],
        ]) {
          if (c[field]) attributes.push([name, u8(c[field], 4), 4, true]);
        }
        return { op: c.op, id: c.id, attributes, indices: u32(c.indices), sphere: c.sphere };
      }
      case 'texture':
        if (c.layers > 1) throw new Error('direct-world: texture arrays are not handled');
        return { ...c, levels: c.levels.map((l) => u8(l)) };
      case 'rows': {
        const words = u32(c.rows);
        return { op: c.op, words, floats: new Float32Array(words.buffer) };
      }
      case 'grassTile':
        return {
          ...c,
          heights: f32(c.heights, 1),
          coverage: u8(c.coverage, 4),
          coverage1: c.coverage1 ? u8(c.coverage1, 4) : null,
          scatter: c.scatter ? u8(c.scatter, 4) : null,
        };
      default:
        return c;
    }
  });
}

/** The world kept by hand; `WorldMirror`'s methods where the bench calls them. */
export class DirectWorld {
  root = new THREE.Group();
  grass = null;
  scene = null;
  pending = 0;
  #view = null;
  #meshes = new Map();
  #textures = new Map();
  #materials = new Map();
  #batches = new Map();
  #tiles = new Map();
  #anisotropy = 1;

  constructor() {
    this.root.matrixAutoUpdate = false;
  }

  get batchCount() {
    return this.#batches.size;
  }

  /** `list` from `decode`. */
  apply(list) {
    let rows = 0;
    let uploadBytes = 0;
    for (const c of list) {
      switch (c.op) {
        case 'mesh':
          uploadBytes += this.#mesh(c);
          break;
        case 'texture':
          uploadBytes += this.#texture(c);
          break;
        case 'anisotropy':
          this.#anisotropy = c.level;
          break;
        case 'material':
          this.#material(c);
          break;
        case 'batch':
          this.#batch(c);
          break;
        case 'rows':
          rows += this.#rows(c);
          break;
        case 'count': {
          const b = this.#batches.get(c.id);
          this.#reserve(b, c.count);
          b.object.count = c.count;
          b.object.boundingSphere = sphere(c.sphere);
          break;
        }
        case 'dropBatch': {
          const b = this.#batches.get(c.id);
          this.#batches.delete(c.id);
          b.object.removeFromParent();
          b.object.dispose();
          if (b.fade) disposeFading(b.object.geometry);
          break;
        }
        case 'dropMesh':
          this.#meshes.get(c.id).dispose();
          this.#meshes.delete(c.id);
          break;
        case 'dropTexture':
          this.#textures.get(c.id).dispose();
          this.#textures.delete(c.id);
          break;
        case 'dropMaterial': {
          const m = this.#materials.get(c.id);
          m.base.dispose();
          m.fading?.dispose();
          this.#materials.delete(c.id);
          break;
        }
        case 'grassSpecies':
          this.#field().setSpecies(c.species);
          break;
        case 'grassTile':
          this.#tiles.set(c.id, this.#field().addTile(c));
          break;
        case 'dropGrassTile':
          this.grass.removeTile(this.#tiles.get(c.id));
          this.#tiles.delete(c.id);
          break;
        case 'environment':
          if (c.diffuse) throw new Error('direct-world: environment maps are not handled');
          break;
        case 'frame':
          this.scene = c.scene;
          if (c.view) this.#view = c.view;
          break;
        default:
          throw new Error(`direct-world: ${c.op} is not handled`);
      }
    }
    return { rows, uploadBytes };
  }

  /** The frame's scene and view settings onto `lighting`, and the grass for the camera. */
  prepare(lighting, camera, height) {
    applyScene(lighting, this.scene);
    if (this.#view) applyView(lighting, this.#view);
    if (this.grass) {
      this.grass.visible = Boolean(this.#view?.grass);
      if (this.grass.visible) {
        this.grass.view = this.#view.grass;
        this.grass.update(camera, height);
      }
    }
    return {};
  }

  #field() {
    if (!this.grass) {
      this.grass = new GrassField();
      this.root.add(this.grass);
    }
    return this.grass;
  }

  #mesh({ id, attributes, indices, sphere: s }) {
    const g = new THREE.BufferGeometry();
    let bytes = indices.byteLength;
    for (const [name, array, width, normalized] of attributes) {
      g.setAttribute(name, new THREE.BufferAttribute(array, width, normalized));
      bytes += array.byteLength;
    }
    g.setIndex(new THREE.BufferAttribute(indices, 1));
    g.boundingSphere = sphere(s);
    this.#meshes.set(id, g);
    return bytes;
  }

  #texture({ id, width, height, format, levels, sampler }) {
    const srgb = format.endsWith('srgb');
    const common = { srgb, sampler, anisotropy: this.#anisotropy };
    const texture = format.startsWith('bc7')
      ? applySampler(
          new THREE.CompressedTexture(
            levels.map((data, i) => ({ data, width: Math.max(1, width >> i), height: Math.max(1, height >> i) })),
            width,
            height,
            THREE.RGBA_BPTC_Format,
          ),
          { ...common, mipmapped: levels.length > 1 },
        )
      : textureFromData({ width, height, levels, ...common });
    this.#textures.set(id, texture);
    return levels.reduce((n, l) => n + l.byteLength, 0);
  }

  #material({ id, lit }) {
    if (!lit) throw new Error('direct-world: water is not handled');
    const resolve = (v) =>
      Array.isArray(v)
        ? v.map(resolve)
        : v && typeof v === 'object'
          ? '$texture' in v
            ? this.#textures.get(v.$texture)
            : Object.fromEntries(Object.entries(v).map(([k, x]) => [k, resolve(x)]))
          : v;
    const params = resolve(lit);
    this.#materials.set(id, { base: new LitMaterial(params), fading: null, params });
  }

  #batch({ id, kind, mesh, material, fade, skinned, mirrored, shadow }) {
    if (skinned) throw new Error('direct-world: skins are not handled');
    const m = this.#materials.get(material);
    if (fade) m.fading ??= new LitMaterial({ ...m.params, instanceFade: true });
    const geometry = this.#meshes.get(mesh);
    const object = new THREE.InstancedMesh(fade ? fadingGeometry(geometry, instanced(new Float32Array([1]), 1)) : geometry, fade ? m.fading : m.base, 1);
    object.instanceMatrix = instanced(new Float32Array(object.matrix.elements), 16);
    object.instanceColor = instanced(new Float32Array(3).fill(1), 3);
    object.count = 0;
    object.matrixAutoUpdate = false;
    if (mirrored) object.matrix.makeScale(-1, 1, 1);
    object.userData.notShadowCaster = !shadow.casts;
    if (shadow.cascades < MAX_CASCADES) object.userData.shadowCascades = shadow.cascades;
    if (shadow.proxies.some((p) => p !== null)) object.userData.shadowGeometry = shadow.proxies.map((p) => (p === null ? null : this.#meshes.get(p)));
    this.root.add(object);
    this.#batches.set(id, { object, single: kind === 'single', fade, capacity: 1 });
  }

  #reserve(b, rows) {
    if (rows <= b.capacity) return;
    const { object } = b;
    b.capacity = Math.max(rows + (rows >> 2), b.capacity * 2);
    const grow = (a) => {
      const array = new Float32Array(b.capacity * a.itemSize);
      array.set(a.array);
      return instanced(array, a.itemSize);
    };
    object.dispose();
    object.instanceMatrix = grow(object.instanceMatrix);
    object.instanceColor = grow(object.instanceColor);
    if (b.fade) {
      const old = object.geometry;
      object.geometry = fadingGeometry(old, grow(old.getAttribute('instanceFade')));
      disposeFading(old);
    }
  }

  #rows({ words, floats }) {
    const highest = new Map();
    for (let at = 0; at < words.length; at += ROW_WORDS) highest.set(words[at], Math.max(highest.get(words[at]) ?? 0, words[at + 1]));
    for (const [id, row] of highest) this.#reserve(this.#batches.get(id), row + 1);
    const edited = new Map();
    for (let at = 0; at < words.length; at += ROW_WORDS) {
      const b = this.#batches.get(words[at]);
      const { object } = b;
      const row = b.single ? 0 : words[at + 1];
      if (b.single) object.matrix.fromArray(floats, at + 2);
      else write(edited, object.instanceMatrix, row, floats, at + 2);
      write(edited, object.instanceColor, row, floats, at + 18);
      if (b.fade) write(edited, object.geometry.getAttribute('instanceFade'), row, floats, at + 21);
    }
    for (const [attribute, list] of edited) {
      const width = attribute.itemSize;
      const sorted = Uint32Array.from(list).sort();
      let first = sorted[0];
      let last = first;
      for (const row of sorted) {
        if (row > last + ROW_GAP) {
          attribute.addUpdateRange(first * width, (last - first + 1) * width);
          first = row;
        }
        last = row;
      }
      attribute.addUpdateRange(first * width, (last - first + 1) * width);
      attribute.needsUpdate = true;
    }
    return words.length / ROW_WORDS;
  }
}

const sphere = ([x, y, z, r]) => new THREE.Sphere(new THREE.Vector3(x, y, z), r);

/** An instance buffer whose edited ranges are dropped once they are up. */
function instanced(array, width) {
  const a = new THREE.InstancedBufferAttribute(array, width);
  a.onUpload(() => a.clearUpdateRanges());
  return a;
}

/** Writes one row where it differs, and lists it for upload. */
function write(edited, attribute, row, floats, at) {
  const width = attribute.itemSize;
  const { array } = attribute;
  let changed = false;
  for (let i = 0; i < width; i++) {
    if (array[row * width + i] !== floats[at + i]) {
      array[row * width + i] = floats[at + i];
      changed = true;
    }
  }
  if (!changed) return;
  const rows = edited.get(attribute);
  if (rows) rows.push(row);
  else edited.set(attribute, [row]);
}

/** `mesh`'s own buffers with `fade` beside them. */
function fadingGeometry(mesh, fade) {
  const g = new THREE.BufferGeometry();
  for (const [name, a] of Object.entries(mesh.attributes)) g.setAttribute(name, a);
  g.setIndex(mesh.index);
  g.setAttribute('instanceFade', fade);
  g.boundingSphere = mesh.boundingSphere;
  return g;
}

/** Frees a fading geometry and its fades, not the mesh's buffers it shares. */
function disposeFading(geometry) {
  for (const name of Object.keys(geometry.attributes)) if (name !== 'instanceFade') geometry.deleteAttribute(name);
  geometry.setIndex(null);
  geometry.dispose();
}
