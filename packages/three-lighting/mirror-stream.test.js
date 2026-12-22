// The caller can reuse a frame's Wasm bytes as soon as apply returns.
import { expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { WorldMirror } from './dist/world-mirror.js';

const sphere = [0, 0, 0, 2];
const positions = [4, 3];
const normals = [40, 3];
const edit = { op: 'positionsNormals', id: 1, positions, normals, sphere };
const skin = { op: 'skin', id: 1, joints: [88, 16] };
const initial = [
  { op: 'mesh', id: 1, positions, normals, indices: [76, 3], wind: [152, 3], sphere },
  { op: 'material', id: 1, lit: {} },
  skin,
  { op: 'batch', id: 1, kind: 'skinned', mesh: 1, material: 1, skin: 1, fade: false,
    shadow: { casts: true, cascades: 4, proxies: [] } },
];

function frame(x) {
  const values = new Float32Array(41);
  values.set([x, 0, 0, 1, 0, 0, 0, 1, 0], 1);
  values.set([0, x, 0, 0, 0, 1, 0, 0, 1], 10);
  new Uint32Array(values.buffer, 76, 3).set([0, 1, 2]);
  values.set([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1], 22);
  const bytes = new Uint8Array(values.buffer);
  bytes[152] = 192;
  return bytes;
}

test('retained geometry and posed matrices survive reuse of an offset input', () => {
  for (const data of [new Uint8Array(172).subarray(8), Buffer.alloc(168).subarray(4), Buffer.alloc(165).subarray(1)]) {
    const mirror = new WorldMirror();
    for (const [x, commands] of [[1, initial], [-1, [skin, edit]]]) {
      data.set(frame(x));
      mirror.apply({ commands, data });
      data.fill(0);
      const mesh = mirror.batch(1);
      expect(mesh.geometry.getAttribute('position').getX(0)).toBe(x);
      expect(mesh.geometry.getAttribute('normal').getY(0)).toBe(x);
      expect(mesh.geometry.index.getX(2)).toBe(2);
      expect(mesh.geometry.getAttribute('_wind').array[0]).toBe(192);
      expect(mesh.skeleton.bones[0].matrixWorld.elements[12]).toBe(x);
    }
    mirror.dispose();
  }
});

test('streamed poses and mesh edits make no temporary float copies', async () => {
  const samples = [];
  const mirror = new WorldMirror();
  mirror.apply({ commands: initial, data: frame(1) });
  const data = frame(-1);
  for (const edits of [1, 8, 64]) {
    const commands = Array.from({ length: edits }, () => [skin, edit]).flat();
    let temporary_bytes = 0;
    const previous = Object.getOwnPropertyDescriptor(Float32Array.prototype, 'slice');
    const slice = Float32Array.prototype.slice;
    try {
      Float32Array.prototype.slice = function (...args) {
        const copy = slice.apply(this, args);
        if (this.buffer === data.buffer) temporary_bytes += copy.byteLength;
        return copy;
      };
      mirror.apply({ commands, data });
    } finally {
      if (previous) Object.defineProperty(Float32Array.prototype, 'slice', previous);
      else delete Float32Array.prototype.slice;
    }
    samples.push({ dimensions: { edits }, metrics: { temporary_bytes } });
  }
  mirror.dispose();
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-mirror-stream.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const sample of samples) expect(sample.metrics.temporary_bytes).toBe(0);
});

test('imported RGBA mip levels become the texture storage without copying', async () => {
  const samples = [];
  for (const width of [16, 128, 1024]) {
    const mirror = new WorldMirror();
    const levels = [new Uint8Array(width * 2 * 4), new Uint8Array(width / 2 * 4)];
    const image = { width, height: 2, srgb: true, levels };
    const apply = (...commands) => mirror.apply({ commands, data: new Uint8Array([5, 6, 7, 8]) });
    apply({ op: 'anisotropy', level: 2 });
    const bytes = mirror.importTexture(1, image);
    expect(bytes).toBe(levels[0].length + levels[1].length);
    const texture = mirror.texture(1);
    expect(texture.image.data).toBe(levels[0]);
    expect(texture.colorSpace).toBe('srgb');
    expect(texture.anisotropy).toBe(2);
    const copied_bytes = levels.reduce((n, level, i) => n + (texture.mipmaps[i].data === level ? 0 : level.length), 0);
    samples.push({ dimensions: { width }, metrics: { copied_bytes } });
    expect(copied_bytes).toBe(0);
    expect(() => mirror.importTexture(1, image)).toThrow();
    apply({ op: 'material', id: 2, lit: { baseColorTexture: { $texture: 1 } } },
      { op: 'writeTexture', id: 1, origin: [1, 0], size: [1, 1], pixels: [0, 4] },
      { op: 'anisotropy', level: 4 }, { op: 'dropTexture', id: 1 });
    expect(mirror.material(2).uniforms.baseColorTexture.value).toBe(texture);
    expect(Array.from(levels[0].subarray(4, 8))).toEqual([5, 6, 7, 8]);
    expect(texture.anisotropy).toBe(4);
    apply({ op: 'dropMaterial', id: 2 });
    expect(mirror.texture(1)).toBeUndefined();
    mirror.dispose();
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'webgl-import-texture.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
});

test('rejects invalid imported levels before registering the texture', () => {
  const mirror = new WorldMirror();
  const level = new Uint8Array(4);
  const image = { width: 1, height: 1, srgb: false, levels: [level] };
  for (const patch of [{ width: 0 }, { height: 0.5 }, { levels: [] }, { levels: [level, level] },
    { levels: [new Uint8Array(3)] }, { levels: [new Float32Array(1)] }]) {
    expect(() => mirror.importTexture(1, { ...image, ...patch })).toThrow();
    expect(mirror.texture(1)).toBeUndefined();
  }
  mirror.importTexture(1, image);
  expect(mirror.texture(1).colorSpace).toBe('srgb-linear');
  mirror.dispose();
});
