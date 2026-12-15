// Geometry uploads ahead of the frame that draws them (#569, #580): one owner for both callers,
// `WorldMirror.prepare` and `Lighting.prepareSteps`.
//
// three uploads an object's vertex and instance buffers as it projects it, before it looks at the
// material, so a stand-in with a hidden material uploads them and is never drawn: no program, no
// vertex array. An index goes up only when a draw binds it, so indices go up on carriers: objects
// sharing one geometry with no attributes and an empty draw range, which takes each carrier's index
// as it draws, with a material that reads no attribute. One program, and one vertex array the
// uploads keep.

import {
  BufferGeometry,
  InstancedBufferAttribute,
  InstancedMesh,
  Mesh,
  Scene,
  ShaderMaterial,
  Sphere,
  Vector3,
  WebGLRenderTarget,
} from 'three';
import type { BufferAttribute, Camera, InterleavedBuffer, InterleavedBufferAttribute, SkinnedMesh, WebGLRenderer } from 'three';

/** The material of a stand-in that uploads and never draws. */
export const UPLOAD_HIDDEN = new ShaderMaterial({ name: 'three-lighting upload (hidden)', visible: false });
/** The carriers' material: reads no attribute, so their one vertex array binds none. */
export const UPLOAD_MATERIAL = new ShaderMaterial({
  name: 'three-lighting upload',
  vertexShader: 'void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }',
  fragmentShader: 'void main() { gl_FragColor = vec4(0.0); }',
});
/** What a stand-in holds between uploads: nothing of the world. */
export const UPLOAD_EMPTY = new BufferGeometry();
const UPLOAD_NO_INSTANCES = new InstancedBufferAttribute(new Float32Array(0), 16);
/** A stand-in's and a carrier's sphere, so three never computes one over a batch's vertices or instances. */
export const UPLOAD_SPHERE = new Sphere(new Vector3(), 0);

/** The carriers' geometry: no attributes, nothing in range, and an index only while one draws. */
function uploadCarrier(): BufferGeometry {
  const g = new BufferGeometry();
  g.setDrawRange(0, 0);
  g.boundingSphere = UPLOAD_SPHERE;
  return g;
}

/** One geometry to upload, with the object whose instance buffers go up with it. */
export interface UploadEntry {
  geometry: BufferGeometry;
  object: InstancedMesh | SkinnedMesh | Mesh | null;
  /** False leaves the index to go up elsewhere (the grass pages share one, #571). */
  index?: boolean;
}

/** What three uploads of an attribute: its own array, or the interleaved buffer it reads. */
function uploadedData(a: BufferAttribute | InterleavedBufferAttribute): BufferAttribute | InterleavedBuffer {
  return (a as InterleavedBufferAttribute).isInterleavedBufferAttribute ? (a as InterleavedBufferAttribute).data : (a as BufferAttribute);
}

/**
 * The stand-ins, carriers and one-pixel target geometry uploads render with, kept from upload to
 * upload (`upload`). Holds nothing of the world between uploads.
 */
export class BufferUploads {
  #target: WebGLRenderTarget | null = null;
  #compiled = false;
  // The stage holds the stand-ins and carriers of one upload while it renders. The carriers share
  // one geometry (one vertex array).
  readonly #stage = new Scene();
  readonly #standIns: Mesh[] = [];
  readonly #instancedStandIns: InstancedMesh[] = [];
  readonly #carriers: Mesh[] = [];
  readonly #carrier = uploadCarrier();
  /** The version of each array these uploads sent (`pendingBytes`). */
  readonly #sent = new WeakMap<object, number>();

  /** The one-pixel target uploads render into. */
  get target(): WebGLRenderTarget {
    this.#target ??= new WebGLRenderTarget(1, 1, { depthBuffer: false });
    return this.#target;
  }

  /**
   * Compiles the carriers' program into the upload target, as `upload` draws it (#575), once:
   * returns whether this call compiled it, so the first upload of an index links nothing.
   */
  compileCarrier(renderer: WebGLRenderer, camera: Camera): boolean {
    if (this.#compiled) return false;
    this.#compiled = true;
    const target = renderer.getRenderTarget();
    try {
      renderer.setRenderTarget(this.target);
      renderer.compile(new Mesh(this.#carrier, UPLOAD_MATERIAL), camera);
    } finally {
      renderer.setRenderTarget(target);
    }
    return true;
  }

  /**
   * Bytes of `entry`'s vertex, index and instance buffers that these uploads have not sent at
   * their current version: what uploading it costs, 0 once it went up here. Buffers a frame
   * uploaded count, as these uploads cannot see them; uploading them again sends nothing.
   */
  pendingBytes({ geometry, object, index = true }: UploadEntry): number {
    let bytes = 0;
    const count = (a: BufferAttribute | InterleavedBufferAttribute | null | undefined): void => {
      if (!a) return;
      const data = uploadedData(a);
      if (this.#sent.get(data) !== data.version) bytes += data.array.byteLength;
    };
    for (const a of Object.values(geometry.attributes)) count(a);
    if (index) count(geometry.index);
    if (object instanceof InstancedMesh && geometry === object.geometry) {
      count(object.instanceMatrix);
      count(object.instanceColor);
    }
    return bytes;
  }

  /**
   * Uploads each geometry's vertex and index buffers (and its instanced mesh's instance buffers)
   * in one render of the stage into the one-pixel target: the buffers on hidden stand-ins sharing
   * them, the indices on carriers; nothing sorted or culled, and nothing drawn but the carriers'
   * empty ranges. Returns the geometries uploaded.
   *
   * `retired` are instance buffers a batch grew out of: they go on a geometry of their own, which a
   * stand-in hands three and which is then disposed, so three deletes them without disposing their
   * batch's object (which walks every geometry's vertex arrays, #571).
   */
  upload(renderer: WebGLRenderer, list: readonly UploadEntry[], camera: Camera, retired: BufferAttribute[] = []): number {
    // The stage holds this upload's stand-ins and carriers alone, set as its children directly (no
    // events: they are never anyone else's), and updates no matrices (they draw nothing).
    const stage = this.#stage;
    stage.matrixWorldAutoUpdate = false;
    const used = stage.children as Mesh[];
    const carrier = this.#carrier;
    // Every stand-in and carrier is free between uploads: this one takes each pool's first.
    const taken = new Map<Mesh[], number>();
    const take = <T extends Mesh>(pool: T[], make: () => T): T => {
      const i = taken.get(pool) ?? 0;
      taken.set(pool, i + 1);
      let m = pool[i];
      if (!m) {
        m = make();
        m.frustumCulled = false;
        m.matrixAutoUpdate = false;
        m.matrixWorldAutoUpdate = false;
        pool.push(m);
      }
      used.push(m);
      return m;
    };
    // Retired buffers: three deletes a geometry's buffers as it disposes one it has seen.
    let reaper: BufferGeometry | null = null;
    if (retired.length > 0) {
      reaper = new BufferGeometry();
      retired.forEach((a, i) => reaper!.setAttribute(`retired${i}`, a));
      reaper.boundingSphere = UPLOAD_SPHERE;
      take(this.#standIns, () => new Mesh(UPLOAD_EMPTY, UPLOAD_HIDDEN)).geometry = reaper;
    }
    const sent: (BufferAttribute | InterleavedBuffer)[] = [];
    const mark = (a: BufferAttribute | InterleavedBufferAttribute | null | undefined): void => {
      if (a) sent.push(uploadedData(a));
    };
    for (const { geometry, object, index = true } of list) {
      if (object instanceof InstancedMesh && geometry === object.geometry) {
        const standIn = take(this.#instancedStandIns, () => {
          const m = new InstancedMesh(UPLOAD_EMPTY, UPLOAD_HIDDEN, 0);
          m.boundingSphere = UPLOAD_SPHERE;
          return m;
        });
        standIn.geometry = geometry;
        standIn.instanceMatrix = object.instanceMatrix;
        standIn.instanceColor = object.instanceColor;
        mark(object.instanceMatrix);
        mark(object.instanceColor);
      } else {
        take(this.#standIns, () => new Mesh(UPLOAD_EMPTY, UPLOAD_HIDDEN)).geometry = geometry;
      }
      for (const a of Object.values(geometry.attributes)) mark(a);
      if (geometry.index && index) {
        mark(geometry.index);
        // The shared carrier geometry takes each carrier's index as it draws.
        take(this.#carriers, () => {
          const m = new Mesh(carrier, UPLOAD_MATERIAL);
          m.onBeforeRender = (_r, _s, _c, g) => {
            (g as BufferGeometry).index = m.userData.index as BufferAttribute;
          };
          return m;
        }).userData.index = geometry.index;
      }
    }
    const target = renderer.getRenderTarget();
    const { autoClear, sortObjects } = renderer;
    renderer.autoClear = false;
    renderer.sortObjects = false;
    try {
      renderer.setRenderTarget(this.target);
      renderer.render(stage, camera);
      for (const data of sent) this.#sent.set(data, data.version);
    } finally {
      renderer.setRenderTarget(target);
      renderer.autoClear = autoClear;
      renderer.sortObjects = sortObjects;
      // The buffers stay with their geometry; the stand-ins and carriers let go of them.
      for (const m of used) {
        if (m.material === UPLOAD_MATERIAL) m.userData.index = null;
        else m.geometry = UPLOAD_EMPTY;
        if (m instanceof InstancedMesh) {
          m.instanceMatrix = UPLOAD_NO_INSTANCES;
          m.instanceColor = null;
        }
      }
      used.length = 0;
      carrier.index = null;
      // Its buffers deleted, and its vertex arrays (it has none: it was never drawn).
      reaper?.dispose();
    }
    return list.length;
  }

  /** Lets go of the target and the carriers' vertex array; the stand-ins own nothing. */
  dispose(): void {
    this.#target?.dispose();
    this.#target = null;
    this.#compiled = false;
    this.#carrier.dispose();
    this.#carriers.length = 0;
    this.#standIns.length = 0;
    this.#instancedStandIns.length = 0;
  }
}
