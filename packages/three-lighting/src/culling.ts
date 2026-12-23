// Per-view instance culling for the shadow passes, render-engine's (#30) on three.js. three culls
// a plain Mesh per view by its bounding sphere, but draws an InstancedMesh whole in every view
// (or culls it by one sphere around all its instances), so each sun cascade and light view would
// redraw the whole field. Here, per shadow view, an InstancedMesh caster:
//
// - draws nothing when no instance's bounding sphere meets the view's frustum (the sphere around
//   them all settles most meshes at once);
// - straddling the frustum with at least PER_INSTANCE_MIN instances, draws only the instances
//   inside, through a stand-in InstancedMesh kept per mesh and view (same geometry, material and
//   world matrix; the shadow materials read no per-instance attribute but the matrix). Each
//   stand-in keeps its own vertex array and uploads its matrices only when its instances change,
//   and the mesh itself is never touched for the main pass;
// - with fewer instances, draws them all: the ones outside cost the GPU less than sorting them
//   out costs the CPU, and clipped (or clamped onto the map's cleared depth) they cast nothing.
//
// The spheres are conservative (the geometry's sphere scaled by the largest axis of the object
// and of the instance), so no instance that reaches a view is dropped and the shadows stay the
// same. They are cached per mesh and recomputed only when its instance matrices, count, world
// matrix or geometry change; a view's per-instance results are kept while its planes and the
// mesh stay the same.
//
// A BatchedMesh caster is culled the same way (#169), whatever three's own per-instance culling
// is set to (`perObjectFrustumCulled`; three rebuilds its one draw list, sorts it and uploads it
// again in every view it culls in): per shadow view it draws nothing, itself, or, straddling the
// view, only the instances inside through a stand-in: the mesh itself with a draw list and
// indirect texture of that view's (three's private `_multiDraw*` and `_indirectTexture`), built
// and uploaded only when the instances in the view change. The mesh's own list is not touched.

import { DataTexture, DynamicDrawUsage, Frustum, Group, InstancedMesh, Matrix4, RedIntegerFormat, Sphere, UnsignedIntType } from 'three';
import { instancesLike } from './skinning.js';
import type { BatchedMesh, BufferAttribute, BufferGeometry, Camera, Material, Object3D, Scene, WebGLRenderer } from 'three';

// three's private BatchedMesh state this module reads and, on stand-ins, replaces.
interface BatchedInternals {
  _instanceInfo: { visible: boolean; active: boolean; geometryIndex: number }[];
  _geometryInfo: { start: number; count: number; boundingSphere: Sphere | null }[];
  _matricesTexture: DataTexture & { image: { data: Float32Array } };
  _indirectTexture: DataTexture & { image: { width: number; data: Uint32Array } };
  _multiDrawStarts: Int32Array;
  _multiDrawCounts: Int32Array;
  _multiDrawCount: number;
  _visibilityChanged: boolean;
}

type Batched = BatchedMesh & BatchedInternals;

// A shadow view's record of an InstancedMesh straddling it.
interface InstancedView {
  result: boolean | InstancedView | null;
  revision: number;
  stamp: number;
  min: number;
  standIn: InstancedMesh | null;
  capacity: number;
  indices: Uint32Array | null;
  count: number;
  filled: number;
  rendererEpoch: number;
}

// An InstancedMesh's cached world bounding spheres.
interface InstancedState {
  spheres: Float32Array;
  all: Float64Array;
  smallest: number;
  largest: number;
  revision: number;
  version: number;
  count: number;
  attribute: BufferAttribute | null;
  geometry: BufferGeometry | null;
  localSphere: Sphere;
  world: Matrix4;
  views: (InstancedView | undefined)[];
}

// A shadow view's record of a BatchedMesh straddling it.
interface BatchView {
  result: boolean | BatchView | null;
  revision: number;
  stamp: number;
  min: number;
  standIn: Batched | null;
  texture: (DataTexture & { image: { data: Uint32Array } }) | null;
  starts: Int32Array | null;
  counts: Int32Array | null;
  size: number;
}

// A BatchedMesh's cached world bounding spheres of its drawn instances.
interface BatchState {
  spheres: Float32Array;
  ids: Uint32Array;
  starts: Int32Array;
  counts: Int32Array;
  codes: Int32Array;
  geometries: Map<number, { start: number; count: number; sphere: Sphere; sourceSphere: Sphere | null }>;
  count: number;
  all: Float64Array;
  smallest: number;
  largest: number;
  revision: number;
  matrices: DataTexture | null;
  drawListVersion: number;
  version: number;
  world: Matrix4;
  views: (BatchView | undefined)[];
}

type Elements = ArrayLike<number>;

const RANGE = {} as NonNullable<Parameters<BatchedMesh['getGeometryRangeAt']>[1]>;
const NOTHING = () => {};

/** Below this many instances a straddling InstancedMesh draws whole, not instance by instance. */
export const PER_INSTANCE_MIN = 64;

const maxScale = (m: Elements, o: number) =>
  Math.sqrt(
    Math.max(
      m[o] * m[o] + m[o + 1] * m[o + 1] + m[o + 2] * m[o + 2],
      m[o + 4] * m[o + 4] + m[o + 5] * m[o + 5] + m[o + 6] * m[o + 6],
      m[o + 8] * m[o + 8] + m[o + 9] * m[o + 9] + m[o + 10] * m[o + 10],
    ),
  );

// The spheres are stored in f32: round them out a little.
const pad = (r: number) => r * 1.0001 + 1e-4;

// Whether sphere `i` of `spheres` (x, y, z, radius) meets the six planes `p` (normal, constant)
// and has at least radius `min`.
const meets = (p: Float64Array, spheres: Float32Array, i: number, min = 0) => {
  if (spheres[i * 4 + 3] < min) return false;
  const x = spheres[i * 4];
  const y = spheres[i * 4 + 1];
  const z = spheres[i * 4 + 2];
  const r = -spheres[i * 4 + 3];
  return (
    p[0] * x + p[1] * y + p[2] * z + p[3] >= r &&
    p[4] * x + p[5] * y + p[6] * z + p[7] >= r &&
    p[8] * x + p[9] * y + p[10] * z + p[11] >= r &&
    p[12] * x + p[13] * y + p[14] * z + p[15] >= r &&
    p[16] * x + p[17] * y + p[18] * z + p[19] >= r &&
    p[20] * x + p[21] * y + p[22] * z + p[23] >= r
  );
};

export class ShadowCulling {
  /** The material a culled mesh with children takes. */
  declare hidden: Material;

  /** The material a stand-in draws with, for one its mesh has. */
  declare standInMaterial: (material: Material, standIn: InstancedMesh) => Material;

  /**
   * @param hidden the material a culled mesh with children takes
   * @param standInMaterial the material a stand-in draws with, for one its mesh has (default: the same)
   */
  constructor(hidden: Material, standInMaterial: (material: Material, standIn: InstancedMesh) => Material = (m) => m) {
    this.hidden = hidden;
    this.standInMaterial = standInMaterial;
    this.#instanced = [];
    this.#states = [];
    this.#state = new WeakMap();
    this.#frustum = new Frustum();
    this.#clip = new Matrix4();
    this.#planes = new Float64Array(24);
    this.#indices = new Uint32Array(0);
    // Per view its last planes and a stamp that changes with them.
    this.#viewPlanes = [];
    this.#viewStamps = [];
    // Meshes this view hid: [mesh, own material, or null when it turned invisible].
    this.#hidden = [];
    // The stand-ins this view draws, in the scene while the shadow passes run.
    this.#standIns = new Group();
    this.#standIns.name = 'three-lighting shadow stand-ins';
    this.#standIns.matrixAutoUpdate = false;
    this.#standIns.matrixWorldAutoUpdate = false;
  }

  #instanced: InstancedMesh[];
  #states: InstancedState[];
  #state: WeakMap<Object3D, InstancedState | BatchState>;
  #frustum: Frustum;
  #clip: Matrix4;
  #planes: Float64Array;
  #indices: Uint32Array;
  #viewPlanes: Float64Array[];
  #viewStamps: number[];
  #hidden: [Object3D, Material | Material[] | null][];
  #standIns: Group;
  #renderer: WebGLRenderer | null = null;
  #rendererEpoch = 0;

  /**
   * How many instance bounding spheres the last `view` tested against its frustum: none where a
   * mesh's sphere around all its instances settled it, or its last result for that view holds.
   */
  tests = 0;

  /** The group of the stand-ins the current view draws, for a caller that lists what it draws. */
  get standIns(): Group {
    return this.#standIns;
  }

  /**
   * Starts this frame's shadow passes with the visible InstancedMeshes that draw any instance.
   * With `scene` the stand-ins join it until `end`; otherwise the caller draws `standIns`.
   * Supply the renderer to upload partial matrix edits to its buffers.
   */
  begin(instanced: InstancedMesh[], scene: Scene | Object3D | null = null, batched: BatchedMesh[] = [], renderer: WebGLRenderer | null = null): void {
    if (renderer !== this.#renderer) {
      this.#renderer = renderer;
      this.#rendererEpoch++;
    }
    this.#instanced = instanced;
    this.#states = instanced.map((mesh) => this.#spheres(mesh));
    this.#batched = batched;
    this.#batchStates = batched.map((mesh) => this.#batchSpheres(mesh as Batched));
    scene?.add(this.#standIns);
  }

  // The visible BatchedMeshes that cast, and their states.
  #batched: BatchedMesh[] = [];
  #batchStates: BatchState[] = [];

  /** Ends the shadow passes: every mesh as it was, the stand-ins out of the scene. */
  end(): void {
    this.reset();
    this.#standIns.removeFromParent();
  }

  #spheres(mesh: InstancedMesh): InstancedState {
    let s = this.#state.get(mesh) as InstancedState | undefined;
    if (!s) {
      s = {
        spheres: new Float32Array(0),
        all: new Float64Array(4),
        smallest: 0,
        largest: 0,
        revision: 0,
        version: -1,
        count: -1,
        attribute: null,
        geometry: null,
        localSphere: new Sphere(),
        world: new Matrix4(),
        views: [],
      };
      this.#state.set(mesh, s);
      const dispose = () => {
        mesh.removeEventListener('dispose', dispose);
        for (const v of s!.views) v?.standIn?.dispose();
        this.#state.delete(mesh);
      };
      mesh.addEventListener('dispose', dispose);
    }
    const instances = mesh.instanceMatrix;
    const geometry = mesh.geometry;
    if (geometry.boundingSphere === null) geometry.computeBoundingSphere();
    // Skinned instances leave their bind pose's sphere: `posedSphere` is around all their poses.
    const localSphere = (mesh.userData.posedSphere as Sphere | undefined) ?? geometry.boundingSphere!;
    if (
      s.attribute === instances &&
      s.version === instances.version &&
      s.count === mesh.count &&
      s.geometry === geometry &&
      s.localSphere.equals(localSphere) &&
      s.world.equals(mesh.matrixWorld)
    ) {
      return s;
    }
    const { center, radius } = localSphere;
    const m = mesh.matrixWorld.elements;
    const objectScale = maxScale(m, 0);
    const a = instances.array as Float32Array;
    const n = mesh.count;
    if (s.spheres.length < n * 4) {
      const oldCapacity = s.spheres.length / 4;
      const capacity = Math.min(instances.count, Math.max(n, 2 * oldCapacity));
      s.spheres = new Float32Array(capacity * 4);
    }
    const spheres = s.spheres;
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    let smallest = Infinity;
    let largest = 0;
    for (let i = 0; i < n; i++) {
      const o = i * 16;
      // The sphere centre through the instance, then through the object.
      const x = a[o] * center.x + a[o + 4] * center.y + a[o + 8] * center.z + a[o + 12];
      const y = a[o + 1] * center.x + a[o + 5] * center.y + a[o + 9] * center.z + a[o + 13];
      const z = a[o + 2] * center.x + a[o + 6] * center.y + a[o + 10] * center.z + a[o + 14];
      const c = [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
      for (let k = 0; k < 3; k++) {
        spheres[i * 4 + k] = c[k];
        lo[k] = Math.min(lo[k], c[k]);
        hi[k] = Math.max(hi[k], c[k]);
      }
      const r = pad(radius * objectScale * maxScale(a, o));
      spheres[i * 4 + 3] = r;
      smallest = Math.min(smallest, r);
      largest = Math.max(largest, r);
    }
    // One sphere around them all, so a view can take or drop the whole mesh at once.
    const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    let reach = 0;
    for (let i = 0; i < n; i++) {
      const dx = spheres[i * 4] - c[0];
      const dy = spheres[i * 4 + 1] - c[1];
      const dz = spheres[i * 4 + 2] - c[2];
      reach = Math.max(reach, Math.sqrt(dx * dx + dy * dy + dz * dz) + spheres[i * 4 + 3]);
    }
    s.all.set([c[0], c[1], c[2], pad(reach)]);
    // The instances' smallest and largest radii, so a size limit can take or drop the whole mesh.
    s.smallest = n > 0 ? Math.fround(smallest) : 0;
    s.largest = Math.fround(largest);
    s.attribute = instances;
    s.version = instances.version;
    s.count = n;
    s.geometry = geometry;
    s.localSphere.copy(localSphere);
    s.world.copy(mesh.matrixWorld);
    // Every view's results are stale.
    s.revision++;
    return s;
  }

  // A culled mesh without children turns invisible, which three skips before any other work;
  // one with children only draws with the hidden material.
  #hide(mesh: Object3D & { material: Material | Material[] }): void {
    if (mesh.children.length === 0) {
      this.#hidden.push([mesh, null]);
      mesh.visible = false;
      return;
    }
    this.#hidden.push([mesh, mesh.material]);
    mesh.material = Array.isArray(mesh.material) ? mesh.material.map(() => this.hidden) : this.hidden;
  }

  // The instances of `mesh`, straddling view `index`, it draws there: none, all, or (a view
  // record with a stand-in) some. Kept while neither the mesh nor the view's planes change.
  #classify(mesh: InstancedMesh, s: InstancedState, index: number, stamp: number, min: number): boolean | InstancedView | null {
    const v: InstancedView = (s.views[index] ??= { result: null, revision: -1, stamp: -1, min: -1, standIn: null, capacity: 0, indices: null, count: -1, filled: -1, rendererEpoch: this.#rendererEpoch });
    if (v.revision === s.revision && v.stamp === stamp && v.min === min) return v.result;
    v.revision = s.revision;
    v.stamp = stamp;
    v.min = min;
    const p = this.#planes;
    const n = s.count;
    if (this.#indices.length < n) this.#indices = new Uint32Array(n);
    const indices = this.#indices;
    let visible = 0;
    for (let i = 0; i < n; i++) if (meets(p, s.spheres, i, min)) indices[visible++] = i;
    this.tests += n;
    if (visible === n || visible === 0) {
      v.result = visible === n;
      return v.result;
    }
    if (!v.standIn || v.capacity < visible) {
      const capacity = Math.min(mesh.instanceMatrix.count, Math.max(visible, 2 * v.capacity));
      v.standIn?.dispose();
      const standIn = instancesLike(mesh, capacity);
      standIn.name = `${mesh.name} (shadow view ${index})`;
      standIn.instanceMatrix.setUsage(DynamicDrawUsage);
      standIn.instanceMatrix.onUpload(() => standIn.instanceMatrix.clearUpdateRanges());
      standIn.frustumCulled = false;
      standIn.matrixAutoUpdate = false;
      standIn.matrixWorldAutoUpdate = false;
      v.standIn = standIn;
      v.capacity = capacity;
      v.indices = new Uint32Array(capacity);
      v.count = -1;
    }
    v.result = v;
    const from = mesh.instanceMatrix.array as Float32Array;
    const attribute = v.standIn.instanceMatrix;
    const to = attribute.array;
    const recheckMatrices = v.filled !== s.revision;
    const matches = (j: number) => {
      if (j >= v.count) return false;
      const id = indices[j];
      if (!recheckMatrices) return v.indices![j] === id;
      const src = id * 16;
      const dst = j * 16;
      for (let k = 0; k < 16; k++) if (to[dst + k] !== from[src + k]) return false;
      return true;
    };
    let first = 0;
    while (first < visible && matches(first)) first++;
    let end = visible;
    while (end > first && matches(end - 1)) end--;
    // The visible IDs are in source order. Copy consecutive rows of the changed span together.
    for (let start = first; start < end;) {
      let next = start + 1;
      while (next < end && indices[next] === indices[next - 1] + 1) next++;
      to.set(from.subarray(indices[start] * 16, (indices[next - 1] + 1) * 16), start * 16);
      start = next;
    }
    // A different source ID can still have exactly the same matrix.
    if (recheckMatrices || first < end) v.indices!.set(indices.subarray(0, visible));
    v.filled = s.revision;
    v.count = visible;
    v.standIn.count = visible;
    if (first < end) {
      // A caller can prepare several times before three consumes this attribute.
      const pending = attribute.updateRanges[0];
      const uploadStart = this.#renderer ? Math.min(first * 16, pending?.start ?? Infinity) : 0;
      const uploadEnd = this.#renderer ? Math.max(end * 16, pending ? pending.start + pending.count : 0) : visible * 16;
      attribute.clearUpdateRanges();
      attribute.addUpdateRange(uploadStart, uploadEnd - uploadStart);
      attribute.needsUpdate = true;
    }
    return v;
  }

  /**
   * Before shadow view `index` renders through `camera` (its culling camera, matrices set): each
   * InstancedMesh draws only what of it meets the camera's frustum, and of that only the instances
   * whose bounding sphere has at least radius `min` (projected-size culling; 0 keeps all).
   */
  view(index: number, camera: Camera, min = 0): void {
    this.reset();
    this.tests = 0;
    this.#clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.#frustum.setFromProjectionMatrix(this.#clip, camera.coordinateSystem, camera.reversedDepth);
    const p = this.#planes;
    this.#frustum.planes.forEach((plane, k) => {
      p[k * 4] = plane.normal.x;
      p[k * 4 + 1] = plane.normal.y;
      p[k * 4 + 2] = plane.normal.z;
      p[k * 4 + 3] = plane.constant;
    });
    const last = (this.#viewPlanes[index] ??= new Float64Array(24).fill(NaN));
    let moved = false;
    for (let k = 0; k < 24 && !moved; k++) moved = last[k] !== p[k];
    if (moved) {
      last.set(p);
      this.#viewStamps[index] = (this.#viewStamps[index] ?? 0) + 1;
    }
    const stamp = this.#viewStamps[index];

    const standIns = this.#standIns.children;
    const instanced = this.#instanced;
    for (let i = 0; i < instanced.length; i++) {
      const mesh = instanced[i];
      const s = this.#states[i];
      // The sphere around all instances first: wholly outside drops the mesh, wholly inside
      // keeps it whole, unless some instances are too small there. All too small drops it.
      const all = s.all;
      const ar = all[3];
      let inside = s.smallest >= min;
      let outside = s.largest < min;
      for (let k = 0; k < 24 && !outside; k += 4) {
        const d = p[k] * all[0] + p[k + 1] * all[1] + p[k + 2] * all[2] + p[k + 3];
        if (d < -ar) {
          outside = true;
          break;
        }
        if (d < ar) inside = false;
      }
      // Outside one plane is outside, whatever the planes before said.
      if (inside && !outside) continue;
      if (!outside && s.count < PER_INSTANCE_MIN) {
        let any = false;
        let j = 0;
        for (; j < s.count && !any; j++) any = meets(p, s.spheres, j, min);
        this.tests += j;
        if (any) continue;
        outside = true;
      }
      const result = outside ? false : this.#classify(mesh, s, index, stamp, min);
      if (result === true) continue;
      if (result) {
        const standIn = result.standIn!;
        if (result.rendererEpoch !== this.#rendererEpoch) {
          // A different WebGL context can be several uploads behind.
          standIn.instanceMatrix.clearUpdateRanges();
          standIn.instanceMatrix.addUpdateRange(0, standIn.count * 16);
          standIn.instanceMatrix.needsUpdate = true;
          result.rendererEpoch = this.#rendererEpoch;
        }
        standIn.geometry = mesh.geometry;
        this.#dress(standIn, mesh);
        standIn.matrixWorld.copy(mesh.matrixWorld);
        standIn.layers.mask = mesh.layers.mask;
        standIn.renderOrder = mesh.renderOrder;
        standIns.push(standIn);
      }
      this.#hide(mesh);
    }

    const batched = this.#batched;
    for (let i = 0; i < batched.length; i++) {
      const mesh = batched[i];
      const s = this.#batchStates[i];
      const all = s.all;
      const ar = all[3];
      let inside = s.smallest >= min;
      let outside = s.count === 0 || s.largest < min;
      for (let k = 0; k < 24 && !outside; k += 4) {
        const d = p[k] * all[0] + p[k + 1] * all[1] + p[k + 2] * all[2] + p[k + 3];
        if (d < -ar) {
          outside = true;
          break;
        }
        if (d < ar) inside = false;
      }
      if (inside && !outside) continue;
      const result = outside ? false : this.#classifyBatch(mesh as Batched, s, index, stamp, min);
      if (result === true) continue;
      if (result) standIns.push(result.standIn!);
      this.#hide(mesh);
    }
  }

  // The world bounding spheres of `mesh`'s drawn instances (active and visible), with each one's
  // id and draw range; recomputed when its matrices, its world matrix, or what it draws change.
  #batchSpheres(mesh: Batched): BatchState {
    let s = this.#state.get(mesh) as BatchState | undefined;
    if (!s) {
      s = {
        spheres: new Float32Array(0),
        ids: new Uint32Array(0),
        starts: new Int32Array(0),
        counts: new Int32Array(0),
        // Per instance id: the geometry + 1 when drawn, zero otherwise.
        codes: new Int32Array(0),
        geometries: new Map(),
        count: 0,
        all: new Float64Array(4),
        smallest: 0,
        largest: 0,
        revision: 0,
        matrices: null,
        drawListVersion: -1,
        version: -1,
        world: new Matrix4(),
        views: [],
      };
      this.#state.set(mesh, s);
      const geometry = mesh.geometry;
      const dispose = () => {
        mesh.removeEventListener('dispose', dispose);
        geometry.removeEventListener('dispose', dispose);
        for (const v of s!.views) v?.texture?.dispose();
        s!.views.length = 0;
        this.#state.delete(mesh);
      };
      mesh.addEventListener('dispose', dispose);
      geometry.addEventListener('dispose', dispose);
    }
    const info = mesh._instanceInfo;
    const matrices = mesh._matricesTexture;
    const moved = s.matrices !== matrices || s.version !== matrices.version || !s.world.equals(mesh.matrixWorld);
    // A draw in another viewport can consume the dirty flag before this cache sees it.
    // Three increments the original list texture's version whenever it rebuilds that list.
    const drawListVersion = mesh._indirectTexture.version;
    const checkList = mesh._visibilityChanged || drawListVersion !== s.drawListVersion;
    s.drawListVersion = drawListVersion;
    if (!moved && s.revision > 0 && s.codes.length === info.length && !(checkList && this.#batchChanged(mesh, s))) {
      return s;
    }
    const n = info.length;
    if (s.codes.length !== n) {
      s.codes = new Int32Array(n);
      s.spheres = new Float32Array(n * 4);
      s.ids = new Uint32Array(n);
      s.starts = new Int32Array(n);
      s.counts = new Int32Array(n);
    }
    s.geometries.clear();
    const index = mesh.geometry.index;
    const bytes = index === null ? 1 : index.array.BYTES_PER_ELEMENT;
    const w = mesh.matrixWorld.elements;
    const objectScale = maxScale(w, 0);
    const a = matrices.image.data;
    const spheres = s.spheres;
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    let smallest = Infinity;
    let largest = 0;
    let count = 0;
    for (let i = 0; i < n; i++) {
      const drawn = info[i].visible && info[i].active;
      const geometry = drawn ? info[i].geometryIndex : -1;
      s.codes[i] = geometry + 1;
      if (!drawn) continue;
      let range = s.geometries.get(geometry);
      if (!range) {
        const { start, count } = mesh.getGeometryRangeAt(geometry, RANGE);
        const sphere = mesh.getBoundingSphereAt(geometry, new Sphere())!;
        range = { start, count, sphere, sourceSphere: mesh._geometryInfo[geometry].boundingSphere };
        s.geometries.set(geometry, range);
      }
      const { center, radius } = range.sphere;
      const o = i * 16;
      const x = a[o] * center.x + a[o + 4] * center.y + a[o + 8] * center.z + a[o + 12];
      const y = a[o + 1] * center.x + a[o + 5] * center.y + a[o + 9] * center.z + a[o + 13];
      const z = a[o + 2] * center.x + a[o + 6] * center.y + a[o + 10] * center.z + a[o + 14];
      const c = [w[0] * x + w[4] * y + w[8] * z + w[12], w[1] * x + w[5] * y + w[9] * z + w[13], w[2] * x + w[6] * y + w[10] * z + w[14]];
      for (let k = 0; k < 3; k++) {
        spheres[count * 4 + k] = c[k];
        lo[k] = Math.min(lo[k], c[k]);
        hi[k] = Math.max(hi[k], c[k]);
      }
      const r = pad(radius * objectScale * maxScale(a, o));
      spheres[count * 4 + 3] = r;
      smallest = Math.min(smallest, r);
      largest = Math.max(largest, r);
      s.ids[count] = i;
      s.starts[count] = range.start * bytes;
      s.counts[count] = range.count;
      count++;
    }
    const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    let reach = 0;
    for (let i = 0; i < count; i++) {
      const dx = spheres[i * 4] - c[0];
      const dy = spheres[i * 4 + 1] - c[1];
      const dz = spheres[i * 4 + 2] - c[2];
      reach = Math.max(reach, Math.sqrt(dx * dx + dy * dy + dz * dz) + spheres[i * 4 + 3]);
    }
    s.all.set(count > 0 ? [c[0], c[1], c[2], pad(reach)] : [0, 0, 0, 0]);
    s.smallest = count > 0 ? Math.fround(smallest) : 0;
    s.largest = Math.fround(largest);
    s.count = count;
    s.matrices = matrices;
    s.version = matrices.version;
    s.world.copy(mesh.matrixWorld);
    s.revision++;
    return s;
  }

  // Whether what `mesh` draws (which instances, each one's geometry, range and sphere) differs
  // from what `s` holds.
  #batchChanged(mesh: Batched, s: BatchState): boolean {
    const info = mesh._instanceInfo;
    for (let i = 0; i < info.length; i++) {
      const row = info[i];
      if (s.codes[i] !== (row.visible && row.active ? row.geometryIndex + 1 : 0)) return true;
    }
    for (const [id, cached] of s.geometries) {
      const g = mesh._geometryInfo[id];
      if (cached.start !== g.start || cached.count !== g.count || cached.sourceSphere !== g.boundingSphere) return true;
    }
    return false;
  }

  // The instances of the BatchedMesh `mesh`, straddling view `index`, it draws there: none, all,
  // or (a view record with a stand-in) some. Kept while neither the mesh nor the view's planes
  // change.
  #classifyBatch(mesh: Batched, s: BatchState, index: number, stamp: number, min: number): boolean | BatchView | null {
    const v: BatchView = (s.views[index] ??= { result: null, revision: -1, stamp: -1, min: -1, standIn: null, texture: null, starts: null, counts: null, size: 0 });
    if (v.revision === s.revision && v.stamp === stamp && v.min === min) return v.result;
    v.revision = s.revision;
    v.stamp = stamp;
    v.min = min;
    const p = this.#planes;
    const n = s.count;
    if (this.#indices.length < n) this.#indices = new Uint32Array(n);
    const indices = this.#indices;
    let visible = 0;
    for (let i = 0; i < n; i++) if (meets(p, s.spheres, i, min)) indices[visible++] = i;
    this.tests += n;
    if (visible === n || visible === 0) {
      v.result = visible === n;
      return v.result;
    }
    // The shader addresses this texture by draw index and reads its width with textureSize.
    // Grow on demand so a sparse cascade pays only for the largest list it has drawn.
    if (!v.standIn || visible > v.size * v.size) {
      const size = Math.min(mesh._indirectTexture.image.width, Math.max(Math.ceil(Math.sqrt(visible)), 2 * v.size));
      const capacity = size * size;
      v.texture?.dispose();
      v.texture = new DataTexture(new Uint32Array(size * size), size, size, RedIntegerFormat, UnsignedIntType) as BatchView['texture'] & object;
      v.starts = new Int32Array(capacity);
      v.counts = new Int32Array(capacity);
      v.size = size;
      // The mesh itself with another draw list: everything else (geometry, the material a view
      // gives it, matrices, colours) is read through to the mesh. It draws its list as it is, so
      // neither three's per-instance culling and sorting nor a subclass's hook runs for it.
      const standIn: Batched = Object.create(mesh);
      standIn.name = `${mesh.name} (shadow view ${index})`;
      standIn.visible = true;
      standIn.children = [];
      standIn.frustumCulled = false;
      standIn.perObjectFrustumCulled = false;
      standIn.sortObjects = false;
      standIn._visibilityChanged = false;
      standIn.onBeforeRender = NOTHING;
      standIn.onAfterRender = NOTHING;
      standIn._indirectTexture = v.texture;
      standIn._multiDrawStarts = v.starts;
      standIn._multiDrawCounts = v.counts;
      standIn._multiDrawCount = -1;
      v.standIn = standIn;
    }
    v.result = v;
    const data = v.texture!.image.data;
    let same = v.standIn._multiDrawCount === visible;
    for (let j = 0; same && j < visible; j++) same = data[j] === s.ids[indices[j]] && v.starts![j] === s.starts[indices[j]] && v.counts![j] === s.counts[indices[j]];
    if (same) return v;
    for (let j = 0; j < visible; j++) {
      const k = indices[j];
      data[j] = s.ids[k];
      v.starts![j] = s.starts[k];
      v.counts![j] = s.counts[k];
    }
    v.standIn._multiDrawCount = visible;
    v.texture!.needsUpdate = true;
    return v;
  }

  /**
   * For `Lighting.prepare`, in place of `view`: one stand-in for each mesh a view may draw
   * through stand-ins whose program differs from the mesh's own (stand-ins carry no instance
   * colours or morphs), so compiling the view compiles that program too. Whatever its count now:
   * a mesh that grows past `PER_INSTANCE_MIN` later draws through one (#564). `reset` drops them.
   */
  standInVariants(): void {
    this.reset();
    const standIns = this.#standIns.children;
    for (let i = 0; i < this.#instanced.length; i++) {
      const mesh = this.#instanced[i];
      if (mesh.instanceColor === null && mesh.morphTexture === null) continue;
      let standIn = this.#variants.get(mesh);
      if (!standIn) {
        standIn = instancesLike(mesh, 1);
        standIn.frustumCulled = false;
        standIn.matrixAutoUpdate = false;
        standIn.matrixWorldAutoUpdate = false;
        this.#variants.set(mesh, standIn);
      }
      standIn.geometry = mesh.geometry;
      this.#dress(standIn, mesh);
      standIns.push(standIn);
    }
  }

  #dress(standIn: InstancedMesh, mesh: InstancedMesh): void {
    const m = mesh.material;
    standIn.material = Array.isArray(m) ? m.map((x) => this.standInMaterial(x, standIn)) : this.standInMaterial(m, standIn);
  }

  // Per mesh, the stand-in standInVariants compiles.
  #variants = new WeakMap<InstancedMesh, InstancedMesh>();

  /** Gives every mesh back its visibility and material, and drops this view's stand-ins. */
  reset(): void {
    for (const [mesh, material] of this.#hidden) {
      if (material === null) mesh.visible = true;
      else (mesh as Object3D & { material: Material | Material[] }).material = material;
    }
    this.#hidden.length = 0;
    this.#standIns.children.length = 0;
  }
}
