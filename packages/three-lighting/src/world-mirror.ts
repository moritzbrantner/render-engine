// One World for both browser lanes (render-engine#551): a consumer compiled to wasm builds its
// render-engine `World` once. On WebGPU the engine draws it; on WebGL 2 the world is mirrored
// (`World::mirrored`) and this module keeps three.js objects in step with it: each frame the page
// applies the world's `mirror_changes` to a `WorldMirror` and renders `root` with `Lighting`.
//
// The world's bookkeeping stays in Rust (`src/mirror.rs`): handles and their lifetimes, which
// batch each instance draws in (per mesh, material, fade, shadow casting and 256 m cell), dense
// rows and bounding spheres. Here a batch is an InstancedMesh (a blended instance one of its own,
// skinned ones a SkinnedInstances), its rows are written where they are sent, and three.js culls it by the sphere
// it is sent; `Lighting`'s `ShadowCulling` culls its instances per shadow view.
//
// Commands (`src/mirror.rs` documents each): mesh, setMesh, positionsNormals, texture,
// writeTexture, anisotropy, material, materialColors, skin, batch, rows, count, the grass (grassSpecies,
// grassScatter, grassTile; #551 slice 2: a `GrassField` places and draws it, #304), the drops,
// and with `World::mirror_frame` the scene's environment and the frame (scene and view settings,
// slice 4), which `prepare` sets on `Lighting` and the grass field.
//
// Given the renderer that draws it (`new WorldMirror({ renderer })`, #558), the mirror shows a new
// batch only once it draws without stalling: `prepare` compiles its programs in the background
// (`Lighting.prepare` on the batch's own object, so every pass and variant it draws in) and uploads
// its geometry, instance buffers and textures within a per-frame byte budget; a batch whose
// material is set again keeps drawing the old one until the new one's programs are ready. Edits
// to a batch's instances go up in `prepare` too, within the same budget (#564): the rows written,
// as runs, or the buffers it grew into (by a quarter or twice its capacity), whole; until then it
// draws what last went up. `Lighting.render` then compiles, links and uploads nothing of the world.
//
// Where the context links as it is asked (no `KHR_parallel_shader_compile`), a link blocks the main
// thread at its program's first use, so programs link ahead of the batches that draw them (#575,
// the precaching of Unreal's PSO precaching and Unity's `ShaderVariantCollection.WarmUp`): a
// material no batch draws yet warms up in `prepare` (or at once with `warm`), faded and not, and a
// kind of batch compiles with a twin of the other fade. A material registered at startup then
// links during the startup, not when its batches first come into view. So does the grass field
// (#595): the field shows once its blades' programs have linked, and the ones it draws with
// while something moves through it link before the first contact.

import {
  BufferAttribute,
  BufferGeometry,
  CompressedTexture,
  DataArrayTexture,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Matrix4,
  Mesh,
  RGBA_BPTC_Format,
  RGBAFormat,
  Scene,
  ShaderMaterial,
  Sphere,
  UnsignedByteType,
  Vector3,
} from 'three';
import type { Camera, CubeTexture, Material, Object3D, PerspectiveCamera, Texture, WebGLRenderer } from 'three';
import {
  GrassField,
  LitMaterial,
  WaterMaterial,
  applySampler,
  cubemapFromImage,
  samplerAnisotropy,
  textureFromData,
  type GrassInteractor,
  type GrassSpeciesParams,
  type GrassViewParams,
  type Lighting,
  type LitMaterialParameters,
  type Sampler,
  type TextureData,
  type ScatterLevel,
  type ScatterSpeciesParams,
  type WaterParameters,
} from './index.js';
import type { TrampleStamp } from './grass-trample.js';
import { ParticleEmitter, type EmitterDescription } from './particles.js';
import { JointPalette, SkinnedInstances } from './skinning.js';
import { BufferUploads, UPLOAD_EMPTY, UPLOAD_HIDDEN, UPLOAD_SPHERE, type UploadEntry } from './upload.js';

/** `[offset, count]` into the changes' data, in elements of the attribute's type. */
type Span = [number, number];
type Sphere4 = [number, number, number, number];

/** One command of `World::mirror_changes` (render-engine `src/mirror.rs`). */
export type MirrorCommand =
  | {
      op: 'mesh' | 'setMesh';
      id: number;
      positions: Span;
      normals: Span | null;
      uvs: Span | null;
      uvs1: Span | null;
      tangents: Span | null;
      colors: Span | null;
      joints: Span | null;
      weights: Span | null;
      wind: Span | null;
      surfaceMask: Span | null;
      surfaceMask1: Span | null;
      indices: Span;
      sphere: Sphere4;
    }
  | { op: 'positionsNormals'; id: number; positions: Span; normals: Span; sphere: Sphere4 }
  | {
      op: 'texture';
      id: number;
      width: number;
      height: number;
      /** Above 1: a 2D texture array, its layers in order in level 0. */
      layers: number;
      /** Whether it has mips (an array's are built here). */
      mipmapped: boolean;
      format: string;
      levels: Span[];
      sampler: Sampler;
    }
  | { op: 'writeTexture'; id: number; origin: [number, number]; size: [number, number]; pixels: Span }
  | { op: 'anisotropy'; level: number }
  | { op: 'material'; id: number; lit?: Record<string, unknown>; water?: WaterParameters }
  | { op: 'materialColors'; id: number; baseColor: [number, number, number]; alpha: number; emissive: [number, number, number] }
  /** A palette, from joint `at` of them all. */
  | { op: 'skin'; at: number; joints: Span }
  | {
      op: 'batch';
      id: number;
      kind: 'instanced' | 'single';
      mesh: number;
      material: number;
      /** Its rows name their palettes' first joints. */
      skinned?: boolean;
      /** Its instances mirror: the object mirrors in x and the rows are in its frame. */
      mirrored?: boolean;
      fade: boolean;
      shadow: { casts: boolean; cascades: number; proxies: (number | null)[] };
    }
  | { op: 'rows'; rows: Span }
  /** `posed`: around a skinned batch's mesh in all its poses, in the mesh's space. */
  | { op: 'count'; id: number; count: number; sphere: Sphere4; posed?: Sphere4 }
  | { op: 'grassSpecies'; species: GrassSpeciesParams[] }
  | { op: 'grassScatter'; species: MirrorScatterSpecies[] }
  | {
      op: 'grassTile';
      id: number;
      origin: [number, number];
      size: number;
      samples: number;
      /** f32, `samples²`. */
      heights: Span;
      /** u8 × 4 a sample. */
      coverage: Span;
      /** Species 4 to 7's (#591), u8 × 4 a sample, or none. */
      coverage1: Span | null;
      scatter: Span | null;
      split: 'mainDiagonal' | 'antiDiagonal';
    }
  | { op: 'grassInteractors'; interactors: GrassInteractor[] }
  /** Its texture as `{ $texture: id }`. */
  | { op: 'emitter'; id: number; emitter: MirrorEmitter }
  | { op: 'emitterTransform'; id: number; transform: number[] }
  | { op: 'burst'; id: number; count: number; transform: number[] }
  | { op: 'stepParticles'; dt: number; cosmeticScale: number }
  | { op: 'environment'; diffuse: MirrorCubemap | null; specular: MirrorCubemap | null }
  | { op: 'frame'; scene: MirrorScene; view: MirrorView | null }
  | { op: 'dropBatch' | 'dropMesh' | 'dropTexture' | 'dropMaterial' | 'dropGrassTile' | 'dropEmitter'; id: number };

/** render-engine's `Emitter`, its texture by the world's id. */
export type MirrorEmitter = Omit<EmitterDescription, 'texture'> & {
  texture: (Omit<NonNullable<EmitterDescription['texture']>, 'texture'> & { texture: { $texture: number } }) | null;
};

/** A scatter species as it crosses: each level's parts as `[mesh, material]` ids. */
export type MirrorScatterSpecies = ScatterSpeciesParams<{ distance: number; parts: [number, number][] }>;

/** One of the scene's environment cube maps: its levels' six faces each, in order. */
export interface MirrorCubemap {
  size: number;
  format: 'rgb9e5ufloat' | 'rgba16float';
  levels: Span[];
}

/**
 * render-engine's `ViewSettings` (`Viewport::set_view_settings`) as `Lighting`'s fields and the
 * grass field's view (`null`: no grass drawn). Light shafts do not cross (none on WebGL 2).
 */
export interface MirrorView {
  wind: Lighting['wind'];
  grass: GrassViewParams | null;
  waterEffects: Lighting['waterEffects'];
  heightFog: Lighting['heightFog'];
  cloudShadows: Lighting['cloudShadows'];
  colorGrading: Lighting['colorGrading'];
  debandDither: boolean;
}

/** `WorldMirror`'s options. */
export interface WorldMirrorOptions {
  /** The grass field's (`GrassFieldOptions`): its placing workers and main-thread budget. */
  grass?: { workers?: number; budgetMs?: number };
  /**
   * The renderer that draws `root` (#558). With it a new batch is held out of `root` until
   * `prepare` has compiled its programs in the background and uploaded what it draws within
   * `uploadBudget`, and a shown batch whose material is set again draws the old one until the new
   * one's programs are ready; edits to a batch's instances go up in `prepare`, within the budget,
   * and it draws its last rows and count until they are up (#564): no `Lighting.render` compiles,
   * links or uploads anything of the world. Without it every batch draws from the `apply` that made
   * it (programs and uploads on the next render), as the oracle's captures want.
   */
  renderer?: WebGLRenderer;
  /**
   * Bytes of geometry, instance buffers, instance edits and textures `prepare` uploads a frame
   * (default {@link MIRROR_UPLOAD_BUDGET}); one held resource goes up every frame, however large
   * and beside whatever edits, and a batch's edits larger than the budget go
   * up alone. `Infinity` uploads everything held and edited at once, still before the batches show.
   */
  uploadBudget?: number;
}

/** `WorldMirrorOptions.uploadBudget`'s default: 16 MiB a frame. */
export const MIRROR_UPLOAD_BUDGET = 16 * 1024 * 1024;

/** What one `WorldMirror.prepare` did for held batches (#558). */
export interface MirrorPrepareWork {
  /** Batches shown, or switched to their new material. */
  shown: number;
  /** Programs it started compiling. */
  programs: number;
  /** Bytes it uploaded. */
  uploadBytes: number;
  /** Geometries whose buffers it uploaded (vertex, index and instance buffers; #569). */
  uploads: number;
  /** Batches still held, drawing an old material, or with edits not yet up. */
  pending: number;
  ms: number;
}

/** What `World::mirror_changes` returns, as the page receives it. */
export interface MirrorChanges {
  /** The JSON array of commands, or the parsed array. */
  commands: string | readonly MirrorCommand[];
  /** The bytes the commands point into. */
  data: Uint8Array;
}

/** What one `WorldMirror.apply` did. */
export interface MirrorApplyWork {
  commands: number;
  /** Instance rows written. */
  rows: number;
  /** Vertex, index and texel bytes copied into three.js arrays (uploaded at the next render). */
  uploadBytes: number;
  /** Batches created and dropped. */
  batches: number;
  drops: number;
  ms: number;
}

interface MeshEntry {
  geometry: BufferGeometry;
  /** Batches drawing it, or casting with it. */
  batches: Set<BatchEntry>;
}

interface TextureEntry {
  texture: Texture;
  /** Its levels' bytes: what uploading it costs the budget. */
  bytes: number;
  /** Still named by the world's handle. */
  live: boolean;
  /** Materials that bind it. */
  users: number;
}

interface MaterialEntry {
  base: LitMaterial | WaterMaterial;
  /** The variant fading instances draw with (`instanceFade`), made when first needed. */
  fading: LitMaterial | null;
  params: LitMaterialParameters | null;
  water: boolean;
  textures: number[];
  batches: Set<BatchEntry>;
  /** Still named by the world's handle (one set again or dropped is not). */
  live: boolean;
  /** Shown batches drawing it: a material set again lives until none does. */
  drawers: number;
}

interface BatchEntry {
  id: number;
  kind: 'instanced' | 'single';
  mesh: number;
  material: number;
  skinned: boolean;
  fade: boolean;
  shadow: { casts: boolean; cascades: number; proxies: (number | null)[] };
  object: InstancedMesh;
  /** A fading batch's own geometry: the mesh's attributes plus its `instanceFade`. */
  wrapper: BufferGeometry | null;
  /** The meshes it draws or casts with. */
  uses: Set<number>;
  capacity: number;
  /** In `root`, drawn. */
  shown: boolean;
  /** The material entry it draws once shown. */
  drawing: MaterialEntry | null;
  /** The material and mesh geometry its programs were compiled for, and are compiling for. */
  compiled: [Material, BufferGeometry] | null;
  compiling: [Material, BufferGeometry] | null;
  /** Holding: what the changes edited since its instance buffers last went up (#564). */
  edit: BatchEdit | null;
}

/**
 * The edits of an instanced batch that `prepare` uploads within the budget (#564): until then it
 * draws its buffers, count and sphere as they last went up.
 */
interface BatchEdit {
  /** Rows written (in any order, maybe twice). */
  rows: Map<InstancedBufferAttribute, number[]>;
  count: number | null;
  sphere: Sphere | null;
  /** Instance buffers it grew into: written in place of the drawn ones, which they replace whole. */
  grown: { matrices: InstancedBufferAttribute; colors: InstancedBufferAttribute; fades: InstancedBufferAttribute | null } | null;
}

/** An instance buffer that drops its update ranges whenever it goes up (also whole, the first time). */
function instanceAttribute(array: Float32Array, width: number): InstancedBufferAttribute {
  const attribute = new InstancedBufferAttribute(array, width);
  attribute.onUpload(() => attribute.clearUpdateRanges());
  return attribute;
}

/**
 * Rows apart by at most this many go up in one range: a few hundred bytes more beat another
 * `bufferSubData`.
 */
const ROW_GAP = 16;

/** `rows` sorted and merged into `[first, last]` runs (inclusive), joining runs `ROW_GAP` apart. */
function runs(rows: readonly number[]): [number, number][] {
  const sorted = Uint32Array.from(rows).sort();
  const out: [number, number][] = [];
  for (const row of sorted) {
    const last = out[out.length - 1];
    if (last && row <= last[1] + ROW_GAP) last[1] = Math.max(last[1], row);
    else out.push([row, row]);
  }
  return out;
}

/** Update ranges are in components. Keep independent runs so a fade never dirties shadow bounds. */
function changes(rows: BatchEdit['rows']) {
  const ranges = [];
  let bytes = 0;
  for (const [attribute, indices] of rows) {
    const spans = runs(indices);
    const width = attribute.itemSize;
    for (const [first, last] of spans) bytes += (last - first + 1) * width * 4;
    ranges.push({ attribute, spans });
  }
  return { ranges, bytes };
}

function publish({ ranges }: ReturnType<typeof changes>): void {
  for (const { attribute, spans } of ranges) {
    const width = attribute.itemSize;
    for (const [first, last] of spans) attribute.addUpdateRange(first * width, (last - first + 1) * width);
    attribute.needsUpdate = true;
  }
}

/** A held batch and what its programs compile for: the material it will draw and its mesh's geometry. */
interface Compiling {
  b: BatchEntry;
  key: [Material, BufferGeometry];
}

/**
 * What a material's warm-up (#575) compiles on: a triangle with normals, as a kit's meshes have,
 * casting its own geometry into the first cascade and its positions alone (a shell proxy) into the
 * others, so both kinds of caster's programs compile. three's programs depend on a geometry only
 * by its normals, positions and morphs (the material's defines and the object's kind do the rest),
 * so batches of the material on any mesh with normals draw these programs. Never uploaded.
 */
const WARM_GEOMETRY = (() => {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), 3));
  g.setAttribute('normal', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
  g.boundingSphere = new Sphere(new Vector3(), 1);
  return g;
})();
const WARM_PROXY = (() => {
  const g = new BufferGeometry();
  g.setAttribute('position', WARM_GEOMETRY.getAttribute('position'));
  g.boundingSphere = WARM_GEOMETRY.boundingSphere;
  return g;
})();
const WARM_PROXIES = [null, WARM_PROXY, WARM_PROXY, WARM_PROXY];
/** The instance fade a fading twin's geometry carries (#575): what a fading batch's wrapper adds. */
const WARM_FADE = new InstancedBufferAttribute(new Float32Array([1]), 1);

/** Shader sources by an id each, so a program signature names them shortly. */
const SHADER_IDS = new Map<string, number>();
const shaderId = (source: string | undefined): number => {
  let id = SHADER_IDS.get(source ?? '');
  if (id === undefined) SHADER_IDS.set(source ?? '', (id = SHADER_IDS.size));
  return id;
};

/**
 * What `material`'s programs depend on (#575): its shaders and defines and the flags three's
 * program key reads from a material. Materials alike but for their textures and values (every
 * chunk's ground, a kit's materials of one kind) share it, and with it their programs, so a fading
 * twin or a warm-up of one stands for them all. With `fade`, its fading variant's.
 */
function programSignature(material: Material, fade = false): string {
  const m = material as ShaderMaterial;
  const defines = Object.entries(m.defines ?? {})
    .map(([k, v]) => `${k}=${String(v)}`)
    .sort()
    .join(',');
  return [
    m.type,
    shaderId(m.vertexShader),
    shaderId(m.fragmentShader),
    defines,
    fade ? 'LIT_INSTANCE_FADE' : '',
    m.side,
    m.transparent,
    m.blending,
    m.alphaTest > 0,
    m.alphaToCoverage,
    m.fog,
    m.toneMapped,
    m.premultipliedAlpha,
    m.dithering,
    m.vertexColors,
    m.wireframe,
    m.lights,
    m.clipping,
    m.glslVersion,
    m.customProgramCacheKey(),
    JSON.stringify(m.extensions ?? {}),
  ].join('|');
}

/** A `drawKind` without its material: what of the object the programs depend on. */
const drawShape = (kind: string): string => kind.split('/').slice(2).join('/');

/** `mesh`'s attributes and index with an instance fade: a fading batch's geometry, for compiling only. */
function fadingGeometry(mesh: BufferGeometry): BufferGeometry {
  const g = new BufferGeometry();
  for (const [name, a] of Object.entries(mesh.attributes)) g.setAttribute(name, a);
  g.setIndex(mesh.index);
  g.setAttribute('instanceFade', WARM_FADE);
  g.boundingSphere = mesh.boundingSphere;
  return g;
}

/**
 * Kinds of draw (`drawKind`) a `Lighting.prepare` call compiles, and the milliseconds a frame starts
 * such calls for: where the context compiles synchronously (no `KHR_parallel_shader_compile`), a
 * kit's programs start over several frames instead of stalling one.
 */
const COMPILE_KINDS = 4;

/** Programs of the grass field (#595) or an emitter compiled in one call, and what follows once they link. */
interface DrawWarm {
  meshes: Mesh[];
  stamp?: TrampleStamp | null;
  linked?: () => void;
}
const COMPILE_SLICE_MS = 8;

/** Dropped batches' objects kept for reuse, of each kind (#571). */
const SPARE_OBJECTS = 64;

const ROW_WORDS = 22;
/** render-engine's `MAX_CASCADES`. */
const MAX_CASCADES = 4;

/** Frees the GPU buffers only `geometry` holds: the attributes it shares are taken off first. */
function disposeWrapper(geometry: BufferGeometry, own: readonly string[]): void {
  for (const name of Object.keys(geometry.attributes)) if (!own.includes(name)) geometry.deleteAttribute(name);
  geometry.setIndex(null);
  geometry.dispose();
}

/** Whether a batch's compile key names this material and mesh geometry. */
function same(a: readonly [Material, BufferGeometry] | null, b: readonly [Material, BufferGeometry]): boolean {
  return a !== null && a[0] === b[0] && a[1] === b[1];
}

/**
 * What the programs a batch draws with depend on: its material (and its defines' version), the
 * kind of object (instanced, with a tint, skinned), its geometry's attributes, and its
 * shadow casting, cascades and proxies' attributes. Batches of one kind share their programs.
 */
function drawKind(object: InstancedMesh, material: Material): string {
  const attributes = (g: BufferGeometry | null) =>
    g
      ? Object.entries(g.attributes)
          .map(([name, a]) => `${name}:${a.itemSize}${a.normalized ? 'n' : ''}`)
          .sort()
          .join(',')
      : '-';
  const u = object.userData;
  const proxies = ((u.shadowGeometry as (BufferGeometry | null)[] | undefined) ?? []).map(attributes).join('|');
  const kind = `instanced${object.instanceColor ? '+tint' : ''}${object instanceof SkinnedInstances ? '+skin' : ''}`;
  return [material.uuid, material.version, kind, attributes(object.geometry), u.notShadowCaster ? 0 : 1, u.shadowCascades ?? MAX_CASCADES, proxies].join('/');
}

/** The buffers a draw of `geometry` uploads: its attributes and index, and `object`'s instance buffers. */
function buffersOf(geometry: BufferGeometry, object: InstancedMesh | null): BufferAttribute[] {
  const list = Object.values(geometry.attributes) as BufferAttribute[];
  if (geometry.index) list.push(geometry.index);
  if (object) {
    list.push(object.instanceMatrix);
    if (object.instanceColor) list.push(object.instanceColor);
  }
  return list;
}

/**
 * The three.js side of a mirrored render-engine `World` (#551). Add `root` to the scene that
 * `Lighting.render` draws, and `apply` the world's changes before each frame's render.
 */
export class WorldMirror {
  /** Every batch of the world, as three.js objects. */
  readonly root = new Group();
  readonly #meshes = new Map<number, MeshEntry>();
  readonly #textures = new Map<number, TextureEntry>();
  readonly #materials = new Map<number, MaterialEntry>();
  /** Every skin's palette. */
  readonly #palette = new JointPalette();
  readonly #batches = new Map<number, BatchEntry>();
  #anisotropy = 1;
  #data: Uint8Array = new Uint8Array(0);
  // The grass (slice 2): the field, made with the first grass command; the page's tile handles by
  // the world's ids; the scatter as it crossed, set again when a mesh or material it draws is.
  readonly #grassOptions: { workers?: number; budgetMs?: number };
  #grass: GrassField | null = null;
  readonly #tiles = new Map<number, number>();
  #scatter: MirrorScatterSpecies[] | null = null;
  #scatterStale = false;
  /** Every emitter; in `root` once its program has linked. */
  readonly #emitters = new Map<number, ParticleEmitter>();
  // The frame (slice 4): the scene's environment maps, the last scene and view settings.
  #environment: { diffuse: CubeTexture; specular: CubeTexture } | null = null;
  #environmentBytes = 0;
  #scene: MirrorScene | null = null;
  #view: MirrorView | null = null;
  // Holding (#558): batches out of `root` until their programs and resources are ready, and shown
  // ones waiting to draw a new material; what was uploaded; the compiles in flight.
  readonly #renderer: WebGLRenderer | null;
  readonly #uploadBudget: number;
  readonly #held = new Group();
  readonly #waiting = new Set<BatchEntry>();
  /** Batches with edits (`BatchEdit`) not yet up, in the order they were first edited. */
  readonly #edited = new Set<BatchEntry>();
  readonly #uploaded = new WeakSet<object>();
  readonly #compiles = new Set<Promise<void>>();
  /** The kinds of draw (`drawKind`) whose programs have linked. */
  readonly #compiledKinds = new Set<string>();
  /**
   * Materials whose programs warm up before a batch draws them (#575): registered with no batch,
   * queued until `prepare` or `warm` starts compiling them; and the warm-ups still linking.
   */
  readonly #warming = new Set<MaterialEntry>();
  #warmsLinking = 0;
  /**
   * The grass field's and the emitters' programs still to start compiling, a call's worth each
   * (#595): the plain blades' first, whose link the field waits for before it shows (`#grassReady`).
   */
  readonly #drawWarming: DrawWarm[] = [];
  #grassReady = true;
  /** The objects compiles stage fading twins and warm-ups on (#575), kept from compile to compile. */
  readonly #twins: InstancedMesh[] = [];
  /** The twins and warm-ups compiled (#575), by program signature (and the twin's object shape). */
  readonly #twinned = new Set<string>();
  readonly #warmed = new Set<string>();
  /** What held batches' buffers are uploaded with (`#uploadBuffers`, #569; upload.ts). */
  readonly #bufferUploads = new BufferUploads();
  // One hidden geometry for all edited arrays. It never owns the attributes it lends to three.
  readonly #editGeometry = new BufferGeometry();
  // Dropped batches' objects kept for later batches (#571), by kind, with the mesh each drew last.
  readonly #spares = new Map<string, { object: InstancedMesh; mesh: number }[]>();

  constructor({ grass = {}, renderer, uploadBudget = MIRROR_UPLOAD_BUDGET }: WorldMirrorOptions = {}) {
    this.root.name = 'WorldMirror';
    this.root.matrixAutoUpdate = false;
    this.#grassOptions = grass;
    this.#renderer = renderer ?? null;
    this.#uploadBudget = uploadBudget;
  }

  /**
   * Batches held until their programs and resources are ready, shown batches still drawing an old
   * material, batches whose edits are not up yet, and materials whose programs are still to warm
   * up or link (#575; always 0 without `renderer`). A still waits for 0, as it waits for
   * `Renderer::pipelines_compiling` on WebGPU.
   */
  get pending(): number {
    return this.#waiting.size + this.#edited.size + this.#warming.size + this.#drawWarming.length + this.#warmsLinking;
  }

  /**
   * Compiles now the programs of every material no batch draws yet, and the grass field's (#595),
   * which `prepare` would start a few a frame (#575): a still's or a loading screen's warm-up, so that they link while nothing
   * moves. As `prepare`, it first sets `lighting` to the last frame, whose lights, sky and fog the
   * programs depend on. Resolves once they and every compile in flight have linked, to how many
   * programs it created. Without `renderer`, nothing.
   */
  async warm(lighting: Lighting, camera: PerspectiveCamera): Promise<number> {
    const renderer = this.#renderer;
    if (!renderer) return 0;
    this.#applyFrame(lighting, renderer, null);
    const materials = [...this.#warming];
    this.#warming.clear();
    const perCall = renderer.extensions.has('KHR_parallel_shader_compile') ? COMPILE_KINDS : 1;
    let created = 0;
    for (let i = 0; i < materials.length; i += perCall) created += this.#compile(renderer, lighting, camera, [], materials.slice(i, i + perCall));
    for (const extra of this.#drawWarming.splice(0)) created += this.#compile(renderer, lighting, camera, [], [], extra);
    await this.compiled();
    return created;
  }

  /** Resolves once the programs compiling now have linked; their batches show at a later `prepare`. */
  async compiled(): Promise<void> {
    await Promise.all([...this.#compiles]);
  }

  /** The world's grass field, once it has grass (species or tiles). */
  get grass(): GrassField | null {
    return this.#grass;
  }

  /** The last frame's scene (`World::mirror_frame`), as `applyScene` takes it. */
  get scene(): MirrorScene | null {
    return this.#scene;
  }

  /** The view settings the frames last carried. */
  get view(): MirrorView | null {
    return this.#view;
  }

  /** The scene's environment cube maps, when the frames carried them. */
  get environment(): { diffuse: CubeTexture; specular: CubeTexture } | null {
    return this.#environment;
  }

  /**
   * Sets `lighting` to the last frame (`World::mirror_frame`): the scene (`applyScene`), its
   * environment cube maps at the scene's intensity, and the view settings (`applyView`: wind,
   * water effects, height fog, cloud shadows, colour grading and dither); then updates the grass
   * field for `camera` drawing `height` pixels high, at the view's `GrassView` (hidden when it
   * has none). The WebGL 2 lane's `Renderer::prepare`: call it after `apply`, with the camera the
   * frame renders with (`sceneCamera` or the page's own), then `lighting.render`.
   *
   * With `renderer` (#558) it first works through the held batches: it starts compiling the
   * programs of those that need them (in the background, under this lighting's lights, sky and
   * passes), uploads what they draw within the budget, and shows those whose programs have linked
   * and whose resources are up. `camera` is then the `PerspectiveCamera` the frame renders with.
   * The grass field then appends blades within what the budget leaves, and they go up here too
   * (#571): new pages whole (none larger than the budget, #575), reused ones the blades appended.
   * Within what is left of the frame's compile slice, materials no batch draws yet warm up
   * (#575; see `warm`).
   */
  prepare(lighting: Lighting, camera: Camera, height: number): MirrorPrepareWork {
    const start = performance.now();
    const work: MirrorPrepareWork = { shown: 0, programs: 0, uploadBytes: 0, uploads: 0, pending: 0, ms: 0 };
    const renderer = this.#renderer;
    this.#applyFrame(lighting, renderer, work);
    if (renderer && (this.#waiting.size > 0 || this.#edited.size > 0 || this.#warming.size > 0 || this.#drawWarming.length > 0)) this.#settle(renderer, lighting, camera as PerspectiveCamera, work);
    const field = this.#grass;
    if (field) {
      if (!this.#view) field.visible = true;
      else {
        field.visible = this.#view.grass !== null;
        if (this.#view.grass) field.view = this.#view.grass;
      }
      if (field.visible) {
        // Holding, the blades it appends go up here, within what the budget leaves (#571).
        if (renderer) {
          field.uploadBudget = this.#uploadBudget;
          field.uploadSpent = work.uploadBytes;
        }
        field.update(camera, height);
        if (renderer) this.#uploadGrass(renderer, field, camera as PerspectiveCamera, work);
        // Grass that reacts to the world's interactors (#590): the trample map, at the scene's time.
        if (renderer) field.stamp(renderer, lighting.time);
        // Held until its programs have linked (#595): its squares fill in meanwhile.
        field.visible = this.#grassReady;
      }
    }
    work.pending = this.pending;
    work.ms = performance.now() - start;
    return work;
  }

  /**
   * Sets `lighting` to the last frame: the scene, its environment (uploaded here when new, counted
   * in `work`) and the view settings.
   */
  #applyFrame(lighting: Lighting, renderer: WebGLRenderer | null, work: MirrorPrepareWork | null): void {
    const s = this.#scene;
    if (s) {
      applyScene(lighting, s);
      const environment = this.#environment;
      if (s.environment && environment) {
        // A new environment goes up here rather than in the render (it draws from this frame).
        if (renderer && !this.#uploaded.has(environment.specular)) {
          renderer.initTexture(environment.diffuse);
          renderer.initTexture(environment.specular);
          this.#uploaded.add(environment.specular);
          if (work) work.uploadBytes += this.#environmentBytes;
        }
        lighting.environment = { ...environment, intensity: s.environment.intensity };
      }
    }
    if (this.#view) applyView(lighting, this.#view);
  }

  // Holding (#558).

  /**
   * Uploads the grass pages this frame's update appended blades to (#571), which it kept within
   * what the budget left (one band at least): new pages whole, the others' appended blades, and
   * the blade's index once.
   */
  #uploadGrass(renderer: WebGLRenderer, field: GrassField, camera: PerspectiveCamera, work: MirrorPrepareWork): void {
    const geometries = field.appended;
    if (geometries.length === 0) return;
    const index = geometries[0].index;
    const withIndex = index !== null && !this.#uploaded.has(index);
    if (withIndex) this.#uploaded.add(index);
    work.uploads += this.#uploadBuffers(
      renderer,
      geometries.map((geometry, i) => ({ geometry, object: null, index: withIndex && i === 0 })),
      camera,
    );
    work.uploadBytes += field.work.pages.uploadBytes;
  }

  /** Uploads the edits, then compiles, uploads and shows what waits, as `prepare` describes. */
  #settle(renderer: WebGLRenderer, lighting: Lighting, camera: PerspectiveCamera, work: MirrorPrepareWork): void {
    // Edits first, in the order the batches were edited, within the budget: what the frame shows.
    if (this.#edited.size > 0) this.#flushEdits(renderer, camera, work);
    const begun = performance.now();
    // Where the context compiles as it is asked (no `KHR_parallel_shader_compile`), one kind or
    // material a call, so the slice stops after each (#564).
    const perCall = renderer.extensions.has('KHR_parallel_shader_compile') ? COMPILE_KINDS : 1;
    let compiles = 0;
    if (this.#waiting.size > 0) compiles = this.#settleWaiting(renderer, lighting, camera, work, begun, perCall);
    // Then, within what is left of the slice (one call at least when nothing else compiled), the
    // materials no batch draws yet warm up (#575).
    while (this.#warming.size > 0 && (compiles === 0 || performance.now() - begun < COMPILE_SLICE_MS)) {
      const materials = [...this.#warming].slice(0, perCall);
      for (const m of materials) this.#warming.delete(m);
      work.programs += this.#compile(renderer, lighting, camera, [], materials);
      compiles++;
    }
    while (this.#drawWarming.length > 0 && (compiles === 0 || performance.now() - begun < COMPILE_SLICE_MS)) {
      work.programs += this.#compile(renderer, lighting, camera, [], [], this.#drawWarming.shift());
      compiles++;
    }
  }

  /** `#settle` for the waiting batches: compiles, uploads and shows them. The compile calls it made. */
  #settleWaiting(renderer: WebGLRenderer, lighting: Lighting, camera: PerspectiveCamera, work: MirrorPrepareWork, begun: number, perCall: number): number {
    // Programs: for each batch whose material or mesh changed since it last compiled, unless batches
    // drawing alike already compiled. One batch of each kind compiles on its own object with the
    // material it will draw, so its every pass and variant (shadow cascades, the fading variant,
    // tint, skinning, its geometry's attributes) compiles as the frame will draw it; the others of
    // its kind share its programs. Beside it a twin compiles the kind with the other fade (#575), so
    // a batch that starts or stops cross-fading later draws programs that already linked. Kinds
    // start compiling a few at a time until the frame has spent its compile slice; the rest start
    // in later frames.
    const groups = new Map<string, Compiling[]>();
    for (const b of this.#waiting) {
      const key: [Material, BufferGeometry] = [this.#batchMaterial(b), this.#meshes.get(b.mesh)!.geometry];
      if (same(b.compiled, key) || same(b.compiling, key)) continue;
      const kind = drawKind(b.object, key[0]);
      if (this.#compiledKinds.has(kind)) b.compiled = key;
      else if (groups.has(kind)) groups.get(kind)!.push({ b, key });
      else groups.set(kind, [{ b, key }]);
    }
    const kinds = [...groups.values()];
    let compiles = 0;
    for (let i = 0; i < kinds.length && (i === 0 || performance.now() - begun < COMPILE_SLICE_MS); i += perCall) {
      work.programs += this.#compile(renderer, lighting, camera, kinds.slice(i, i + perCall));
      compiles++;
    }

    // Uploads, in the order the batches arrived, within the budget; then what is ready shows.
    // The first goes up whatever the edits took: with something moving every frame, a resource
    // larger than the budget (a ground's textures) would wait for ever.
    const buffers: { geometry: BufferGeometry; object: InstancedMesh }[] = [];
    let spent = work.uploadBytes;
    let first = true;
    uploading: for (const b of this.#waiting) {
      for (const u of this.#uploads(b)) {
        if (!first && spent + u.bytes > this.#uploadBudget) break uploading;
        first = false;
        spent += u.bytes;
        if (u.texture) {
          renderer.initTexture(u.texture);
          this.#uploaded.add(u.texture);
        } else {
          // Counted once: a later batch sharing these buffers finds them on their way up.
          buffers.push({ geometry: u.geometry!, object: b.object });
          for (const a of buffersOf(u.geometry!, u.geometry === b.object.geometry ? b.object : null)) this.#uploaded.add(a);
        }
      }
    }
    if (buffers.length > 0) work.uploads += this.#uploadBuffers(renderer, buffers, camera);
    work.uploadBytes = spent;
    for (const b of [...this.#waiting]) {
      // A new batch with edits still to go up waits for them (a reused object's buffers hold
      // another batch's rows until then, #571).
      if ((!b.shown && b.edit) || !same(b.compiled, [this.#batchMaterial(b), this.#meshes.get(b.mesh)!.geometry]) || this.#uploads(b).length > 0) continue;
      this.#waiting.delete(b);
      if (b.shown) this.#draw(b);
      else this.#show(b);
      work.shown++;
    }
    return compiles;
  }

  /**
   * Starts compiling the programs of each kind's first batch, on its own object, through
   * `Lighting.prepare`; every batch of the kinds counts as compiled once they link. Beside each, a
   * twin of it with the other fade (#575): a lit, unskinned batch's material faded or not, on its
   * mesh with or without the instance fade, shadows cast alike; its kind counts as compiled too.
   * And `warm`'s materials (#575), each faded and not, on `WARM_GEOMETRY`, and the grass field's
   * programs `grass` names (#595). The programs it created.
   */
  #compile(renderer: WebGLRenderer, lighting: Lighting, camera: PerspectiveCamera, kinds: Compiling[][], warm: MaterialEntry[] = [], extra: DrawWarm | null = null): number {
    const stage = new Scene();
    if (extra) stage.add(...extra.meshes);
    const staged = kinds.map(([{ b, key }]) => {
      const s = { b, drawn: b.object.material, parent: b.object.parent! };
      b.object.material = key[0];
      stage.add(b.object);
      return s;
    });
    // The twins, and the warm-ups, on the kept objects.
    let used = 0;
    const twins: { object: InstancedMesh; material: Material }[] = [];
    const stageTwin = (material: Material, geometry: BufferGeometry, userData: Record<string, unknown>): InstancedMesh => {
      const object = this.#twin(used++);
      object.material = material;
      object.geometry = geometry;
      object.userData = userData;
      stage.add(object);
      return object;
    };
    for (const [{ b, key }] of kinds) {
      const m = this.#materials.get(b.material)!;
      if (m.water || b.skinned) continue;
      // One twin for kinds alike but for their material's textures and values.
      const twinKey = `${programSignature(m.base, !b.fade)}#${drawShape(drawKind(b.object, key[0]))}`;
      if (this.#twinned.has(twinKey)) continue;
      this.#twinned.add(twinKey);
      const material = b.fade ? m.base : this.#fading(m);
      const geometry = b.fade ? key[1] : fadingGeometry(key[1]);
      const u = b.object.userData;
      const userData: Record<string, unknown> = { notShadowCaster: u.notShadowCaster };
      if (u.shadowCascades !== undefined) userData.shadowCascades = u.shadowCascades;
      if (u.shadowGeometry !== undefined) userData.shadowGeometry = u.shadowGeometry;
      const object = stageTwin(material, geometry, userData);
      if (this.#compiledKinds.has(drawKind(object, material))) {
        // Already linked: the object goes back.
        object.removeFromParent();
        object.geometry = UPLOAD_EMPTY;
        used--;
      } else twins.push({ object, material });
    }
    for (const m of warm) {
      // One warm-up for materials alike but for their textures and values.
      const signature = programSignature(m.base);
      if (this.#warmed.has(signature)) continue;
      this.#warmed.add(signature);
      for (const material of m.water ? [m.base] : [m.base, this.#fading(m)]) stageTwin(material, WARM_GEOMETRY, { notShadowCaster: false, shadowGeometry: WARM_PROXIES });
    }
    // Warm-ups of materials whose like already warmed up: nothing to compile.
    if (kinds.length === 0 && used === 0 && !extra) return 0;
    const before = new Set(renderer.info.programs);
    // The first compile compiles the carriers' program too (#575), into the upload target, as
    // `#uploadBuffers` draws it: the first upload of an index links nothing. And the grass's
    // stamp, into a map of its own (#595).
    this.#bufferUploads.compileCarrier(renderer, camera);
    extra?.stamp?.compile(renderer);
    const own = renderer.info.programs!.filter((p) => !before.has(p));
    // At the size the frame renders at, so the lighting keeps its targets.
    const [width, height] = lighting.size;
    let done: Promise<unknown>;
    try {
      // Its compiles run now; only the linking is waited for.
      done = lighting.prepare(renderer, stage, camera, null, width || undefined, height || undefined);
    } finally {
      for (const s of staged) {
        s.b.object.material = s.drawn;
        s.parent.add(s.b.object);
      }
    }
    const created = renderer.info.programs!.filter((p) => !before.has(p)).length;
    // Each kind as the lighting left its material (its defines may have changed): what later
    // batches of the kind find.
    const compiledKinds = [...kinds.map(([{ b, key }]) => drawKind(b.object, key[0])), ...twins.map(({ object, material }) => drawKind(object, material))];
    // The kept objects hold nothing of the world between compiles.
    for (let i = 0; i < used; i++) {
      const object = this.#twins[i];
      object.removeFromParent();
      object.geometry = UPLOAD_EMPTY;
      object.material = UPLOAD_HIDDEN;
      object.userData = {};
    }
    const members = kinds.flat();
    const warming = warm.length > 0 || extra !== null;
    const compiled = () => {
      // The carriers' and the stamp's programs' first use (their link's log, uniforms and
      // attributes), as the lighting's linking gives its own (a task between frames), not in the
      // first upload or contact.
      for (const program of own) {
        if (!renderer.info.programs!.includes(program)) continue;
        program.getUniforms();
        program.getAttributes();
      }

      extra?.linked?.();
      for (const kind of compiledKinds) this.#compiledKinds.add(kind);
      for (const { b, key } of members) {
        if (b.compiling !== null && !same(b.compiling, key)) continue;
        b.compiling = null;
        b.compiled = key;
      }
      if (warming) this.#warmsLinking--;
    };
    if (warming) this.#warmsLinking++;
    // Programs an earlier call created may be these kinds' too, and their first use (which waits
    // for the link) is still to come: the kinds count as compiled once those calls are done too
    // (without `KHR_parallel_shader_compile` every program reads as ready, #564).
    const earlier = [...this.#compiles];
    // Nothing new and nothing still linking: they draw now.
    const linked = created === 0 && earlier.length === 0 && renderer.info.programs!.every((p) => (p as unknown as { isReady(): boolean }).isReady());
    if (linked) {
      compiled();
      void done.catch(() => {});
    } else {
      for (const { b, key } of members) b.compiling = key;
      // A failed compile shows the batches anyway: the frame compiles them, as without holding.
      const prepared = done.catch((error: unknown) => console.warn(`WorldMirror: programs not prepared (${String(error)})`));
      const settled = Promise.all([prepared, ...earlier]).then(compiled);
      this.#compiles.add(settled);
      void settled.finally(() => this.#compiles.delete(settled));
    }
    return created;
  }

  /**
   * The `i`th object compiles stage a twin or a warm-up on (#575): an `InstancedMesh` of one
   * instance with a tint, as a batch draws (single batches too).
   */
  #twin(i: number): InstancedMesh {
    let object = this.#twins[i];
    if (!object) {
      object = new InstancedMesh(UPLOAD_EMPTY, UPLOAD_HIDDEN, 1);
      object.instanceColor = new InstancedBufferAttribute(new Float32Array(3).fill(1), 3);
      object.boundingSphere = UPLOAD_SPHERE;
      object.frustumCulled = false;
      object.matrixAutoUpdate = false;
      this.#twins.push(object);
    }
    return object;
  }

  /**
   * Uploads the batches' edits in the order they were made, while the budget lasts (an edit larger
   * than the budget alone): the rows written, as runs, or buffers they grew into, whole; then the
   * count and sphere they draw. An edit that does not fit waits, its batch drawing what last went
   * up.
   */
  #flushEdits(renderer: WebGLRenderer, camera: PerspectiveCamera, work: MirrorPrepareWork): void {
    const buffers: InstancedBufferAttribute[] = [];
    let uploads = 0;
    // The instance buffers grown out of, deleted with the upload (#571).
    const retired: BufferAttribute[] = [];
    let spent = work.uploadBytes;
    for (const b of this.#edited) {
      const e = b.edit!;
      const object = b.object as InstancedMesh;
      // Nothing of a batch whose buffers never went up is on the GPU: they go up whole with it.
      const up = e.grown !== null || this.#uploaded.has(object.instanceMatrix);
      const delta = up && !e.grown ? changes(e.rows) : null;
      const bytes = e.grown
        ? Object.values(e.grown).reduce((n, a) => n + (a?.array.byteLength ?? 0), 0)
        : delta?.bytes ?? 0;
      if (bytes > 0 && spent > 0 && spent + bytes > this.#uploadBudget) break;
      spent += bytes;
      this.#edited.delete(b);
      b.edit = null;
      if (e.grown) {
        this.#swapBuffers(b, e.grown, retired);
        for (const a of Object.values(e.grown)) if (a) buffers.push(a);
      } else if (delta) {
        publish(delta);
        for (const { attribute } of delta.ranges) buffers.push(attribute);
      }
      if (e.count !== null) object.count = e.count;
      if (e.sphere) object.boundingSphere = e.sphere;
      if (bytes > 0) uploads++;
    }
    if (buffers.length) {
      // WebGLObjects updates every attribute of a hidden geometry. No static vertex data,
      // index carriers or per-object traversal are needed for these independent buffers.
      const geometry = this.#editGeometry;
      for (let i = 0; i < buffers.length; i++) geometry.setAttribute(String(i), buffers[i]);
      try {
        this.#uploadBuffers(renderer, [{ geometry, object: null, index: false }], camera, retired);
        for (const a of buffers) this.#uploaded.add(a);
        work.uploads += uploads;
      } finally {
        geometry.attributes = {};
      }
    }
    work.uploadBytes = spent;
  }

  /**
   * What batch `b` still needs uploaded: its material's textures, and unless it is shown its
   * geometry with its instance buffers and its shadow proxies' geometry, with their bytes.
   */
  #uploads(b: BatchEntry): { bytes: number; texture?: Texture; geometry?: BufferGeometry }[] {
    const list: { bytes: number; texture?: Texture; geometry?: BufferGeometry }[] = [];
    for (const id of this.#materials.get(b.material)!.textures) {
      const t = this.#textures.get(id);
      if (t && !this.#uploaded.has(t.texture)) list.push({ bytes: t.bytes, texture: t.texture });
    }
    if (b.shown) return list;
    const geometries = [b.object.geometry, ...((b.object.userData.shadowGeometry as (BufferGeometry | null)[] | undefined) ?? [])];
    for (const geometry of geometries) {
      if (!geometry || list.some((u) => u.geometry === geometry)) continue;
      let bytes = 0;
      for (const a of buffersOf(geometry, geometry === b.object.geometry ? b.object : null)) {
        if (!this.#uploaded.has(a)) bytes += (a.array as ArrayBufferView).byteLength;
      }
      if (bytes > 0) list.push({ bytes, geometry });
    }
    return list;
  }

  /**
   * Uploads each geometry's vertex and index buffers (and its batch's instance buffers) ahead of
   * the frame that draws them (#569, `BufferUploads.upload`). Returns the geometries uploaded.
   */
  #uploadBuffers(renderer: WebGLRenderer, list: UploadEntry[], camera: PerspectiveCamera, retired: BufferAttribute[] = []): number {
    return this.#bufferUploads.upload(renderer, list, camera, retired);
  }

  /** The world's batches, held ones included. */
  get batchCount(): number {
    return this.#batches.size;
  }

  /** The geometry of mesh `id`, the texture or material of `id` (for tests and tools). */
  geometry(id: number): BufferGeometry | undefined {
    return this.#meshes.get(id)?.geometry;
  }
  texture(id: number): Texture | undefined {
    return this.#textures.get(id)?.texture;
  }
  material(id: number): Material | undefined {
    return this.#materials.get(id)?.base;
  }
  /** Batch `id`'s object. */
  batch(id: number): InstancedMesh | undefined {
    return this.#batches.get(id)?.object;
  }
  /** Every texture still alive, for `applyTextureQuality`. */
  textures(): Texture[] {
    return [...this.#textures.values()].map((t) => t.texture);
  }

  /**
   * Take ownership of decoded RGBA8 levels under the id from `World::reserve_mirror_texture`.
   * Call before applying commands that reference it. The arrays become texture storage and must
   * not be reused, detached or backed by growable Wasm memory. Returns the bytes to upload.
   */
  importTexture(id: number, image: Omit<TextureData, 'anisotropy'>): number {
    const { width, height, levels } = image;
    if (!Number.isSafeInteger(id) || id <= 0 || this.#textures.has(id)) throw new Error('WorldMirror: invalid or duplicate texture id');
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        !levels.length || levels.length > 1 + Math.floor(Math.log2(Math.max(width, height)))) {
      throw new Error('WorldMirror: invalid texture dimensions or level count');
    }
    let w = width, h = height;
    for (const level of levels) {
      if (!(level instanceof Uint8Array) || level.byteLength !== w * h * 4) throw new Error('WorldMirror: invalid RGBA8 level');
      w = Math.max(1, Math.floor(w / 2));
      h = Math.max(1, Math.floor(h / 2));
    }
    return this.#storeTexture(id, textureFromData({ ...image, anisotropy: this.#anisotropy }), levels);
  }

  /** Applies one `World::mirror_changes`, in order. */
  apply(changes: MirrorChanges): MirrorApplyWork {
    const start = performance.now();
    const commands: readonly MirrorCommand[] =
      typeof changes.commands === 'string' ? JSON.parse(changes.commands) : changes.commands;
    // Typed views need 4-byte alignment; a Node Buffer or a wasm view may not have it.
    // Buffer.slice() would keep the same unaligned offset.
    this.#data = changes.data.byteOffset % 4 === 0 ? changes.data : new Uint8Array(changes.data);
    const work: MirrorApplyWork = { commands: commands.length, rows: 0, uploadBytes: 0, batches: 0, drops: 0, ms: 0 };
    for (const c of commands) {
      switch (c.op) {
        case 'mesh':
        case 'setMesh':
          work.uploadBytes += this.#mesh(c);
          break;
        case 'positionsNormals':
          work.uploadBytes += this.#positionsNormals(c);
          break;
        case 'texture':
          work.uploadBytes += this.#texture(c);
          break;
        case 'writeTexture':
          work.uploadBytes += this.#writeTexture(c);
          break;
        case 'anisotropy':
          this.#setAnisotropy(c.level);
          break;
        case 'material':
          this.#material(c);
          break;
        case 'materialColors':
          this.#materialColors(c);
          break;
        case 'skin':
          this.#palette.write(c.at, this.#floatView(c.joints, 1));
          break;
        case 'batch':
          this.#batch(c);
          work.batches++;
          break;
        case 'rows':
          work.rows += this.#rows(c.rows);
          break;
        case 'count':
          this.#count(c);
          break;
        case 'dropBatch':
          this.#dropBatch(c.id);
          work.drops++;
          break;
        case 'dropMesh':
          this.#dropMesh(c.id);
          break;
        case 'dropTexture':
          this.#dropTexture(c.id);
          break;
        case 'dropMaterial':
          this.#dropMaterial(c.id);
          break;
        case 'grassSpecies':
          this.#field().setSpecies(c.species);
          break;
        case 'grassScatter':
          // Its meshes and materials came before it.
          this.#scatter = c.species;
          this.#setScatter();
          break;
        case 'grassTile':
          work.uploadBytes += this.#grassTile(c);
          break;
        case 'dropGrassTile': {
          const handle = this.#tiles.get(c.id);
          if (handle !== undefined) this.#grass?.removeTile(handle);
          this.#tiles.delete(c.id);
          break;
        }
        case 'grassInteractors':
          // Stamped every frame in `prepare` until the next list (#590).
          this.#field().setInteractors(c.interactors);
          break;
        case 'emitter':
          this.#emitter(c);
          break;
        case 'emitterTransform':
          this.#emitters.get(c.id)!.setTransform(new Matrix4().fromArray(c.transform));
          break;
        case 'burst':
          this.#emitters.get(c.id)!.burst(c.count, new Matrix4().fromArray(c.transform));
          break;
        case 'stepParticles':
          for (const emitter of this.#emitters.values()) {
            emitter.cosmeticScale = c.cosmeticScale;
            emitter.step(c.dt);
            // A hidden emitter asks for no depth (`depthFade`) and no draw.
            emitter.visible = emitter.aliveCount > 0;
          }
          break;
        case 'dropEmitter':
          this.#dropEmitter(c.id);
          break;
        case 'environment':
          work.uploadBytes += this.#setEnvironment(c);
          break;
        case 'frame':
          this.#scene = c.scene;
          if (c.view) this.#view = c.view;
          break;
        default:
          throw new Error(`WorldMirror: unknown command ${(c as { op: string }).op}`);
      }
    }
    if (this.#scatterStale) this.#setScatter();
    this.#data = new Uint8Array(0);
    work.ms = performance.now() - start;
    return work;
  }

  /** Every batch, mesh, texture and material, freed. */
  dispose(): void {
    // Dropping the batches frees the materials set again that only they still drew.
    for (const id of [...this.#batches.keys()]) this.#dropBatch(id);
    for (const { object } of [...this.#spares.values()].flat()) object.dispose();
    this.#spares.clear();
    for (const m of this.#materials.values()) {
      m.base.dispose();
      m.fading?.dispose();
    }
    // The carriers' vertex array goes (their geometry let go of its index after the last upload);
    // the stand-ins own nothing.
    this.#bufferUploads.dispose();
    this.#editGeometry.dispose();
    for (const m of this.#meshes.values()) m.geometry.dispose();
    for (const t of this.#textures.values()) t.texture.dispose();
    this.#materials.clear();
    this.#meshes.clear();
    this.#textures.clear();
    this.#palette.dispose();
    this.#grass?.removeFromParent();
    this.#grass?.dispose();
    this.#grass = null;
    this.#drawWarming.length = 0;
    this.#tiles.clear();
    this.#scatter = null;
    for (const id of [...this.#emitters.keys()]) this.#dropEmitter(id);
    this.#environment?.diffuse.dispose();
    this.#environment?.specular.dispose();
    this.#environment = null;
  }

  // Particles.

  /** Emitter `id`, new or with another description; a new one waits for its program (#558). */
  #emitter(c: Extract<MirrorCommand, { op: 'emitter' }>): void {
    const description = this.#resolve(c.emitter, []) as EmitterDescription;
    const known = this.#emitters.get(c.id);
    if (known) {
      known.setEmitter(description);
      return;
    }
    const emitter = new ParticleEmitter(description);
    emitter.visible = false;
    this.#emitters.set(c.id, emitter);
    if (!this.#renderer) this.root.add(emitter);
    // Compiled on a stand-in: the emitter itself is hidden until it has particles.
    else {
      const linked = () => {
        if (this.#emitters.get(c.id) === emitter) this.root.add(emitter);
      };
      this.#drawWarming.push({ meshes: [new Mesh(emitter.geometry, emitter.material)], linked });
    }
  }

  #dropEmitter(id: number): void {
    const emitter = this.#emitters.get(id);
    if (!emitter) return;
    this.#emitters.delete(id);
    emitter.removeFromParent();
    emitter.dispose();
  }

  // Grass.

  /** The grass field, made on first use. */
  #field(): GrassField {
    if (!this.#grass) {
      this.#grass = new GrassField(this.#grassOptions);
      this.#grass.name = 'grass';
      this.root.add(this.#grass);
      const renderer = this.#renderer;
      if (renderer) {
        const { plain, trampled, stamp } = this.#grass.warmUps(renderer);
        this.#drawWarming.push({ meshes: plain, linked: () => (this.#grassReady = true) });
        if (trampled.length > 0) this.#drawWarming.push({ meshes: trampled, stamp });
        this.#grassReady = false;
      }
    }
    return this.#grass;
  }

  #grassTile(c: Extract<MirrorCommand, { op: 'grassTile' }>): number {
    const heights = this.#floats(c.heights, 1);
    const coverage = this.#bytes(c.coverage, 4);
    const coverage1 = c.coverage1 ? this.#bytes(c.coverage1, 4) : null;
    const scatter = c.scatter ? this.#bytes(c.scatter, 4) : null;
    const handle = this.#field().addTile({ origin: c.origin, size: c.size, samples: c.samples, heights, coverage, coverage1, scatter, split: c.split });
    this.#tiles.set(c.id, handle);
    return heights.byteLength + coverage.byteLength + (coverage1?.byteLength ?? 0) + (scatter?.byteLength ?? 0);
  }

  /** The scatter with its parts' geometries and fading materials (as the engine draws every placement dithering). */
  #setScatter(): void {
    this.#scatterStale = false;
    const species = this.#scatter ?? [];
    const resolved: ScatterSpeciesParams<ScatterLevel>[] = species.map((s) => ({
      ...s,
      levels: s.levels.map((l) => ({
        distance: l.distance,
        parts: l.parts.map(([mesh, material]) => {
          const geometry = this.#meshes.get(mesh)?.geometry;
          const m = this.#materials.get(material);
          if (!geometry || !m) throw new Error(`WorldMirror: the scatter draws mesh ${mesh} with material ${material}, which are not in the world`);
          return { geometry, material: this.#fading(m) };
        }),
      })),
    }));
    if (resolved.length > 0 || this.#grass) this.#field().setScatter(resolved);
  }

  /** Whether the scatter draws mesh or material `id`. */
  #scatterUses(key: 0 | 1, id: number): boolean {
    return this.#scatter?.some((s) => s.levels.some((l) => l.parts.some((p) => p[key] === id))) ?? false;
  }

  // The frame.

  #setEnvironment(c: Extract<MirrorCommand, { op: 'environment' }>): number {
    this.#environment?.diffuse.dispose();
    this.#environment?.specular.dispose();
    this.#environment = null;
    if (!c.diffuse || !c.specular) return 0;
    let bytes = 0;
    const cube = (m: MirrorCubemap): CubeTexture => {
      const rgb9e5 = m.format === 'rgb9e5ufloat';
      const levels = m.levels.map((span, i) => {
        const data = this.#bytes(span);
        bytes += data.byteLength;
        const side = Math.max(1, m.size >> i);
        const face = data.byteLength / 6;
        const faces = Array.from({ length: 6 }, (_, f) => {
          const slice = data.slice(f * face, (f + 1) * face);
          return rgb9e5 ? new Uint32Array(slice.buffer) : new Uint16Array(slice.buffer);
        });
        return { width: side, height: side, depth: 1, faces };
      });
      return cubemapFromImage({ vkFormat: rgb9e5 ? 123 : 97, faceCount: 6, levels });
    };
    this.#environment = { diffuse: cube(c.diffuse), specular: cube(c.specular) };
    this.#environmentBytes = bytes;
    return bytes;
  }

  /** Only for immediate reads during apply. The caller can reuse the bytes afterwards. */
  #floatView([offset, count]: Span, width: number): Float32Array {
    return new Float32Array(this.#data.buffer, this.#data.byteOffset + offset, count * width);
  }
  /** Retained attributes own their storage. */
  #floats(span: Span, width: number): Float32Array {
    return this.#floatView(span, width).slice();
  }
  #u32([offset, count]: Span): Uint32Array {
    return new Uint32Array(this.#data.buffer, this.#data.byteOffset + offset, count);
  }
  #bytes([offset, count]: Span, width = 1): Uint8Array {
    // Buffer.slice() aliases the input even when it is aligned.
    return Uint8Array.prototype.slice.call(this.#data, offset, offset + count * width);
  }

  // Meshes.

  #mesh(c: Extract<MirrorCommand, { op: 'mesh' | 'setMesh' }>): number {
    const g = new BufferGeometry();
    g.setAttribute('position', new BufferAttribute(this.#floats(c.positions, 3), 3));
    if (c.normals) g.setAttribute('normal', new BufferAttribute(this.#floats(c.normals, 3), 3));
    if (c.uvs) g.setAttribute('uv', new BufferAttribute(this.#floats(c.uvs, 2), 2));
    if (c.uvs1) g.setAttribute('uv1', new BufferAttribute(this.#floats(c.uvs1, 2), 2));
    if (c.tangents) g.setAttribute('tangent', new BufferAttribute(this.#floats(c.tangents, 4), 4));
    if (c.colors) g.setAttribute('color', new BufferAttribute(this.#floats(c.colors, 4), 4));
    if (c.joints) {
      const [offset, count] = c.joints;
      const joints = new Uint16Array(this.#data.buffer, this.#data.byteOffset + offset, count * 4).slice();
      g.setAttribute('skinIndex', new BufferAttribute(joints, 4));
    }
    if (c.weights) g.setAttribute('skinWeight', new BufferAttribute(this.#floats(c.weights, 4), 4));
    if (c.wind) g.setAttribute('_wind', new BufferAttribute(this.#bytes(c.wind, 4), 4, true));
    if (c.surfaceMask) g.setAttribute('_surface_mask', new BufferAttribute(this.#bytes(c.surfaceMask, 4), 4, true));
    if (c.surfaceMask1) g.setAttribute('_surface_mask_1', new BufferAttribute(this.#bytes(c.surfaceMask1, 4), 4, true));
    g.setIndex(new BufferAttribute(this.#u32(c.indices).slice(), 1));
    g.boundingSphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
    const old = this.#meshes.get(c.id);
    if (!old) {
      this.#meshes.set(c.id, { geometry: g, batches: new Set() });
    } else {
      // Same handle, new data: every batch drawing or casting with it takes the new geometry.
      const previous = old.geometry;
      old.geometry = g;
      for (const b of old.batches) this.#fit(b);
      previous.dispose();
      if (this.#scatterUses(0, c.id)) this.#scatterStale = true;
    }
    let bytes = 0;
    for (const a of Object.values(g.attributes)) bytes += (a.array as ArrayBufferView).byteLength;
    return bytes + (g.index!.array as Uint32Array).byteLength;
  }

  #positionsNormals(c: Extract<MirrorCommand, { op: 'positionsNormals' }>): number {
    const g = this.#meshes.get(c.id)!.geometry;
    const positions = g.getAttribute('position') as BufferAttribute;
    const normals = g.getAttribute('normal') as BufferAttribute;
    (positions.array as Float32Array).set(this.#floatView(c.positions, 3));
    positions.needsUpdate = true;
    if (normals) {
      (normals.array as Float32Array).set(this.#floatView(c.normals, 3));
      normals.needsUpdate = true;
    }
    g.boundingSphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
    return (positions.array as Float32Array).byteLength * 2;
  }

  #dropMesh(id: number): void {
    this.#meshes.get(id)?.geometry.dispose();
    this.#meshes.delete(id);
  }

  // Textures.

  #texture(c: Extract<MirrorCommand, { op: 'texture' }>): number {
    const levels = c.levels.map((l) => this.#bytes(l));
    let texture: Texture;
    if (c.layers > 1) {
      // A layered surface's library array (render-engine#549): level 0 of every layer; WebGL 2
      // builds the mips, as three-lighting's `layerArray` does.
      if (!c.format.startsWith('rgba8unorm')) throw new Error(`WorldMirror: a ${c.format} texture array is not drawn on WebGL 2 (RGBA8)`);
      const array = new DataArrayTexture(levels[0], c.width, c.height, c.layers);
      array.format = RGBAFormat;
      array.type = UnsignedByteType;
      texture = applySampler(array, { srgb: c.format.endsWith('srgb'), sampler: c.sampler, mipmapped: c.mipmapped, anisotropy: this.#anisotropy });
      texture.generateMipmaps = c.mipmapped;
    } else if (c.format === 'rgba8unorm' || c.format === 'rgba8unorm-srgb') {
      texture = textureFromData({
        width: c.width,
        height: c.height,
        srgb: c.format === 'rgba8unorm-srgb',
        levels,
        sampler: c.sampler,
        anisotropy: this.#anisotropy,
      });
    } else if (c.format === 'bc7-rgba-unorm' || c.format === 'bc7-rgba-unorm-srgb') {
      // BC7 needs EXT_texture_compression_bptc, as the engine needs BC on the device.
      const mipmaps = levels.map((data, i) => ({ data, width: Math.max(1, c.width >> i), height: Math.max(1, c.height >> i) }));
      texture = applySampler(new CompressedTexture(mipmaps, c.width, c.height, RGBA_BPTC_Format), {
        srgb: c.format.endsWith('srgb'),
        sampler: c.sampler,
        mipmapped: levels.length > 1,
        anisotropy: this.#anisotropy,
      });
    } else {
      throw new Error(`WorldMirror: texture format ${c.format} is not drawn on WebGL 2 (RGBA8 or BC7)`);
    }
    return this.#storeTexture(c.id, texture, levels);
  }

  #storeTexture(id: number, texture: Texture, levels: Uint8Array[]): number {
    const bytes = levels.reduce((n, l) => n + l.byteLength, 0);
    this.#textures.set(id, { texture, bytes, live: true, users: 0 });
    return bytes;
  }

  #writeTexture(c: Extract<MirrorCommand, { op: 'writeTexture' }>): number {
    const t = this.#textures.get(c.id)!.texture as Texture & { image: { data: Uint8Array; width: number } };
    const pixels = this.#bytes(c.pixels);
    const [x0, y0] = c.origin;
    const [w, h] = c.size;
    const level0 = t.image.data;
    for (let y = 0; y < h; y++) level0.set(pixels.subarray(y * w * 4, (y + 1) * w * 4), ((y0 + y) * t.image.width + x0) * 4);
    t.needsUpdate = true;
    return pixels.byteLength;
  }

  #setAnisotropy(level: number): void {
    this.#anisotropy = level;
    for (const { texture } of this.#textures.values()) {
      const sampler = texture.userData.sampler as Sampler | undefined;
      if (!sampler || sampler.anisotropyClamp != null) continue;
      const anisotropy = samplerAnisotropy(sampler, level);
      if (texture.anisotropy !== anisotropy) {
        texture.anisotropy = anisotropy;
        texture.needsUpdate = true;
      }
    }
  }

  #dropTexture(id: number): void {
    const t = this.#textures.get(id);
    if (!t) return;
    t.live = false;
    this.#release(id);
  }

  #release(id: number): void {
    const t = this.#textures.get(id);
    if (t && !t.live && t.users === 0) {
      t.texture.dispose();
      this.#textures.delete(id);
    }
  }

  // Materials.

  /** `params` with each `{ $texture: id }` the texture it names, and the ids it named. */
  #resolve(value: unknown, ids: number[]): unknown {
    if (Array.isArray(value)) return value.map((v) => this.#resolve(v, ids));
    if (value === null || typeof value !== 'object') return value;
    const record = value as Record<string, unknown>;
    if (typeof record.$texture === 'number') {
      const t = this.#textures.get(record.$texture);
      if (!t) throw new Error(`WorldMirror: a material binds texture ${record.$texture}, which is not in the world`);
      ids.push(record.$texture);
      return t.texture;
    }
    return Object.fromEntries(Object.entries(record).map(([k, v]) => [k, this.#resolve(v, ids)]));
  }

  #material(c: Extract<MirrorCommand, { op: 'material' }>): void {
    const textures: number[] = [];
    let entry: MaterialEntry;
    const common = { fading: null, textures, batches: new Set<BatchEntry>(), live: true, drawers: 0 };
    if (c.water) {
      entry = { ...common, base: new WaterMaterial(c.water), params: null, water: true };
    } else {
      const params = this.#resolve(c.lit, textures) as LitMaterialParameters;
      entry = { ...common, base: new LitMaterial(params), params, water: false };
    }
    for (const id of textures) this.#textures.get(id)!.users++;
    const old = this.#materials.get(c.id);
    this.#materials.set(c.id, entry);
    if (old) {
      entry.batches = old.batches;
      old.live = false;
      this.#warming.delete(old);
      for (const b of entry.batches) {
        // Held, it takes the new one; shown and holding, it draws the old one until the new one's
        // programs are ready.
        if (!b.shown) b.object.material = this.#batchMaterial(b);
        else if (this.#renderer) this.#waiting.add(b);
        else this.#draw(b);
      }
      this.#releaseMaterial(old);
      if (this.#scatterUses(1, c.id)) this.#scatterStale = true;
    }
    // Holding, a material no batch draws yet warms up (#575): its programs link before one does.
    // One that batches draw compiles with them (and their twins with the other fade).
    if (this.#renderer && entry.batches.size === 0) this.#warming.add(entry);
  }

  // The colours are uniforms, shared with the shadow pass. Keep the parameters
  // current too, since the first fading batch can arrive after this edit.
  #materialColors(c: Extract<MirrorCommand, { op: 'materialColors' }>): void {
    const m = this.#materials.get(c.id);
    if (!m?.params) {
      throw new Error(`WorldMirror: expected a standard material at ${c.id}`);
    }
    const [r, g, b] = c.baseColor;
    m.params.baseColor = [r, g, b];
    m.params.alpha = c.alpha;
    m.params.emissive = [...c.emissive];
    for (const material of [m.base, m.fading]) {
      if (material) {
        material.uniforms.baseColor.value.set(r, g, b, c.alpha);
        material.uniforms.emissive.value.set(...c.emissive);
      }
    }
  }

  #batchMaterial(b: BatchEntry): Material {
    const m = this.#materials.get(b.material)!;
    if (!b.fade || m.water) return m.base;
    return this.#fading(m);
  }

  /** The variant fading instances draw with (`instanceFade`). */
  #fading(m: MaterialEntry): Material {
    m.fading ??= new LitMaterial({ ...m.params, instanceFade: true });
    return m.fading;
  }

  /** Frees `m` once the world no longer names it and no shown batch draws it. */
  #releaseMaterial(m: MaterialEntry): void {
    if (!m.live && m.drawers === 0) this.#freeMaterial(m);
  }

  #freeMaterial(m: MaterialEntry): void {
    m.base.dispose();
    m.fading?.dispose();
    for (const id of m.textures) {
      const t = this.#textures.get(id);
      if (t) t.users--;
      this.#release(id);
    }
  }

  #dropMaterial(id: number): void {
    const m = this.#materials.get(id);
    if (!m) return;
    this.#materials.delete(id);
    m.live = false;
    this.#warming.delete(m);
    this.#releaseMaterial(m);
  }

  // Batches.

  #batch(c: Extract<MirrorCommand, { op: 'batch' }>): void {
    const mesh = this.#meshes.get(c.mesh);
    if (!mesh) throw new Error(`WorldMirror: batch ${c.id} draws mesh ${c.mesh}, which is not in the world`);
    const b: BatchEntry = {
      id: c.id,
      kind: c.kind,
      mesh: c.mesh,
      material: c.material,
      skinned: c.skinned ?? false,
      fade: c.fade,
      shadow: c.shadow,
      object: null as unknown as InstancedMesh,
      wrapper: null,
      uses: new Set(),
      capacity: 0,
      shown: false,
      drawing: null,
      compiled: null,
      compiling: null,
      edit: null,
    };
    const material = this.#materials.get(c.material)!;
    material.batches.add(b);
    // Its batch compiles it now, with a twin of the other fade (#575).
    this.#warming.delete(material);
    // A dropped batch's object of this kind, with its instance buffers (#571), or a new one.
    let object = this.#spareObject(b);
    if (object) {
      object.material = this.#batchMaterial(b);
      object.matrix.identity();
    } else {
      const drawn = this.#batchMaterial(b);
      object = b.skinned ? new SkinnedInstances(mesh.geometry, drawn, 1, this.#palette) : new InstancedMesh(mesh.geometry, drawn, 1);
      // A batch of one draws its instance at the identity (its matrix is the object's).
      object.instanceMatrix = instanceAttribute(new Float32Array(IDENTITY), 16);
      object.instanceColor = instanceAttribute(new Float32Array(3).fill(1), 3);
    }
    object.count = 0;
    // Mirrored instances (a negative determinant): three.js turns the winding by the object's
    // matrix, so the object mirrors and the rows are sent in its frame.
    if (c.mirrored) object.matrix.makeScale(-1, 1, 1);
    b.object = object;
    b.capacity = object.instanceMatrix.count;
    b.object.matrixAutoUpdate = false;
    b.object.matrixWorldAutoUpdate = true;
    this.#batches.set(c.id, b);
    this.#fit(b);
    if (this.#renderer) {
      this.#held.add(b.object);
      this.#waiting.add(b);
    } else this.#show(b);
  }

  /** Into `root`, drawing its material. */
  #show(b: BatchEntry): void {
    b.shown = true;
    this.root.add(b.object);
    this.#draw(b);
  }

  /** A shown batch draws its material as the world has it now; the one it drew may go. */
  #draw(b: BatchEntry): void {
    const entry = this.#materials.get(b.material)!;
    b.object.material = this.#batchMaterial(b);
    const previous = b.drawing;
    if (previous === entry) return;
    b.drawing = entry;
    entry.drawers++;
    if (previous) {
      previous.drawers--;
      this.#releaseMaterial(previous);
    }
  }

  /** The batch's geometry (its mesh's, or a fading wrapper of it) and shadow proxies. */
  #fit(b: BatchEntry): void {
    const mesh = this.#meshes.get(b.mesh)!;
    mesh.batches.add(b);
    b.uses.add(b.mesh);
    if (b.fade) {
      const fade =
        (b.wrapper?.getAttribute('instanceFade') as InstancedBufferAttribute | undefined) ??
        instanceAttribute(new Float32Array(b.capacity).fill(1), 1);
      const wrapper = new BufferGeometry();
      for (const [name, a] of Object.entries(mesh.geometry.attributes)) wrapper.setAttribute(name, a);
      wrapper.setIndex(mesh.geometry.index);
      wrapper.setAttribute('instanceFade', fade);
      wrapper.boundingSphere = mesh.geometry.boundingSphere;
      // The old wrapper's VAO goes; its attributes are shared or moved here.
      if (b.wrapper) disposeWrapper(b.wrapper, []);
      b.wrapper = wrapper;
      b.object.geometry = wrapper;
    } else {
      b.object.geometry = mesh.geometry;
    }
    const u = b.object.userData;
    u.notShadowCaster = !b.shadow.casts;
    if (b.shadow.cascades < MAX_CASCADES) u.shadowCascades = b.shadow.cascades;
    else delete u.shadowCascades;
    if (b.shadow.proxies.some((p) => p !== null)) {
      // A cascade without a proxy casts the batch's own geometry (`shadowGeometry`'s fallback).
      u.shadowGeometry = b.shadow.proxies.map((p) => {
        if (p === null) return null;
        const proxy = this.#meshes.get(p)!;
        proxy.batches.add(b);
        b.uses.add(p);
        return proxy.geometry;
      });
    } else delete u.shadowGeometry;
  }

  /**
   * Grows an instanced batch to hold `rows` rows: to twice its capacity, or a quarter more than
   * `rows`, so a batch that streams grows now and then rather than with every row. Holding, a batch
   * whose buffers are up keeps drawing them; it writes the grown ones, which replace them once up.
   */
  #reserve(b: BatchEntry, rows: number): void {
    if (rows <= b.capacity) return;
    const capacity = Math.max(rows + (rows >> 2), b.capacity * 2);
    const now = this.#arrays(b);
    const matrices = new Float32Array(capacity * 16);
    matrices.set(now.matrices);
    const colors = new Float32Array(capacity * 3).fill(1);
    colors.set(now.colors);
    let fades: Float32Array | null = null;
    if (now.fades) {
      fades = new Float32Array(capacity).fill(1);
      fades.set(now.fades);
    }
    const grown = {
      matrices: instanceAttribute(matrices, 16),
      colors: instanceAttribute(colors, 3),
      fades: fades ? instanceAttribute(fades, 1) : null,
    };
    b.capacity = capacity;
    if (this.#renderer && this.#uploaded.has((b.object as InstancedMesh).instanceMatrix)) this.#edit(b).grown = grown;
    else this.#swapBuffers(b, grown);
  }

  /**
   * Gives an instanced batch its grown instance buffers, freeing the old ones: into `retired`,
   * which the upload deletes (#571), where the old ones went up; otherwise by three's
   * InstancedMesh dispose (nothing to walk for an object never drawn).
   */
  #swapBuffers(b: BatchEntry, grown: NonNullable<BatchEdit['grown']>, retired: BufferAttribute[] | null = null): void {
    const object = b.object as InstancedMesh;
    if (retired) {
      for (const a of [object.instanceMatrix, object.instanceColor]) if (a && this.#uploaded.has(a)) retired.push(a);
    } else object.dispose();
    object.instanceMatrix = grown.matrices;
    object.instanceColor = grown.colors;
    if (b.wrapper && grown.fades) {
      const old = b.wrapper;
      const geometry = new BufferGeometry();
      for (const [name, a] of Object.entries(old.attributes)) if (name !== 'instanceFade') geometry.setAttribute(name, a);
      geometry.setIndex(old.index);
      geometry.setAttribute('instanceFade', grown.fades);
      geometry.boundingSphere = old.boundingSphere;
      disposeWrapper(old, ['instanceFade']);
      b.wrapper = geometry;
      object.geometry = geometry;
    }
  }

  /** The arrays an instanced batch's rows are written into: its grown buffers', or its own. */
  #arrays(b: BatchEntry): { matrices: Float32Array; colors: Float32Array; fades: Float32Array | null } {
    const grown = b.edit?.grown;
    if (grown) return { matrices: grown.matrices.array as Float32Array, colors: grown.colors.array as Float32Array, fades: (grown.fades?.array as Float32Array | undefined) ?? null };
    const object = b.object as InstancedMesh;
    return {
      matrices: object.instanceMatrix.array as Float32Array,
      colors: object.instanceColor!.array as Float32Array,
      fades: b.wrapper ? ((b.wrapper.getAttribute('instanceFade') as BufferAttribute).array as Float32Array) : null,
    };
  }

  /** Holding: batch `b`'s edits still to go up, begun if it has none. */
  #edit(b: BatchEntry): BatchEdit {
    if (!b.edit) {
      b.edit = { rows: new Map(), count: null, sphere: null, grown: null };
      this.#edited.add(b);
    }
    return b.edit;
  }

  /** Immediate mode publishes once per attribute at the end of a rows command. */
  readonly #dirty: BatchEdit['rows'] = new Map();

  #rows(span: Span): number {
    const words = this.#u32([span[0], span[1]]);
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const n = words.length / ROW_WORDS;
    // Each instanced batch grows once for all its rows here, not row by row.
    const highest = new Map<BatchEntry, number>();
    for (let at = 0; at < words.length; at += ROW_WORDS) {
      const b = this.#batches.get(words[at])!;
      if (b.kind === 'instanced') highest.set(b, Math.max(highest.get(b) ?? 0, words[at + 1]));
    }
    for (const [b, row] of highest) this.#reserve(b, row + 1);
    for (let r = 0; r < n; r++) {
      const at = r * ROW_WORDS;
      const b = this.#batches.get(words[at])!;
      const row = words[at + 1];
      if (b.kind !== 'instanced') {
        // One instance: its matrix is the object's, so three.js sorts and culls it there; the
        // instance stays at the identity, with its first joint.
        const { elements } = b.object.matrix.fromArray(floats, at + 2);
        if (b.skinned) {
          ONE_POSED[3] = elements[3];
          elements[3] = 0;
          this.#writeAttribute(b, b.object.instanceMatrix, 0, ONE_POSED, 0);
        }
        this.#write(b, 0, floats, at, false);
        continue;
      }
      this.#write(b, row, floats, at, true);
    }
    if (this.#dirty.size) {
      publish(changes(this.#dirty));
      this.#dirty.clear();
    }
    return n;
  }

  /** Row `row`'s matrix (unless `matrix` is false: a batch of one), tint and fade. */
  #write(b: BatchEntry, row: number, floats: Float32Array, at: number, matrix: boolean): void {
    const object = b.object as InstancedMesh;
    const grown = b.edit?.grown;
    if (matrix) this.#writeAttribute(b, grown?.matrices ?? object.instanceMatrix, row, floats, at + 2);
    this.#writeAttribute(b, grown?.colors ?? object.instanceColor!, row, floats, at + 18);
    if (b.wrapper) {
      const fade = grown?.fades ?? (b.wrapper.getAttribute('instanceFade') as InstancedBufferAttribute);
      this.#writeAttribute(b, fade, row, floats, at + 21);
    }
  }

  #writeAttribute(b: BatchEntry, attribute: InstancedBufferAttribute, row: number, floats: Float32Array, at: number): void {
    const width = attribute.itemSize;
    const array = attribute.array;
    const start = row * width;
    for (let i = 0; i < width; i++) {
      if (array[start + i] === floats[at + i]) continue;
      for (; i < width; i++) array[start + i] = floats[at + i];
      // New arrays go up whole on first use, including a new fade on a reused mesh.
      if (this.#renderer && !this.#uploaded.has(attribute)) return;
      const dirty = this.#renderer ? this.#edit(b).rows : this.#dirty;
      const rows = dirty.get(attribute);
      if (rows) rows.push(row);
      else dirty.set(attribute, [row]);
      return;
    }
  }

  #count(c: Extract<MirrorCommand, { op: 'count' }>): void {
    const b = this.#batches.get(c.id)!;
    this.#reserve(b, c.count);
    if (c.posed) b.object.userData.posedSphere = new Sphere(new Vector3(c.posed[0], c.posed[1], c.posed[2]), c.posed[3]);
    const sphere = new Sphere(new Vector3(c.sphere[0], c.sphere[1], c.sphere[2]), c.sphere[3]);
    if (this.#renderer) {
      // With the rows it counts.
      const edit = this.#edit(b);
      edit.count = c.count;
      edit.sphere = sphere;
      return;
    }
    b.object.count = c.count;
    b.object.boundingSphere = sphere;
  }

  /**
   * Keeps a dropped batch's object for a later batch of its kind (#571), with its instance
   * buffers and vertex arrays: disposing it makes three walk every geometry's vertex arrays
   * (`releaseStatesOfObject`), and Lighting's shadow culling rebuild its stand-ins. Past
   * `SPARE_OBJECTS` of a kind it is disposed.
   */
  #spare(b: BatchEntry): void {
    const { object } = b;
    const spares = this.#sparesOf(b);
    // An unpublished edit can leave CPU data ahead of the GPU. Reusing that buffer
    // would make an identical first row look clean.
    if (b.edit?.rows.size || spares.length >= SPARE_OBJECTS) {
      object.dispose();
      return;
    }
    // Nothing of the world but its buffers: its geometry and material go back with their entries.
    object.geometry = UPLOAD_EMPTY;
    object.material = UPLOAD_HIDDEN;
    object.count = 0;
    object.boundingSphere = null;
    object.userData = {};
    spares.push({ object, mesh: b.mesh });
  }

  /**
   * A spare object for new batch `b`: the last one of its kind that drew its mesh (its
   * vertex arrays fit), else the last kept. A single's instance stays at the identity (its rows
   * write only the tint and fade); an instanced one's rows write all its instances.
   */
  #spareObject(b: BatchEntry): InstancedMesh | null {
    const spares = this.#sparesOf(b);
    if (spares.length === 0) return null;
    let i = spares.findLastIndex((s) => s.mesh === b.mesh);
    if (i < 0) i = spares.length - 1;
    return spares.splice(i, 1)[0].object;
  }

  #sparesOf(b: BatchEntry): { object: InstancedMesh; mesh: number }[] {
    const kind = b.skinned ? `skinned ${b.kind}` : b.kind;
    let spares = this.#spares.get(kind);
    if (!spares) this.#spares.set(kind, (spares = []));
    return spares;
  }

  #dropBatch(id: number): void {
    const b = this.#batches.get(id);
    if (!b) return;
    this.#batches.delete(id);
    this.#waiting.delete(b);
    this.#edited.delete(b);
    b.object.removeFromParent();
    if (b.drawing) {
      b.drawing.drawers--;
      this.#releaseMaterial(b.drawing);
    }
    this.#spare(b);
    if (b.wrapper) disposeWrapper(b.wrapper, ['instanceFade']);
    for (const m of b.uses) this.#meshes.get(m)?.batches.delete(b);
    this.#materials.get(b.material)?.batches.delete(b);
  }
}

const IDENTITY = new Matrix4().elements;
/** A skinned batch of one's row: the identity with its first joint. */
const ONE_POSED = new Float32Array(IDENTITY);

/** `scene_json`'s output: render-engine's `Scene` as `Lighting`'s fields. */
export interface MirrorScene {
  camera: { eye: [number, number, number]; target: [number, number, number]; up: [number, number, number]; fovY: number; near: number };
  ev100: number;
  shadowFilter: Lighting['shadowFilter'];
  tonemapping: Lighting['tonemapping'];
  clearColor: Lighting['clearColor'];
  sun: Lighting['sun'];
  minCasterTexels: number;
  cascadeUpdateIntervals: number[];
  moon: Lighting['moon'];
  sky: Lighting['sky'];
  pointLights: Lighting['pointLights'];
  spotLights: Lighting['spotLights'];
  shadowMapSize: number;
  pointShadowMapSize: number;
  ambient: Lighting['ambient'];
  environment: { intensity: number } | null;
  fog: Lighting['fog'];
  time: number;
}

/**
 * Sets `lighting` to render-engine's `scene` (`render_engine::mirror::scene_json`): exposure, tone
 * mapping, shadow filter, clear colour, sun and cascades, moon, sky, lights, ambient light, fog
 * and time. The shadow map sizes are `Lighting`'s constructor options (`sceneLightingOptions`);
 * the environment map's cube maps are the page's (`loadCubemap`): a scene with one keeps
 * `lighting.environment`'s maps at the scene's intensity, one without clears it.
 */
export function applyScene(lighting: Lighting, scene: MirrorScene | string): MirrorScene {
  const s: MirrorScene = typeof scene === 'string' ? JSON.parse(scene) : scene;
  lighting.ev100 = s.ev100;
  lighting.shadowFilter = s.shadowFilter;
  lighting.tonemapping = s.tonemapping;
  lighting.clearColor = s.clearColor;
  lighting.sun = s.sun;
  lighting.minCasterTexels = s.minCasterTexels;
  lighting.cascadeUpdateIntervals = s.cascadeUpdateIntervals;
  lighting.moon = s.moon;
  lighting.sky = s.sky;
  lighting.pointLights = s.pointLights;
  lighting.spotLights = s.spotLights;
  lighting.ambient = s.ambient;
  lighting.fog = s.fog;
  lighting.time = s.time;
  if (!s.environment) lighting.environment = null;
  else if (lighting.environment) lighting.environment = { ...lighting.environment, intensity: s.environment.intensity };
  return s;
}

/**
 * Sets `lighting` to render-engine's view settings (`ViewSettings`, as `World::mirror_frame`
 * sends them): `wind`, `waterEffects`, `heightFog`, `cloudShadows`, `colorGrading` and
 * `debandDither`. The grass view is the grass field's (`WorldMirror.prepare`); a quality profile
 * resolved in Rust (`ResolvedQuality::apply_view`) has limited them already.
 */
export function applyView(lighting: Lighting, view: MirrorView): void {
  lighting.wind = view.wind;
  lighting.waterEffects = view.waterEffects;
  lighting.heightFog = view.heightFog;
  lighting.cloudShadows = view.cloudShadows;
  lighting.colorGrading = view.colorGrading;
  lighting.debandDither = view.debandDither;
}

/** `Lighting`'s constructor options for `scene`'s shadow maps. */
export function sceneLightingOptions(scene: MirrorScene): { shadowMapSize: number; pointShadowMapSize: number } {
  return { shadowMapSize: scene.shadowMapSize, pointShadowMapSize: scene.pointShadowMapSize };
}

/**
 * Where `sceneCamera` puts the far plane (metres). The engine has none, and Three.js needs one; its
 * own default of 2000 m would cut off what the wgpu lane draws (#690).
 */
const FAR = 100_000;

/**
 * Points `camera` as `scene`'s camera looks (eye, target, up, vertical field of view, near plane), at
 * `aspect`, with a far plane beyond any scene. A page with its own camera skips it.
 */
export function sceneCamera(camera: PerspectiveCamera, scene: MirrorScene, aspect = camera.aspect): PerspectiveCamera {
  const c = scene.camera;
  camera.fov = (c.fovY * 180) / Math.PI;
  camera.near = c.near;
  camera.far = FAR;
  camera.aspect = aspect;
  camera.position.set(...c.eye);
  camera.up.set(...c.up);
  camera.lookAt(...c.target);
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
  return camera;
}
