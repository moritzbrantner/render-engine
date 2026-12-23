// Grass that reacts to objects on WebGL 2 (render-engine `grass/trample.rs`, #590): the trample
// map, a toroidal window of push (x, z), crush (m above the ground) and age (s) per texel around
// the eye, stamped by the interactors every frame and read by the blades' vertex stage
// (`grassVertex`). After Jahrmann and Wimmer, "Responsive Real-Time Grass Rendering for General 3D
// Scenes" (I3D 2017): a sphere pushes a blade's tip out of it and a recovery force stands it up
// again; since blades keep no state from frame to frame, the state lives in the map (Horizon
// Zero Dawn's and the many interactive-grass tutorials' top-down render target, faded each frame).
//
// render-engine stamps it in a compute pass; here a fullscreen triangle renders the next map from
// the last into a half-float render target (two, ping-ponged), which WebGL 2 does with
// `EXT_color_buffer_float`; the blades fetch it in their vertex shader (vertex texture fetch).
// The contacts (`trampleContacts`), the window (`trampleWindow`) and the stamp are render-engine's
// `grass::{trample_contacts, TrampleWindow, trample_stamp_texel}`, checked against its committed
// reference (`tests/fixtures/grass/trample.json`).

import {
  BufferAttribute,
  BufferGeometry,
  GLSL3,
  HalfFloatType,
  LinearFilter,
  Mesh,
  NearestFilter,
  OrthographicCamera,
  RawShaderMaterial,
  RepeatWrapping,
  RGBAFormat,
  Scene,
  Texture,
  Vector4,
  WebGLRenderTarget,
} from 'three';
import type { WebGLRenderer } from 'three';

/** The most interactors a frame stamps (render-engine `MAX_GRASS_INTERACTORS`). */
export const MAX_GRASS_INTERACTORS = 16;
/** The age (s) of an untouched texel (`TRAMPLE_REST_AGE`). */
export const TRAMPLE_REST_AGE = 32;
/** The step ages advance in (s, `TRAMPLE_AGE_STEP`): exact in half floats up to the rest age. */
export const TRAMPLE_AGE_STEP = 1 / 32;
/** The crush (m) of an untouched texel (`TRAMPLE_REST_CRUSH`). */
export const TRAMPLE_REST_CRUSH = 8;
/** The longest recovery (s) a species may have (`MAX_TRAMPLE_RECOVERY`). */
export const MAX_TRAMPLE_RECOVERY = 30;
/** A texel touched again within this age (s) keeps the deeper crush (`TRAMPLE_MERGE_AGE`). */
export const TRAMPLE_MERGE_AGE = 1;

/**
 * Something moving through the grass (render-engine `GrassInteractor`): a sphere (`end` left out
 * or equal to `start`) or a capsule from `start` to `end`, of `radius`, in world space (m).
 */
export interface GrassInteractor {
  start: readonly [number, number, number];
  end?: readonly [number, number, number];
  radius: number;
}

/** The trample map's window (render-engine `TrampleWindow`): its first texel (texels from world 0), texels per side and a texel's side (m). */
export interface TrampleWindow {
  originX: number;
  originZ: number;
  texels: number;
  texel: number;
}

/** The window of `texels` texels over `extent` metres around `eye` (`TrampleWindow::around`). */
export function trampleWindow(eye: ArrayLike<number>, extent: number, texels: number): TrampleWindow {
  const texel = Math.fround(extent / texels);
  const half = Math.trunc(texels / 2);
  return {
    originX: Math.floor(Math.fround(eye[0] / texel)) - half,
    originZ: Math.floor(Math.fround(eye[2] / texel)) - half,
    texels,
    texel,
  };
}

/** The ground at (x, z): its height and slope (dy/dx, dy/dz), or null where no tile is. */
export type TrampleGround = (x: number, z: number) => readonly [number, number, number] | null;

/**
 * The frame's contacts (render-engine `grass::trample_contacts`): of `interactors`, those over
 * grass that reach below `tallest` metres above it and whose footprint meets `window`, nearest
 * `eye` first, at most 16, as the stamp's rows (three vec4s each: start and radius; end and the
 * ground's height; the plane's point x, z and slope).
 */
export function trampleContacts(
  interactors: readonly GrassInteractor[],
  ground: TrampleGround,
  eye: ArrayLike<number>,
  window: TrampleWindow,
  tallest: number,
): Float32Array[] {
  const lo = [window.originX * window.texel, window.originZ * window.texel];
  const extent = window.texel * window.texels;
  const hi = [lo[0] + extent, lo[1] + extent];
  const out: { d: number; rows: Float32Array }[] = [];
  for (const i of interactors) {
    const a = i.start;
    const b = i.end ?? i.start;
    const r = i.radius;
    if (!(r > 0) || ![...a, ...b].every(Number.isFinite)) continue;
    const low = b[1] < a[1] ? b : a;
    const g = ground(low[0], low[2]);
    if (!g) continue;
    const min = [Math.min(a[0], b[0]) - r, Math.min(a[2], b[2]) - r];
    const max = [Math.max(a[0], b[0]) + r, Math.max(a[2], b[2]) + r];
    if (max[0] < lo[0] || max[1] < lo[1] || min[0] > hi[0] || min[1] > hi[1]) continue;
    const reach = Math.abs(g[1]) * (max[0] - min[0]) + Math.abs(g[2]) * (max[1] - min[1]);
    if (low[1] - r - g[0] - reach > tallest) continue;
    const c = [0.5 * (a[0] + b[0]) - eye[0], 0.5 * (a[1] + b[1]) - eye[1], 0.5 * (a[2] + b[2]) - eye[2]];
    const rows = new Float32Array([a[0], a[1], a[2], r, b[0], b[1], b[2], g[0], low[0], low[2], g[1], g[2]]);
    out.push({ d: c[0] * c[0] + c[1] * c[1] + c[2] * c[2], rows });
  }
  out.sort((x, y) => x.d - y.d);
  return out.slice(0, MAX_GRASS_INTERACTORS).map((c) => c.rows);
}

/**
 * The trample map's clock (render-engine `TrampleClock`): whole age steps of the scene's time
 * since the last frame, the rest carried (a clock going back advances nothing; a jump at most the
 * rest age).
 */
export class TrampleClock {
  last: number | null = null;
  carry = 0;

  advance(time: number): number {
    const dt = this.last === null ? 0 : time - this.last;
    this.last = time;
    this.carry = Math.min(this.carry + Math.max(dt, 0), TRAMPLE_REST_AGE);
    const steps = Math.floor(this.carry / TRAMPLE_AGE_STEP);
    this.carry -= steps * TRAMPLE_AGE_STEP;
    return steps * TRAMPLE_AGE_STEP;
  }
}

// The stamp (render-engine `grass_trample.wgsl`): one fragment per texel. Slot (x, y) is the
// fragment's pixel; world texel w = origin + (slot − origin) mod n.
const stampVertex = /* glsl */ `
in vec3 position;
void main() {
    gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const stampFragment = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D previousMap;
// xy: this frame's window's first texel; zw: the frame before's.
uniform vec4 window;
// x: texels per side, y: interactors, z: 1 when no texel is kept (the map is new).
uniform vec4 counts;
// x: a texel's side (m), y: the ages' advance this frame (s).
uniform vec4 stepInfo;
uniform vec4 interactors[${3 * MAX_GRASS_INTERACTORS}];
out vec4 texelOut;

float trampleWrap(float a, float n) {
    return a - n * floor(a / n);
}

void main() {
    float n = counts.x;
    vec2 slot = floor(gl_FragCoord.xy);
    vec2 origin = window.xy;
    vec2 w = origin + vec2(trampleWrap(slot.x - origin.x, n), trampleWrap(slot.y - origin.y, n));
    vec4 texel = vec4(0.0, 0.0, ${TRAMPLE_REST_CRUSH.toFixed(1)}, ${TRAMPLE_REST_AGE.toFixed(1)});
    vec2 before = window.zw;
    if (counts.z < 0.5 && all(greaterThanEqual(w, before)) && all(lessThan(w, before + vec2(n)))) {
        texel = texelFetch(previousMap, ivec2(slot), 0);
        texel.w = min(texel.w + stepInfo.y, ${TRAMPLE_REST_AGE.toFixed(1)});
    }
    vec2 p = (w + 0.5) * stepInfo.x;
    float best = ${TRAMPLE_REST_CRUSH.toFixed(1)};
    vec2 push = vec2(0.0);
    bool hit = false;
    int count = int(counts.y + 0.5);
    for (int k = 0; k < ${MAX_GRASS_INTERACTORS}; k++) {
        if (k >= count) {
            break;
        }
        vec4 a = interactors[3 * k];
        vec4 b = interactors[3 * k + 1];
        vec4 g = interactors[3 * k + 2];
        // The axis' point nearest p on the ground plane (an upright axis' lower end).
        vec3 axis = b.xyz - a.xyz;
        float along = dot(axis.xz, axis.xz);
        float t = b.y < a.y ? 1.0 : 0.0;
        if (along > 1e-8) {
            t = clamp(dot(p - a.xz, axis.xz) / along, 0.0, 1.0);
        }
        vec3 c = a.xyz + axis * t;
        vec2 off = p - c.xz;
        float d2 = dot(off, off);
        float r2 = a.w * a.w;
        if (d2 >= r2) {
            continue;
        }
        float bottom = c.y - sqrt(r2 - d2);
        float ground = b.w + dot(g.zw, p - g.xy);
        float crush = max(bottom - ground, 0.0);
        if (crush < best) {
            best = crush;
            push = d2 > 1e-8 ? off / sqrt(d2) : vec2(0.0);
            hit = true;
        }
    }
    if (hit) {
        if (texel.w < ${TRAMPLE_MERGE_AGE.toFixed(1)} && texel.z <= best) {
            texel.w = 0.0;
        } else {
            texel = vec4(push, best, 0.0);
        }
    }
    texelOut = texel;
}
`;

function mapTarget(texels: number): WebGLRenderTarget {
  const target = new WebGLRenderTarget(texels, texels, {
    type: HalfFloatType,
    format: RGBAFormat,
    depthBuffer: false,
    stencilBuffer: false,
    generateMipmaps: false,
    // World texels wrap onto the map: it repeats, filtered as render-engine samples it.
    wrapS: RepeatWrapping,
    wrapT: RepeatWrapping,
    minFilter: LinearFilter,
    magFilter: LinearFilter,
  });
  return target;
}

/**
 * One view's trample map (render-engine's per-viewport `TrampleFrame`): two half-float maps of
 * the window, the next stamped from the last each `step`. A `GrassField` makes one with the first
 * interactor over its grass and drops it once every trail has recovered.
 */
/**
 * The stamp's program and the triangle it draws: a field keeps one for its life, so a trail that
 * fades and a later contact compile nothing (#595).
 */
export class TrampleStamp {
  readonly material = new RawShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: stampVertex,
    fragmentShader: stampFragment,
    uniforms: {
      previousMap: { value: null as Texture | null },
      window: { value: new Vector4() },
      counts: { value: new Vector4() },
      stepInfo: { value: new Vector4() },
      interactors: { value: Array.from({ length: 3 * MAX_GRASS_INTERACTORS }, () => new Vector4()) },
    },
    depthTest: false,
    depthWrite: false,
  });
  #scene = new Scene();
  #camera = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  #mesh: Mesh;

  constructor() {
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
    this.#mesh = new Mesh(geometry, this.material);
    this.#mesh.frustumCulled = false;
    this.#scene.add(this.#mesh);
  }

  /** Draws the stamp into `target`. */
  render(renderer: WebGLRenderer, target: WebGLRenderTarget): void {
    this.#into(renderer, target, () => renderer.render(this.#scene, this.#camera));
  }

  /** Starts compiling its program as `render` draws it (a program depends on its target's kind). */
  compile(renderer: WebGLRenderer): void {
    const target = mapTarget(1);
    this.#into(renderer, target, () => renderer.compile(this.#scene, this.#camera));
    target.dispose();
  }

  #into(renderer: WebGLRenderer, target: WebGLRenderTarget, draw: () => void): void {
    const before = renderer.getRenderTarget();
    const autoClear = renderer.autoClear;
    renderer.autoClear = false;
    renderer.setRenderTarget(target);
    draw();
    renderer.setRenderTarget(before);
    renderer.autoClear = autoClear;
  }

  dispose(): void {
    this.material.dispose();
    this.#mesh.geometry.dispose();
  }
}

export class GrassTrample {
  readonly texels: number;
  readonly extent: number;
  readonly targets: [WebGLRenderTarget, WebGLRenderTarget];
  readonly clock = new TrampleClock();
  /** The map the last step wrote, which the blades read. */
  current = 1;
  /** The window the map written last holds. */
  window: TrampleWindow | null = null;
  /** Seconds since anything touched the grass. */
  sinceContact = 0;
  /** Its owner's (a `GrassField`'s), which disposes it. */
  readonly #stamp: TrampleStamp;
  #rows = new Float32Array(12 * MAX_GRASS_INTERACTORS);

  constructor(texels: number, extent: number, stamp: TrampleStamp) {
    this.texels = texels;
    this.extent = extent;
    this.targets = [mapTarget(texels), mapTarget(texels)];
    this.#stamp = stamp;
  }

  /** The map the blades read. */
  get texture(): Texture {
    return this.targets[this.current].texture;
  }

  /**
   * One frame: the window moved to `window`, the clock to `time`, the next map stamped by
   * `contacts` (`trampleContacts`' rows) from the last; returns the advance (s).
   */
  step(renderer: WebGLRenderer, window: TrampleWindow, contacts: readonly Float32Array[], time: number): number {
    const advance = this.clock.advance(time);
    this.sinceContact = contacts.length > 0 ? 0 : this.sinceContact + advance;
    const read = this.current;
    const write = 1 - read;
    const u = this.#stamp.material.uniforms;
    const before = this.window;
    u.previousMap.value = this.targets[read].texture;
    u.window.value.set(window.originX, window.originZ, before?.originX ?? 0, before?.originZ ?? 0);
    u.counts.value.set(window.texels, contacts.length, before ? 0 : 1, 0);
    u.stepInfo.value.set(window.texel, advance, 0, 0);
    this.#rows.fill(0);
    contacts.forEach((rows, k) => this.#rows.set(rows, 12 * k));
    u.interactors.value.forEach((v: Vector4, k: number) => v.fromArray(this.#rows, 4 * k));
    this.#stamp.render(renderer, this.targets[write]);
    this.current = write;
    this.window = window;
    return advance;
  }

  dispose(): void {
    for (const t of this.targets) t.dispose();
    this.#stamp.material.uniforms.previousMap.value = null;
  }
}

/** A map that is never read: what the blades bind while no trample map is. */
export function noTrampleMap(): Texture {
  const t = new Texture();
  t.magFilter = NearestFilter;
  t.minFilter = NearestFilter;
  return t;
}
