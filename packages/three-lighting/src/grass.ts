// Procedural grass on WebGL 2 (render-engine `grass`, #298; here #304). render-engine places its
// blades every frame in a compute pass (`grass_place.wgsl`); WebGL 2 has none, so this port splits
// that work in two:
//
// - On the CPU, per 8 m square of each tile (render-engine's `TilePart`), the part of the
//   placement that does not depend on the eye (grass-place.js): the same lattice, ranks, coverage,
//   edge noise, clumps, heights, facing, lean, tone and dryness as `grass::place`, bit for bit
//   where it decides which cell a blade belongs to. A square keeps the candidates whose share is
//   at most its cached threshold, sorted by share; since a threshold keeps a sorted prefix, the
//   square draws the prefix its nearest point can keep this frame, and extends its cache (by the
//   candidates between the old and a new threshold, appended in order) only when the camera comes
//   close enough to need more: it never re-places what it has. The bands are placed in a small
//   pool of module workers (grass-worker.js, #333), nearest squares and those ahead first, and
//   come back as transferable arrays the main thread appends and uploads; where workers are
//   unavailable, on the main thread within a time budget per update.
// - On the GPU, per blade vertex, the rest of `grass_place.wgsl` (the threshold at the blade's
//   own distance, growing in, the far fade, width compensation, the wind's bend from the gust
//   field, the near-to-far morph) and all of `grass.wgsl`: the Bezier blade, edge-on turn, rounded
//   normals, colour, and the lighting of `litRadiance` once per vertex with one sun-shadow lookup
//   shared by the transmitted lobe, then the fog. Fragments only interpolate.
//
// A `GrassField` is a three.js Group of instanced meshes, a square's blades over one or a few pages
// that never grow: 15 vertices a blade within `lodDistance`, 7 beyond. Pages come in powers of two,
// share the blade's index and positions, and keep their buffers for reuse when a square lets go of
// them (#571). `Lighting` lights it like a
// LitMaterial (it receives the sun's shadow and casts none, as render-engine's).
//
// Its scatter (render-engine `grass::scatter`, #368; here #369) splits the same way: the workers
// place each square's plants beside its blades (scatter-place.js: cell, coverage, drift,
// lushness, placement and tint), kept in share order on the CPU; each update keeps those its
// distance keeps (fade, level, cross-fade), culls them and writes their instances into an
// InstancedMesh per species, level and part, drawn through the kit's LitMaterials.

import type { BufferGeometry, Camera, IUniform, Material, Texture, WebGLRenderer } from 'three';
import {
  BufferAttribute,
  BufferGeometry as Geometry,
  DynamicDrawUsage,
  DoubleSide,
  Frustum,
  GLSL3,
  Group,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  InstancedMesh,
  Matrix4,
  Mesh,
  ShaderMaterial,
  Sphere,
  Vector3,
  Vector4,
  WebGLCoordinateSystem,
} from 'three';
import {
  boxDistance,
  bladeShare,
  boxIn,
  Candidates,
  clamp,
  grassDistanceDensity,
  groundAt,
  GrassView,
  HEIGHT_RANGE,
  MAX_GRASS_SPECIES,
  packCandidates,
  placeSquare,
  resolveTile,
  speciesParams,
  squareMemo,
  tileParts,
} from './grass-place.js';
import type {
  GrassSpeciesParams,
  GrassTile,
  GrassViewParams,
  PlaceCursor,
  PlacedBand,
  ResolvedTile,
  SpeciesParams,
  SquareMemo,
  TilePart,
} from './grass-place.js';
import type { GrassWorkerReply, GrassWorkerRequest, PlaceSquare } from './grass-worker.js';
import {
  fadeDraws,
  lushGrass,
  MAX_SCATTER_LEVELS,
  MAX_SCATTER_PARTS,
  MAX_SCATTER_SPECIES,
  P_COVER,
  P_MATRIX,
  P_RANK,
  P_SHARE,
  P_SPECIES,
  P_TINT,
  placePlantBand,
  PLANT_FIELDS,
  plantDraws,
  Plants,
  scatterParams,
  scatterReach,
  scatterShare,
} from './scatter-place.js';
import type { PlacedPlants, PlantDraw, ScatterParams, ScatterSpeciesParams } from './scatter-place.js';
import { litLighting, litMaterialUniforms, litPrelude, NO_LOCAL_LIGHTS } from './shaders.js';
import { windGustShader } from './wind.js';
import { GrassTrample, MAX_TRAMPLE_RECOVERY, noTrampleMap, TRAMPLE_AGE_STEP, trampleContacts, TrampleStamp, trampleWindow } from './grass-trample.js';
import type { GrassInteractor } from './grass-trample.js';

export {
  GRASS_LEVELS,
  GrassSpecies,
  GrassView,
  grassDistanceDensity,
  grassGroundColor,
  MAX_GRASS_SPECIES,
  placeGrass,
} from './grass-place.js';
export type { GrassBlade, GrassSpeciesParams, GrassTile, GrassViewParams } from './grass-place.js';
export { MAX_SCATTER_LEVELS, MAX_SCATTER_PARTS, MAX_SCATTER_SPECIES, placeScatter, SCATTER_CHANNELS, ScatterSpecies } from './scatter-place.js';
export type { ScatterLevelLike, ScatterPlant, ScatterSpeciesParams } from './scatter-place.js';
export { GrassTrample, MAX_GRASS_INTERACTORS, TRAMPLE_AGE_STEP, TRAMPLE_REST_AGE, TRAMPLE_REST_CRUSH, trampleContacts, TrampleStamp, trampleWindow } from './grass-trample.js';
export type { GrassInteractor, TrampleWindow } from './grass-trample.js';

/** What a `GrassField.update` did. */
export interface GrassWork {
  /** Squares (8 m) in the frustum and within the view's distance. */
  squares: number;
  /** Squares drawn. */
  drawn: number;
  /** Blade instances drawn, near (15 vertices) and far (7); the shader drops those not kept. */
  blades: { near: number; far: number };
  /** Candidates placed (on the workers: appended), and tested, this update. */
  placed: number;
  tested: number;
  /** Squares in view still short of the blades their nearest point keeps (waiting or being placed). */
  pending: number;
  /** Blades kept by all squares. */
  cached: number;
  /** Workers placing the blades (0: the main thread does, within `budgetMs`), and their jobs in flight. */
  workers: number;
  jobs: number;
  /** Main-thread milliseconds of the update, and of its placing (or appending the workers' blades). */
  ms: number;
  placeMs: number;
  /**
   * The share of its blades each list keeps over its cap (twice `GrassView.maxBlades` drawn): 1
   * under it; below, the list thins evenly and widens its blades, as a lower `density` would.
   */
  thin: { near: number; far: number };
  /** The scatter (#369). */
  scatter: ScatterWork;
  /** The blades' pages (#571). */
  pages: PageWork;
}

/**
 * A `GrassField`'s blade pages after an update (#571). A page squares let go of keeps its buffers
 * for the next page of its size, so a field streaming along creates few.
 */
export interface PageWork {
  /** Pages the squares hold, and those kept for reuse. */
  live: number;
  free: number;
  /** Pages this update created (each three buffers the next render creates: none for a reused one). */
  created: number;
  /**
   * Bytes of the pages' buffers this update appended blades to: what the next render uploads (a
   * new page's whole buffers, a reused one's appended blades), or `WorldMirror.prepare` before it.
   */
  uploadBytes: number;
}

/** What a `GrassField.update` did with the scatter (#369). */
export interface ScatterWork {
  /** Squares (8 m) in the frustum and within the scatter's reach, and those still short of plants. */
  squares: number;
  pending: number;
  /** Plants kept by all squares, and those this frame draws (inside the frustum, kept at their distance). */
  cached: number;
  plants: number;
  /** Instances drawn: a plant's parts, twice while it cross-fades between levels. */
  instances: number;
  /** The share of its plants the scatter keeps over its cap (`GrassView.maxScatter`), 1 under it. */
  thin: number;
  /** Whether this update wrote the instances again (the eye, the view or the plants changed). */
  rebuilt: boolean;
}

/** A part of a scatter level (#369): a kit primitive, drawn at every placement of its level. */
export interface ScatterPart {
  geometry: BufferGeometry;
  /**
   * A `LitMaterial` with `instanceFade: true` (each placement dithers in and out, #277): opaque,
   * masked or alpha-to-coverage, with any translucency, card fade or wind.
   */
  material: Material;
}

/** A level of detail of a scatter species (render-engine `ScatterLevel`): its parts and switch distance (m). */
export interface ScatterLevel {
  parts: readonly ScatterPart[];
  /** A plant nearer than this draws this level, else the next; they cross-fade over its last tenth. */
  distance: number;
}

/** A `GrassField`'s options. */
export interface GrassFieldOptions {
  species?: readonly Partial<GrassSpeciesParams>[];
  view?: GrassViewParams;
  /** Main-thread milliseconds each `update` may spend placing (without workers) or appending blades; 4. */
  budgetMs?: number;
  /** Module workers placing the blades: by default a quarter of the cores, 1 to 4; 0 places them on the main thread. */
  workers?: number;
  /** Small meshes scattered through the grass (#369, `setScatter`); none by default. */
  scatter?: readonly ScatterSpeciesParams<ScatterLevel>[];
}

/** The uniforms a field's two materials share. */
export interface GrassUniforms {
  grassSpecies: { value: Vector4[] };
  grassView: { value: Vector4 };
  grassPlanes: { value: Vector4[] };
  grassPixel: { value: number };
  reflectance: { value: number };
  /** The trample map (#590) the blades read, its window (corner x, z, side, 1 while read) and per species the trail's tint and recovery. */
  grassTrampleMap: { value: Texture };
  grassTrampleWindow: { value: Vector4 };
  grassTrampleSpecies: { value: Vector4[] };
}

/** A field's material: lit by `Lighting` like a LitMaterial. */
type GrassMaterial = ShaderMaterial & { usesLighting?: boolean; isGrassMaterial?: boolean };

/**
 * A page of a square's blades: an instanced mesh over arrays that never grow. Its geometry shares
 * the field's blade index and positions; its blades' attributes are its own.
 */
interface Page {
  first: number;
  count: number;
  capacity: number;
  root: Float32Array;
  data: Uint32Array;
  wind: Uint32Array;
  mesh: Mesh<InstancedBufferGeometry, ShaderMaterial>;
  attributes: InstancedBufferAttribute[];
  /** Whether its buffers went up (three created them): appending then uploads only the blades appended. */
  live: boolean;
  /** Bytes of its buffers this update's appends upload. */
  pending: number;
}

/** A placement worker and its jobs in flight. */
interface Slot {
  worker: Worker;
  busy: number;
}

/** A square's band in a worker's job. */
interface JobSquare {
  square: Placeable;
  epoch: number;
  from: number;
  to: number;
}

/** A job in flight on a worker. */
interface Job {
  squares: JobSquare[];
  slot: Slot;
  cancelled: boolean;
}

/** A band a worker placed, waiting to be appended. */
interface Received {
  square: Placeable;
  epoch: number;
  to: number;
  band: PlacedBand | PlacedPlants;
}

/** The main thread's placing job. */
interface MainJob {
  square: Square;
  target: number;
  k: number;
  at: PlaceCursor;
}

// ------------------------------------------------------------------------------------ shaders
// The blade vertex: grass_place.wgsl's shaping for this frame, then grass.wgsl's blade, lit by
// litLighting with this vertex's values as its inputs.
export const grassVertex: string = /* glsl */ `
${litPrelude}
// litLighting's inputs, per blade vertex.
vec3 vWorld;
vec3 vNormal;
vec2 vUv;
vec4 vTangent;
vec4 vColor;
float vHasTangents;
vec4 grassClip;
#define LIT_FRAG_COORD grassClip.xy
${litMaterialUniforms}
// Every blade transmits (Bevy's diffuse transmission through 4 mm and a forward scatter towards
// the sun, #274) its species' share, and shares one sun-shadow lookup with the transmitted lobe.
#define LIT_TRANSLUCENCY
#define LIT_GIVEN_SUN_SHADOW
vec4 translucency;
float litSunShadow;
// The cloud shadows' share of the sun (#374), looked up once per vertex for the sheen too.
float litSunClouds;
${litLighting}
${windGustShader}

in vec4 grassRoot;
in uvec4 grassData;
in uint grassWind;
// Per species, five vec4s: curvature, width, stiffness, variation; root colour + translucency;
// tip colour + root occlusion; dry colour + perceptual roughness; tallest blade, dryness, broad
// blades (#341). MAX_GRASS_SPECIES of them (#591).
uniform vec4 grassSpecies[40];
// GrassView: near, distance, density, lod distance.
uniform vec4 grassView;
// The camera's frustum, inside where dot(xyz, p) + w >= 0.
uniform vec4 grassPlanes[6];
// A pixel's width per metre of distance.
uniform float grassPixel;
// The share this list keeps over its cap (GrassField.update), 1 under it.
uniform float grassThin;
// Grass that reacts to objects (#590, grass-trample.js): the trample map (push x, z, crush m
// above the ground, age s per texel, toroidal around the eye), its window (x, z of its corner,
// its side, 1 while read) and per species the trail's tint (rgb) and recovery (s).
// Only in the trample variant (GRASS_TRAMPLE), drawn while a map is read: the plain one is the
// blade as it was.
#ifdef GRASS_TRAMPLE
uniform highp sampler2D grassTrampleMap;
uniform vec4 grassTrampleWindow;
uniform vec4 grassTrampleSpecies[${MAX_GRASS_SPECIES}];
#endif
out vec3 vRadiance;
#ifdef GRASS_TAA
// Temporal anti-aliasing (#360, taa.js): the frame before's time (x) and eye; this vertex's world
// position now and the frame before.
uniform vec4 taaFrame;
uniform vec3 taaPreviousEye;
out vec3 vGrassWorld;
out vec3 vGrassPreviousWorld;
#endif

const float GRASS_TAU = 6.283185307179586;
// grass.wgsl's volume tricks (#341).
const float GRASS_CANOPY_OCCLUSION = 2.4;
const float GRASS_CANOPY_SUN = 1.3;
const float GRASS_DRY_BLADES = 0.15;
const float GRASS_DOME = 1.4;
const float GRASS_SHEEN = 1.0;
const float GRASS_SHEEN_SHARPNESS = 10.0;

// The sun's light arriving at p: its colour through the sky's transmittance and the share of its
// disc above the horizon (grass.wgsl's grass_sun_at).
vec3 grassSunAt(vec3 p, vec3 L) {
    vec3 color = sunColor;
    if (atmosphere.z > 0.5) {
        vec3 P = atmosphereClampToSurface((worldToAtmosphere * vec4(p, 1.0)).xyz);
        float r = length(P);
        float mu = dot(L, normalize(P));
        color *= atmosphereTransmittanceAt(r, mu) * visibleSunRatio(r, mu, disks.x);
    }
    return color;
}

vec3 grassBezier(vec3 p0, vec3 p1, vec3 p2, float t) {
    float s = 1.0 - t;
    return s * s * p0 + 2.0 * s * t * p1 + t * t * p2;
}

float grassWidth(float t) {
    return (1.0 - pow(t, 1.8)) * (1.0 - 0.25 * t);
}

bool grassInFrustum(vec3 centre, float radius) {
    for (int i = 0; i < 6; i++) {
        if (dot(grassPlanes[i].xyz, centre) + grassPlanes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

// The blade's tilt at time (s): its own lean and the wind's bend (#273: the gust field at the
// root, in gust, and each blade's own sway and flick), stored as render-engine stores it (f16).
vec2 grassTilt(vec3 root, vec2 facing, float leanAngle0, float stiffness, float time, out float gust) {
    vec2 tilt = facing * leanAngle0;
    gust = 0.0;
    if (windFrame.z > 0.0) {
        float ux = (float(grassWind & 1023u) + 0.5) / 1024.0;
        float bx = (float((grassWind >> 10u) & 2047u) + 0.5) / 2048.0;
        float bz = (float(grassWind >> 21u) + 0.5) / 2048.0;
        gust = windGustAt(root.xz, time);
        float strength = windFrame.z * (1.0 + windFrame.w * gust);
        float phase = (bz + ux) * GRASS_TAU;
        float sway = 0.75 + 0.25 * sin(time * 1.3 * (0.8 + 0.4 * bz) + phase);
        float flick = 0.08 * sin(time * (3.1 + 1.7 * bx) + 2.3 * phase);
        float bend = strength * (0.55 * sway + flick) / max(stiffness, 0.05);
        tilt += windFrame.xy * min(bend, 1.2);
    }
    return unpackHalf2x16(packHalf2x16(tilt));
}

#ifdef GRASS_TRAMPLE
// render-engine grass::TrampleBend: the push's direction, the lean it lays the blade at, how much
// that takes over from the blade's own tilt and how flat the blade lies.
struct GrassTrample {
    vec2 dir;
    float lean;
    float weight;
    float laid;
};

// grass.wgsl's grass_trample_at (Jahrmann and Wimmer's sphere collision and recovery): laid at
// acos(crush / h) from upright while fresh, rising as its age nears its species' recovery; pushed
// away from the interactor's axis, along its own facing where the pushes cancel. Nothing outside
// the window.
GrassTrample grassTrampleAt(vec3 root, float h, vec2 facing, int species) {
    GrassTrample out_;
    out_.dir = facing;
    out_.lean = 0.0;
    out_.weight = 0.0;
    out_.laid = 0.0;
    vec4 v = grassTrampleWindow;
    float n = float(textureSize(grassTrampleMap, 0).x);
    vec2 local = (root.xz - v.xy) / v.z;
    if (any(lessThan(local, vec2(1.0 / n))) || any(greaterThan(local, vec2(1.0 - 1.0 / n)))) {
        return out_;
    }
    // World coordinates wrap onto the map (it repeats): texel w is in slot w mod n.
    vec4 s = textureLod(grassTrampleMap, root.xz / v.z, 0.0);
    float recovery = grassTrampleSpecies[species].w;
    float rise = smoothstep(0.0, recovery, s.w);
    float lean = acos(clamp(max(s.z, 0.0) / max(h, 1e-3), 0.0, 1.0)) * (1.0 - rise);
    if (lean <= 0.0) {
        return out_;
    }
    vec2 push = s.xy;
    vec2 dir = push + facing * (1.0 - clamp(4.0 * length(push), 0.0, 1.0));
    if (dot(dir, dir) > 1e-8) {
        out_.dir = normalize(dir);
    }
    out_.lean = lean;
    out_.weight = smoothstep(0.0, 0.6, lean);
    out_.laid = lean / (0.5 * PI);
    return out_;
}

// grass.wgsl's grass_trample_tilt: the blade's tilt bent towards the push.
vec2 grassTrampleTilt(vec2 tilt, GrassTrample tr) {
    if (tr.weight <= 0.0) {
        return tilt;
    }
    return mix(tilt, tr.dir * tr.lean, tr.weight);
}
#endif

// A blade vertex (grass.wgsl's grass_shape): its position, its spine's point and tangent, the
// blade's side, how far up and across.
struct GrassShape {
    vec3 world;
    vec3 spine;
    vec3 tangent;
    vec3 side;
    float t;
    float across;
};

// Vertex vertex of a blade at root, h tall and w wide, facing facing (normalised),
// tilted by tilt, seen from eye.
GrassShape grassShape(vec3 root, float h, float w, vec2 facing, vec2 tilt, float curvature, float morph, vec3 eye, int vertex) {
    // Blades seen edge-on turn their plane a little to the camera; the lean keeps its direction.
    vec3 toEye = eye - root;
    vec2 view = toEye.xz;
    if (dot(view, view) < 1e-8) {
        view = facing;
    }
    view = normalize(view);
    float facingView = dot(facing, view);
    float edgeOn = 1.0 - abs(facingView);
    vec2 turned = normalize(facing + view * ((facingView >= 0.0 ? 1.0 : -1.0) * 0.6 * edgeOn));
    vec3 side = vec3(-turned.y, 0.0, turned.x);

    // The spine: a quadratic Bezier rising from the root at the base lean and curving over to the
    // tip's, scaled to the blade's length.
    float lean = length(tilt);
    vec2 dir = facing;
    if (lean > 1e-4) {
        dir = tilt / lean;
    }
    float aBase = min(lean, 1.35) * (1.0 - 0.7 * curvature);
    float aTip = min(min(lean, 1.35) * (1.0 + 0.6 * curvature) + 0.25 * curvature, 1.6);
    vec3 baseDir = vec3(dir.x * sin(aBase), cos(aBase), dir.y * sin(aBase));
    vec3 tipDir = vec3(dir.x * sin(aTip), cos(aTip), dir.y * sin(aTip));
    vec3 p1 = baseDir * (0.5 * h);
    vec3 p2 = p1 + tipDir * (0.5 * h);
    // Jahrmann and Wimmer's length estimate of a quadratic Bezier.
    float estimate = (2.0 * length(p2) + length(p1) + length(p2 - p1)) / 3.0;
    float scale = h / max(estimate, 1e-6);
    p1 = root + p1 * scale;
    p2 = root + p2 * scale;

    float t = 1.0;
    float across = 0.0;
    if (vertex < 2 * GRASS_SEGMENTS) {
        t = float(vertex / 2) / float(GRASS_SEGMENTS);
        across = (vertex & 1) == 1 ? 1.0 : -1.0;
    }
    vec3 spine = grassBezier(root, p1, p2, t);
    float width = grassWidth(t);
#if GRASS_SEGMENTS > 3
    if (morph > 0.0) {
        // Near the switch, the 7-segment blade folds onto the 3-segment one.
        float j = min(floor(t * 3.0), 2.0);
        float s = t * 3.0 - j;
        vec3 a = grassBezier(root, p1, p2, j / 3.0);
        vec3 c = grassBezier(root, p1, p2, (j + 1.0) / 3.0);
        spine = mix(spine, mix(a, c, s), morph);
        width = mix(width, mix(grassWidth(j / 3.0), grassWidth((j + 1.0) / 3.0), s), morph);
    }
#endif
    GrassShape shape;
    shape.world = spine + side * (across * 0.5 * w * width);
    shape.spine = spine;
    shape.tangent = normalize(2.0 * (1.0 - t) * (p1 - root) + 2.0 * t * (p2 - p1));
    shape.side = side;
    shape.t = t;
    shape.across = across;
    return shape;
}

void main() {
    // A blade not kept this frame collapses to a point.
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    vRadiance = vec3(0.0);
    vec3 root = grassRoot.xyz;
    // The share's sign bit is the species' third (#591, packBlade).
    float share = abs(grassRoot.w);
    vec2 coverHeight = unpackUnorm2x16(grassData.x);
    uint traits = grassData.w;
    int si = int((traits & 3u) | ((floatBitsToUint(grassRoot.w) >> 31u) << 2u));
    vec4 sp0 = grassSpecies[si * 5];
    vec4 sp1 = grassSpecies[si * 5 + 1];
    vec4 sp2 = grassSpecies[si * 5 + 2];
    vec4 sp3 = grassSpecies[si * 5 + 3];
    vec4 sp4 = grassSpecies[si * 5 + 4];

    // grass_place.wgsl: kept at its own distance (its rank at most the threshold, coverage ×
    // tuft × the distance's share of blades: its share at most the distance's), grown in as its
    // rank nears the threshold, shrunk into the ground over the far fade, widened as the
    // neighbours thin out.
    float d = length(root - cameraPosition);
    float near = max(grassView.x, 0.01);
    float falloff = d > near ? (near / d) * (near / d) : 1.0;
    float fade = 1.0 - smoothstep(0.75 * grassView.y, grassView.y, d);
    float density = clamp(grassView.z, 0.0, 1.0) * grassThin;
    float kept = falloff * fade * density;
    if (share > kept) {
        return;
    }
    // Outside the frustum with its full height (grass_place.wgsl's test).
    float full = coverHeight.y * ${HEIGHT_RANGE.toFixed(1)};
    if (!grassInFrustum(root + vec3(0.0, 0.5 * full, 0.0), 0.6 * full + 0.05)) {
        return;
    }
    float grow = smoothstep(0.0, 1.0, (kept - share) / max(0.25 * kept, 1e-12));
    float height = full * grow * mix(0.35, 1.0, fade);
    if (height < 0.004) {
        return;
    }
    // A quarter wider up close (#341); never narrower than about a pixel at the blade's distance.
    float widen = 1.0 + 0.25 * (1.0 - smoothstep(0.25 * grassView.x, grassView.x, d));
    float bladeWidth = max(sp0.y * widen * min(inversesqrt(max(falloff * density, 0.04)), 5.0), 1.2 * grassPixel * d);
    vec2 facing = unpackSnorm2x16(grassData.y);
    float leanAngle0 = float(traits >> 22u) / 1023.0 * PI;
    float gust;
    vec2 tilt = grassTilt(root, facing, leanAngle0, sp0.z, windGust.z, gust);
    float lod = grassView.w;
    // Stored as render-engine stores them: f16 height, width and tilt (grassTilt), 5-bit morph
    // and gust.
    vec2 size = unpackHalf2x16(packHalf2x16(vec2(height, bladeWidth)));
    float morph = float(uint(smoothstep(0.75 * lod, lod, d) * 31.0) & 31u) / 31.0;
    gust = float(uint(gust * 31.0) & 31u) / 31.0;
    float tone = float((traits >> 2u) & 127u) / 127.0;
    float bladeValue = float((traits >> 9u) & 127u) / 127.0;
    float dryness = float((traits >> 16u) & 63u) / 63.0;

    // grass.wgsl's blade. The canopy it stands in (#341, canopyWord): the share of blades the
    // ground keeps there, its clump's top and how far out in the clump.
    uint canopy = grassData.x & 0xffffu;
    float cover = float(canopy & 63u) / 63.0;
    float canopyTop = float((canopy >> 6u) & 63u) / 63.0 * 1.6 * sp4.x;
    float clumpEdge = float((canopy >> 12u) & 15u) / 15.0;
    // A few blades grow broad, a few dry: by the blade's own value, uniform.
    bool broad = bladeValue < sp4.z;
    bool dryBlade = bladeValue > 1.0 - GRASS_DRY_BLADES * sp4.y;
    float h = size.x;
    float w = size.y;
    if (broad) {
        w *= 2.2;
        h *= 0.8;
    }
    facing = normalize(facing);
#ifdef GRASS_TRAMPLE
    // Pushed and flattened by what moves through the grass (#590).
    GrassTrample trample;
    trample.weight = 0.0;
    trample.laid = 0.0;
    if (grassTrampleWindow.w > 0.5) {
        trample = grassTrampleAt(root, h, facing, si);
        tilt = grassTrampleTilt(tilt, trample);
    }
#endif
    vec2 gxz = unpackSnorm2x16(grassData.z);
    vec3 ground = vec3(gxz.x, sqrt(max(1.0 - dot(gxz, gxz), 0.0)), gxz.y);
    vec3 toEye = cameraPosition - root;
    float distance = length(toEye);
    int vertex = int(position.x + 0.5);
    GrassShape shape = grassShape(root, h, w, facing, tilt, sp0.x, morph, cameraPosition, vertex);
    vec3 world = shape.world;
    vec3 spine = shape.spine;
    vec3 tangent = shape.tangent;
    vec3 side = shape.side;
    float t = shape.t;
    float across = shape.across;
#ifdef GRASS_TAA
    // Under temporal anti-aliasing (#360): where this vertex was the frame before, the blade bent
    // by the wind at that frame's time and turned to that frame's eye (render-engine's previous tilt).
    float previousGust;
    vec2 previousTilt = grassTilt(root, unpackSnorm2x16(grassData.y), leanAngle0, sp0.z, taaFrame.x, previousGust);
    vGrassWorld = world;
#ifdef GRASS_TRAMPLE
    previousTilt = grassTrampleTilt(previousTilt, trample);
#endif
    vGrassPreviousWorld = grassShape(root, h, w, facing, previousTilt, sp0.x, morph, taaPreviousEye, vertex).world;
#endif
    // Rounded across the blade: the normal turns towards each edge.
    vec3 flatNormal = normalize(cross(tangent, side));
    vec3 normal = normalize(flatNormal + side * (0.45 * across));

    // The canopy (#341): how deep inside it this vertex is and how dense it is there; ambient
    // occlusion and the sun's light through the canopy above.
    float top = max(canopyTop * mix(0.35, 1.0, fade), 0.005);
    // Far off a blade takes its mean depth (its tip's, a third of the way down): no sub-pixel
    // contrast to shimmer.
    float farBlade = smoothstep(grassView.x, 3.0 * grassView.x, distance);
    float tipDepth = clamp(1.0 - h / top, 0.0, 1.0);
    float depth = mix(clamp(1.0 - (spine.y - root.y) / top, 0.0, 1.0), mix(tipDepth, 1.0, 0.35), farBlade);
#ifdef GRASS_TRAMPLE
    if (trample.laid > 0.0) {
        // Laid grass has no canopy over it: its neighbours lie flat too (#590).
        depth *= 1.0 - trample.laid;
    }
#endif
    float canopyDensity = sp2.w * cover;
    float occlusion = exp(-GRASS_CANOPY_OCCLUSION * canopyDensity * depth);
    vec3 toSun = directionToLight;
    float sunThrough = exp(-GRASS_CANOPY_SUN * canopyDensity * depth / max(toSun.y, 0.15));

    // Colour: root to tip, sunlit tips yellow-green; the tone from yellow-green to deep green and
    // the blade's own brightness (fading with distance); dry patches and a few dry blades; broad
    // blades a little darker; a gust brightens.
    float variation = sp0.w;
    float nearShare = 1.0 - smoothstep(grassView.x, 3.0 * grassView.x, distance);
    vec3 green = mix(sp1.rgb, sp2.rgb, pow(t, 0.8));
    float sunlitTip = smoothstep(0.55, 1.0, t) * (1.0 - depth);
    green = mix(green, sp2.rgb * vec3(1.45, 1.25, 0.7), 0.45 * sunlitTip);
    vec3 hue = mix(vec3(1.2, 1.06, 0.6), vec3(0.85, 1.0, 1.15), tone);
    green *= mix(vec3(1.0), hue, variation);
    float brightness = 1.0 + variation * (1.2 * (tone - 0.5) + 0.35 * nearShare * (bladeValue - 0.5));
    vec3 dry = mix(sp3.rgb * 0.6, sp3.rgb, t);
    // Single dry and broad blades fade into their neighbours' colour with distance.
    float bladeScale = 1.0 - smoothstep(grassView.x, 3.0 * grassView.x, distance);
    float dryShare = dryBlade ? max(dryness, 0.85 * bladeScale) : dryness;
    vec3 color = mix(green, dry, dryShare) * brightness;
    if (broad) {
        color *= mix(vec3(1.0), vec3(0.8, 0.86, 0.9), bladeScale);
    }
    float gusting = gust * windFrame.z;
    color *= 1.0 + 0.35 * gusting;
#ifdef GRASS_TRAMPLE
    if (trample.laid > 0.0) {
        // The trail's tint (#590), by how flat the blade lies.
        color *= mix(vec3(1.0), grassTrampleSpecies[si].rgb, trample.laid);
    }
#endif

    // The face towards the camera; up close a third of the canopy's normal, all of it towards the
    // view's distance, so far grass shades as the terrain beyond it. Near, the canopy is each
    // clump's dome (#341), its normal turning outwards towards the clump's edge.
    vec3 V = normalize(cameraPosition - world);
    vec3 bladeNormal = dot(flatNormal, V) < 0.0 ? -normal : normal;
    float dome = (1.0 - smoothstep(0.5 * grassView.x, 2.5 * grassView.x, distance)) * GRASS_DOME * sqrt(clumpEdge);
    vec3 canopyNormal = normalize(ground + vec3(facing.x, 0.0, facing.y) * dome);
    float upShare = mix(0.35, 1.0, smoothstep(grassView.x, 0.6 * grassView.y, distance));
    vec3 N = normalize(mix(bladeNormal, canopyNormal, upShare));
    MaterialSample m;
    m.baseColor = vec4(color, 1.0);
    m.emissive = vec3(0.0);
    m.metallic = 0.0;
    m.perceptualRoughness = sp3.w;
    m.diffuseOcclusion = occlusion;
    m.Nt = vec3(0.0, 0.0, 1.0);
    m.Nw = vec3(0.0);
    translucency = vec4(sp1.w, 0.004, 1.5, 6.0);
    litSunShadow = sunThrough;
    if (hasSun > 0.5 && sunShadows > 0.5) {
        litSunShadow *= sunShadow(world, ground);
    }
    litSunClouds = 1.0;
    float sheenLight = litSunShadow;
    if (hasSun > 0.5 && cloudShadowsOn()) {
        litSunClouds = cloudShadow(world);
        sheenLight *= litSunClouds;
    }
    vec4 clip = projectionMatrix * viewMatrix * vec4(world, 1.0);
    grassClip = clip;
    vWorld = world;
    vNormal = N;
    vec3 radiance = litRadiance(N, N, m);
    if (hasSun > 0.5) {
        // The sun's sheen along the blades (#341): a Kajiya–Kay highlight on the blade's
        // tangent, on the upper blade, broader with distance; gusts sweep it over the field.
        // Far off it turns to an upright blade's, smooth over the field (not the ground's normal,
        // whose lattice cells and creases would show).
        float farSheen = smoothstep(0.25 * grassView.x, 1.5 * grassView.x, distance);
        vec3 sheenTangent = normalize(mix(tangent, vec3(0.0, 1.0, 0.0), farSheen));
        vec3 H = normalize(toSun + V);
        float along = dot(sheenTangent, H);
        float sharp = mix(GRASS_SHEEN_SHARPNESS, 4.0, farSheen);
        float lobe = pow(clamp(1.0 - along * along, 0.0, 1.0), 0.5 * sharp);
        float litFace = mix(clamp(0.5 + 0.5 * dot(bladeNormal, toSun), 0.0, 1.0), 1.0, farSheen);
        float upper = mix(smoothstep(0.35, 1.0, t), 0.5, farSheen);
        float sheen = GRASS_SHEEN * (1.0 - sp3.w) * lobe * litFace * upper * (1.0 + 1.5 * gusting) * sheenLight;
        vec3 tint = mix(vec3(1.0), sp2.rgb / max(max(sp2.g, sp2.r), 1e-3), 0.7);
        radiance += exposure * grassSunAt(world, toSun) * tint * (sheen / PI);
    }
    if (fogOn()) {
        radiance = applyFog(radiance, world);
    }
    vRadiance = radiance;
    gl_Position = clip;
}
`;

export const grassFragment: string = /* glsl */ `
in vec3 vRadiance;
layout(location = 0) out highp vec4 fragColor;
#ifdef GRASS_TAA
// The blade's motion vector into the main pass's second target (render-engine motion.wgsl's
// grass_fs): (clip − previous clip) · (0.5, −0.5) through the unjittered views.
in vec3 vGrassWorld;
in vec3 vGrassPreviousWorld;
uniform mat4 taaClipFromWorld;
uniform mat4 taaPreviousClipFromWorld;
layout(location = 1) out highp vec4 grassMotion;
#endif
void main() {
    fragColor = vec4(vRadiance, 1.0);
#ifdef GRASS_TAA
    vec4 clip = taaClipFromWorld * vec4(vGrassWorld, 1.0);
    vec4 previous = taaPreviousClipFromWorld * vec4(vGrassPreviousWorld, 1.0);
    grassMotion = vec4((clip.xy / clip.w - previous.xy / previous.w) * vec2(0.5, -0.5), 0.0, 0.0);
#endif
}
`;

// A near blade (7 segments, 15 vertices) then a far one (3, 7) as triangle lists from their
// strips; each vertex's index in its blade in position.x.
const NEAR_VERTICES = 15;
const FAR_VERTICES = 7;
const strip = (n: number) => Array.from({ length: n - 2 }, (_, k) => [k, k + 1, k + 2]).flat();
const BLADE_INDICES = new Uint16Array([...strip(NEAR_VERTICES), ...strip(FAR_VERTICES)]);
const NEAR_INDICES = (NEAR_VERTICES - 2) * 3;
const FAR_INDICES = (FAR_VERTICES - 2) * 3;
const BLADE_POSITIONS = new Float32Array(Array.from({ length: NEAR_VERTICES }, (_, i) => [i, 0, 0]).flat());

// A page's geometry with one blade of zeros, for `GrassField.warmUps`: compiled with, never uploaded.
const WARM_BLADE = (() => {
  const g = new InstancedBufferGeometry();
  g.setIndex(new BufferAttribute(BLADE_INDICES, 1));
  g.setAttribute('position', new BufferAttribute(BLADE_POSITIONS, 3));
  g.setAttribute('grassRoot', new InstancedBufferAttribute(new Float32Array(4), 4));
  g.setAttribute('grassData', new InstancedBufferAttribute(new Uint32Array(4), 4));
  g.setAttribute('grassWind', new InstancedBufferAttribute(new Uint32Array(1), 1));
  g.instanceCount = 1;
  g.boundingSphere = new Sphere(new Vector3(), 1);
  return g;
})();

// `trampled`: the trample variant (#590, GRASS_TRAMPLE), drawn while the field reads a trample map.
function grassMaterial(segments: number, uniforms: { [uniform: string]: IUniform }, trampled = false): ShaderMaterial {
  const m: GrassMaterial = new ShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: grassVertex,
    fragmentShader: grassFragment,
    uniforms,
    defines: { ...NO_LOCAL_LIGHTS, GRASS_SEGMENTS: segments, ...(trampled ? { GRASS_TRAMPLE: 1 } : {}) },
    side: DoubleSide,
  });
  // Lighting gives it the frame's uniforms and light-count defines, as a LitMaterial; it casts
  // no shadow.
  m.usesLighting = true;
  m.isGrassMaterial = true;
  m.toneMapped = false;
  return m;
}

// ------------------------------------------------------------------------------------ the field

// Blades drawn per blade `GrassView.maxBlades` counts (kept ones): see `update`.
const INSTANCES_PER_BLADE = 2;
// The most blades a worker's job places (about 15 ms of V8): a near square fills in over a few
// jobs, as a coarser thinning of itself, and a job of a square that left the view ends soon.
const WORKER_BAND = 8192;
// Jobs each worker holds: one running, one waiting, so it never idles while the main thread is
// busy with a frame.
const WORKER_DEPTH = 2;
// The most squares a job places a band of.
const WORKER_SQUARES = 16;
// The fewest blades a square's page has room for. Pages come in powers of two from it, so a page a
// square lets go of fits a later one (#571).
const MIN_PAGE = 1024;
// Bytes a blade's attributes hold: grassRoot and grassData 16 each, grassWind 4.
const BLADE_BYTES = 36;
// The most blades the pages squares let go of keep for reuse, with their buffers (#571; 18 MiB of
// them on the GPU and as much on the CPU). Past it a page let go of is freed.
const FREE_PAGE_BLADES = 1 << 19;
// How much a square ahead (in the camera's heading) counts as nearer: its distance × (1 − this).
const AHEAD = 0.3;

/** How many placement workers a field starts by default: a quarter of the cores, 1 to 4. */
function defaultWorkers() {
  const cores = globalThis.navigator?.hardwareConcurrency ?? 4;
  return Math.min(4, Math.max(1, Math.floor(cores / 4)));
}

/** One 8 m square of a tile: its cached candidates, sorted by share, and their instanced mesh. */
class Square {
  declare readonly kind: 'blades';
  declare tile: ResolvedTile;
  declare part: TilePart;
  declare tileId: number;
  declare index: number;
  declare cached: number;
  declare placing: number;
  declare job: number;
  declare bands: number;
  declare epoch: number;
  declare count: number;
  declare pages: Page[];
  declare memo: (SquareMemo | undefined)[];
  declare seen: number;
  declare grows: boolean;
  declare perRank: number;
  declare nearest: number;
  declare threshold: number;
  declare priority: number;
  declare drawn: number;

  constructor(tile: ResolvedTile, id: number, part: TilePart, index: number) {
    this.kind = 'blades';
    this.tile = tile;
    this.part = part;
    // The tile's handle and its part: the workers key the square by both (`partKey`).
    this.tileId = id;
    this.index = index;
    // Every candidate with share ≤ `cached` is in its arrays (-1: none yet; a share may be 0), and
    // every one with share ≤ `placing` in them or on its way (a job in flight, a band received).
    this.cached = -1;
    this.placing = -1;
    // Its job in flight (0: none), bands received and not yet appended, and how often it was
    // freed (a band placed before is dropped).
    this.job = 0;
    this.bands = 0;
    this.epoch = 0;
    // Its blades, in share order, over pages that never grow: `{ first, count, capacity, root,
    // data, wind, mesh }`, each an instanced mesh of its own (see `#reserve`).
    this.count = 0;
    this.pages = [];
    this.memo = [];
    this.seen = 0;
    // Whether a species of the field grows on it and its candidates per unit of share at full
    // coverage; this update's nearest distance, threshold and place in the queue.
    this.grows = false;
    this.perRank = 0;
    this.nearest = 0;
    this.threshold = 0;
    this.priority = 0;
    this.drawn = 0;
  }
}

/**
 * One 8 m square of a tile's scatter (#369): its cached plants (`PLANT_FIELDS` floats each, kept
 * on the CPU), sorted by share, and the same placing state as a `Square`'s blades.
 */
class PlantSquare {
  readonly kind = 'plants' as const;
  declare tile: ResolvedTile;
  declare part: TilePart;
  declare tileId: number;
  declare index: number;
  cached = -1;
  placing = -1;
  job = 0;
  bands = 0;
  epoch = 0;
  count = 0;
  data = new Float32Array(0);
  seen = 0;
  grows = false;
  perRank = 0;
  nearest = 0;
  threshold = 0;
  priority = 0;

  constructor(tile: ResolvedTile, id: number, part: TilePart, index: number) {
    this.tile = tile;
    this.part = part;
    this.tileId = id;
    this.index = index;
  }
}

/** A square of blades or of the scatter's plants: what the workers place. */
type Placeable = Square | PlantSquare;

/**
 * A scatter draw list (#369): a level of a species, its instances (model matrix, tint, dither
 * fade) shared by an InstancedMesh per part.
 */
interface ScatterList {
  species: number;
  level: number;
  capacity: number;
  count: number;
  matrices: InstancedBufferAttribute;
  colors: InstancedBufferAttribute;
  fades: InstancedBufferAttribute;
  meshes: InstancedMesh[];
}

// The fewest instances a scatter list has room for.
const MIN_LIST = 256;

const byPriority = (a: Placeable, b: Placeable) => a.priority - b.priority;

/**
 * Procedural grass (render-engine `World::set_grass_species`, `World::add_grass_tile`,
 * `Viewport::set_grass`; #298, #304): blades placed from the consumer's tiles of heights and
 * per-species coverage, drawn and lit by `Lighting` like a LitMaterial, bent by `lighting.wind`.
 * Add it to the scene, give it species and tiles (in world coordinates: the field's own transform
 * is ignored), and call `update(camera, height)` each frame before `lighting.render`.
 */
export class GrassField extends Group {
  declare readonly isGrassField: true;
  /** How far and how dense (`GrassView`-shaped); may change between frames. */
  declare view: GrassViewParams;
  /** Main-thread milliseconds each `update` may spend placing or appending blades (at least one square). */
  declare budgetMs: number;
  /** Frames a square out of view keeps its blades before they are freed. */
  declare keepFrames: number;
  /** What the last `update` did. */
  declare work: GrassWork;
  /**
   * Bytes of uploads a frame may make (#571), of which `uploadSpent` are spent before `update`:
   * the update appends blades while what the next render uploads for them fits in the rest. When
   * nothing is spent, one band goes even beyond it, alone. `WorldMirror.prepare` sets both from
   * its upload budget; unlimited by default.
   */
  declare uploadBudget: number;
  declare uploadSpent: number;
  declare readonly uniforms: GrassUniforms;
  declare readonly nearMaterial: ShaderMaterial;
  declare readonly farMaterial: ShaderMaterial;
  /** Their trample variants (#590), drawn while the field reads a trample map (`stamp`). */
  declare readonly nearTrampleMaterial: ShaderMaterial;
  declare readonly farTrampleMaterial: ShaderMaterial;

  /**
   * @param {{ species?: object[], view?: object, budgetMs?: number, workers?: number }} options
   * `species` (up to `MAX_GRASS_SPECIES`, eight, `GrassSpecies`-shaped), `view` (`GrassView.HIGH` by default),
   * `workers`, how many module workers place the blades (by default a quarter of the cores, 1 to
   * 4; 0 places them on the main thread, as where workers are unavailable), and `budgetMs`, the
   * main-thread time each `update` may spend placing blades (without workers) or appending the
   * workers' (squares come in nearest and ahead first; the rest wait).
   */
  constructor({ species = [], view = GrassView.HIGH, budgetMs = 4, workers = defaultWorkers(), scatter = [] }: GrassFieldOptions = {}) {
    super();
    this.isGrassField = true;
    /** How far and how dense (`GrassView`-shaped); may change between frames. */
    this.view = view;
    /** Main-thread milliseconds each `update` may spend placing or appending blades (at least one square). */
    this.budgetMs = budgetMs;
    /** Frames a square out of view keeps its blades before they are freed. */
    this.keepFrames = 120;
    /**
     * What the last `update` did: `squares` in view, `drawn` squares drawn, `blades` (near and
     * far instances drawn, kept or collapsed by the shader), `placed` candidates placed (appended)
     * and `tested` candidates tested, `pending` squares in view still short of blades, `cached`
     * blades kept in all squares, `workers` placing (0: on the main thread) and their `jobs` in
     * flight, its main-thread milliseconds (`ms`, of which `placeMs` placing or appending) and the
     * scatter's (`scatter`, #369).
     */
    this.work = emptyWork();
    this.uploadBudget = Infinity;
    this.uploadSpent = 0;
    this.#bladePositions.onUpload(() => (this.#bladeLive = true));
    this.uniforms = {
      grassSpecies: { value: Array.from({ length: 5 * MAX_GRASS_SPECIES }, () => new Vector4()) },
      grassView: { value: new Vector4() },
      grassPlanes: { value: Array.from({ length: 6 }, () => new Vector4()) },
      grassPixel: { value: 0 },
      // Every blade's reflectance (render-engine's 0.35).
      reflectance: { value: 0.35 },
      // No trample map until something tramples (#590): the blades read none.
      grassTrampleMap: { value: noTrampleMap() },
      grassTrampleWindow: { value: new Vector4() },
      grassTrampleSpecies: { value: Array.from({ length: MAX_GRASS_SPECIES }, () => new Vector4()) },
    };
    // Each list thins on its own over its cap (`update`): its own `grassThin`, shared with its
    // trample variant (#590).
    const nearThin = { value: 1 };
    const farThin = { value: 1 };
    this.nearMaterial = grassMaterial(7, { ...this.uniforms, grassThin: nearThin });
    this.farMaterial = grassMaterial(3, { ...this.uniforms, grassThin: farThin });
    this.nearTrampleMaterial = grassMaterial(7, { ...this.uniforms, grassThin: nearThin }, true);
    this.farTrampleMaterial = grassMaterial(3, { ...this.uniforms, grassThin: farThin }, true);
    this.#workerCount = Math.max(0, Math.floor(workers));
    this.#species = [];
    this.#rawSpecies = [];
    this.#tiles = new Map();
    this.#next = 1;
    this.#frame = 0;
    // The scatter's instanced meshes, drawn where the instances say (the field's own transform is ignored).
    this.#plantGroup = new Group();
    this.#plantGroup.matrixAutoUpdate = false;
    this.#plantGroup.matrixWorldAutoUpdate = false;
    this.#plantGroup.name = 'scatter';
    this.setSpecies(species);
    this.setScatter(scatter);
  }

  #species: SpeciesParams[];
  // Grass that reacts to objects (#590): the interactors (`setInteractors`), the trample map while
  // anything tramples or a trail is fresh, the species' tallest blade and longest recovery, and
  // whether the context renders to half floats (checked with the first map).
  #interactors: GrassInteractor[] = [];
  #trample: GrassTrample | null = null;
  #stamp = new TrampleStamp();
  #tallest = 0;
  #recovery = TRAMPLE_AGE_STEP;
  #trampleSupported: boolean | null = null;
  #trampleWarned = false;
  #ground = new Float64Array(8);
  #rawSpecies: GrassSpeciesParams[];
  #tiles: Map<number, { t: ResolvedTile; squares: Square[]; plants: PlantSquare[] }>;
  #next: number;
  #frame: number;
  // The main thread's placing (without workers): the square being placed, the candidates it
  // placed so far, and how many candidates this update tested.
  #job: MainJob | null = null;
  #candidates = new Candidates();
  #tested = 0;
  // The workers: requested, then null (not started), their slots (`{ worker, busy }`) or false (the
  // main thread places); jobs in flight by id; bands received, to append in order; the squares in
  // view by priority (the queue the workers take from between updates); `settled` promises.
  #workerCount: number;
  #pool: Slot[] | false | null = null;
  #jobs = new Map<number, Job>();
  #nextJob = 1;
  #received: Received[] = [];
  #queue: Placeable[] = [];
  #waiters: (() => void)[] = [];
  #frustum = new Frustum();
  #planes = new Float64Array(24);
  #inView: Square[] = [];
  #clip = new Matrix4();
  #eye = new Vector3();
  #forward = new Vector3();
  #lastEye: number[] | null = null;
  // The blade's index and positions, one buffer each for every page (#571), and whether they went
  // up; the pages squares let go of, by capacity, kept with their buffers for the next of their
  // size, and their blades; the pages squares hold; the pages this update appended to, the bytes
  // their uploads take, and the pages it created.
  #bladeIndex = new BufferAttribute(BLADE_INDICES, 1);
  #bladePositions = new BufferAttribute(BLADE_POSITIONS, 3);
  #bladeLive = false;
  #freePages = new Map<number, Page[]>();
  #freeBlades = 0;
  #livePages = 0;
  #appended = new Set<Page>();
  #appendedBytes = 0;
  #created = 0;
  #disposing = false;
  // The scatter (#369): its species as given and as placed, the grass species its lushness reads,
  // each species' bounds (centre, radius in its mesh frame) and largest scale, the tallest a
  // placement stands, its draw lists by species and level, the squares in view, the plants placed
  // on the main thread, the instances' inputs at their last writing (`#scatterKey`) and a serial
  // bumped whenever any square's plants change.
  #plantGroup: Group;
  #scatterRaw: ScatterSpeciesParams<ScatterLevel>[] = [];
  #scatter: ScatterParams[] = [];
  #lush: GrassSpeciesParams[] = [];
  #bounds: { x: number; y: number; z: number; radius: number; largest: number }[] = [];
  #plantTallest = 0;
  #lists: ScatterList[][] = [];
  #plantsInView: PlantSquare[] = [];
  #plants = new Plants();
  #scatterKey: number[] = [];
  #plantSerial = 0;
  #draw: PlantDraw = { threshold: 0, visibility: 0, level: 0, blend: 0 };
  // Per plant this frame keeps: its square, index, the share of the view's at which it would go
  // (its rank over its threshold) and its rows.
  #keptSquares: PlantSquare[] = [];
  #keptIndices = new Int32Array(1024);
  #keptShares = new Float32Array(1024);
  #keptRows = new Uint8Array(1024);
  // And at the view's share: its level, then its blend and visibility.
  #keptLevels = new Uint8Array(1024);
  #keptDraws = new Float32Array(2048);

  /**
   * The species (up to `MAX_GRASS_SPECIES`, eight, `GrassSpecies`-shaped); every square places its blades again, and its
   * plants (a scatter species may follow a grass species' lush clumps).
   */
  setSpecies(species: readonly Partial<GrassSpeciesParams>[]): void {
    if (species.length > MAX_GRASS_SPECIES) throw new Error(`a grass field has at most ${MAX_GRASS_SPECIES} species`);
    this.#species = species.map((s, i) => speciesParams(s, i));
    this.#rawSpecies = this.#species.map((s) => s.raw);
    this.#lush = lushGrass(this.#rawSpecies);
    const u = this.uniforms.grassSpecies.value;
    u.forEach((v) => v.set(0, 0, 0, 0));
    this.#species.forEach((p, i) => {
      const s = p.raw;
      u[i * 5].set(clamp(s.curvature, 0, 1), s.width, Math.max(s.stiffness, 0.05), clamp(s.variation, 0, 1));
      u[i * 5 + 1].set(...s.rootColor, clamp(s.translucency, 0, 1));
      u[i * 5 + 2].set(...s.tipColor, clamp(s.rootOcclusion, 0, 1));
      u[i * 5 + 3].set(...s.dryColor, clamp(s.perceptualRoughness, 0.089, 1));
      u[i * 5 + 4].set(p.h1, clamp(s.dryness, 0, 1), clamp(s.broadBlades ?? 0, 0, 1), 0);
    });
    // The trail's tint and recovery (#590), and the tallest blade an interactor reaches into
    // (render-engine `GrassSpecies::tallest`).
    const trail = this.uniforms.grassTrampleSpecies.value;
    trail.forEach((v) => v.set(0, 0, 0, 0));
    this.#tallest = 0;
    this.#recovery = TRAMPLE_AGE_STEP;
    this.#species.forEach((p, i) => {
      const s = p.raw;
      const recovery = clamp(s.recovery ?? 4, TRAMPLE_AGE_STEP, MAX_TRAMPLE_RECOVERY);
      trail[i].set(...(s.trailTint ?? [1, 1, 1]), recovery);
      this.#recovery = Math.max(this.#recovery, recovery);
      const tallest = Math.max(s.height[1], s.height[0]) * (1 + 0.4 * clamp(s.clumping, 0, 1)) * (1 + 0.5 * clamp(s.variation, 0, 1));
      this.#tallest = Math.max(this.#tallest, tallest);
    });
    this.#broadcast({ type: 'species', species: this.#rawSpecies });
    // A scatter species following a grass species past the new ones follows none.
    this.#scatter = this.#scatterRaw.map((s, i) => scatterParams(s, i, this.#lush.length));
    for (const tile of this.#tiles.values()) {
      for (const square of tile.squares) {
        this.#release(square);
        this.#measure(square);
      }
      for (const square of tile.plants) this.#release(square);
    }
    // The squares in view place again without waiting for an update.
    this.#dispatch();
  }

  /**
   * The scatter (#369, render-engine `World::set_grass_scatter`): up to 16 species of small kit
   * meshes (`ScatterSpecies`-shaped, each level's `parts` a geometry and a `LitMaterial` made with
   * `instanceFade: true`) placed through the grass on the tiles' `scatter` channels, as
   * render-engine's `grass::scatter` places them, and drawn as instanced meshes per species, level
   * and part. Every square places its plants again. `[]` for none.
   */
  setScatter(species: readonly ScatterSpeciesParams<ScatterLevel>[]): void {
    if (species.length > MAX_SCATTER_SPECIES) throw new Error(`a grass field scatters at most ${MAX_SCATTER_SPECIES} species`);
    for (const s of species) {
      if (s.levels.length < 1 || s.levels.length > MAX_SCATTER_LEVELS) throw new Error(`a scatter species has 1 to ${MAX_SCATTER_LEVELS} levels`);
      for (const level of s.levels) {
        if (level.parts.length > MAX_SCATTER_PARTS) throw new Error(`a scatter level has at most ${MAX_SCATTER_PARTS} parts`);
        for (const { material } of level.parts) {
          const m = material as Material & { isLitMaterial?: boolean; instanceFade?: boolean };
          if (m.isLitMaterial && !m.instanceFade) throw new Error('a scatter part\'s LitMaterial needs `instanceFade: true` (its placements dither in and out)');
        }
      }
    }
    for (const lists of this.#lists) for (const list of lists) disposeList(list);
    this.#plantGroup.clear();
    // A child only while there is a scatter: the blades' pages are the field's other children.
    if (species.length > 0) this.add(this.#plantGroup);
    else this.remove(this.#plantGroup);
    this.#scatterRaw = [...species];
    this.#scatter = species.map((s, i) => scatterParams(s, i, this.#lush.length));
    // Each species' levels' bounding sphere in its mesh frame (render-engine `ScatterStore::set`).
    this.#bounds = species.map((s) => {
      let [x, y, z, radius] = [0, 0, 0, -1];
      for (const level of s.levels) {
        for (const { geometry } of level.parts) {
          if (!geometry.boundingSphere) geometry.computeBoundingSphere();
          const b = geometry.boundingSphere!;
          if (radius < 0) [x, y, z, radius] = [b.center.x, b.center.y, b.center.z, b.radius];
          else {
            // The sphere around both.
            const d = Math.hypot(b.center.x - x, b.center.y - y, b.center.z - z);
            if (d + b.radius <= radius) continue;
            if (d + radius <= b.radius) [x, y, z, radius] = [b.center.x, b.center.y, b.center.z, b.radius];
            else {
              const r = 0.5 * (d + radius + b.radius);
              const k = (r - radius) / d;
              [x, y, z, radius] = [x + (b.center.x - x) * k, y + (b.center.y - y) * k, z + (b.center.z - z) * k, r];
            }
          }
        }
      }
      return { x, y, z, radius: Math.max(radius, 0), largest: Math.max(s.scale[0], s.scale[1]) };
    });
    this.#plantTallest = this.#bounds.reduce((m, b) => Math.max(m, (Math.hypot(b.x, b.y, b.z) + b.radius) * b.largest), 0);
    this.#lists = species.map((s, k) => s.levels.map((level, l) => this.#makeList(k, l, level, MIN_LIST)));
    this.#broadcast({ type: 'scatter', species: species.map((s) => ({ ...s, levels: s.levels.map((l) => l.distance) })) });
    for (const tile of this.#tiles.values()) {
      for (const square of tile.plants) {
        this.#release(square);
        this.#measurePlants(square);
      }
    }
    this.#scatterKey = [];
    this.#dispatch();
  }

  /** A draw list of species `k`'s level `l` with room for `capacity` instances: an InstancedMesh per part. */
  #makeList(k: number, l: number, level: ScatterLevel, capacity: number): ScatterList {
    const matrices = new InstancedBufferAttribute(new Float32Array(capacity * 16), 16).setUsage(DynamicDrawUsage);
    const colors = new InstancedBufferAttribute(new Float32Array(capacity * 3), 3).setUsage(DynamicDrawUsage);
    const fades = new InstancedBufferAttribute(new Float32Array(capacity), 1).setUsage(DynamicDrawUsage);
    const meshes = level.parts.map(({ geometry, material }) => {
      // The part's geometry with the list's fades: its own attributes object over the kit's.
      const g = new Geometry();
      g.setIndex(geometry.index);
      for (const [name, attribute] of Object.entries(geometry.attributes)) g.setAttribute(name, attribute);
      for (const group of geometry.groups) g.addGroup(group.start, group.count, group.materialIndex);
      g.setDrawRange(geometry.drawRange.start, geometry.drawRange.count);
      g.setAttribute('instanceFade', fades);
      const mesh = new InstancedMesh(g, material, 0);
      mesh.instanceMatrix = matrices;
      mesh.instanceColor = colors;
      mesh.count = 0;
      mesh.visible = false;
      mesh.frustumCulled = false;
      mesh.matrixAutoUpdate = false;
      mesh.matrixWorldAutoUpdate = false;
      // render-engine's scatter casts no shadow; a placement stands still (temporal
      // anti-aliasing's motion takes the instance's matrix as the frame before's, taa.js).
      mesh.userData.notShadowCaster = true;
      mesh.userData.stillInstances = true;
      mesh.name = `scatter ${k}.${l}`;
      this.#plantGroup.add(mesh);
      return mesh;
    });
    return { species: k, level: l, capacity, count: 0, matrices, colors, fades, meshes };
  }

  /** Whether a scatter species grows on `square`, and its candidates per unit of share at full coverage. */
  #measurePlants(square: PlantSquare) {
    const p = square.part;
    const area = (p.max[0] - p.min[0]) * (p.max[1] - p.min[1]);
    square.grows = this.#scatter.some((s) => p.maxScatter[s.channel] > 0 && s.coverage > 0);
    square.perRank = this.#scatter.reduce((sum, sp) => sum + ((p.maxScatter[sp.channel] / 255) * sp.coverage * area) / (sp.cell * sp.cell), 0);
  }

  /** Whether a species grows on `square`, and its candidates per unit of share at full coverage. */
  #measure(square: Square) {
    const p = square.part;
    const area = (p.max[0] - p.min[0]) * (p.max[1] - p.min[1]);
    square.grows = this.#species.some((s) => p.maxCoverage[s.index] > 0);
    square.perRank = this.#species.reduce((sum, sp) => sum + ((p.maxCoverage[sp.index] / 255) * area) / (sp.cell * sp.cell), 0);
  }

  /**
   * Adds a tile of ground (`{ origin: [x, z], size, samples, heights, coverage, scatter }`,
   * render-engine `GrassTile`: heights `samples²` world y in metres, rows along +z; coverage
   * four bytes per point on the same or finer grid (see `GrassTile`), `scatter` four bytes per terrain
   * sample, one channel per scatter
   * channel, or none; `split` the terrain's diagonal, `TileSplit`; tiles may differ in `samples`, as
   * a chunk's levels of detail do, #308). Returns its handle for `removeTile`.
   */
  addTile(tile: GrassTile): number {
    const t = resolveTile(tile);
    const handle = this.#next++;
    const parts = tileParts(t);
    const squares = parts.map((part, i) => new Square(t, handle, part, i));
    const plants = parts.map((part, i) => new PlantSquare(t, handle, part, i));
    for (const square of squares) this.#measure(square);
    for (const square of plants) this.#measurePlants(square);
    this.#tiles.set(handle, { t, squares, plants });
    if (this.#pool) for (const slot of this.#pool) this.#sendTile(slot, handle, t);
    return handle;
  }

  /** Removes a tile added by `addTile`, freeing its blades and plants. */
  removeTile(handle: number): void {
    const tile = this.#tiles.get(handle);
    if (!tile) return;
    for (const square of [...tile.squares, ...tile.plants]) {
      this.#release(square);
      // Out of the queue until the next update leaves it out.
      square.seen = 0;
    }
    this.#tiles.delete(handle);
    this.#broadcast({ type: 'removeTile', id: handle });
    this.#checkSettled();
  }

  /**
   * This frame's grass for `camera` (a PerspectiveCamera) drawing `height` pixels high: culls the
   * squares against the frustum and the view's distance, appends the blades the workers placed
   * (or places them itself within `budgetMs`, without workers), queues what the squares in view
   * still need (nearest and ahead first) and sets what each draws.
   */
  update(camera: Camera, height: number): void {
    const start = performance.now();
    const frame = ++this.#frame;
    const view = this.view;
    // What the last update appended went up with the render since.
    for (const page of this.#appended) page.pending = 0;
    this.#appended.clear();
    this.#appendedBytes = 0;
    this.#created = 0;
    camera.updateMatrixWorld();
    const eye = camera.getWorldPosition(this.#eye).toArray();
    this.#clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.#frustum.setFromProjectionMatrix(this.#clip, WebGLCoordinateSystem, camera.reversedDepth);
    const planes = this.#planes;
    this.#frustum.planes.forEach((p, k) => {
      planes.set([p.normal.x, p.normal.y, p.normal.z, p.constant], k * 4);
      this.uniforms.grassPlanes.value[k].set(p.normal.x, p.normal.y, p.normal.z, p.constant);
    });
    this.uniforms.grassView.value.set(view.near, view.distance, view.density, view.lodDistance);
    this.uniforms.grassPixel.value = 2 / (camera.projectionMatrix.elements[5] * Math.max(height, 1));
    // The tallest blade a species can grow: its tallest in the tallest clump of the tallest patch
    // (render-engine's `GrassSpecies::tallest`).
    const tallest = this.#species.reduce((m, s) => Math.max(m, tallestBlade(s.raw)), 0);
    const work = emptyWork();
    const [ex, ey, ez] = eye;
    // The heading on the ground: where the camera went since the last update, else where it looks.
    const forward = camera.getWorldDirection(this.#forward);
    let [hx, hz] = [forward.x, forward.z];
    if (this.#lastEye) {
      const [mx, mz] = [ex - this.#lastEye[0], ez - this.#lastEye[2]];
      if (mx * mx + mz * mz > 1e-4) [hx, hz] = [mx, mz];
    }
    const hl = Math.hypot(hx, hz);
    [hx, hz] = hl > 1e-6 ? [hx / hl, hz / hl] : [0, 0];
    this.#lastEye = eye;
    // Every square in view with what its nearest point keeps; nearest and ahead first.
    const inView = this.#inView;
    inView.length = 0;
    for (const { t, squares } of this.#tiles.values()) {
      const hi = t.hi + tallest + 0.05;
      const tileIn =
        this.#species.length > 0 &&
        boxDistance(t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1], ex, ey, ez) < view.distance &&
        boxIn(planes, t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1]);
      for (const square of squares) {
        let keep = false;
        const p = square.part;
        if (tileIn && square.grows) {
          const top = p.hi + tallest + 0.05;
          const nearest = boxDistance(p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1], ex, ey, ez);
          const threshold = grassDistanceDensity(view, nearest);
          if (nearest < view.distance && threshold > 0 && boxIn(planes, p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1])) {
            const [cx, cz] = [0.5 * (p.min[0] + p.max[0]) - ex, 0.5 * (p.min[1] + p.max[1]) - ez];
            const cl = Math.hypot(cx, cz);
            const ahead = cl > 1e-6 ? (cx * hx + cz * hz) / cl : 0;
            square.nearest = nearest;
            square.threshold = threshold;
            square.priority = nearest * (1 - AHEAD * ahead);
            square.seen = frame;
            inView.push(square);
            keep = true;
          }
        }
        if (!keep) for (const page of square.pages) page.mesh.visible = false;
        if (!keep && square.count > 0 && frame - square.seen > this.keepFrames) this.#release(square);
      }
    }
    inView.sort(byPriority);
    work.squares = inView.length;
    const plantsInView = this.#cullPlants(eye, planes, frame, hx, hz);
    work.scatter.squares = plantsInView.length;
    const lacking = (s: Placeable) => s.placing < s.threshold;
    if (this.#pool === null && this.#workerCount > 0 && (inView.some(lacking) || plantsInView.some(lacking))) this.#startPool();
    const placeStart = performance.now();
    const deadline = placeStart + this.budgetMs;
    if (this.#pool) {
      // Append the bands the workers placed, in order, within the budget; cancel the waiting jobs
      // whose squares all left the view (a running one finishes, and its blades are kept); hand
      // the workers what the squares in view lack, nearest and ahead first.
      this.#append(deadline, work);
      for (const [id, job] of this.#jobs) {
        if (!job.cancelled && job.squares.every((j) => j.square.seen !== frame)) {
          job.cancelled = true;
          job.slot.worker.postMessage({ type: 'cancel', job: id });
        }
      }
      this.#queue = plantsInView.length > 0 ? [...inView, ...plantsInView].sort(byPriority) : inView;
      this.#dispatch();
      work.workers = this.#pool.length;
      work.jobs = this.#jobs.size;
    } else {
      // Place what the nearest squares lack, within the budget: a square's placing may run over
      // several updates, and what it has meanwhile draws on (a coarser thinning of the same
      // blades). Bands the workers placed before they failed come first.
      this.#append(deadline, work);
      if (this.#job && this.#job.square.seen !== frame) this.#job = null;
      for (const s of inView) {
        if (s.cached >= s.threshold && this.#job?.square !== s) continue;
        if (s.bands > 0 || performance.now() > deadline) continue;
        if (!this.#job) {
          // Twice what it needs now, so an approaching camera places again only now and then; but
          // no more blades a job than the budget can place and append in an update (at most the
          // square's candidates of that rank band at its highest coverage), so a near square fills
          // in over a few jobs, as a coarser thinning of itself.
          const room = Math.max(2048, this.budgetMs * 2000);
          const target = Math.min(1, 2 * s.threshold, Math.max(s.cached, 0) + room / Math.max(s.perRank, 1e-9));
          this.#candidates.count = 0;
          this.#job = { square: s, target, k: 0, at: { level: 0, row: null, tested: 0 } };
        }
        if (this.#job.square !== s) continue;
        // Once the uploads' budget is spent, placing waits for the next update (#571).
        if (!this.#fits(1)) break;
        const placed = this.#place(deadline);
        if (placed >= 0) work.placed += placed;
      }
      work.tested += this.#tested;
      this.#tested = 0;
      this.#placePlants(plantsInView, deadline, work);
    }
    work.placeMs = performance.now() - placeStart;
    // What each square draws: the prefix its nearest point keeps, near or far blades.
    let [nearTotal, farTotal] = [0, 0];
    for (const s of inView) {
      s.drawn = drawnCount(s, s.threshold);
      if (s.cached < s.threshold) work.pending++;
      // Far squares let go of what they placed for a nearer camera.
      if (s.cached > 4 * s.threshold && s.job === 0 && s.bands === 0 && this.#job?.square !== s) this.#truncate(s, 2 * s.threshold);
      if (s.nearest < view.lodDistance) nearTotal += s.drawn;
      else farTotal += s.drawn;
    }
    // Over the budget, the list thins evenly (#341), as a lower `GrassView.density` would: every
    // square draws the prefix of its blades (in the order they thin out in) its nearest point
    // keeps at the lower density, and the shader keeps its blades at it and widens them to cover
    // the same ground, so a capped field stays as full as it was, only coarser. A square draws
    // every blade its nearest point keeps, and the vertex shader drops those its own distance or
    // the frustum does not (about half), so the budget is twice `maxBlades`.
    const cap = INSTANCES_PER_BLADE * view.maxBlades;
    const nearScale = Math.min(1, cap / Math.max(nearTotal, 1));
    const farScale = Math.min(1, cap / Math.max(farTotal, 1));
    this.nearMaterial.uniforms.grassThin.value = nearScale;
    this.farMaterial.uniforms.grassThin.value = farScale;
    work.thin = { near: nearScale, far: farScale };
    for (const s of inView) {
      const near = s.nearest < view.lodDistance;
      const scale = near ? nearScale : farScale;
      const count = scale < 1 ? drawnCount(s, s.threshold * scale) : s.drawn;
      // Its pages in order, each drawing its part of the prefix.
      for (const { first, count: held, mesh } of s.pages) {
        const n = Math.min(Math.max(count - first, 0), held);
        mesh.visible = n > 0;
        if (n === 0) continue;
        mesh.geometry.instanceCount = n;
        mesh.material = this.#material(near);
        mesh.geometry.setDrawRange(near ? 0 : NEAR_INDICES, near ? NEAR_INDICES : FAR_INDICES);
      }
      if (count === 0) continue;
      work.drawn++;
      work.blades[near ? 'near' : 'far'] += count;
    }
    for (const { squares, plants } of this.#tiles.values()) {
      for (const s of squares) work.cached += s.count;
      for (const s of plants) work.scatter.cached += s.count;
    }
    for (const s of plantsInView) if (s.cached < s.threshold) work.scatter.pending++;
    this.#drawPlants(eye, planes, work);
    work.pages = { live: this.#livePages, free: [...this.#freePages.values()].reduce((n, l) => n + l.length, 0), created: this.#created, uploadBytes: this.#appendedBytes };
    work.ms = performance.now() - start;
    this.work = work;
    this.#checkSettled();
  }

  /**
   * What moves through the grass (#590, render-engine `World::set_grass_interactors`): spheres
   * and capsules in world space (`GrassInteractor`). Blades they reach bend away, lie flattened
   * behind them and stand up again over their species' `recovery`, tinted by its `trailTint`;
   * `stamp` keeps the trail in a trample map around the eye (`view.trampleExtent`). The list stays
   * until set again; `[]` stops stamping.
   */
  setInteractors(interactors: readonly GrassInteractor[]): void {
    this.#interactors = [...interactors];
  }

  /** The interactors `setInteractors` set (#590). */
  get interactors(): readonly GrassInteractor[] {
    return this.#interactors;
  }

  /**
   * Stamps this frame's interactors into the trample map (#590) around the eye of the last
   * `update`, at the scene's `time` (s, `Lighting.time`): call it after `update`, before
   * `lighting.render`. The map is made with the first interactor over the grass and dropped once
   * every trail has recovered; without it the blades read none and draw as they do without
   * interactors. Needs `EXT_color_buffer_float` (half-float render targets); without it the grass
   * does not react (a warning, once). Returns whether a map is read this frame.
   */
  stamp(renderer: WebGLRenderer, time: number): boolean {
    const view = this.view;
    const extent = view.trampleExtent ?? 64;
    const texels = Math.floor(view.trampleTexels ?? 256);
    const window = this.uniforms.grassTrampleWindow.value;
    const off = () => {
      if (this.#trample) {
        this.#trample.dispose();
        this.#trample = null;
        this.#useTrample();
      }
      window.set(0, 0, 0, 0);
      return false;
    };
    if (!(extent > 0) || texels < 1) return off();
    const eye = this.#eye.toArray();
    const w = trampleWindow(eye, extent, texels);
    const contacts = this.#interactors.length > 0 ? trampleContacts(this.#interactors, (x, z) => this.#groundAt(x, z), eye, w, this.#tallest) : [];
    if (this.#trample && (this.#trample.texels !== texels || this.#trample.extent !== extent)) off();
    if (!this.#trample && contacts.length === 0) return off();
    if (!this.#tramples(renderer)) {
      if (!this.#trampleWarned) console.warn('GrassField: grass does not react to interactors without EXT_color_buffer_float (half-float render targets)');
      this.#trampleWarned = true;
      return off();
    }
    if (!this.#trample) {
      this.#trample = new GrassTrample(texels, extent, this.#stamp);
      this.#useTrample();
    }
    const t = this.#trample;
    t.step(renderer, w, contacts, time);
    if (contacts.length === 0 && t.sinceContact >= this.#recovery) return off();
    this.uniforms.grassTrampleMap.value = t.texture;
    window.set(w.originX * w.texel, w.originZ * w.texel, w.texel * w.texels, 1);
    return true;
  }

  /** Whether `renderer`'s context renders the half-float trample maps. */
  #tramples(renderer: WebGLRenderer): boolean {
    return (this.#trampleSupported ??= renderer.extensions.has('EXT_color_buffer_float'));
  }

  /**
   * What the field draws with, to compile ahead of its first blade and of its first contact
   * (#595): a mesh per blade program, as its pages draw them but holding no blade (compile them,
   * never draw them), those without a trample map (near, far) and those with one, and the stamp
   * that writes it. The last two are empty where the context has no half-float targets.
   */
  warmUps(renderer: WebGLRenderer): { plain: Mesh[]; trampled: Mesh[]; stamp: TrampleStamp | null } {
    const meshes = (materials: ShaderMaterial[]) =>
      materials.map((material) => {
        const mesh = new Mesh(WARM_BLADE, material);
        mesh.frustumCulled = false;
        mesh.matrixAutoUpdate = false;
        mesh.userData.notShadowCaster = true;
        return mesh;
      });
    const tramples = this.#tramples(renderer);
    return {
      plain: meshes([this.nearMaterial, this.farMaterial]),
      trampled: tramples ? meshes([this.nearTrampleMaterial, this.farTrampleMaterial]) : [],
      stamp: tramples ? this.#stamp : null,
    };
  }

  /** The material near or far blades draw with: the trample variant while a map is read (#590). */
  #material(near: boolean): ShaderMaterial {
    if (this.#trample) return near ? this.nearTrampleMaterial : this.farTrampleMaterial;
    return near ? this.nearMaterial : this.farMaterial;
  }

  /** Every page drawn through the plain or the trample variant as the map comes or goes (#590). */
  #useTrample(): void {
    for (const { squares } of this.#tiles.values()) {
      for (const s of squares) {
        for (const { mesh } of s.pages) {
          const near = mesh.material === this.nearMaterial || mesh.material === this.nearTrampleMaterial;
          mesh.material = this.#material(near);
        }
      }
    }
  }

  /** The trample map while one is read (#590; for tests and tools). */
  get trample(): GrassTrample | null {
    return this.#trample;
  }

  /** The ground at (x, z) of the first tile holding it: height and slope, or null (#590). */
  #groundAt(x: number, z: number): [number, number, number] | null {
    for (const { t } of this.#tiles.values()) {
      if (x < t.origin[0] || z < t.origin[1] || x >= t.origin[0] + t.size || z >= t.origin[1] + t.size) continue;
      const g = this.#ground;
      groundAt(t, x, z, g);
      return [g[0], -g[1] / g[2], -g[3] / g[2]];
    }
    return null;
  }

  /**
   * The geometries of the pages the last `update` appended blades to (#571): what the next render
   * uploads, `work.pages.uploadBytes` of them. `WorldMirror.prepare` uploads them before
   * `Lighting.render`, within its budget.
   */
  get appended(): InstancedBufferGeometry[] {
    return [...this.#appended].map((page) => page.mesh.geometry);
  }

  /**
   * Resolves once the workers have placed everything the squares in view at the last `update`
   * need (the next `update` appends and draws it); at once without workers, where `update` places
   * within its budget. For tests, captures and benchmarks.
   */
  settled(): Promise<void> {
    if (this.#isSettled()) return Promise.resolve();
    return new Promise<void>((resolve) => this.#waiters.push(resolve));
  }

  #isSettled() {
    if (!this.#pool) return true;
    if (this.#jobs.size > 0) return false;
    return !this.#queue.some((s) => s.seen === this.#frame && s.placing < s.threshold);
  }

  #checkSettled() {
    if (this.#waiters.length === 0 || !this.#isSettled()) return;
    const waiters = this.#waiters;
    this.#waiters = [];
    for (const resolve of waiters) resolve();
  }

  // ---------------------------------------------------------------------------- the workers

  /** Starts the placement workers, or settles for the main thread where they are unavailable. */
  #startPool() {
    if (typeof Worker === 'undefined') {
      this.#pool = false;
      return;
    }
    const pool: Slot[] = [];
    this.#pool = pool;
    try {
      for (let i = 0; i < this.#workerCount; i++) {
        // Written out so bundlers (Vite) see the worker and bundle it with its imports.
        const worker = new Worker(new URL('./grass-worker.js', import.meta.url), { type: 'module' });
        const slot: Slot = { worker, busy: 0 };
        pool.push(slot);
        worker.onmessage = (e: MessageEvent<GrassWorkerReply>) => this.#onPlaced(slot, e.data);
        worker.onerror = (e) => this.#fail(e.message || 'the worker failed to load');
        worker.onmessageerror = () => this.#fail('a message could not be read');
        worker.postMessage({ type: 'species', species: this.#rawSpecies });
        if (this.#scatterRaw.length > 0) worker.postMessage({ type: 'scatter', species: this.#scatterRaw.map((s) => ({ ...s, levels: s.levels.map((l) => l.distance) })) });
        for (const [handle, { t }] of this.#tiles) this.#sendTile(slot, handle, t);
      }
    } catch (error) {
      this.#fail((error as Error).message);
    }
  }

  /** Sends a worker its own copy of a tile, transferred. */
  #sendTile(slot: Slot, handle: number, t: ResolvedTile) {
    const tile = { ...t, heights: t.heights.slice(), coverage: t.coverage.slice(), coverage1: t.coverage1?.slice() ?? null, scatter: t.scatter?.slice() ?? null };
    const buffers = [tile.heights.buffer, tile.coverage.buffer, ...(tile.coverage1 ? [tile.coverage1.buffer] : []), ...(tile.scatter ? [tile.scatter.buffer] : [])];
    slot.worker.postMessage({ type: 'tile', id: handle, tile } satisfies GrassWorkerRequest, buffers);
  }

  #broadcast(message: GrassWorkerRequest) {
    if (this.#pool) for (const slot of this.#pool) slot.worker.postMessage(message);
  }

  /**
   * Hands idle workers the squares that lack blades, nearest and ahead first: a job places a band
   * of each of up to `WORKER_SQUARES` squares, about `WORKER_BAND` blades in all, so far squares
   * with few blades each share a message.
   */
  #dispatch() {
    const pool = this.#pool;
    if (!pool) return;
    const queue = this.#queue;
    let i = 0;
    for (;;) {
      let slot: Slot | null = null;
      for (const w of pool) if (w.busy < WORKER_DEPTH && (!slot || w.busy < slot.busy)) slot = w;
      if (!slot) return;
      const id = this.#nextJob;
      const squares: JobSquare[] = [];
      const message: PlaceSquare[] = [];
      let blades = 0;
      for (; i < queue.length && blades < WORKER_BAND && squares.length < WORKER_SQUARES; i++) {
        const s = queue[i];
        if (s.job !== 0 || s.seen !== this.#frame || !(s.placing < s.threshold)) continue;
        // Twice what it needs now, so an approaching camera places again only now and then; at
        // most `WORKER_BAND` blades (at its highest coverage) a band.
        const from = s.placing;
        const to = Math.min(1, 2 * s.threshold, Math.max(from, 0) + WORKER_BAND / Math.max(s.perRank, 1e-9));
        s.job = id;
        s.placing = to;
        blades += s.perRank * (to - Math.max(from, 0));
        squares.push({ square: s, epoch: s.epoch, from, to });
        message.push({ kind: s.kind, tile: s.tileId, part: s.index, from, to });
      }
      if (squares.length === 0) return;
      this.#nextJob++;
      slot.busy++;
      this.#jobs.set(id, { squares, slot, cancelled: false });
      slot.worker.postMessage({ type: 'place', job: id, squares: message });
    }
  }

  /** A worker's answer: bands placed (kept to append at the next update) or a job cancelled. */
  #onPlaced(slot: Slot, m: GrassWorkerReply) {
    const job = this.#jobs.get(m.job);
    if (!job) return;
    this.#jobs.delete(m.job);
    slot.busy--;
    job.squares.forEach(({ square: s, epoch, from, to }, k) => {
      if (s.job === m.job) s.job = 0;
      if (s.epoch !== epoch) return;
      if (m.type === 'placed') {
        s.bands++;
        this.#received.push({ square: s, epoch, to, band: m.bands[k] });
      } else {
        s.placing = from;
      }
    });
    this.#dispatch();
    this.#checkSettled();
  }

  /** The workers failed (a bundler that left the worker out, say): the main thread places from now on. */
  #fail(reason: string) {
    if (this.#pool === false) return;
    console.warn(`GrassField: placing on the main thread (${reason})`);
    if (this.#pool) for (const slot of this.#pool) slot.worker.terminate();
    this.#pool = false;
    for (const [id, job] of this.#jobs) {
      for (const { square: s, epoch, from } of job.squares) {
        if (s.job === id && s.epoch === epoch) {
          s.job = 0;
          s.placing = from;
        }
      }
    }
    this.#jobs.clear();
    this.#checkSettled();
  }

  /** Appends the bands received, in order, until `deadline` (at least one). */
  #append(deadline: number, work: GrassWork) {
    const received = this.#received;
    let i = 0;
    for (; i < received.length; i++) {
      if (i > 0 && performance.now() > deadline) break;
      const { square, epoch, to, band } = received[i];
      if (square.epoch !== epoch) continue;
      // Past the uploads' budget the rest wait for the next update (#571).
      if (square.kind === 'blades' && band.count > 0 && !this.#fits(this.#appendBytes(square, band.count, to))) break;
      square.bands--;
      square.cached = to;
      work.placed += band.count;
      work.tested += band.tested;
      if (band.count === 0) continue;
      if (square.kind === 'plants') {
        this.#appendPlants(square, band as PlacedPlants);
        continue;
      }
      const blades = band as PlacedBand;
      const page = this.#reserve(square, blades.count, to);
      page.root.set(blades.root, page.count * 4);
      page.data.set(blades.data, page.count * 4);
      page.wind.set(blades.wind, page.count);
      this.#uploaded(square, page, blades.count);
    }
    received.splice(0, i);
  }

  // ------------------------------------------------------------------------ the main thread

  /**
   * Runs the placing job (a square's candidates with shares above what it has, up to the job's
   * target) until `deadline`: when it finishes, the blades it placed; otherwise -1.
   */
  #place(deadline: number) {
    const job = this.#job!;
    const square = job.square;
    for (; job.k < this.#species.length; job.k++, job.at.level = 0, job.at.row = null) {
      const sp = this.#species[job.k];
      if (square.part.maxCoverage[sp.index] === 0) continue;
      square.memo[sp.index] ??= squareMemo(square.part, sp);
      const before = job.at.tested;
      const done = placeSquare(square.tile, square.part, sp, square.memo[sp.index]!, square.cached, job.target, this.#candidates, job.at, deadline);
      this.#tested += job.at.tested - before;
      if (!done) return -1;
    }
    const out = this.#candidates;
    // Placed, it waits for the next update when its upload does not fit this one's (#571).
    if (out.count > 0 && !this.#fits(this.#appendBytes(square, out.count, job.target))) return -1;
    this.#job = null;
    square.cached = square.placing = job.target;
    if (out.count === 0) return 0;
    const page = this.#reserve(square, out.count, job.target);
    packCandidates(out, page.root, page.data, page.wind, page.count);
    this.#uploaded(square, page, out.count);
    return out.count;
  }

  /**
   * A page of `square` with room for `count` more blades, which give it every share up to `to`.
   * Pages never grow (a grown array is a new buffer, uploaded whole): when the last is full, a new
   * one takes the band and room for what the square should still get at twice its threshold, at
   * its blades per share so far (between `MIN_PAGE` and 4× what it will have), so a square filling
   * in band by band has a page or a few, and uploads its blades about once. The page is one a
   * square let go of, with its buffers, when one of its size is free (#571).
   */
  #reserve(square: Square, count: number, to: number) {
    const last = square.pages.at(-1);
    if (last && last.capacity - last.count >= count) return last;
    const page = this.#takePage(this.#capacity(square, count, to));
    page.first = square.count;
    this.add(page.mesh);
    square.pages.push(page);
    return page;
  }

  /**
   * A new page's capacity for `#reserve`: a power of two from `MIN_PAGE`, so it fits a later page.
   * A new page goes up whole, so it holds no more than `uploadBudget` can send in one frame beside
   * the blade's own buffers (#575): a square that needs more fills more pages, and no upload of a
   * page passes the budget. Only a band too large for such a page (a budget under a few bands'
   * bytes) takes a larger one, which goes up alone.
   */
  #capacity(square: Square, count: number, to: number) {
    const total = square.count + count;
    const expected = (total / Math.max(to, 1e-6)) * Math.min(1, 2 * square.threshold) * 1.1;
    const room = Math.max(MIN_PAGE, count, Math.min(expected, 4 * total) - square.count);
    const most = (this.uploadBudget - BLADE_INDICES.byteLength - BLADE_POSITIONS.byteLength) / BLADE_BYTES;
    let capacity = MIN_PAGE;
    while (capacity < room && 2 * capacity <= most) capacity *= 2;
    while (capacity < count) capacity *= 2;
    return capacity;
  }

  /** Whether appending blades that upload `bytes` stays within the frame's uploads (`uploadBudget`), or goes alone. */
  #fits(bytes: number) {
    const spent = this.uploadSpent + this.#appendedBytes;
    return spent === 0 || spent + bytes <= this.uploadBudget;
  }

  /** The bytes appending `count` blades to `square` would upload: theirs, or a new page's whole buffers. */
  #appendBytes(square: Square, count: number, to: number) {
    const blade = this.#bladeBytes();
    let page = square.pages.at(-1);
    if (!page || page.capacity - page.count < count) {
      const capacity = this.#capacity(square, count, to);
      page = this.#freePages.get(capacity)?.at(-1);
      if (!page) return blade + capacity * BLADE_BYTES;
    }
    return blade + (page.live ? count * BLADE_BYTES : page.pending > 0 ? 0 : page.capacity * BLADE_BYTES);
  }

  /** The blade's index and positions' bytes, while they have yet to go up with the first page appended to. */
  #bladeBytes() {
    return this.#bladeLive || this.#appended.size > 0 ? 0 : BLADE_INDICES.byteLength + BLADE_POSITIONS.byteLength;
  }

  /**
   * An empty page of `capacity` blades: one squares let go of, its buffers kept (#571), or a new
   * one. A page's geometry shares the field's blade index and positions.
   */
  #takePage(capacity: number): Page {
    this.#livePages++;
    const free = this.#freePages.get(capacity)?.pop();
    if (free) {
      this.#freeBlades -= capacity;
      free.count = 0;
      free.mesh.geometry.instanceCount = 0;
      free.mesh.visible = false;
      return free;
    }
    this.#created++;
    const geometry = new InstancedBufferGeometry();
    const root = new Float32Array(capacity * 4);
    const data = new Uint32Array(capacity * 4);
    const wind = new Uint32Array(capacity);
    const attributes = [new InstancedBufferAttribute(root, 4), new InstancedBufferAttribute(data, 4), new InstancedBufferAttribute(wind, 1)];
    const page: Page = { first: 0, count: 0, capacity, root, data, wind, mesh: new Mesh(geometry, this.nearMaterial), attributes, live: false, pending: 0 };
    // Ranges left from before a buffer's first upload (which sends it whole) are spent.
    for (const a of attributes) {
      a.onUpload(() => {
        page.live = true;
        a.clearUpdateRanges();
      });
    }
    geometry.setIndex(this.#bladeIndex);
    geometry.setAttribute('position', this.#bladePositions);
    geometry.setAttribute('grassRoot', attributes[0]);
    geometry.setAttribute('grassData', attributes[1]);
    geometry.setAttribute('grassWind', attributes[2]);
    geometry.instanceCount = 0;
    page.mesh.frustumCulled = false;
    page.mesh.matrixAutoUpdate = false;
    page.mesh.visible = false;
    page.mesh.userData.notShadowCaster = true;
    return page;
  }

  /** `page` of `square` has `count` new blades at its end: count them and upload them. */
  #uploaded(square: Square, page: Page, count: number) {
    const first = page.count;
    page.count += count;
    square.count += count;
    for (const a of page.attributes) {
      a.addUpdateRange(first * a.itemSize, count * a.itemSize);
      a.needsUpdate = true;
    }
    // A page whose buffers are up uploads the blades appended; a new one goes up whole, once.
    const bytes = page.live ? count * BLADE_BYTES : page.pending > 0 ? 0 : page.capacity * BLADE_BYTES;
    this.#appendedBytes += this.#bladeBytes() + bytes;
    page.pending += bytes;
    this.#appended.add(page);
  }

  /** Keeps only `square`'s candidates with shares up to `threshold`, freeing the pages beyond. */
  #truncate(square: Square, threshold: number) {
    const count = drawnCount(square, threshold);
    while (square.pages.length > 0 && square.pages.at(-1)!.first >= count) this.#drop(square.pages.pop()!);
    const last = square.pages.at(-1);
    if (last) last.count = Math.min(last.count, count - last.first);
    square.count = count;
    square.cached = square.placing = threshold;
  }

  /**
   * A square lets go of `page`: it is kept, with its buffers, for the next page of its size
   * (#571), unless the pages kept hold `FREE_PAGE_BLADES` already.
   */
  #drop(page: Page) {
    this.remove(page.mesh);
    this.#livePages--;
    if (this.#appended.delete(page)) this.#appendedBytes -= page.pending;
    page.pending = 0;
    // Ranges appended and not yet up are no longer wanted.
    for (const a of page.attributes) a.clearUpdateRanges();
    if (!this.#disposing && this.#freeBlades + page.capacity > FREE_PAGE_BLADES) {
      freePage(page);
      return;
    }
    this.#freeBlades += page.capacity;
    const list = this.#freePages.get(page.capacity);
    if (list) list.push(page);
    else this.#freePages.set(page.capacity, [page]);
  }

  /** Frees `square`'s blades and meshes; it places them again when it comes into view. */
  #release(square: Placeable) {
    // A job in flight or a band received belongs to what it had.
    square.epoch++;
    square.job = 0;
    square.bands = 0;
    square.count = 0;
    square.cached = square.placing = -1;
    if (square.kind === 'plants') {
      square.data = new Float32Array(0);
      this.#plantSerial++;
      return;
    }
    if (this.#job?.square === square) this.#job = null;
    for (const page of square.pages) this.#drop(page);
    square.pages = [];
    square.memo = [];
  }

  // ------------------------------------------------------------------------------ the scatter

  /**
   * Every scatter square in view (#369), with the largest share of plants its nearest point keeps
   * (its threshold), nearest and ahead first; frees those out of view for `keepFrames`.
   */
  #cullPlants(eye: number[], planes: Float64Array, frame: number, hx: number, hz: number): PlantSquare[] {
    const inView = this.#plantsInView;
    inView.length = 0;
    if (this.#scatter.length === 0) return inView;
    const view = this.view;
    const keep = clamp(view.scatterDensity ?? 1, 0, 1);
    const reaches = this.#scatter.map((sp) => scatterReach(sp, view));
    const reach = Math.max(...reaches);
    const tallest = this.#plantTallest;
    const [ex, ey, ez] = eye;
    for (const { t, plants } of this.#tiles.values()) {
      const hi = t.hi + tallest + 0.05;
      const tileIn =
        keep > 0 &&
        boxDistance(t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1], ex, ey, ez) < reach &&
        boxIn(planes, t.origin[0], t.lo - 0.05, t.origin[1], t.end[0], hi, t.end[1]);
      for (const square of plants) {
        const p = square.part;
        if (tileIn && square.grows) {
          const top = p.hi + tallest + 0.05;
          const nearest = boxDistance(p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1], ex, ey, ez);
          let threshold = 0;
          this.#scatter.forEach((sp, k) => {
            if (p.maxScatter[sp.channel] > 0) threshold = Math.max(threshold, scatterShare(sp, reaches[k], keep, nearest));
          });
          if (nearest < reach && threshold > 0 && boxIn(planes, p.min[0], p.lo - 0.05, p.min[1], p.max[0], top, p.max[1])) {
            const [cx, cz] = [0.5 * (p.min[0] + p.max[0]) - ex, 0.5 * (p.min[1] + p.max[1]) - ez];
            const cl = Math.hypot(cx, cz);
            const ahead = cl > 1e-6 ? (cx * hx + cz * hz) / cl : 0;
            square.nearest = nearest;
            square.threshold = threshold;
            square.priority = nearest * (1 - AHEAD * ahead);
            square.seen = frame;
            inView.push(square);
            // Receding, it lets go of what it placed for a nearer camera.
            if (square.cached > 4 * threshold && square.job === 0 && square.bands === 0) this.#truncatePlants(square, 2 * threshold);
            continue;
          }
        }
        if (square.count > 0 && frame - square.seen > this.keepFrames) this.#release(square);
      }
    }
    return inView.sort(byPriority);
  }

  /** Without workers: places what the scatter squares in view lack, at least one square an update, then within `deadline`. */
  #placePlants(inView: PlantSquare[], deadline: number, work: GrassWork) {
    let placed = 0;
    for (const s of inView) {
      if (s.cached >= s.threshold || s.bands > 0) continue;
      if (placed > 0 && performance.now() > deadline) break;
      const to = Math.min(1, 2 * s.threshold);
      const band = placePlantBand(s.tile, s.part, this.#scatter, this.#lush, s.cached, to, this.#plants);
      s.cached = s.placing = to;
      work.placed += band.count;
      work.tested += band.tested;
      this.#appendPlants(s, band);
      placed++;
    }
  }

  /** Keeps only `square`'s plants of share up to `threshold`. */
  #truncatePlants(square: PlantSquare, threshold: number) {
    let [lo, hi] = [0, square.count];
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (square.data[mid * PLANT_FIELDS + P_SHARE] <= threshold) lo = mid + 1;
      else hi = mid;
    }
    square.count = lo;
    square.cached = square.placing = threshold;
    this.#plantSerial++;
  }

  /** Appends a band of plants (in share order, above what `square` has) to its plants. */
  #appendPlants(square: PlantSquare, band: PlacedPlants) {
    this.#plantSerial++;
    if (band.count === 0) return;
    const needed = (square.count + band.count) * PLANT_FIELDS;
    if (needed > square.data.length) {
      const grown = new Float32Array(Math.max(needed, 2 * square.data.length));
      grown.set(square.data.subarray(0, square.count * PLANT_FIELDS));
      square.data = grown;
    }
    square.data.set(band.data, square.count * PLANT_FIELDS);
    square.count += band.count;
  }

  /**
   * Writes this frame's scatter instances (#369): every plant the squares in view keep at its own
   * distance (`plantDraws`) and inside the frustum, an instance a part of each level it draws with
   * its dither fade; over `GrassView.maxScatter` instances the plants thin evenly, as a lower
   * `scatterDensity` would. Only when the eye, the frustum, the view or the plants changed.
   */
  #drawPlants(eye: number[], planes: Float64Array, work: GrassWork) {
    const scatter = work.scatter;
    if (this.#scatter.length === 0) return;
    const view = this.view;
    const keep = clamp(view.scatterDensity ?? 1, 0, 1);
    const cap = Math.max(1, Math.floor(view.maxScatter ?? 32_768));
    const key = [...eye, ...planes, keep, cap, view.distance, this.#plantSerial, this.#plantsInView.length];
    if (key.length === this.#scatterKey.length && key.every((v, i) => v === this.#scatterKey[i])) {
      Object.assign(scatter, this.#lastScatter, { cached: scatter.cached, pending: scatter.pending, squares: scatter.squares, rebuilt: false });
      return;
    }
    this.#scatterKey = key;
    const [ex, ey, ez] = eye;
    const reaches = this.#scatter.map((sp) => scatterReach(sp, view));
    const draw = this.#draw;
    // The plants kept at the view's share, with the share of it each would still be kept at.
    let kept = 0;
    let rows = 0;
    for (const s of this.#plantsInView) {
      const d = s.data;
      for (let i = 0; i < s.count; i++) {
        const o = i * PLANT_FIELDS;
        // In share order: past the square's threshold, none is kept.
        if (d[o + P_SHARE] > s.threshold) break;
        const k = d[o + P_SPECIES];
        const sp = this.#scatter[k];
        if (!plantDraws(d, o, sp, reaches[k], keep, ex, ey, ez, draw)) continue;
        if (!this.#plantInFrustum(d, o, k, planes)) continue;
        const parts = this.#scatterRaw[k].levels;
        let n = parts[draw.level].parts.length * (fadeDraws(draw.visibility * (1 - draw.blend)) ? 1 : 0);
        if (draw.blend > 0 && fadeDraws(draw.visibility * draw.blend)) n += parts[draw.level + 1].parts.length;
        if (n === 0) continue;
        if (kept === this.#keptIndices.length) this.#growKept();
        this.#keptSquares[kept] = s;
        this.#keptIndices[kept] = o;
        this.#keptShares[kept] = draw.threshold > 0 ? d[o + P_RANK] / draw.threshold : 0;
        this.#keptRows[kept] = n;
        this.#keptLevels[kept] = draw.level;
        this.#keptDraws[kept * 2] = draw.blend;
        this.#keptDraws[kept * 2 + 1] = draw.visibility;
        kept++;
        rows += n;
      }
    }
    // Over the cap: the largest share of the view's whose plants' instances fit (render-engine's
    // thinning, #365: every species keeps the same share, those of lowest rank against their
    // threshold), from a histogram of the shares at which each plant would go.
    let thin = 1;
    if (rows > cap) {
      const BINS = 1024;
      const histogram = new Uint32Array(BINS);
      for (let i = 0; i < kept; i++) histogram[Math.min(BINS - 1, Math.floor(this.#keptShares[i] * BINS))] += this.#keptRows[i];
      let sum = 0;
      let b = 0;
      for (; b < BINS && sum + histogram[b] <= cap; b++) sum += histogram[b];
      thin = b / BINS;
    }
    // The instances, list by list.
    for (const lists of this.#lists) for (const list of lists) list.count = 0;
    let plants = 0;
    let instances = 0;
    for (let i = 0; i < kept; i++) {
      const s = this.#keptSquares[i];
      const d = s.data;
      const o = this.#keptIndices[i];
      const k = d[o + P_SPECIES];
      let [level, blend, v] = [this.#keptLevels[i], this.#keptDraws[i * 2], this.#keptDraws[i * 2 + 1]];
      if (thin < 1) {
        if (!(this.#keptShares[i] < thin) || !plantDraws(d, o, this.#scatter[k], reaches[k], keep * thin, ex, ey, ez, draw)) continue;
        [level, blend, v] = [draw.level, draw.blend, draw.visibility];
      }
      const lists = this.#lists[k];
      plants++;
      for (let next = 0; next < 2; next++) {
        const fade = next === 0 ? v * (1 - blend) : -v * blend;
        if (!fadeDraws(fade)) continue;
        const list = lists[level + next];
        if (list.count === list.capacity) this.#growList(list);
        const n = list.count++;
        const m = list.matrices.array as Float32Array;
        const b = n * 16;
        const a = o + P_MATRIX;
        m[b] = d[a];
        m[b + 1] = d[a + 1];
        m[b + 2] = d[a + 2];
        m[b + 3] = 0;
        m[b + 4] = d[a + 3];
        m[b + 5] = d[a + 4];
        m[b + 6] = d[a + 5];
        m[b + 7] = 0;
        m[b + 8] = d[a + 6];
        m[b + 9] = d[a + 7];
        m[b + 10] = d[a + 8];
        m[b + 11] = 0;
        m[b + 12] = d[a + 9];
        m[b + 13] = d[a + 10];
        m[b + 14] = d[a + 11];
        m[b + 15] = 1;
        const c = list.colors.array as Float32Array;
        c[n * 3] = d[o + P_TINT];
        c[n * 3 + 1] = d[o + P_TINT + 1];
        c[n * 3 + 2] = d[o + P_TINT + 2];
        (list.fades.array as Float32Array)[n] = fade;
        instances += list.meshes.length;
      }
    }
    for (const lists of this.#lists) {
      for (const list of lists) {
        for (const mesh of list.meshes) {
          mesh.count = list.count;
          mesh.visible = list.count > 0;
        }
        if (list.count === 0) continue;
        for (const [a, size] of [
          [list.matrices, 16],
          [list.colors, 3],
          [list.fades, 1],
        ] as [InstancedBufferAttribute, number][]) {
          a.clearUpdateRanges();
          a.addUpdateRange(0, list.count * size);
          a.needsUpdate = true;
        }
      }
    }
    Object.assign(scatter, { plants, instances, thin, rebuilt: true });
    this.#lastScatter = { plants, instances, thin };
  }

  #lastScatter = { plants: 0, instances: 0, thin: 1 };

  /** Whether the plant at `o` of `d` (species `k`) reaches into the frustum: its levels' sphere, placed. */
  #plantInFrustum(d: Float32Array, o: number, k: number, planes: Float64Array) {
    const b = this.#bounds[k];
    const a = o + P_MATRIX;
    const x = d[a] * b.x + d[a + 3] * b.y + d[a + 6] * b.z + d[a + 9];
    const y = d[a + 1] * b.x + d[a + 4] * b.y + d[a + 7] * b.z + d[a + 10];
    const z = d[a + 2] * b.x + d[a + 5] * b.y + d[a + 8] * b.z + d[a + 11];
    const r = b.radius * Math.hypot(d[a], d[a + 1], d[a + 2]) + 0.05;
    for (let i = 0; i < 24; i += 4) if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < -r) return false;
    return true;
  }

  #growKept() {
    const n = this.#keptIndices.length * 2;
    const indices = new Int32Array(n);
    indices.set(this.#keptIndices);
    const shares = new Float32Array(n);
    shares.set(this.#keptShares);
    const rows = new Uint8Array(n);
    rows.set(this.#keptRows);
    const levels = new Uint8Array(n);
    levels.set(this.#keptLevels);
    const draws = new Float32Array(2 * n);
    draws.set(this.#keptDraws);
    [this.#keptIndices, this.#keptShares, this.#keptRows, this.#keptLevels, this.#keptDraws] = [indices, shares, rows, levels, draws];
  }

  /** Doubles a list's room: new instance arrays (the old ones' buffers freed), its first `count` kept. */
  #growList(list: ScatterList) {
    const capacity = list.capacity * 2;
    const grow = (a: InstancedBufferAttribute, size: number) => {
      const array = new Float32Array(capacity * size);
      array.set((a.array as Float32Array).subarray(0, list.count * size));
      return new InstancedBufferAttribute(array, size).setUsage(DynamicDrawUsage);
    };
    // InstancedMesh.dispose frees its matrices' and colours' buffers; the fades are the
    // geometry's, replaced (three frees the old buffer with the attribute).
    for (const mesh of list.meshes) mesh.dispose();
    list.matrices = grow(list.matrices, 16);
    list.colors = grow(list.colors, 3);
    list.fades = grow(list.fades, 1);
    for (const mesh of list.meshes) {
      mesh.instanceMatrix = list.matrices;
      mesh.instanceColor = list.colors;
      mesh.geometry.setAttribute('instanceFade', list.fades);
    }
    list.capacity = capacity;
  }

  /** Frees every square's blades and plants, the workers and the field's materials. */
  override dispose(): void {
    // Every page goes to the free pages, then each is freed; the last one drawn takes the blade's
    // index and positions with it (three frees a geometry's attributes as it disposes it).
    this.#disposing = true;
    for (const { squares, plants } of this.#tiles.values()) for (const s of [...squares, ...plants]) this.#release(s);
    this.#disposing = false;
    const pages = [...this.#freePages.values()].flat();
    const keeper = pages.findLast((p) => p.live);
    for (const page of pages) if (page !== keeper) freePage(page);
    keeper?.mesh.geometry.dispose();
    this.#freePages.clear();
    this.#freeBlades = 0;
    this.#appended.clear();
    this.#appendedBytes = 0;
    this.#tiles.clear();
    if (this.#pool) for (const slot of this.#pool) slot.worker.terminate();
    this.#pool = false;
    this.#jobs.clear();
    this.#received.length = 0;
    this.#queue = [];
    this.#checkSettled();
    for (const lists of this.#lists) for (const list of lists) disposeList(list);
    this.#lists = [];
    this.#plantGroup.clear();
    this.#trample?.dispose();
    this.#trample = null;
    this.#stamp.dispose();
    this.nearMaterial.dispose();
    this.farMaterial.dispose();
    this.nearTrampleMaterial.dispose();
    this.farTrampleMaterial.dispose();
  }
}

/** A field's `work` before its first update. */
/** The tallest blade a species can grow (m): render-engine `GrassSpecies::tallest`. */
function tallestBlade(s: GrassSpeciesParams): number {
  return Math.max(s.height[1], s.height[0]) * (1 + 0.4 * clamp(s.clumping, 0, 1)) * (1 + 0.5 * clamp(s.variation, 0, 1));
}

function emptyWork(): GrassWork {
  return {
    squares: 0,
    drawn: 0,
    blades: { near: 0, far: 0 },
    placed: 0,
    tested: 0,
    pending: 0,
    cached: 0,
    workers: 0,
    jobs: 0,
    ms: 0,
    placeMs: 0,
    thin: { near: 1, far: 1 },
    scatter: { squares: 0, pending: 0, cached: 0, plants: 0, instances: 0, thin: 1, rebuilt: false },
    pages: { live: 0, free: 0, created: 0, uploadBytes: 0 },
  };
}

/**
 * Frees a scatter list's meshes: their instance buffers, and their geometries' own (the fades),
 * leaving the kit geometry's attributes they share alone.
 */
/** Frees a page's own buffers and vertex arrays; the blade's index and positions are every page's. */
function freePage(page: Page) {
  const g = page.mesh.geometry;
  g.setIndex(null);
  g.deleteAttribute('position');
  g.dispose();
}

function disposeList(list: ScatterList) {
  for (const mesh of list.meshes) {
    mesh.dispose();
    const g = mesh.geometry;
    for (const name of Object.keys(g.attributes)) if (name !== 'instanceFade') g.deleteAttribute(name);
    g.setIndex(null);
    g.dispose();
    mesh.removeFromParent();
  }
}

/** How many of `square`'s blades (over its pages, in share order) have share ≤ `threshold`. */
function drawnCount(square: Square, threshold: number) {
  for (const page of square.pages) {
    if (page.count > 0 && !(bladeShare(page.root, page.count - 1) <= threshold)) return page.first + upperBound(page.root, page.count, threshold);
  }
  return square.count;
}

/** How many of a square's `count` blades (share in `root`'s w, `bladeShare`, sorted) have share ≤ `threshold`. */
function upperBound(root: Float32Array, count: number, threshold: number) {
  let [lo, hi] = [0, count];
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (bladeShare(root, mid) <= threshold) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
