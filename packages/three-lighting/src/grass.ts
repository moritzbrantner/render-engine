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
// that never grow: 15 vertices a blade within `lodDistance`, 7 beyond. `Lighting` lights it like a
// LitMaterial (it receives the sun's shadow and casts none, as render-engine's).

import type { Camera, IUniform } from 'three';
import {
  BufferAttribute,
  DoubleSide,
  Frustum,
  GLSL3,
  Group,
  InstancedBufferAttribute,
  InstancedBufferGeometry,
  Matrix4,
  Mesh,
  ShaderMaterial,
  Vector3,
  Vector4,
  WebGLCoordinateSystem,
} from 'three';
import {
  boxDistance,
  boxIn,
  Candidates,
  clamp,
  grassDistanceDensity,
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
import type { GrassWorkerReply, GrassWorkerRequest } from './grass-worker.js';
import { litLighting, litMaterialUniforms, litPrelude, NO_LOCAL_LIGHTS } from './shaders.js';
import { windGustShader } from './wind.js';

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
}

/** A `GrassField`'s options. */
export interface GrassFieldOptions {
  species?: readonly Partial<GrassSpeciesParams>[];
  view?: GrassViewParams;
  /** Main-thread milliseconds each `update` may spend placing (without workers) or appending blades; 4. */
  budgetMs?: number;
  /** Module workers placing the blades: by default a quarter of the cores, 1 to 4; 0 places them on the main thread. */
  workers?: number;
}

/** The uniforms a field's two materials share. */
export interface GrassUniforms {
  grassSpecies: { value: Vector4[] };
  grassView: { value: Vector4 };
  grassPlanes: { value: Vector4[] };
  grassPixel: { value: number };
  reflectance: { value: number };
}

/** A field's material: lit by `Lighting` like a LitMaterial. */
type GrassMaterial = ShaderMaterial & { usesLighting?: boolean; isGrassMaterial?: boolean };

/** A page of a square's blades: an instanced mesh over arrays that never grow. */
interface Page {
  first: number;
  count: number;
  capacity: number;
  root: Float32Array;
  data: Uint32Array;
  wind: Uint32Array;
  mesh: Mesh<InstancedBufferGeometry, ShaderMaterial>;
}

/** A placement worker and its jobs in flight. */
interface Slot {
  worker: Worker;
  busy: number;
}

/** A square's band in a worker's job. */
interface JobSquare {
  square: Square;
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
  square: Square;
  epoch: number;
  to: number;
  band: PlacedBand;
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
${litLighting}
${windGustShader}

in vec4 grassRoot;
in uvec4 grassData;
in uint grassWind;
// Per species, five vec4s: curvature, width, stiffness, variation; root colour + translucency;
// tip colour + root occlusion; dry colour + perceptual roughness; tallest blade, dryness, broad
// blades (#341).
uniform vec4 grassSpecies[20];
// GrassView: near, distance, density, lod distance.
uniform vec4 grassView;
// The camera's frustum, inside where dot(xyz, p) + w >= 0.
uniform vec4 grassPlanes[6];
// A pixel's width per metre of distance.
uniform float grassPixel;
// The share this list keeps over its cap (GrassField.update), 1 under it.
uniform float grassThin;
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
    float share = grassRoot.w;
    vec2 coverHeight = unpackUnorm2x16(grassData.x);
    uint traits = grassData.w;
    int si = int(traits & 3u);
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
        float sheen = GRASS_SHEEN * (1.0 - sp3.w) * lobe * litFace * upper * (1.0 + 1.5 * gusting) * litSunShadow;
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

function grassMaterial(segments: number, uniforms: { [uniform: string]: IUniform }): ShaderMaterial {
  const m: GrassMaterial = new ShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: grassVertex,
    fragmentShader: grassFragment,
    uniforms,
    defines: { ...NO_LOCAL_LIGHTS, GRASS_SEGMENTS: segments },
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
// The fewest blades a square's page has room for.
const MIN_PAGE = 1024;
// How much a square ahead (in the camera's heading) counts as nearer: its distance × (1 − this).
const AHEAD = 0.3;

/** How many placement workers a field starts by default: a quarter of the cores, 1 to 4. */
function defaultWorkers() {
  const cores = globalThis.navigator?.hardwareConcurrency ?? 4;
  return Math.min(4, Math.max(1, Math.floor(cores / 4)));
}

/** One 8 m square of a tile: its cached candidates, sorted by share, and their instanced mesh. */
class Square {
  declare tile: ResolvedTile;
  declare part: TilePart;
  declare tileId: number;
  declare index: number;
  declare key: number;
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
    this.tile = tile;
    this.part = part;
    // The tile's handle, and the square's key in the workers (its tile's handle × 16 + its part).
    this.tileId = id;
    this.index = index;
    this.key = id * 16 + index;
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

const byPriority = (a: Square, b: Square) => a.priority - b.priority;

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
  declare readonly uniforms: GrassUniforms;
  declare readonly nearMaterial: ShaderMaterial;
  declare readonly farMaterial: ShaderMaterial;

  /**
   * @param {{ species?: object[], view?: object, budgetMs?: number, workers?: number }} options
   * `species` (up to four, `GrassSpecies`-shaped), `view` (`GrassView.HIGH` by default),
   * `workers`, how many module workers place the blades (by default a quarter of the cores, 1 to
   * 4; 0 places them on the main thread, as where workers are unavailable), and `budgetMs`, the
   * main-thread time each `update` may spend placing blades (without workers) or appending the
   * workers' (squares come in nearest and ahead first; the rest wait).
   */
  constructor({ species = [], view = GrassView.HIGH, budgetMs = 4, workers = defaultWorkers() }: GrassFieldOptions = {}) {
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
     * flight, and its main-thread milliseconds (`ms`, of which `placeMs` placing or appending).
     */
    this.work = { squares: 0, drawn: 0, blades: { near: 0, far: 0 }, placed: 0, tested: 0, pending: 0, cached: 0, workers: 0, jobs: 0, ms: 0, placeMs: 0, thin: { near: 1, far: 1 } };
    this.uniforms = {
      grassSpecies: { value: Array.from({ length: 20 }, () => new Vector4()) },
      grassView: { value: new Vector4() },
      grassPlanes: { value: Array.from({ length: 6 }, () => new Vector4()) },
      grassPixel: { value: 0 },
      // Every blade's reflectance (render-engine's 0.35).
      reflectance: { value: 0.35 },
    };
    // Each list thins on its own over its cap (`update`): its own `grassThin`.
    this.nearMaterial = grassMaterial(7, { ...this.uniforms, grassThin: { value: 1 } });
    this.farMaterial = grassMaterial(3, { ...this.uniforms, grassThin: { value: 1 } });
    this.#workerCount = Math.max(0, Math.floor(workers));
    this.#species = [];
    this.#rawSpecies = [];
    this.#tiles = new Map();
    this.#next = 1;
    this.#frame = 0;
    this.setSpecies(species);
  }

  #species: SpeciesParams[];
  #rawSpecies: GrassSpeciesParams[];
  #tiles: Map<number, { t: ResolvedTile; squares: Square[] }>;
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
  #queue: Square[] = [];
  #waiters: (() => void)[] = [];
  #frustum = new Frustum();
  #planes = new Float64Array(24);
  #inView: Square[] = [];
  #clip = new Matrix4();
  #eye = new Vector3();
  #forward = new Vector3();
  #lastEye: number[] | null = null;

  /** The species (up to four, `GrassSpecies`-shaped); every square places its blades again. */
  setSpecies(species: readonly Partial<GrassSpeciesParams>[]): void {
    if (species.length > MAX_GRASS_SPECIES) throw new Error(`a grass field has at most ${MAX_GRASS_SPECIES} species`);
    this.#species = species.map((s, i) => speciesParams(s, i));
    this.#rawSpecies = this.#species.map((s) => s.raw);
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
    this.#broadcast({ type: 'species', species: this.#rawSpecies });
    for (const tile of this.#tiles.values()) {
      for (const square of tile.squares) {
        this.#release(square);
        this.#measure(square);
      }
    }
    // The squares in view place again without waiting for an update.
    this.#dispatch();
  }

  /** Whether a species grows on `square`, and its candidates per unit of share at full coverage. */
  #measure(square: Square) {
    const p = square.part;
    const area = (p.max[0] - p.min[0]) * (p.max[1] - p.min[1]);
    square.grows = this.#species.some((s) => p.maxCoverage[s.index] > 0);
    square.perRank = this.#species.reduce((sum, sp) => sum + ((p.maxCoverage[sp.index] / 255) * area) / (sp.cell * sp.cell), 0);
  }

  /**
   * Adds a tile of ground (`{ origin: [x, z], size, samples, heights, coverage }`, render-engine
   * `GrassTile`: heights `samples²` world y in metres, rows along +z; coverage `samples² × 4`
   * bytes, one channel per species; `split` the terrain's diagonal, `TileSplit`; tiles may differ in
   * `samples`, as a chunk's levels of detail do, #308). Returns its handle for `removeTile`.
   */
  addTile(tile: GrassTile): number {
    const t = resolveTile(tile);
    const handle = this.#next++;
    const squares = tileParts(t).map((part, i) => new Square(t, handle, part, i));
    for (const square of squares) this.#measure(square);
    this.#tiles.set(handle, { t, squares });
    if (this.#pool) for (const slot of this.#pool) this.#sendTile(slot, handle, t);
    return handle;
  }

  /** Removes a tile added by `addTile`, freeing its blades. */
  removeTile(handle: number): void {
    const tile = this.#tiles.get(handle);
    if (!tile) return;
    for (const square of tile.squares) {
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
    const tallest = this.#species.reduce((m, s) => Math.max(m, s.raw.height[1]), 0);
    const work: GrassWork = { squares: 0, drawn: 0, blades: { near: 0, far: 0 }, placed: 0, tested: 0, pending: 0, cached: 0, workers: 0, jobs: 0, ms: 0, placeMs: 0, thin: { near: 1, far: 1 } };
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
    if (this.#pool === null && this.#workerCount > 0 && inView.some((s) => s.placing < s.threshold)) this.#startPool();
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
      this.#queue = inView;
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
        const placed = this.#place(deadline);
        if (placed >= 0) work.placed += placed;
      }
      work.tested += this.#tested;
      this.#tested = 0;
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
        mesh.material = near ? this.nearMaterial : this.farMaterial;
        mesh.geometry.setDrawRange(near ? 0 : NEAR_INDICES, near ? NEAR_INDICES : FAR_INDICES);
      }
      if (count === 0) continue;
      work.drawn++;
      work.blades[near ? 'near' : 'far'] += count;
    }
    for (const { squares } of this.#tiles.values()) for (const s of squares) work.cached += s.count;
    work.ms = performance.now() - start;
    this.work = work;
    this.#checkSettled();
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
        for (const [handle, { t }] of this.#tiles) this.#sendTile(slot, handle, t);
      }
    } catch (error) {
      this.#fail((error as Error).message);
    }
  }

  /** Sends a worker its own copy of a tile, transferred. */
  #sendTile(slot: Slot, handle: number, t: ResolvedTile) {
    const tile = { ...t, heights: t.heights.slice(), coverage: t.coverage.slice() };
    slot.worker.postMessage({ type: 'tile', id: handle, tile } satisfies GrassWorkerRequest, [tile.heights.buffer, tile.coverage.buffer]);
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
      const message: { tile: number; part: number; square: number; from: number; to: number }[] = [];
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
        message.push({ tile: s.tileId, part: s.index, square: s.key, from, to });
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
      square.bands--;
      square.cached = to;
      work.placed += band.count;
      work.tested += band.tested;
      if (band.count === 0) continue;
      const page = this.#reserve(square, band.count, to);
      page.root.set(band.root, page.count * 4);
      page.data.set(band.data, page.count * 4);
      page.wind.set(band.wind, page.count);
      this.#uploaded(square, page, band.count);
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
    this.#job = null;
    const out = this.#candidates;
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
   * in band by band has a page or a few, and uploads its blades about once.
   */
  #reserve(square: Square, count: number, to: number) {
    const last = square.pages.at(-1);
    if (last && last.capacity - last.count >= count) return last;
    const total = square.count + count;
    const expected = (total / Math.max(to, 1e-6)) * Math.min(1, 2 * square.threshold) * 1.1;
    const capacity = Math.ceil(Math.max(MIN_PAGE, count, Math.min(expected, 4 * total) - square.count));
    const geometry = new InstancedBufferGeometry();
    const page: Page = {
      first: square.count,
      count: 0,
      capacity,
      root: new Float32Array(capacity * 4),
      data: new Uint32Array(capacity * 4),
      wind: new Uint32Array(capacity),
      mesh: new Mesh(geometry, this.nearMaterial),
    };
    // Its own attributes over the shared blade: disposing it frees only its buffers.
    geometry.setIndex(new BufferAttribute(BLADE_INDICES, 1));
    geometry.setAttribute('position', new BufferAttribute(BLADE_POSITIONS, 3));
    geometry.setAttribute('grassRoot', new InstancedBufferAttribute(page.root, 4));
    geometry.setAttribute('grassData', new InstancedBufferAttribute(page.data, 4));
    geometry.setAttribute('grassWind', new InstancedBufferAttribute(page.wind, 1));
    geometry.instanceCount = 0;
    page.mesh.frustumCulled = false;
    page.mesh.matrixAutoUpdate = false;
    page.mesh.visible = false;
    page.mesh.userData.notShadowCaster = true;
    this.add(page.mesh);
    square.pages.push(page);
    return page;
  }

  /** `page` of `square` has `count` new blades at its end: count them and upload them. */
  #uploaded(square: Square, page: Page, count: number) {
    const first = page.count;
    page.count += count;
    square.count += count;
    const { grassRoot, grassData, grassWind } = page.mesh.geometry.attributes as Record<string, BufferAttribute>;
    for (const [a, size] of [
      [grassRoot, 4],
      [grassData, 4],
      [grassWind, 1],
    ] as [BufferAttribute, number][]) {
      a.addUpdateRange(first * size, count * size);
      a.needsUpdate = true;
    }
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

  #drop(page: Page) {
    page.mesh.geometry.dispose();
    this.remove(page.mesh);
  }

  /** Frees `square`'s blades and meshes; it places them again when it comes into view. */
  #release(square: Square) {
    if (this.#job?.square === square) this.#job = null;
    for (const page of square.pages) this.#drop(page);
    square.pages = [];
    square.count = 0;
    square.cached = square.placing = -1;
    // A job in flight or a band received belongs to what it had.
    square.epoch++;
    square.job = 0;
    square.bands = 0;
    square.memo = [];
  }

  /** Frees every square's blades, the workers and the field's materials. */
  override dispose(): void {
    for (const { squares } of this.#tiles.values()) for (const s of squares) this.#release(s);
    this.#tiles.clear();
    if (this.#pool) for (const slot of this.#pool) slot.worker.terminate();
    this.#pool = false;
    this.#jobs.clear();
    this.#received.length = 0;
    this.#queue = [];
    this.#checkSettled();
    this.nearMaterial.dispose();
    this.farMaterial.dispose();
  }
}

/** How many of `square`'s blades (over its pages, in share order) have share ≤ `threshold`. */
function drawnCount(square: Square, threshold: number) {
  for (const page of square.pages) {
    if (page.count > 0 && !(page.root[(page.count - 1) * 4 + 3] <= threshold)) return page.first + upperBound(page.root, page.count, threshold);
  }
  return square.count;
}

/** How many of a square's `count` blades (share in `root`'s w, sorted) have share ≤ `threshold`. */
function upperBound(root: Float32Array, count: number, threshold: number) {
  let [lo, hi] = [0, count];
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (root[mid * 4 + 3] <= threshold) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
