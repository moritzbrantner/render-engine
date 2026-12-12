// Octahedral impostors (render-engine `impostor::OctahedralImpostor`, #388; Ryan Brucks,
// *Octahedral Impostors*, 2018): a piece drawn far away as one camera-facing card that shows the
// views of an atlas baked around it, as asset-tooling's kits ship their last level
// (`octahedral-impostor-v1`, asset-tooling#1060). The atlas holds `frames × frames` orthographic
// views over the piece's bounding sphere: the albedo and coverage (`baseColorTexture`), the normal
// in the piece's frame and the depth in alpha (`normalMapTexture`), the translucency in red and the
// roughness in green (`metallicRoughnessTexture`). Per fragment the view's place on the grid picks
// three frames (Brucks' triangle), each sampled where the fragment's ray meets the surface its
// depth gives (two parallax steps), blended by coverage; the fragment shades at that point. As
// `lit.wgsl`'s impostor section computes it; these functions are its CPU reference.

import { BufferAttribute, BufferGeometry, Vector4 } from 'three';

type Triple = readonly number[];

/** Which directions an atlas's frames cover: the upper hemisphere, or the whole sphere. */
export type ImpostorLayout = 'hemi-octahedral' | 'octahedral';

/** An octahedral impostor's atlas (render-engine `OctahedralImpostor`), in its mesh's frame. */
export interface OctahedralImpostor {
  layout: ImpostorLayout;
  /** Views per side of the atlas. */
  frames: number;
  /** The bounding sphere every frame covers (m, the mesh's frame). */
  center: Triple;
  radius: number;
  /** What the depth map's 0 and 1 stand for along a frame's view (m from the centre): `[−radius, radius]` by default. */
  depthRange?: readonly [number, number];
}

const LAYOUTS: readonly string[] = ['hemi-octahedral', 'octahedral'];

const dot = (a: Triple, b: Triple) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Triple, b: Triple) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Triple) => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);

/** The unit direction (towards the viewer) frame `(col, row)` was baked from (`OctahedralImpostor::frame_direction`). */
export function impostorFrameDirection(impostor: OctahedralImpostor, col: number, row: number): number[] {
  const n = impostor.frames;
  const u = (2 * (col + 0.5)) / n - 1;
  const v = (2 * (row + 0.5)) / n - 1;
  if (impostor.layout === 'hemi-octahedral') {
    const x = (u + v) / 2;
    const z = (u - v) / 2;
    return normalize([x, 1 - Math.abs(x) - Math.abs(z), z]);
  }
  const y = 1 - Math.abs(u) - Math.abs(v);
  return normalize(y < 0 ? [(1 - Math.abs(v)) * Math.sign(u), y, (1 - Math.abs(u)) * Math.sign(v)] : [u, y, v]);
}

/** Where `view` (towards the viewer, mesh frame) lies on the grid of frames (`OctahedralImpostor::grid`). */
export function impostorGrid(impostor: OctahedralImpostor, view: Triple): [number, number] {
  const sign = (x: number) => (x < 0 ? -1 : 1);
  const d = [view[0], impostor.layout === 'hemi-octahedral' ? Math.max(view[1], 0) : view[1], view[2]];
  const l1 = Math.max(Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]), 1e-12);
  const p = d.map((c) => c / l1);
  let uv: number[];
  if (impostor.layout === 'hemi-octahedral') uv = [p[0] + p[2], p[0] - p[2]];
  else if (p[1] < 0) uv = [(1 - Math.abs(p[2])) * sign(p[0]), (1 - Math.abs(p[0])) * sign(p[2])];
  else uv = [p[0], p[2]];
  const n = impostor.frames;
  return [clamp(((uv[0] + 1) / 2) * n - 0.5, 0, n - 1), clamp(((uv[1] + 1) / 2) * n - 0.5, 0, n - 1)];
}

/** The three frames a view blends and their weights (`OctahedralImpostor::blend`): `[[col, row], weight]`. */
export function impostorBlend(impostor: OctahedralImpostor, view: Triple): [[number, number], number][] {
  const g = impostorGrid(impostor, view);
  const last = Math.max(impostor.frames, 2) - 2;
  const b = [Math.min(Math.floor(g[0]), last), Math.min(Math.floor(g[1]), last)];
  const f = [g[0] - b[0], g[1] - b[1]];
  if (f[0] + f[1] <= 1) {
    return [
      [[b[0], b[1]], 1 - f[0] - f[1]],
      [[b[0] + 1, b[1]], f[0]],
      [[b[0], b[1] + 1], f[1]],
    ];
  }
  return [
    [[b[0] + 1, b[1] + 1], f[0] + f[1] - 1],
    [[b[0] + 1, b[1]], 1 - f[1]],
    [[b[0], b[1] + 1], 1 - f[0]],
  ];
}

/** A frame's right and up axes for its direction `view` (`OctahedralImpostor::frame_axes`). */
export function impostorFrameAxes(view: Triple): [number[], number[]] {
  const length = Math.hypot(view[0], view[2]);
  const right = length < 1e-9 ? [1, 0, 0] : [view[2] / length, 0, -view[0] / length];
  return [right, cross(view, right)];
}

/** Where `point` (mesh frame) lies in frame `(col, row)`, as atlas texture coordinates, half a texel inside the frame (`OctahedralImpostor::frame_uv`; v from the top, as glTF and render-engine read it). */
export function impostorFrameUv(impostor: OctahedralImpostor, col: number, row: number, point: Triple, texels: number): [number, number] {
  const view = impostorFrameDirection(impostor, col, row);
  const [right, up] = impostorFrameAxes(view);
  return projectFrame(impostor, col, row, point, right, up, 0.5 / Math.max(texels, 1));
}

function projectFrame(impostor: OctahedralImpostor, col: number, row: number, point: Triple,
  right: Triple, up: Triple, inset: number): [number, number] {
  const q = [point[0] - impostor.center[0], point[1] - impostor.center[1], point[2] - impostor.center[2]];
  const s = clamp(0.5 + dot(q, right) / (2 * impostor.radius), inset, 1 - inset);
  const t = clamp(0.5 - dot(q, up) / (2 * impostor.radius), inset, 1 - inset);
  return [(col + s) / impostor.frames, (row + t) / impostor.frames];
}

/**
 * Frame `(col, row)`'s texture coordinates on the ray from `origin` along `ray` (mesh frame) after
 * `steps` parallax steps, `depth(uv)` reading the depth map (`OctahedralImpostor::parallax_uv`).
 */
export function impostorParallaxUv(
  impostor: OctahedralImpostor,
  col: number,
  row: number,
  origin: Triple,
  ray: Triple,
  texels: number,
  steps: number,
  depth: (uv: [number, number]) => number,
): [number, number] {
  const view = impostorFrameDirection(impostor, col, row);
  const [lo, hi] = impostor.depthRange ?? [-impostor.radius, impostor.radius];
  let denom = dot(ray, view);
  if (Math.abs(denom) < 1e-4) denom = -1e-4;
  const plane = dot([origin[0] - impostor.center[0], origin[1] - impostor.center[1], origin[2] - impostor.center[2]], view);
  const [right, up] = impostorFrameAxes(view);
  const inset = 0.5 / Math.max(texels, 1);
  const uvAt = (offset: number) => {
    const t = (offset - plane) / denom;
    const point = [origin[0] + ray[0] * t, origin[1] + ray[1] * t, origin[2] + ray[2] * t];
    return projectFrame(impostor, col, row, point, right, up, inset);
  };
  let uv = uvAt(0);
  for (let s = 0; s < steps; s++) uv = uvAt(lo + depth(uv) * (hi - lo));
  return uv;
}

/**
 * The card an impostor LitMaterial draws (`OctahedralImpostor::card`): four corners whose UVs place
 * them on the camera-facing quad (the vertex shader ignores their positions), at corners of the
 * sphere's box, so culling and bounds see the whole sphere.
 */
export function impostorCard(impostor: OctahedralImpostor): BufferGeometry {
  const [cx, cy, cz] = impostor.center;
  const r = impostor.radius;
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array([cx - r, cy + r, cz + r, cx + r, cy + r, cz - r, cx - r, cy - r, cz - r, cx + r, cy - r, cz + r]), 3));
  g.setAttribute('normal', new BufferAttribute(new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0]), 3));
  g.setAttribute('uv', new BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), 2));
  g.setIndex([2, 3, 1, 2, 1, 0]);
  return g;
}

/** An impostor resolved for a LitMaterial (`resolveImpostor`). */
export interface ResolvedImpostor {
  impostor: Readonly<OctahedralImpostor> | null;
  defines: Record<string, string>;
  uniforms: { impostor?: { value: Vector4 }; impostorGrid?: { value: Vector4 } };
}

/** A LitMaterial's `impostor` (#388): its defines and uniforms; the depth parallax needs the normal map. */
export function resolveImpostor(impostor: OctahedralImpostor | null | undefined, normalMap: boolean): ResolvedImpostor {
  if (!impostor) return { impostor: null, defines: {}, uniforms: {} };
  if (!LAYOUTS.includes(impostor.layout)) throw new Error(`unknown impostor layout ${impostor.layout}`);
  if (!(impostor.frames >= 1 && impostor.radius > 0)) throw new Error('an impostor needs frames and a radius');
  const [lo, hi] = normalMap ? (impostor.depthRange ?? [-impostor.radius, impostor.radius]) : [0, 0];
  const defines: Record<string, string> = { LIT_IMPOSTOR: '', LIT_GIVEN_SUN_SHADOW: '' };
  if (impostor.layout === 'octahedral') defines.LIT_IMPOSTOR_OCTAHEDRAL = '';
  return {
    impostor: Object.freeze({ ...impostor, center: [...impostor.center], depthRange: [lo, hi] as const }),
    defines,
    uniforms: {
      impostor: { value: new Vector4(impostor.center[0], impostor.center[1], impostor.center[2], impostor.radius) },
      impostorGrid: { value: new Vector4(Math.min(Math.max(Math.round(impostor.frames), 1), 64), impostor.layout === 'octahedral' ? 1 : 0, lo, hi) },
    },
  };
}

// The atlas's frames, grid and card in GLSL, for the lit pass and the shadow passes alike.
const impostorCommon = /* glsl */ `
// The atlas (#388): the sphere's centre (mesh frame) and radius; frames per side, 1 for the
// whole-sphere layout, the depth range (m).
uniform vec4 impostor;
uniform vec4 impostorGrid;
// The viewer of a projection m (clip from world): xyz / w its position, or w 0 and xyz the unit
// direction towards it (orthographic; render-engine projection_viewer).
vec4 impostorViewer(mat4 m) {
    vec4 a = vec4(m[0].x, m[1].x, m[2].x, m[3].x);
    vec4 b = vec4(m[0].y, m[1].y, m[2].y, m[3].y);
    vec4 c = vec4(m[0].w, m[1].w, m[2].w, m[3].w);
    vec3 p = vec3(dot(a.yzw, cross(b.yzw, c.yzw)), -dot(a.xzw, cross(b.xzw, c.xzw)), dot(a.xyw, cross(b.xyw, c.xyw)));
    float w = -dot(a.xyz, cross(b.xyz, c.xyz));
    if (abs(w) <= 1e-6 * length(p)) {
        vec3 depth = vec3(m[0].z, m[1].z, m[2].z);
        return vec4(normalize(p) * (dot(depth, p) >= 0.0 ? 1.0 : -1.0), 0.0);
    }
    return vec4(p / w, 1.0);
}
// The card's corner uv (its TEXCOORD_0) in the world for an object placed by model, facing
// viewer over the sphere (render-engine impostor_corner).
vec3 impostorCorner(mat4 model, vec2 uv, vec4 viewer) {
    mat3 linear = mat3(model);
    float scale = max(length(linear[0]), max(length(linear[1]), length(linear[2])));
    vec3 centre = (model * vec4(impostor.xyz, 1.0)).xyz;
    float r = impostor.w * scale;
    vec3 f = viewer.xyz;
    float half_ = r;
    if (viewer.w != 0.0) {
        vec3 toViewer = viewer.xyz - centre;
        float d = max(length(toViewer), 1e-4);
        f = toViewer / d;
        half_ = r * min(d * inversesqrt(max(d * d - r * r, 0.0625 * d * d)), 4.0);
    }
    vec3 upHint = abs(f.y) > 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    vec3 right = normalize(cross(upHint, f));
    vec3 up = cross(f, right);
    if (determinant(linear) < 0.0) right = -right;
    vec2 corner = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return centre + (right * corner.x + up * corner.y) * half_;
}
`;

const impostorSampling = /* glsl */ `
#define IMPOSTOR_STEPS 2
vec3 impostorFrameDirection(vec2 frame) {
    float n = impostorGrid.x;
    float u = 2.0 * (frame.x + 0.5) / n - 1.0;
    float v = 2.0 * (frame.y + 0.5) / n - 1.0;
#ifdef LIT_IMPOSTOR_OCTAHEDRAL
    float y = 1.0 - abs(u) - abs(v);
    return normalize(y < 0.0 ? vec3((1.0 - abs(v)) * sign(u), y, (1.0 - abs(u)) * sign(v)) : vec3(u, y, v));
#else
    float x = (u + v) * 0.5;
    float z = (u - v) * 0.5;
    return normalize(vec3(x, 1.0 - abs(x) - abs(z), z));
#endif
}
// The baker fixes the right axis to +X at either pole.
vec3 impostorFrameRight(vec3 view) {
    vec3 right = vec3(view.z, 0.0, -view.x);
    return dot(right, right) < 1e-18 ? vec3(1.0, 0.0, 0.0) : normalize(right);
}
vec2 impostorGridOf(vec3 view) {
    vec3 d = view;
#ifndef LIT_IMPOSTOR_OCTAHEDRAL
    d.y = max(d.y, 0.0);
#endif
    vec3 p = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-12);
#ifdef LIT_IMPOSTOR_OCTAHEDRAL
    vec2 uv = p.y < 0.0 ? vec2((1.0 - abs(p.z)) * (p.x < 0.0 ? -1.0 : 1.0), (1.0 - abs(p.x)) * (p.z < 0.0 ? -1.0 : 1.0)) : p.xz;
#else
    vec2 uv = vec2(p.x + p.z, p.x - p.z);
#endif
    float n = impostorGrid.x;
    return clamp((uv + 1.0) * 0.5 * n - 0.5, vec2(0.0), vec2(n - 1.0));
}
vec2 impostorUv(vec2 cell, vec3 q, vec3 right, vec3 up, float radius, float inset) {
    vec2 st = vec2(0.5 + dot(q, right) / (2.0 * radius), 0.5 - dot(q, up) / (2.0 * radius));
    return (cell + clamp(st, vec2(inset), vec2(1.0 - inset))) / impostorGrid.x;
}
// The blended frames at the card point (world) of an object placed at origin whose normal matrix
// is normalMatrix, seen from viewer (render-engine impostor_sample): the albedo times the
// coverage and the coverage, the normal, the translucency and roughness, and the surface point
// (mesh frame), each times the coverage.
struct ImpostorSample {
    vec4 color;
    vec3 normal;
    vec2 data;
    vec3 point;
};
ImpostorSample impostorSample(vec3 point, vec3 origin, mat3 normalMatrix, vec4 viewer, bool full) {
    mat3 localFromWorld = transpose(normalMatrix);
    vec3 o = localFromWorld * (point - origin);
    vec3 view;
    vec3 ray;
    if (viewer.w == 0.0) {
        view = normalize(localFromWorld * viewer.xyz);
        ray = -view;
    } else {
        vec3 eye = localFromWorld * (viewer.xyz - origin);
        view = normalize(eye - impostor.xyz);
        ray = normalize(o - eye);
    }
    vec2 g = impostorGridOf(view);
    vec2 base = min(floor(g), vec2(max(impostorGrid.x, 2.0) - 2.0));
    vec2 f = g - base;
    vec2 frames[3];
    vec3 weights;
    frames[1] = base + vec2(1.0, 0.0);
    frames[2] = base + vec2(0.0, 1.0);
    if (f.x + f.y <= 1.0) {
        frames[0] = base;
        weights = vec3(1.0 - f.x - f.y, f.x, f.y);
    } else {
        frames[0] = base + vec2(1.0);
        weights = vec3(f.x + f.y - 1.0, 1.0 - f.y, 1.0 - f.x);
    }
    float texels = float(textureSize(baseColorTexture, 0).x) / impostorGrid.x;
    float inset = 0.5 / max(texels, 1.0);
    ImpostorSample s;
    s.color = vec4(0.0);
    s.normal = vec3(0.0);
    s.data = vec2(0.0);
    s.point = vec3(0.0);
    for (int k = 0; k < 3; k++) {
        vec2 cell = frames[k];
        vec3 fd = impostorFrameDirection(cell);
        vec3 right = impostorFrameRight(fd);
        vec3 up = cross(fd, right);
        float denom = dot(ray, fd);
        denom = abs(denom) < 1e-4 ? -1e-4 : denom;
        float plane = dot(o - impostor.xyz, fd);
        vec3 p = o + ray * ((0.0 - plane) / denom);
        vec2 uv = impostorUv(cell, p - impostor.xyz, right, up, impostor.w, inset);
        for (int step = 0; step < IMPOSTOR_STEPS; step++) {
#ifdef LIT_NORMAL_MAP
            float depth = LIT_SAMPLE(normalMapTexture, uv).a;
#else
            float depth = 0.5;
#endif
            float offset = impostorGrid.z + depth * (impostorGrid.w - impostorGrid.z);
            p = o + ray * ((offset - plane) / denom);
            uv = impostorUv(cell, p - impostor.xyz, right, up, impostor.w, inset);
        }
        vec4 albedo = LIT_SAMPLE(baseColorTexture, uv);
        float w = weights[k] * albedo.a;
        s.color += vec4(albedo.rgb * w, w);
        s.point += p * w;
        if (full) {
#ifdef LIT_NORMAL_MAP
            s.normal += (LIT_SAMPLE(normalMapTexture, uv).rgb * 2.0 - 1.0) * w;
#endif
#ifdef LIT_METALLIC_ROUGHNESS_TEXTURE
            s.data += LIT_SAMPLE(metallicRoughnessTexture, uv).rg * w;
#endif
        }
    }
    return s;
}
`;

/** The lit vertex stage's impostor declarations (LIT_IMPOSTOR). */
export const impostorVertexDeclarations: string = /* glsl */ `#ifdef LIT_IMPOSTOR
${impostorCommon}
// The card unbent by the wind (where the fragments sample the atlas, so the picture sways with
// the card) and the object's origin.
out vec3 vImpostorPoint;
flat out vec3 vImpostorOrigin;
#endif
`;

/**
 * The lit vertex stage's impostor main part: the card's corner facing the camera replaces the
 * vertex (before the wind bends it), its normal the camera's way.
 */
export const impostorVertexMain: string = /* glsl */ `#ifdef LIT_IMPOSTOR
    // An octahedral impostor's card (render-engine impostor_vertex, #388).
    world = vec4(impostorCorner(model, uv, vec4(cameraPosition, 1.0)), 1.0);
    n = normalize(cameraPosition - world.xyz);
    vec3 litCard = world.xyz;
    vImpostorPoint = litCard;
    vImpostorOrigin = litObjectMatrix()[3].xyz;
#endif
`;

/** The lit fragment stage's impostor shading: the material sample its atlas gives (LIT_IMPOSTOR). */
export const impostorShading: string = /* glsl */ `#ifdef LIT_IMPOSTOR
${impostorCommon}
in vec3 vImpostorPoint;
flat in vec3 vImpostorOrigin;
${impostorSampling}
// The blended frames as a material sample; sets the surface point (vWorld), its normal and the
// sun's shadow there, looked up no deeper than the card the shadow maps hold through the sphere's
// centre (render-engine impostor_shade).
MaterialSample impostorMaterial() {
    ImpostorSample s = impostorSample(vImpostorPoint, vImpostorOrigin, vObjectNormal, vec4(cameraPosition, 1.0), true);
    float a = max(s.color.a, 1e-6);
    mat3 worldFromLocal = inverse(transpose(vObjectNormal));
    litWorld = vImpostorOrigin + worldFromLocal * (s.point / a);
    MaterialSample m;
    m.Nw = vec3(0.0);
    m.baseColor = vec4(vColor.rgb * baseColor.rgb * (s.color.rgb / a), s.color.a);
    m.emissive = emissive;
    m.metallic = 0.0;
    m.perceptualRoughness = perceptualRoughness;
    m.diffuseOcclusion = 1.0;
    vec3 local = s.normal / a;
    m.Nt = dot(local, local) > 1e-12 ? normalize(local) : vec3(0.0, 1.0, 0.0);
#ifdef LIT_NORMAL_MAP
    litImpostorNormal = normalize(vObjectNormal * m.Nt);
#else
    litImpostorNormal = normalize(vNormal);
#endif
#ifdef LIT_METALLIC_ROUGHNESS_TEXTURE
    vec2 data = s.data / a;
    litImpostorTranslucency = data.x;
    m.perceptualRoughness *= data.y;
#endif
    litSunShadow = 1.0;
    litSunClouds = cloudShadowsOn() ? cloudShadow(litWorld) : 1.0;
    if (sunShadows > 0.5 && hasSun > 0.5) {
        vec3 centre = vImpostorOrigin + worldFromLocal * impostor.xyz;
        float r = impostor.w * max(length(worldFromLocal[0]), max(length(worldFromLocal[1]), length(worldFromLocal[2])));
        float behind = dot(litWorld - centre, directionToLight);
        litSunShadow = sunShadow(litWorld + directionToLight * (max(-behind, 0.0) + 0.02 * r), litImpostorNormal);
    }
    return m;
}
#endif
`;

/** The shadow vertex stage's impostor part: the card faces the shadow view's viewer (LIT_IMPOSTOR; `clip` its clip-from-world). */
export const impostorShadowVertex: string = /* glsl */ `#ifdef LIT_IMPOSTOR
${impostorCommon}
out vec3 vImpostorPoint;
flat out vec3 vImpostorOrigin;
flat out mat3 vImpostorNormal;
vec4 impostorShadowWorld(mat4 model, mat4 clip) {
    vec4 world = vec4(impostorCorner(model, uv, impostorViewer(clip)), 1.0);
    vec3 origin = litObjectMatrix()[3].xyz;
    vImpostorPoint = world.xyz;
    vImpostorOrigin = origin;
    vImpostorNormal = transpose(inverse(mat3(model)));
#ifdef LIT_WIND
    // Bent by the wind as the lit pass bends it.
    world.xyz = windDisplace(world.xyz, origin, vec3(0.0), vec4(1.0));
#endif
    return world;
}
#endif
`;

/** The shadow fragment stage's impostor cut-out (LIT_IMPOSTOR; `clip` its clip-from-world). */
export const impostorShadowFragment: string = /* glsl */ `#ifdef LIT_IMPOSTOR
#define LIT_SAMPLE(t, uv) texture(t, uv)
${impostorCommon}
#ifdef LIT_NORMAL_MAP
uniform sampler2D normalMapTexture;
#endif
${impostorSampling}
in vec3 vImpostorPoint;
flat in vec3 vImpostorOrigin;
flat in mat3 vImpostorNormal;
// The coverage the shadow view sees: the frame nearest its view, where the ray meets its middle
// plane, one sample (render-engine impostor_shadow_coverage).
float impostorCoverage(mat4 clip) {
    vec4 viewer = impostorViewer(clip);
    mat3 localFromWorld = transpose(vImpostorNormal);
    vec3 o = localFromWorld * (vImpostorPoint - vImpostorOrigin);
    vec3 view;
    vec3 ray;
    if (viewer.w == 0.0) {
        view = normalize(localFromWorld * viewer.xyz);
        ray = -view;
    } else {
        vec3 eye = localFromWorld * (viewer.xyz - vImpostorOrigin);
        view = normalize(eye - impostor.xyz);
        ray = normalize(o - eye);
    }
    vec2 cell = floor(impostorGridOf(view) + 0.5);
    vec3 fd = impostorFrameDirection(cell);
    vec3 right = impostorFrameRight(fd);
    vec3 up = cross(fd, right);
    float denom = dot(ray, fd);
    denom = abs(denom) < 1e-4 ? -1e-4 : denom;
    vec3 p = o + ray * (-dot(o - impostor.xyz, fd) / denom);
    float inset = 0.5 * impostorGrid.x / float(textureSize(baseColorTexture, 0).x);
    return texture(baseColorTexture, impostorUv(cell, p - impostor.xyz, right, up, impostor.w, inset)).a;
}
#endif
`;

/**
 * An `octahedral-impostor-v1` layout (a material's `extras.octahedralImpostor`, a descriptor
 * piece's `impostor`, asset-tooling#1060) as LitMaterial's `impostor` (render-engine-kits
 * `scene::impostor`), or null for anything else.
 */
export function impostorLayout(layout: unknown): OctahedralImpostor | null {
  const l = layout as { schema?: unknown; layout?: unknown; frames?: unknown; center?: unknown; radius?: unknown; depthRange?: unknown } | null | undefined;
  if (l?.schema !== 'octahedral-impostor-v1') return null;
  if (l.layout !== 'hemi-octahedral' && l.layout !== 'octahedral') return null;
  const frames = l.frames;
  if (typeof frames !== 'number' || frames < 1 || frames > 64 || typeof l.radius !== 'number' || !Array.isArray(l.center)) return null;
  const depthRange: [number, number] = Array.isArray(l.depthRange) ? [l.depthRange[0] as number, l.depthRange[1] as number] : [-l.radius, l.radius];
  return { layout: l.layout, frames, center: [...(l.center as number[])], radius: l.radius, depthRange };
}
