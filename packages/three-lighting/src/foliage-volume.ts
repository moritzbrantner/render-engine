// Crown volume (render-engine `FoliageVolume`, #342): the ellipsoid a tree's or bush's leaves fill,
// in the object's (or instance's) frame, and how it shades them as one soft mass: the shading
// normal leans to the crown's normal by a share that grows with distance (a normal map's slopes
// stay on top), the interior takes a share of the indirect light, the sun's way through the crown
// sets an optical depth the transmitted light (and a share of the sunlit front) falls off by, and a
// broad sheen of the sun lies on the crown's normal. As `lit.wgsl`'s `foliage_volume` computes it.

import { Vector4 } from 'three';

/** Three numbers: a point, half-axes or a colour. */
type Triple = readonly number[];

/**
 * A crown's volume (render-engine `FoliageVolume`, #342): the ellipsoid a tree's or bush's leaves
 * fill, in the object's (or instance's) frame, and how it shades the leaves in it.
 */
export interface FoliageVolume {
  /** The ellipsoid's centre in the object's frame (m). */
  centre: Triple;
  /** Its half-axes along the object's x, y and z (m). */
  radii: Triple;
  /** The share of the crown's normal in the shading normal at the camera, 0 to 1. */
  nearShare: number;
  /** Its share from `far` metres on, 0 to 1. */
  farShare: number;
  /** The distance (m) at which the share reaches `farShare`. */
  far: number;
  /** The share of the indirect light lost at the crown's centre, 0 to 1; none at its shell. */
  interiorShade: number;
  /** The sunlight's optical depth per radius of crown it crosses. */
  density: number;
  /** The share of that optical depth the sunlit front takes, 0 to 1 (the transmitted light takes all of it). */
  selfShadow: number;
  /** The leaf sheen's reflectance, linear RGB, times the leaf's hue (zero: none). */
  sheen: Triple;
  /** The leaf sheen's perceptual roughness. */
  sheenRoughness: number;
}

/** A LitMaterial's `foliageVolume`: its ellipsoid and any of `CROWN_DEFAULTS`' fields. */
export type FoliageVolumeOptions = Partial<FoliageVolume> & Pick<FoliageVolume, 'centre' | 'radii'>;

/** A crown volume resolved for a LitMaterial (`resolveFoliageVolume`). */
export interface ResolvedFoliageVolume {
  volume: Readonly<FoliageVolume> | null;
  defines: Record<string, string>;
  uniforms: { foliageVolume?: { value: Vector4[] } };
}

/**
 * A crown's defaults besides its ellipsoid (render-engine `FoliageVolume::crown`): crown normals
 * from 0.15 at the camera to 0.9 from 40 m, interior shade to half, an optical depth of 1.6 per
 * radius, 0.15 of it on the sunlit front, a faint pale green sheen.
 */
export const CROWN_DEFAULTS: Readonly<Omit<FoliageVolume, 'centre' | 'radii'>> = Object.freeze({
  nearShare: 0.15,
  farShare: 0.9,
  far: 40,
  interiorShade: 0.5,
  density: 1.6,
  selfShadow: 0.15,
  sheen: Object.freeze([0.0175, 0.02, 0.0125]),
  sheenRoughness: 0.55,
});

/** A crown centred at `centre` with half-axes `radii` (object frame, m), with the defaults (render-engine `FoliageVolume::crown`). */
export function crownVolume(centre: Triple, radii: Triple): FoliageVolume {
  return { ...CROWN_DEFAULTS, centre: [...centre], radii: [...radii], sheen: [...CROWN_DEFAULTS.sheen] };
}

/** The crown inscribed in the box `min`..`max` (object frame): a kit piece's leaves' bounds (render-engine `FoliageVolume::from_bounds`). */
export function crownFromBounds(min: Triple, max: Triple): FoliageVolume {
  return crownVolume(
    min.map((v, i) => (v + max[i]) / 2),
    min.map((v, i) => Math.max((max[i] - v) / 2, 1e-3)),
  );
}

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi);
const smoothstep = (e0: number, e1: number, x: number) => {
  if (!(e1 > e0)) return x < e0 ? 0 : 1;
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};
const radiiOf = (v: FoliageVolume) => v.radii.map((r) => Math.max(r, 1e-3));
const unit = (v: FoliageVolume, local: Triple) => {
  const r = radiiOf(v);
  return local.map((p, i) => (p - v.centre[i]) / r[i]);
};
const length = (a: Triple) => Math.hypot(...a);
const dot = (a: Triple, b: Triple) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The crown's outward normal at `local` (object frame; not normalised), render-engine `FoliageVolume::gradient`. */
export function crownGradient(volume: FoliageVolume, local: Triple): number[] {
  const r = radiiOf(volume);
  return unit(volume, local).map((q, i) => q / r[i]);
}

/** How deep `local` lies in the crown, 0 at its shell (and outside) to 1 at its centre (`FoliageVolume::depth`). */
export function crownDepth(volume: FoliageVolume, local: Triple): number {
  return clamp(1 - length(unit(volume, local)), 0, 1);
}

/** The crown normal's share at `local` seen from `distance` metres (`FoliageVolume::share`). */
export function crownShare(volume: FoliageVolume, distance: number, local: Triple): number {
  const share = volume.nearShare + (volume.farShare - volume.nearShare) * smoothstep(0, volume.far, distance);
  return share * (1 - smoothstep(1.2, 1.8, length(unit(volume, local))));
}

/**
 * How far, in radii, light from `towardsLight` (object frame) crosses the crown before it reaches
 * `local` (`FoliageVolume::light_path`).
 */
export function crownLightPath(volume: FoliageVolume, local: Triple, towardsLight: Triple): number {
  const q = unit(volume, local);
  const r = radiiOf(volume);
  const d0 = towardsLight.map((v, i) => v / r[i]);
  const len = length(d0);
  if (!(len > 0)) return 0;
  const d = d0.map((v) => v / len);
  const b = dot(q, d);
  const c = dot(q, q) - 1;
  const disc = b * b - c;
  if (disc <= 0) return 0;
  const root = Math.sqrt(disc);
  return Math.max(-b + root - Math.max(-b - root, 0), 0);
}

/**
 * A LitMaterial's crown volume, resolved and clamped as render-engine's `material_uniform` clamps
 * it: `{ volume, defines, uniforms }`, volume null without one (or on an unlit material). `volume`
 * takes `{ centre, radii }` and any of `CROWN_DEFAULTS`' fields.
 */
export function resolveFoliageVolume(volume: FoliageVolumeOptions | null | undefined, unlit = false): ResolvedFoliageVolume {
  if (!volume || unlit) return { volume: null, defines: {}, uniforms: {} };
  if (!volume.centre || !volume.radii) throw new Error('foliageVolume needs its centre and radii');
  const v = Object.freeze({ ...CROWN_DEFAULTS, ...volume, centre: [...volume.centre], radii: [...volume.radii], sheen: [...(volume.sheen ?? CROWN_DEFAULTS.sheen)] });
  return {
    volume: v,
    defines: { LIT_FOLIAGE_VOLUME: '' },
    uniforms: {
      foliageVolume: {
        value: [
          new Vector4(...(v.centre as [number, number, number]), clamp(v.nearShare, 0, 1)),
          new Vector4(...(v.radii.map((r) => Math.max(r, 1e-3)) as [number, number, number]), clamp(v.farShare, 0, 1)),
          new Vector4(Math.max(v.far, 1e-3), clamp(v.interiorShade, 0, 1), Math.max(v.density, 0), clamp(v.selfShadow, 0, 1)),
          new Vector4(...(v.sheen.map((c) => Math.max(c, 0)) as [number, number, number]), clamp(v.sheenRoughness, 0, 1)),
        ],
      },
    },
  };
}

/** The vertex stage's part: the object's frame and the position in it, as the fragment needs them. */
export const foliageVolumeVertexDeclarations: string = /* glsl */ `
#ifdef LIT_FOLIAGE_VOLUME
// The crown's frame (#342): the object's normal matrix and the (wind-moved) position in it.
flat out mat3 vVolumeFrame;
out vec3 vVolumeLocal;
#endif
`;

/** In the vertex stage's main, once `world` holds the wind-moved world position. */
export const foliageVolumeVertexMain: string = /* glsl */ `
#ifdef LIT_FOLIAGE_VOLUME
    mat4 volumeObject = litObjectMatrix();
    vVolumeFrame = inverseTranspose3x3(mat3(volumeObject));
    vVolumeLocal = transpose(vVolumeFrame) * (world.xyz - volumeObject[3].xyz);
#endif
`;

/** The fragment's inputs and the material's uniforms (with `litMaterialUniforms`). */
export const foliageVolumeUniforms: string = /* glsl */ `
#ifdef LIT_FOLIAGE_VOLUME
flat in mat3 vVolumeFrame;
in vec3 vVolumeLocal;
// render-engine Material::volume_centre..volume_sheen: centre and near share; half-axes and far
// share; the far share's distance, interior shade, density, self-shadow share; sheen and its
// roughness.
uniform vec4 foliageVolume[4];
// What foliageVolumeShade leaves litRadiance: x the interior's share of the indirect light, y the
// sun's optical depth on the sunlit front, z on the transmitted light, w 1; and the crown's normal.
vec4 litVolume = vec4(0.0);
vec3 litVolumeNormal = vec3(0.0, 1.0, 0.0);
#endif
`;

/** render-engine `foliage_volume`: the shading normal under the crown, and its light for litRadiance. */
export const foliageVolumeShading: string = /* glsl */ `
#ifdef LIT_FOLIAGE_VOLUME
// How far, in radii, light from towardsLight (world, unit) crosses the crown before it reaches q.
float foliageVolumePath(vec3 q, vec3 towardsLight) {
    vec3 d = (transpose(vVolumeFrame) * towardsLight) / foliageVolume[1].xyz;
    float length2 = dot(d, d);
    if (length2 <= 0.0) {
        return 0.0;
    }
    vec3 dir = d * inversesqrt(length2);
    float b = dot(q, dir);
    float c = dot(q, q) - 1.0;
    float disc = b * b - c;
    if (disc <= 0.0) {
        return 0.0;
    }
    float root = sqrt(disc);
    return max(-b + root - max(-b - root, 0.0), 0.0);
}

vec3 foliageVolumeShade(vec3 N, vec3 worldNormal) {
    vec3 vertex = normalize(worldNormal);
    vec3 q = (vVolumeLocal - foliageVolume[0].xyz) / foliageVolume[1].xyz;
    vec3 gradient = vVolumeFrame * (q / foliageVolume[1].xyz);
    float g2 = dot(gradient, gradient);
    vec3 crown = g2 > 1e-12 ? gradient * inversesqrt(g2) : vertex;
    float t = smoothstep(0.0, foliageVolume[2].x, distance(cameraPosition, vWorld));
    float share = mix(foliageVolume[0].w, foliageVolume[1].w, t) * (1.0 - smoothstep(1.2, 1.8, length(q)));
    vec3 n = mix(vertex, crown, share) + (N - vertex * dot(N, vertex));
    float n2 = dot(n, n);
    float depth = clamp(1.0 - length(q), 0.0, 1.0);
    float tau = hasSun > 0.5 ? foliageVolume[2].z * foliageVolumePath(q, directionToLight) : 0.0;
    litVolume = vec4(foliageVolume[2].y * depth, tau * foliageVolume[2].w, tau, 1.0);
    litVolumeNormal = crown;
    return n2 > 1e-12 ? n * inversesqrt(n2) : crown;
}
#endif
`;
