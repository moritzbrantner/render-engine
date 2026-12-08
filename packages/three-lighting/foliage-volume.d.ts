import type { Vector4 } from 'three';

type Vec3 = readonly [number, number, number] | number[];

/**
 * A crown's volume (render-engine `FoliageVolume`, #342): the ellipsoid a tree's or bush's leaves
 * fill, in the object's (or instance's) frame, and how it shades the leaves in it.
 */
export interface FoliageVolume {
  /** The ellipsoid's centre in the object's frame (m). */
  centre: Vec3;
  /** Its half-axes along the object's x, y and z (m). */
  radii: Vec3;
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
  sheen: Vec3;
  /** The leaf sheen's perceptual roughness. */
  sheenRoughness: number;
}

/** A crown's defaults besides its ellipsoid (render-engine `FoliageVolume::crown`). */
export const CROWN_DEFAULTS: Readonly<Omit<FoliageVolume, 'centre' | 'radii'>>;
/** A crown centred at `centre` with half-axes `radii` (object frame, m), with the defaults. */
export function crownVolume(centre: Vec3, radii: Vec3): FoliageVolume;
/** The crown inscribed in the box `min`..`max` (object frame): a kit piece's leaves' bounds. */
export function crownFromBounds(min: Vec3, max: Vec3): FoliageVolume;
/** The crown's outward normal at `local` (object frame; not normalised). */
export function crownGradient(volume: FoliageVolume, local: Vec3): number[];
/** How deep `local` lies in the crown, 0 at its shell (and outside) to 1 at its centre. */
export function crownDepth(volume: FoliageVolume, local: Vec3): number;
/** The crown normal's share at `local` seen from `distance` metres. */
export function crownShare(volume: FoliageVolume, distance: number, local: Vec3): number;
/** How far, in radii, light from `towardsLight` (object frame) crosses the crown before it reaches `local`. */
export function crownLightPath(volume: FoliageVolume, local: Vec3, towardsLight: Vec3): number;
/** A LitMaterial's crown volume, resolved and clamped as render-engine's `material_uniform` clamps it. */
export function resolveFoliageVolume(
  volume: (Partial<FoliageVolume> & Pick<FoliageVolume, 'centre' | 'radii'>) | null | undefined,
  unlit?: boolean,
): {
  volume: Readonly<FoliageVolume> | null;
  defines: Record<string, string>;
  uniforms: { foliageVolume?: { value: Vector4[] } };
};
export const foliageVolumeVertexDeclarations: string;
export const foliageVolumeVertexMain: string;
export const foliageVolumeUniforms: string;
export const foliageVolumeShading: string;
