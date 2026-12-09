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
    uniforms: {
        foliageVolume?: {
            value: Vector4[];
        };
    };
}
/**
 * A crown's defaults besides its ellipsoid (render-engine `FoliageVolume::crown`): crown normals
 * from 0.15 at the camera to 0.9 from 40 m, interior shade to half, an optical depth of 1.6 per
 * radius, 0.15 of it on the sunlit front, a faint pale green sheen.
 */
export declare const CROWN_DEFAULTS: Readonly<Omit<FoliageVolume, 'centre' | 'radii'>>;
/** A crown centred at `centre` with half-axes `radii` (object frame, m), with the defaults (render-engine `FoliageVolume::crown`). */
export declare function crownVolume(centre: Triple, radii: Triple): FoliageVolume;
/** The crown inscribed in the box `min`..`max` (object frame): a kit piece's leaves' bounds (render-engine `FoliageVolume::from_bounds`). */
export declare function crownFromBounds(min: Triple, max: Triple): FoliageVolume;
/** The crown's outward normal at `local` (object frame; not normalised), render-engine `FoliageVolume::gradient`. */
export declare function crownGradient(volume: FoliageVolume, local: Triple): number[];
/** How deep `local` lies in the crown, 0 at its shell (and outside) to 1 at its centre (`FoliageVolume::depth`). */
export declare function crownDepth(volume: FoliageVolume, local: Triple): number;
/** The crown normal's share at `local` seen from `distance` metres (`FoliageVolume::share`). */
export declare function crownShare(volume: FoliageVolume, distance: number, local: Triple): number;
/**
 * How far, in radii, light from `towardsLight` (object frame) crosses the crown before it reaches
 * `local` (`FoliageVolume::light_path`).
 */
export declare function crownLightPath(volume: FoliageVolume, local: Triple, towardsLight: Triple): number;
/**
 * A LitMaterial's crown volume, resolved and clamped as render-engine's `material_uniform` clamps
 * it: `{ volume, defines, uniforms }`, volume null without one (or on an unlit material). `volume`
 * takes `{ centre, radii }` and any of `CROWN_DEFAULTS`' fields.
 */
export declare function resolveFoliageVolume(volume: FoliageVolumeOptions | null | undefined, unlit?: boolean): ResolvedFoliageVolume;
/** The vertex stage's part: the object's frame and the position in it, as the fragment needs them. */
export declare const foliageVolumeVertexDeclarations: string;
/** In the vertex stage's main, once `world` holds the wind-moved world position. */
export declare const foliageVolumeVertexMain: string;
/** The fragment's inputs and the material's uniforms (with `litMaterialUniforms`). */
export declare const foliageVolumeUniforms: string;
/** render-engine `foliage_volume`: the shading normal under the crown, and its light for litRadiance. */
export declare const foliageVolumeShading: string;
export {};
