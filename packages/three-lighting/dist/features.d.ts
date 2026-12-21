/** A material feature whose composition with others `resolveFeatures` decides. */
export type Feature = 'unlit' | 'cutOut' | 'normalMap' | 'objectNormalMap' | 'occlusionMap' | 'layered' | 'layeredAttributeMasks' | 'impostor' | 'detailNormal' | 'moss' | 'wetness' | 'wear' | 'sampling' | 'parallax' | 'cardFade' | 'bakedOcclusion' | 'foliageVolume' | 'windAttribute';
/** Every feature, in render-engine's `Feature::ALL` order. */
export declare const FEATURES: readonly Feature[];
/** Why an asked-for feature is not used: displaced by an active feature, or missing one it needs. */
export type FeatureCause = {
    conflictsWith: Feature;
} | {
    requires: Feature;
};
/** What `resolveFeatures` decided. */
export interface ResolvedFeatures {
    /** The features the material is drawn with, in FEATURES' order. */
    readonly active: readonly Feature[];
    /** Each asked-for feature that is not active, and why. */
    readonly fallbacks: Readonly<Partial<Record<Feature, FeatureCause>>>;
}
/** An active feature brings the other with it: an impostor always cuts out. */
export declare const FEATURE_IMPLIES: readonly (readonly [Feature, Feature])[];
/** The first falls back while the second is active (render-engine `features::CONFLICTS`). */
export declare const FEATURE_CONFLICTS: readonly (readonly [Feature, Feature])[];
/** The first falls back unless the second is active. */
export declare const FEATURE_REQUIRES: readonly (readonly [Feature, Feature])[];
/**
 * Never both active: render-engine's meshes carry the wind weights and the layered masks in the
 * same four bytes of a vertex, so a material asking for both is rejected on every backend.
 */
export declare const FEATURE_REJECTS: readonly (readonly [Feature, Feature])[];
/**
 * Resolves the features a material asks for: the rules applied in the order IMPLIES, CONFLICTS,
 * REQUIRES, REJECTS (each list in its own order). Throws on a rejected pair.
 */
export declare function resolveFeatures(requested: Iterable<Feature>): ResolvedFeatures;
