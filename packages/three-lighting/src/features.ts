// Material feature resolution (render-engine `features`, #399): which of a LitMaterial's
// features compose, which fall back (dropped, with the feature that displaced them), and which
// combinations are rejected. LitMaterial resolves once, in its constructor, and reads the result
// (`LitMaterial.features`); render-engine's `features::resolve` decides the same, both checked
// against the shared cases in tests/fixtures/material-features.json.

/** A material feature whose composition with others `resolveFeatures` decides. */
export type Feature =
  | 'unlit'
  | 'cutOut'
  | 'normalMap'
  | 'objectNormalMap'
  | 'occlusionMap'
  | 'layered'
  | 'layeredAttributeMasks'
  | 'impostor'
  | 'detailNormal'
  | 'moss'
  | 'wetness'
  | 'wear'
  | 'sampling'
  | 'parallax'
  | 'cardFade'
  | 'bakedOcclusion'
  | 'foliageVolume'
  | 'windAttribute';

/** Every feature, in render-engine's `Feature::ALL` order. */
export const FEATURES: readonly Feature[] = Object.freeze([
  'unlit',
  'cutOut',
  'normalMap',
  'objectNormalMap',
  'occlusionMap',
  'layered',
  'layeredAttributeMasks',
  'impostor',
  'detailNormal',
  'moss',
  'wetness',
  'wear',
  'sampling',
  'parallax',
  'cardFade',
  'bakedOcclusion',
  'foliageVolume',
  'windAttribute',
] as const);

/** Why an asked-for feature is not used: displaced by an active feature, or missing one it needs. */
export type FeatureCause = { conflictsWith: Feature } | { requires: Feature };

/** What `resolveFeatures` decided. */
export interface ResolvedFeatures {
  /** The features the material is drawn with, in FEATURES' order. */
  readonly active: readonly Feature[];
  /** Each asked-for feature that is not active, and why. */
  readonly fallbacks: Readonly<Partial<Record<Feature, FeatureCause>>>;
}

/** An active feature brings the other with it: an impostor always cuts out. */
export const FEATURE_IMPLIES: readonly (readonly [Feature, Feature])[] = [['impostor', 'cutOut']];

/** The first falls back while the second is active (render-engine `features::CONFLICTS`). */
export const FEATURE_CONFLICTS: readonly (readonly [Feature, Feature])[] = [
  ['layered', 'impostor'],
  ['cardFade', 'impostor'],
  ['normalMap', 'layered'],
  ['occlusionMap', 'layered'],
  ['wear', 'layered'],
  ['sampling', 'layered'],
  ['parallax', 'layered'],
  ['detailNormal', 'unlit'],
  ['moss', 'unlit'],
  ['wetness', 'unlit'],
  ['foliageVolume', 'unlit'],
  ['bakedOcclusion', 'unlit'],
];

/** The first falls back unless the second is active. */
export const FEATURE_REQUIRES: readonly (readonly [Feature, Feature])[] = [
  ['cardFade', 'cutOut'],
  ['bakedOcclusion', 'occlusionMap'],
  ['layeredAttributeMasks', 'layered'],
];

/**
 * Never both active: render-engine's meshes carry the wind weights and the layered masks in the
 * same four bytes of a vertex, so a material asking for both is rejected on every backend.
 */
export const FEATURE_REJECTS: readonly (readonly [Feature, Feature])[] = [['windAttribute', 'layeredAttributeMasks']];

/**
 * Resolves the features a material asks for: the rules applied in the order IMPLIES, CONFLICTS,
 * REQUIRES, REJECTS (each list in its own order). Throws on a rejected pair.
 */
export function resolveFeatures(requested: Iterable<Feature>): ResolvedFeatures {
  const active = new Set<Feature>();
  for (const f of requested) {
    if (!FEATURES.includes(f)) throw new Error(`unknown material feature ${f}`);
    active.add(f);
  }
  const fallbacks: Partial<Record<Feature, FeatureCause>> = {};
  for (const [a, b] of FEATURE_IMPLIES) if (active.has(a)) active.add(b);
  for (const [a, b] of FEATURE_CONFLICTS) {
    if (active.has(a) && active.has(b)) {
      active.delete(a);
      fallbacks[a] = Object.freeze({ conflictsWith: b });
    }
  }
  for (const [a, b] of FEATURE_REQUIRES) {
    if (active.has(a) && !active.has(b)) {
      active.delete(a);
      fallbacks[a] = Object.freeze({ requires: b });
    }
  }
  for (const [a, b] of FEATURE_REJECTS) {
    if (active.has(a) && active.has(b)) throw new Error(`a material cannot have both ${a} and ${b}`);
  }
  return Object.freeze({ active: Object.freeze(FEATURES.filter((f) => active.has(f))), fallbacks: Object.freeze(fallbacks) });
}
