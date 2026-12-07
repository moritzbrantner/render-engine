/** Quality profile names, lowest first. */
export type QualityProfile = 'low' | 'medium' | 'high';

/** The shadow options and budgets a profile sets (render-engine `QualitySettings`). */
export interface QualitySettings {
  /** `Lighting` constructor `shadowMapSize`. */
  shadowMapSize: number;
  /** `Lighting` constructor `pointShadowMapSize`. */
  pointShadowMapSize: number;
  /** At most this many sun cascades: a sun with fewer keeps its own. */
  sunCascades: number;
  shadowFilter: 'gaussian' | 'hardware2x2';
  cascadeUpdateIntervals: number[];
  minCasterTexels: number;
  /** Point lights that keep their shadows, nearest the camera first; `null`: the device's limit. */
  maxShadowedPointLights: number | null;
  /** Spot lights that keep their shadows, likewise. */
  maxShadowedSpotLights: number | null;
  /** The share (0 to 1) of their spawns `cosmetic` particle emitters keep. */
  cosmeticParticles: number;
  /** The water effects to draw (`Lighting.waterEffects`, render-engine#229): none on low, all but caustics on medium, all on high. */
  waterEffects: ('localFlow' | 'waves' | 'foam' | 'caustics')[];
  /** Light shafts through the height fog's glow (render-engine#279): off on low, half on medium, full on high; WebGL 2 draws none (`noLightShafts`). */
  lightShafts: 'off' | 'half' | 'full';
  /** Texture anisotropy (render-engine#262): 4 on low, 8 on medium, 16 on high; set with `applyTextureQuality`. */
  textureAnisotropy: number;
}

/** What the device offers (render-engine `Capabilities`). */
export interface Capabilities {
  maxTextureSize: number;
  maxTextureArrayLayers: number;
  msaaSamples: number;
  clusteredLighting: boolean;
  gpuCulling: boolean;
  sky: boolean;
  unclippedDepth: boolean;
  timestamps: boolean;
  /** Most point lights with shadows (`WEBGL2_SHADOWED_LIGHTS` on WebGL 2). */
  maxShadowedPointLights: number;
  /** Most spot lights with shadows. */
  maxShadowedSpotLights: number;
  /** The `EXT_texture_filter_anisotropic` limit, 1 to 16 (1 without it). */
  maxAnisotropy: number;
  /** Light shafts (render-engine#279): false on WebGL 2. */
  lightShafts: boolean;
}

export type Degradation =
  | { kind: 'shadowMapSize'; map: 'directional' | 'point'; asked: number; got: number }
  | { kind: 'shadowedLights'; light: 'point' | 'spot'; asked: number; got: number }
  | { kind: 'perFragmentLights' }
  | { kind: 'msaa'; asked: number; got: number }
  | { kind: 'noSky' }
  | { kind: 'noLightShafts' }
  | { kind: 'anisotropy'; asked: number; got: number };

export interface ResolvedQuality {
  profile: QualityProfile;
  settings: QualitySettings;
  /** What differs from the profile, or from the default renderer, because the device lacks it. */
  degradations: Degradation[];
  /** What it was resolved against. */
  capabilities: Capabilities;
}

/** Per profile, the settings it asks for (`quality-profiles.json`, shared with render-engine). */
export const QUALITY_PROFILES: Readonly<Record<QualityProfile, Readonly<QualitySettings>>>;
export const PROFILES: readonly QualityProfile[];
/** MSAA samples of the HDR pass. */
export const MSAA_SAMPLES: 4;
/** Shadowed point lights, and shadowed spot lights, the WebGL 2 port draws at most. */
export const WEBGL2_SHADOWED_LIGHTS: 4;

/** What a WebGL 2 context (three's `renderer.getContext()`) offers the port. */
export function webgl2Capabilities(gl: WebGL2RenderingContext): Capabilities;
/** A profile within `capabilities`; throws on an unknown profile name. */
export function resolveQuality(profile: QualityProfile, capabilities: Capabilities): ResolvedQuality;
/**
 * The `Lighting` constructor's shadow map sizes under `resolved`: the page's own (default the
 * Lighting defaults), no larger than the profile's; `high` keeps them within the texture limit.
 */
export function lightingOptions(
  resolved: ResolvedQuality,
  own?: { shadowMapSize?: number; pointShadowMapSize?: number },
): { shadowMapSize: number; pointShadowMapSize: number };
/**
 * Limits a `Lighting` to `resolved` (render-engine `ResolvedQuality::apply`): at most `sunCascades`
 * cascades, cascades redrawn no more often and casters dropped no smaller than the profile asks,
 * the hardware filter where it asks, and its shadowed-light budgets (the device's limit where the
 * profile sets none); what is already cheaper stays, and `high` changes nothing but that limit.
 * Again after replacing `lighting.sun`.
 */
export function applyQuality(
  lighting: {
    shadowFilter: string;
    cascadeUpdateIntervals: number[];
    minCasterTexels: number;
    maxShadowedPointLights: number;
    maxShadowedSpotLights: number;
    sun: { shadows: { numCascades: number } | null } | null;
  },
  resolved: ResolvedQuality,
): void;
/**
 * Sets a `ParticleEmitter`'s cosmetic particle budget to the profile's (render-engine
 * `ResolvedQuality::apply_particles`); only emitters described `cosmetic: true` spawn fewer.
 */
export function applyParticleQuality(emitter: { cosmeticScale: number }, resolved: ResolvedQuality): void;
/**
 * Sets the profile's texture anisotropy (render-engine `ResolvedQuality::apply_textures`) on
 * `textureFromData` textures whose sampler has no `anisotropyClamp` and filters linearly.
 */
export function applyTextureQuality(textures: Iterable<import('three').Texture>, resolved: ResolvedQuality): void;
/**
 * `lights` with the shadows of all but the `max` shadowed ones nearest to `eye` left out (equally
 * near ones in list order); `lights` itself when every shadow stays. `Lighting` applies its
 * budgets with it.
 */
export function shadowBudget<L extends { position: [number, number, number]; shadows?: unknown }>(
  lights: L[],
  max: number,
  eye: [number, number, number],
): L[];
