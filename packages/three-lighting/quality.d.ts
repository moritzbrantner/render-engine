/** Quality profile names, lowest first. */
export type QualityProfile = 'low' | 'medium' | 'high';

/** The shadow options a profile sets (render-engine `QualitySettings`). */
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
}

export type Degradation =
  | { kind: 'shadowMapSize'; map: 'directional' | 'point'; asked: number; got: number }
  | { kind: 'perFragmentLights' }
  | { kind: 'msaa'; asked: number; got: number }
  | { kind: 'noSky' };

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
 * the hardware filter where it asks; what is already cheaper stays, and `high` changes nothing.
 * Again after replacing `lighting.sun`.
 */
export function applyQuality(lighting: { shadowFilter: string; cascadeUpdateIntervals: number[]; minCasterTexels: number; sun: { shadows: { numCascades: number } | null } | null }, resolved: ResolvedQuality): void;
