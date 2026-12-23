import type { Texture } from 'three';
/** Quality profile names, lowest first. */
export type QualityProfile = 'low' | 'medium' | 'high';
/** A water effect a profile draws (`Lighting.waterEffects`, render-engine#229). */
export type WaterEffect = 'localFlow' | 'waves' | 'foam' | 'caustics';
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
    waterEffects: WaterEffect[];
    /** Light shafts through the height fog's glow (render-engine#279): off on low, half on medium, full on high; WebGL 2 draws none (`noLightShafts`). */
    lightShafts: 'off' | 'half' | 'full';
    /** Cloud shadows (render-engine#374, `Lighting.cloudShadows`): off on low, on on medium and high; set with `applyCloudShadowQuality`. */
    cloudShadows: boolean;
    /** Texture anisotropy (render-engine#262): 4 on low, 8 on medium, 16 on high; set with `applyTextureQuality`. */
    textureAnisotropy: number;
}
/** A profile's settings as `QUALITY_PROFILES` keeps them, frozen. */
export type ProfileSettings = Readonly<Omit<QualitySettings, 'cascadeUpdateIntervals' | 'waterEffects'> & {
    cascadeUpdateIntervals: readonly number[];
    waterEffects: readonly WaterEffect[];
}>;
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
    /** HDR bloom (render-engine#233): false on WebGL 2 (`bloomSupport`). */
    bloom: boolean;
    /** Screen-space ambient occlusion (render-engine#232): false on WebGL 2 (`ambientOcclusionSupport`). */
    ambientOcclusion: boolean;
    /** Local reflections on water (render-engine#228): false on WebGL 2 (`waterReflectionSupport`). */
    waterReflections: boolean;
    /** The view from inside a water volume (render-engine#230): false on WebGL 2 (`underwaterSupport`). */
    underwater: boolean;
    /** Dynamic render resolution (render-engine#203): false on WebGL 2. */
    renderScale: boolean;
    /** The HUD overlay (render-engine#101): false on WebGL 2, where a page draws its HUD in CSS. */
    overlay: boolean;
}
/**
 * Features a page turns on itself, which no profile sets and WebGL 2, the reduced browser tier
 * (docs/webgl2-fallback.md), does not draw (render-engine `OptionalFeature`), in the order
 * `resolveQuality` lists the missing ones.
 */
export declare const OPTIONAL_FEATURES: readonly ["bloom", "ambientOcclusion", "waterReflections", "underwater", "renderScale", "overlay"];
/** One of `OPTIONAL_FEATURES`. */
export type OptionalFeature = (typeof OPTIONAL_FEATURES)[number];
/** What had to give when a profile was resolved against a device. */
export type Degradation = {
    kind: 'shadowMapSize';
    map: 'directional' | 'point';
    asked: number;
    got: number;
} | {
    kind: 'shadowedLights';
    light: 'point' | 'spot';
    asked: number;
    got: number;
} | {
    kind: 'perFragmentLights';
} | {
    kind: 'msaa';
    asked: number;
    got: number;
} | {
    kind: 'noSky';
} | {
    kind: 'noLightShafts';
} | {
    kind: 'anisotropy';
    asked: number;
    got: number;
} | {
    kind: 'unsupported';
    feature: OptionalFeature;
};
/** A profile resolved against a device (`resolveQuality`). */
export interface ResolvedQuality {
    profile: QualityProfile;
    settings: QualitySettings;
    /** What differs from the profile, or from the default renderer, because the device lacks it. */
    degradations: Degradation[];
    /** What it was resolved against. */
    capabilities: Capabilities;
}
/** The parts of a `Lighting` `applyQuality` limits. */
export interface QualityTarget {
    shadowFilter: string;
    cascadeUpdateIntervals: number[];
    minCasterTexels: number;
    maxShadowedPointLights: number;
    maxShadowedSpotLights: number;
    waterEffects: WaterEffect[];
    sun: {
        shadows: {
            numCascades: number;
        } | null;
    } | null;
}
/** Per profile: the shadow options and budgets it sets (`quality-profiles.json`). */
export declare const QUALITY_PROFILES: Readonly<Record<QualityProfile, ProfileSettings>>;
/** Profile names, lowest first. */
export declare const PROFILES: readonly QualityProfile[];
/** MSAA samples of the HDR pass (render-engine `SAMPLE_COUNT`). */
export declare const MSAA_SAMPLES: 4;
/**
 * Shadow maps the port's lit shader samples per kind (`shaders.js` `MAX_POINT_SHADOWS` and
 * `MAX_SPOT_SHADOWS`): at most this many point and this many spot lights cast shadows on WebGL 2.
 */
export declare const WEBGL2_SHADOWED_LIGHTS: 4;
/**
 * What a WebGL 2 context offers the port, in render-engine's `Capabilities` shape. `gl` is a
 * `WebGL2RenderingContext` (three's `renderer.getContext()`). Point and spot lights are always
 * assigned per fragment here, and there is no GPU culling.
 */
export declare function webgl2Capabilities(gl: WebGL2RenderingContext): Capabilities;
/**
 * The settings of `profile` (`'low'`, `'medium'` or `'high'`) within `capabilities`, with what had
 * to give, in render-engine's order: `{ profile, settings, degradations, capabilities }`. Each
 * degradation is `{ kind: 'shadowMapSize', map: 'directional' | 'point', asked, got }`,
 * `{ kind: 'shadowedLights', light: 'point' | 'spot', asked, got }`, `{ kind: 'perFragmentLights' }`,
 * `{ kind: 'msaa', asked, got }`, `{ kind: 'noSky' }`, `{ kind: 'noLightShafts' }` (WebGL 2 draws no
 * light shafts), `{ kind: 'anisotropy', asked, got }` or `{ kind: 'unsupported', feature }` (one of
 * `OPTIONAL_FEATURES` the device does not draw, whether or not the page turns it on). A budget of `null` (no limit) meets the device's limit when applied, without a degradation.
 */
export declare function resolveQuality(profile: QualityProfile, capabilities: Capabilities): ResolvedQuality;
/**
 * The `Lighting` constructor's options under `resolved`: the shadow map sizes the page would use
 * (`own`, default the Lighting defaults), no larger than the profile's. `high` keeps them, within
 * the texture limit.
 */
export declare function lightingOptions(resolved: ResolvedQuality, own?: {
    shadowMapSize?: number;
    pointShadowMapSize?: number;
}): {
    shadowMapSize: number;
    pointShadowMapSize: number;
};
/**
 * Limits a `Lighting` (made with `lightingOptions(resolved)`) to `resolved`, like render-engine's
 * `ResolvedQuality::apply`: at most `sunCascades` cascades on its sun, each redrawn no more often
 * and dropping casters no smaller than the profile asks, the hardware filter where it asks for it,
 * and its shadowed-light budgets (`maxShadowedPointLights`, `maxShadowedSpotLights`; the device's
 * limit where the profile sets none), and the water effects to the profile's tier
 * (`lighting.waterEffects`, render-engine#229: none on low, all but caustics on medium, all on
 * high). What is already cheaper stays; `high` changes nothing else but the shadowed-light limit.
 * Call it again after replacing `lighting.sun`.
 */
export declare function applyQuality(lighting: QualityTarget, resolved: ResolvedQuality): void;
/**
 * Sets a `ParticleEmitter`'s cosmetic particle budget to the profile's (render-engine
 * `ResolvedQuality::apply_particles`): an emitter described `cosmetic: true` then keeps
 * `cosmeticParticles` of its spawns; the others are untouched. For every emitter, once, or again
 * after changing profile.
 */
export declare function applyParticleQuality(emitter: {
    cosmeticScale: number;
}, resolved: ResolvedQuality): void;
/**
 * Sets `lighting.cloudShadows` to `clouds` where the profile draws them, else null (render-engine
 * `ResolvedQuality::apply_cloud_shadows`, #374: off on low): once, or again after changing profile
 * or clouds.
 */
export declare function applyCloudShadowQuality<C>(lighting: {
    cloudShadows: C | null;
}, resolved: ResolvedQuality, clouds: C | null): void;
/**
 * Sets the profile's texture anisotropy (render-engine `ResolvedQuality::apply_textures`, #262:
 * 4 on low, 8 on medium, 16 on high, within the context's limit) on `textures` made by
 * `textureFromData` whose sampler has no `anisotropyClamp` of its own and filters linearly; the
 * others keep theirs. Changed textures upload again. Until a page calls it, textures sample at 1.
 * New textures take the level as `textureFromData`'s `anisotropy`.
 */
export declare function applyTextureQuality(textures: Iterable<Texture>, resolved: ResolvedQuality): void;
/**
 * `lights` with the shadows of all but the `max` shadowed lights nearest to `eye` (`[x, y, z]`;
 * equally near ones in list order) left out, as render-engine's `ResolvedQuality::apply` leaves
 * them out. Returns `lights` itself when every shadow stays; never changes a light in place.
 * `Lighting` applies its budgets with it each frame.
 */
export declare function shadowBudget<L extends {
    position: ArrayLike<number>;
    shadows?: unknown;
}>(lights: L[], max: number, eye: ArrayLike<number>): L[];
