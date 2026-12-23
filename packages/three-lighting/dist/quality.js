// Rendering quality profiles (render-engine#202, #204): low, medium and high settings over the
// existing shadow options, with budgets for shadowed point and spot lights and for cosmetic
// particles, resolved against what the WebGL 2 context supports. The same three profiles, with the
// same values, drive render-engine's wgpu renderer (`render_engine::quality`); both are checked
// against `quality-profiles.json`. `high` is the default and changes nothing. Game LOD, vegetation
// density, which effects are cosmetic and other content policy stay the game's. Imports only
// `backend.js`, which imports nothing, so a page can pick a profile before it loads a renderer.
import { ambientOcclusionSupport, bloomSupport, underwaterSupport, waterReflectionSupport } from './backend.js';
/**
 * Features a page turns on itself, which no profile sets and WebGL 2, the reduced browser tier
 * (docs/webgl2-fallback.md), does not draw (render-engine `OptionalFeature`), in the order
 * `resolveQuality` lists the missing ones.
 */
export const OPTIONAL_FEATURES = Object.freeze(['bloom', 'ambientOcclusion', 'waterReflections', 'underwater', 'renderScale', 'overlay']);
/** Per profile: the shadow options and budgets it sets (`quality-profiles.json`). */
export const QUALITY_PROFILES = Object.freeze({
    low: Object.freeze({
        shadowMapSize: 1024,
        pointShadowMapSize: 256,
        sunCascades: 2,
        shadowFilter: 'hardware2x2',
        cascadeUpdateIntervals: Object.freeze([1, 2, 2, 2]),
        minCasterTexels: 2,
        maxShadowedPointLights: 1,
        maxShadowedSpotLights: 2,
        cosmeticParticles: 0.25,
        waterEffects: Object.freeze([]),
        lightShafts: 'off',
        cloudShadows: false,
        textureAnisotropy: 4,
    }),
    medium: Object.freeze({
        shadowMapSize: 2048,
        pointShadowMapSize: 512,
        sunCascades: 3,
        shadowFilter: 'gaussian',
        cascadeUpdateIntervals: Object.freeze([1, 1, 2, 2]),
        minCasterTexels: 1,
        maxShadowedPointLights: 2,
        maxShadowedSpotLights: 4,
        cosmeticParticles: 0.5,
        waterEffects: Object.freeze(['localFlow', 'waves', 'foam']),
        lightShafts: 'half',
        cloudShadows: true,
        textureAnisotropy: 8,
    }),
    high: Object.freeze({
        shadowMapSize: 2048,
        pointShadowMapSize: 1024,
        sunCascades: 4,
        shadowFilter: 'gaussian',
        cascadeUpdateIntervals: Object.freeze([1, 1, 1, 1]),
        minCasterTexels: 0,
        maxShadowedPointLights: null,
        maxShadowedSpotLights: null,
        cosmeticParticles: 1,
        waterEffects: Object.freeze(['localFlow', 'waves', 'foam', 'caustics']),
        lightShafts: 'full',
        cloudShadows: true,
        textureAnisotropy: 16,
    }),
});
/** Profile names, lowest first. */
export const PROFILES = Object.freeze(['low', 'medium', 'high']);
/** MSAA samples of the HDR pass (render-engine `SAMPLE_COUNT`). */
export const MSAA_SAMPLES = 4;
/**
 * Shadow maps the port's lit shader samples per kind (`shaders.js` `MAX_POINT_SHADOWS` and
 * `MAX_SPOT_SHADOWS`): at most this many point and this many spot lights cast shadows on WebGL 2.
 */
export const WEBGL2_SHADOWED_LIGHTS = 4;
/**
 * What a WebGL 2 context offers the port, in render-engine's `Capabilities` shape. `gl` is a
 * `WebGL2RenderingContext` (three's `renderer.getContext()`). Point and spot lights are always
 * assigned per fragment here, and there is no GPU culling.
 */
export function webgl2Capabilities(gl) {
    const sampleCounts = gl.getInternalformatParameter(gl.RENDERBUFFER, gl.RGBA16F, gl.SAMPLES);
    return {
        maxTextureSize: gl.getParameter(gl.MAX_TEXTURE_SIZE),
        maxTextureArrayLayers: gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS),
        msaaSamples: Math.min(MSAA_SAMPLES, Math.max(1, ...(sampleCounts ?? [1]))),
        clusteredLighting: false,
        gpuCulling: false,
        sky: Boolean(gl.getExtension('OES_texture_float_linear')),
        unclippedDepth: false,
        timestamps: Boolean(gl.getExtension('EXT_disjoint_timer_query_webgl2')),
        maxShadowedPointLights: WEBGL2_SHADOWED_LIGHTS,
        maxShadowedSpotLights: WEBGL2_SHADOWED_LIGHTS,
        maxAnisotropy: maxAnisotropy(gl),
        // The port draws no light shafts (render-engine#279): the height fog's glow stays analytic.
        lightShafts: false,
        bloom: bloomSupport('webgl2').supported,
        ambientOcclusion: ambientOcclusionSupport('webgl2').supported,
        waterReflections: waterReflectionSupport('webgl2').supported,
        underwater: underwaterSupport('webgl2').supported,
        renderScale: false,
        overlay: false,
    };
}
/** The context's `EXT_texture_filter_anisotropic` limit, within 1 to 16 (1 without it). */
function maxAnisotropy(gl) {
    const ext = gl.getExtension('EXT_texture_filter_anisotropic');
    if (!ext)
        return 1;
    const max = gl.getParameter(ext.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
    return Math.min(16, Math.max(1, Math.floor(max ?? 1)));
}
/**
 * The settings of `profile` (`'low'`, `'medium'` or `'high'`) within `capabilities`, with what had
 * to give, in render-engine's order: `{ profile, settings, degradations, capabilities }`. Each
 * degradation is `{ kind: 'shadowMapSize', map: 'directional' | 'point', asked, got }`,
 * `{ kind: 'shadowedLights', light: 'point' | 'spot', asked, got }`, `{ kind: 'perFragmentLights' }`,
 * `{ kind: 'msaa', asked, got }`, `{ kind: 'noSky' }`, `{ kind: 'noLightShafts' }` (WebGL 2 draws no
 * light shafts), `{ kind: 'anisotropy', asked, got }` or `{ kind: 'unsupported', feature }` (one of
 * `OPTIONAL_FEATURES` the device does not draw, whether or not the page turns it on). A budget of `null` (no limit) meets the device's limit when applied, without a degradation.
 */
export function resolveQuality(profile, capabilities) {
    const asked = QUALITY_PROFILES[profile];
    if (!asked)
        throw new Error(`unknown quality profile ${JSON.stringify(profile)}; one of ${PROFILES.join(', ')}`);
    const settings = { ...asked, cascadeUpdateIntervals: [...asked.cascadeUpdateIntervals], waterEffects: [...asked.waterEffects] };
    const degradations = [];
    const max = capabilities.maxTextureSize;
    for (const [key, map] of [
        ['shadowMapSize', 'directional'],
        ['pointShadowMapSize', 'point'],
    ]) {
        if (settings[key] > max) {
            degradations.push({ kind: 'shadowMapSize', map, asked: settings[key], got: max });
            settings[key] = max;
        }
    }
    for (const [key, light] of [
        ['maxShadowedPointLights', 'point'],
        ['maxShadowedSpotLights', 'spot'],
    ]) {
        const limit = capabilities[key];
        if (settings[key] !== null && settings[key] > limit) {
            degradations.push({ kind: 'shadowedLights', light, asked: settings[key], got: limit });
            settings[key] = limit;
        }
    }
    if (!capabilities.clusteredLighting)
        degradations.push({ kind: 'perFragmentLights' });
    if (capabilities.msaaSamples < MSAA_SAMPLES) {
        degradations.push({ kind: 'msaa', asked: MSAA_SAMPLES, got: capabilities.msaaSamples });
    }
    if (!capabilities.sky)
        degradations.push({ kind: 'noSky' });
    if (settings.lightShafts !== 'off' && !capabilities.lightShafts) {
        degradations.push({ kind: 'noLightShafts' });
        settings.lightShafts = 'off';
    }
    if (settings.textureAnisotropy > capabilities.maxAnisotropy) {
        degradations.push({ kind: 'anisotropy', asked: settings.textureAnisotropy, got: capabilities.maxAnisotropy });
        settings.textureAnisotropy = capabilities.maxAnisotropy;
    }
    for (const feature of OPTIONAL_FEATURES) {
        if (!capabilities[feature])
            degradations.push({ kind: 'unsupported', feature });
    }
    return { profile, settings, degradations, capabilities: { ...capabilities } };
}
/** The `Lighting` defaults: `high` keeps a Lighting's own sizes, within the texture limit. */
const DEFAULT_SIZES = Object.freeze({ shadowMapSize: 2048, pointShadowMapSize: 1024 });
/**
 * The `Lighting` constructor's options under `resolved`: the shadow map sizes the page would use
 * (`own`, default the Lighting defaults), no larger than the profile's. `high` keeps them, within
 * the texture limit.
 */
export function lightingOptions(resolved, own = {}) {
    const sizes = { ...DEFAULT_SIZES, ...own };
    // The profile's sizes are within the texture limit already.
    const limit = (key) => (resolved.profile === 'high' ? resolved.capabilities.maxTextureSize : resolved.settings[key]);
    return {
        shadowMapSize: Math.min(sizes.shadowMapSize, limit('shadowMapSize')),
        pointShadowMapSize: Math.min(sizes.pointShadowMapSize, limit('pointShadowMapSize')),
    };
}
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
export function applyQuality(lighting, resolved) {
    const s = resolved.settings;
    const caps = resolved.capabilities;
    lighting.waterEffects = [...s.waterEffects];
    for (const key of ['maxShadowedPointLights', 'maxShadowedSpotLights']) {
        lighting[key] = Math.min(lighting[key] ?? Infinity, s[key] ?? Infinity, caps[key] ?? Infinity);
    }
    if (resolved.profile === 'high')
        return;
    if (s.shadowFilter === 'hardware2x2')
        lighting.shadowFilter = 'hardware2x2';
    lighting.cascadeUpdateIntervals = s.cascadeUpdateIntervals.map((k, i) => Math.max(k, lighting.cascadeUpdateIntervals?.[i] ?? 1));
    lighting.minCasterTexels = Math.max(lighting.minCasterTexels ?? 0, s.minCasterTexels);
    const shadows = lighting.sun?.shadows;
    if (shadows && shadows.numCascades > s.sunCascades) {
        lighting.sun = { ...lighting.sun, shadows: { ...shadows, numCascades: s.sunCascades } };
    }
}
/**
 * Sets a `ParticleEmitter`'s cosmetic particle budget to the profile's (render-engine
 * `ResolvedQuality::apply_particles`): an emitter described `cosmetic: true` then keeps
 * `cosmeticParticles` of its spawns; the others are untouched. For every emitter, once, or again
 * after changing profile.
 */
export function applyParticleQuality(emitter, resolved) {
    emitter.cosmeticScale = resolved.settings.cosmeticParticles;
}
/**
 * Sets `lighting.cloudShadows` to `clouds` where the profile draws them, else null (render-engine
 * `ResolvedQuality::apply_cloud_shadows`, #374: off on low): once, or again after changing profile
 * or clouds.
 */
export function applyCloudShadowQuality(lighting, resolved, clouds) {
    lighting.cloudShadows = resolved.settings.cloudShadows ? clouds : null;
}
/**
 * Sets the profile's texture anisotropy (render-engine `ResolvedQuality::apply_textures`, #262:
 * 4 on low, 8 on medium, 16 on high, within the context's limit) on `textures` made by
 * `textureFromData` whose sampler has no `anisotropyClamp` of its own and filters linearly; the
 * others keep theirs. Changed textures upload again. Until a page calls it, textures sample at 1.
 * New textures take the level as `textureFromData`'s `anisotropy`.
 */
export function applyTextureQuality(textures, resolved) {
    const level = resolved.settings.textureAnisotropy;
    for (const texture of textures) {
        const s = texture.userData?.sampler;
        if (!s || s.anisotropyClamp != null)
            continue;
        const linear = s.magFilter === 'linear' && s.minFilter === 'linear' && s.mipmapFilter === 'linear';
        const anisotropy = linear ? level : 1;
        if (texture.anisotropy !== anisotropy) {
            texture.anisotropy = anisotropy;
            texture.needsUpdate = true;
        }
    }
}
/**
 * `lights` with the shadows of all but the `max` shadowed lights nearest to `eye` (`[x, y, z]`;
 * equally near ones in list order) left out, as render-engine's `ResolvedQuality::apply` leaves
 * them out. Returns `lights` itself when every shadow stays; never changes a light in place.
 * `Lighting` applies its budgets with it each frame.
 */
export function shadowBudget(lights, max, eye) {
    const shadowed = lights.flatMap((l, i) => (l.shadows ? [i] : []));
    if (shadowed.length <= max)
        return lights;
    const distance = (i) => {
        const p = lights[i].position;
        return (p[0] - eye[0]) ** 2 + (p[1] - eye[1]) ** 2 + (p[2] - eye[2]) ** 2;
    };
    const kept = new Set(shadowed.sort((a, b) => distance(a) - distance(b) || a - b).slice(0, max));
    return lights.map((l, i) => (l.shadows && !kept.has(i) ? { ...l, shadows: null } : l));
}
