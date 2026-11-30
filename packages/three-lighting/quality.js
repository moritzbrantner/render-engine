// Rendering quality profiles (render-engine#202): low, medium and high settings over the existing
// shadow options, resolved against what the WebGL 2 context supports. The same three profiles,
// with the same values, drive render-engine's wgpu renderer (`render_engine::quality`); both are
// checked against `quality-profiles.json`. `high` is the default and changes nothing. Game LOD,
// vegetation density and other content policy stay the game's. Imports nothing, like
// `backend.js`, so a page can pick a profile before it loads a renderer.

/** Per profile: the shadow options it sets (`quality-profiles.json`). */
export const QUALITY_PROFILES = Object.freeze({
  low: Object.freeze({
    shadowMapSize: 1024,
    pointShadowMapSize: 256,
    sunCascades: 2,
    shadowFilter: 'hardware2x2',
    cascadeUpdateIntervals: Object.freeze([1, 2, 2, 2]),
    minCasterTexels: 2,
  }),
  medium: Object.freeze({
    shadowMapSize: 2048,
    pointShadowMapSize: 512,
    sunCascades: 3,
    shadowFilter: 'gaussian',
    cascadeUpdateIntervals: Object.freeze([1, 1, 2, 2]),
    minCasterTexels: 1,
  }),
  high: Object.freeze({
    shadowMapSize: 2048,
    pointShadowMapSize: 1024,
    sunCascades: 4,
    shadowFilter: 'gaussian',
    cascadeUpdateIntervals: Object.freeze([1, 1, 1, 1]),
    minCasterTexels: 0,
  }),
});

/** Profile names, lowest first. */
export const PROFILES = Object.freeze(['low', 'medium', 'high']);

/** MSAA samples of the HDR pass (render-engine `SAMPLE_COUNT`). */
export const MSAA_SAMPLES = 4;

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
  };
}

/**
 * The settings of `profile` (`'low'`, `'medium'` or `'high'`) within `capabilities`, with what had
 * to give, in render-engine's order: `{ profile, settings, degradations, capabilities }`. Each degradation is
 * `{ kind: 'shadowMapSize', map: 'directional' | 'point', asked, got }`,
 * `{ kind: 'perFragmentLights' }`, `{ kind: 'msaa', asked, got }` or `{ kind: 'noSky' }`.
 */
export function resolveQuality(profile, capabilities) {
  const asked = QUALITY_PROFILES[profile];
  if (!asked) throw new Error(`unknown quality profile ${JSON.stringify(profile)}; one of ${PROFILES.join(', ')}`);
  const settings = { ...asked, cascadeUpdateIntervals: [...asked.cascadeUpdateIntervals] };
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
  if (!capabilities.clusteredLighting) degradations.push({ kind: 'perFragmentLights' });
  if (capabilities.msaaSamples < MSAA_SAMPLES) {
    degradations.push({ kind: 'msaa', asked: MSAA_SAMPLES, got: capabilities.msaaSamples });
  }
  if (!capabilities.sky) degradations.push({ kind: 'noSky' });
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
 * and dropping casters no smaller than the profile asks, and the hardware filter where it asks for
 * it. What is already cheaper stays; `high` changes nothing. Call it again after replacing
 * `lighting.sun`.
 */
export function applyQuality(lighting, resolved) {
  if (resolved.profile === 'high') return;
  const s = resolved.settings;
  if (s.shadowFilter === 'hardware2x2') lighting.shadowFilter = 'hardware2x2';
  lighting.cascadeUpdateIntervals = s.cascadeUpdateIntervals.map((k, i) => Math.max(k, lighting.cascadeUpdateIntervals?.[i] ?? 1));
  lighting.minCasterTexels = Math.max(lighting.minCasterTexels ?? 0, s.minCasterTexels);
  const shadows = lighting.sun?.shadows;
  if (shadows && shadows.numCascades > s.sunCascades) {
    lighting.sun = { ...lighting.sun, shadows: { ...shadows, numCascades: s.sunCascades } };
  }
}
