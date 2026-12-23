// Quality profiles (quality.js, render-engine#202): the shared values, resolution against a WebGL 2
// context's limits and what they set on a Lighting. Runs without a GPU: stand-in contexts.
import { describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import {
  MSAA_SAMPLES,
  OPTIONAL_FEATURES,
  PROFILES,
  QUALITY_PROFILES,
  WEBGL2_SHADOWED_LIGHTS,
  applyParticleQuality,
  applyQuality,
  applyTextureQuality,
  lightingOptions,
  resolveQuality,
  shadowBudget,
  webgl2Capabilities,
} from './dist/quality.js';
import { DEFAULT_SAMPLER, samplerAnisotropy, textureFromData } from './dist/index.js';
import { MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS } from './dist/shaders.js';

const shared = JSON.parse(readFileSync(new URL('./quality-profiles.json', import.meta.url), 'utf8'));

const full = {
  maxTextureSize: 8192,
  maxTextureArrayLayers: 256,
  msaaSamples: 4,
  clusteredLighting: true,
  gpuCulling: true,
  sky: true,
  unclippedDepth: true,
  timestamps: true,
  maxShadowedPointLights: 42,
  maxShadowedSpotLights: 252,
  maxAnisotropy: 16,
  lightShafts: true,
  bloom: true,
  ambientOcclusion: true,
  waterReflections: true,
  underwater: true,
  renderScale: true,
  overlay: true,
};

function gl({
  maxTexture = 4096,
  layers = 256,
  samples = [8, 4, 2],
  anisotropy = 16,
  extensions = ['OES_texture_float_linear', 'EXT_texture_filter_anisotropic'],
} = {}) {
  return {
    RENDERBUFFER: 1,
    RGBA16F: 2,
    SAMPLES: 3,
    MAX_TEXTURE_SIZE: 4,
    MAX_ARRAY_TEXTURE_LAYERS: 5,
    getInternalformatParameter: (target, format, name) => (target === 1 && format === 2 && name === 3 ? samples : null),
    getParameter: (name) => ({ 4: maxTexture, 5: layers, 6: anisotropy })[name],
    getExtension: (name) =>
      extensions.includes(name) ? (name === 'EXT_texture_filter_anisotropic' ? { MAX_TEXTURE_MAX_ANISOTROPY_EXT: 6 } : {}) : null,
  };
}

describe('profiles', () => {
  test('are the shared file render-engine checks too', () => {
    expect(JSON.parse(JSON.stringify(QUALITY_PROFILES))).toEqual(shared);
    expect(PROFILES).toEqual(['low', 'medium', 'high']);
  });

  test('high is the Lighting defaults', () => {
    expect(QUALITY_PROFILES.high).toMatchObject({ shadowMapSize: 2048, pointShadowMapSize: 1024, shadowFilter: 'gaussian', minCasterTexels: 0 });
  });

  test('a full device resolves every profile unchanged', () => {
    for (const p of PROFILES) {
      const r = resolveQuality(p, full);
      expect(r.settings).toEqual(JSON.parse(JSON.stringify(QUALITY_PROFILES[p])));
      expect(r.capabilities).toEqual(full);
      expect(r.degradations).toEqual([]);
    }
  });

  test('an unknown profile is an error', () => {
    expect(() => resolveQuality('ultra', full)).toThrow(/unknown quality profile "ultra"/);
  });
});

describe('WebGL 2', () => {
  test('capabilities: texture limit, half-float MSAA, sky, per-fragment lights', () => {
    expect(webgl2Capabilities(gl())).toEqual({
      maxTextureSize: 4096,
      maxTextureArrayLayers: 256,
      msaaSamples: MSAA_SAMPLES,
      clusteredLighting: false,
      gpuCulling: false,
      sky: true,
      unclippedDepth: false,
      timestamps: false,
      maxShadowedPointLights: 4,
      maxShadowedSpotLights: 4,
      maxAnisotropy: 16,
      lightShafts: false,
      bloom: false,
      ambientOcclusion: false,
      waterReflections: false,
      underwater: false,
      renderScale: false,
      overlay: false,
    });
    expect([MAX_POINT_SHADOWS, MAX_SPOT_SHADOWS]).toEqual([WEBGL2_SHADOWED_LIGHTS, WEBGL2_SHADOWED_LIGHTS]);
    expect(webgl2Capabilities(gl({ samples: [2], extensions: [] }))).toMatchObject({ msaaSamples: 2, sky: false, maxAnisotropy: 1 });
    expect(webgl2Capabilities(gl({ anisotropy: 8 })).maxAnisotropy).toBe(8);
  });

  test('a small context degrades explicitly, in render-engine order', () => {
    const caps = webgl2Capabilities(gl({ maxTexture: 1024, samples: [], extensions: [] }));
    const r = resolveQuality('high', caps);
    expect(r.settings.shadowMapSize).toBe(1024);
    expect(r.settings.pointShadowMapSize).toBe(1024);
    expect(r.degradations).toEqual([
      { kind: 'shadowMapSize', map: 'directional', asked: 2048, got: 1024 },
      { kind: 'perFragmentLights' },
      { kind: 'msaa', asked: 4, got: 1 },
      { kind: 'noSky' },
      { kind: 'noLightShafts' },
      { kind: 'anisotropy', asked: 16, got: 1 },
      ...OPTIONAL_FEATURES.map((feature) => ({ kind: 'unsupported', feature })),
    ]);
    // Resolving copies: the profile table stays as it was.
    expect(QUALITY_PROFILES.high.shadowMapSize).toBe(2048);
  });

  test('every profile reports the features the tier does not draw', () => {
    for (const p of PROFILES) {
      const { degradations } = resolveQuality(p, webgl2Capabilities(gl()));
      expect(degradations.filter((d) => d.kind === 'unsupported').map((d) => d.feature)).toEqual([...OPTIONAL_FEATURES]);
    }
  });
});

describe('applying', () => {
  test('limits the Lighting and keeps a sun with fewer cascades', () => {
    const low = resolveQuality('low', full);
    expect(lightingOptions(low)).toEqual({ shadowMapSize: 1024, pointShadowMapSize: 256 });
    const sun = { direction: [0, -1, 0], color: [1, 1, 1], illuminance: 1e4, shadows: { numCascades: 4, maxDistance: 150 } };
    const lighting = { sun, shadowFilter: 'gaussian', cascadeUpdateIntervals: [], minCasterTexels: 0 };
    applyQuality(lighting, low);
    expect(lighting).toMatchObject({ shadowFilter: 'hardware2x2', cascadeUpdateIntervals: [1, 2, 2, 2], minCasterTexels: 2 });
    expect(lighting.sun.shadows).toEqual({ numCascades: 2, maxDistance: 150 });
    // The caller's sun is not changed in place.
    expect(sun.shadows.numCascades).toBe(4);
  });

  test('keeps what is already cheaper', () => {
    const medium = resolveQuality('medium', full);
    expect(lightingOptions(medium, { pointShadowMapSize: 128 })).toEqual({ shadowMapSize: 2048, pointShadowMapSize: 128 });
    const cheap = {
      sun: { shadows: { numCascades: 1 } },
      shadowFilter: 'hardware2x2',
      cascadeUpdateIntervals: [4],
      minCasterTexels: 3,
    };
    applyQuality(cheap, medium);
    expect(cheap).toMatchObject({ shadowFilter: 'hardware2x2', cascadeUpdateIntervals: [4, 1, 2, 2], minCasterTexels: 3 });
    expect(cheap.sun.shadows.numCascades).toBe(1);
  });

  test('high changes nothing but the texture limit', () => {
    const high = resolveQuality('high', full);
    expect(lightingOptions(high, { shadowMapSize: 4096 })).toEqual({ shadowMapSize: 4096, pointShadowMapSize: 1024 });
    expect(lightingOptions(resolveQuality('high', { ...full, maxTextureSize: 2048 }), { shadowMapSize: 4096 })).toEqual({
      shadowMapSize: 2048,
      pointShadowMapSize: 1024,
    });
    const lighting = { sun: { shadows: { numCascades: 4 } }, shadowFilter: 'gaussian', cascadeUpdateIntervals: [], minCasterTexels: 0 };
    const before = JSON.stringify(lighting);
    applyQuality(lighting, resolveQuality('high', webgl2Capabilities(gl())));
    // Only the port's own shadowed-light limit, and every water effect (the Lighting default).
    const { maxShadowedPointLights, maxShadowedSpotLights, waterEffects, ...rest } = lighting;
    expect(JSON.stringify(rest)).toBe(before);
    expect([maxShadowedPointLights, maxShadowedSpotLights]).toEqual([4, 4]);
    expect(waterEffects).toEqual(['localFlow', 'waves', 'foam', 'caustics']);
  });

  test('sets the water tier (render-engine#229)', () => {
    const tier = (profile) => {
      const lighting = { cascadeUpdateIntervals: [], minCasterTexels: 0 };
      applyQuality(lighting, resolveQuality(profile, full));
      return lighting.waterEffects;
    };
    expect(tier('low')).toEqual([]);
    expect(tier('medium')).toEqual(['localFlow', 'waves', 'foam']);
    expect(tier('high')).toEqual(['localFlow', 'waves', 'foam', 'caustics']);
  });
});

describe('budgets (render-engine#204)', () => {
  test('shadowed-light budgets meet the device limit', () => {
    // render-engine `shadowed_light_budgets_meet_the_device_limit`.
    const caps = { ...full, maxShadowedPointLights: 4, maxShadowedSpotLights: 3 };
    const medium = resolveQuality('medium', caps);
    expect([medium.settings.maxShadowedPointLights, medium.settings.maxShadowedSpotLights]).toEqual([2, 3]);
    expect(medium.degradations).toEqual([{ kind: 'shadowedLights', light: 'spot', asked: 4, got: 3 }]);
    const high = resolveQuality('high', caps);
    expect(high.degradations).toEqual([]);
    expect(high.settings.maxShadowedPointLights).toBeNull();
    const lighting = { sun: null, cascadeUpdateIntervals: [], minCasterTexels: 0, maxShadowedPointLights: Infinity, maxShadowedSpotLights: Infinity };
    applyQuality(lighting, high);
    expect([lighting.maxShadowedPointLights, lighting.maxShadowedSpotLights]).toEqual([4, 3]);
    applyQuality(lighting, resolveQuality('low', caps));
    expect([lighting.maxShadowedPointLights, lighting.maxShadowedSpotLights]).toEqual([1, 2]);
  });

  // render-engine `budgets_keep_the_nearest_shadowed_lights`: the `i`-th of `n` lights `n − i` m in
  // front of the eye, so listed farthest first.
  const eye = [0, 2, 5];
  const lights = (n) => Array.from({ length: n }, (_, i) => ({ position: [0, 2, 5 - (n - i)], shadows: { nearZ: 0.1 } }));
  const shadowed = (ls) => ls.flatMap((l, i) => (l.shadows ? [i] : []));

  test('keep the nearest shadowed lights, without changing any in place', () => {
    const points = lights(5);
    points[2] = { ...points[2], shadows: null };
    const kept = shadowBudget(points, 1, eye);
    expect(shadowed(kept)).toEqual([4]);
    expect(shadowed(points)).toEqual([0, 1, 3, 4]);
    expect(shadowed(shadowBudget(points, 2, eye))).toEqual([3, 4]);
    // Equally near lights keep the list order; within budget the list itself comes back.
    const tied = lights(3).map((l) => ({ ...l, position: [1, 2, 5] }));
    expect(shadowed(shadowBudget(tied, 2, eye))).toEqual([0, 1]);
    expect(shadowBudget(tied, 3, eye)).toBe(tied);
    expect(shadowBudget(tied, Infinity, eye)).toBe(tied);
  });

  test('particles take the profile share', () => {
    const emitter = { cosmeticScale: 1 };
    for (const [p, scale] of [['low', 0.25], ['medium', 0.5], ['high', 1]]) {
      applyParticleQuality(emitter, resolveQuality(p, full));
      expect(emitter.cosmeticScale).toBe(scale);
    }
  });
});

describe('texture anisotropy (render-engine#262)', () => {
  const texels = (sampler, anisotropy) =>
    textureFromData({ width: 2, height: 2, srgb: true, levels: [new Uint8Array(16), new Uint8Array(4)], sampler, anisotropy });

  test('textures sample at 1 until the page applies a profile', () => {
    const follows = texels(undefined);
    const own = texels({ ...DEFAULT_SAMPLER, anisotropyClamp: 2 });
    const nearest = texels({ ...DEFAULT_SAMPLER, mipmapFilter: 'nearest' });
    expect([follows.anisotropy, own.anisotropy, nearest.anisotropy]).toEqual([1, 2, 1]);
    for (const [p, level] of [['low', 4], ['medium', 8], ['high', 16]]) {
      applyTextureQuality([follows, own, nearest], resolveQuality(p, full));
      expect([follows.anisotropy, own.anisotropy, nearest.anisotropy]).toEqual([level, 2, 1]);
    }
    // Within the context's limit; new textures take the page's level.
    applyTextureQuality([follows], resolveQuality('high', { ...full, maxAnisotropy: 8 }));
    expect(follows.anisotropy).toBe(8);
    expect(texels(undefined, 8).anisotropy).toBe(8);
    expect(samplerAnisotropy({ ...DEFAULT_SAMPLER, anisotropyClamp: 64 })).toBe(16);
  });
});
