// Quality profiles (quality.js, render-engine#202): the shared values, resolution against a WebGL 2
// context's limits and what they set on a Lighting. Runs without a GPU: stand-in contexts.
import { describe, expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import {
  MSAA_SAMPLES,
  PROFILES,
  QUALITY_PROFILES,
  applyQuality,
  lightingOptions,
  resolveQuality,
  webgl2Capabilities,
} from './quality.js';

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
};

function gl({ maxTexture = 4096, layers = 256, samples = [8, 4, 2], extensions = ['OES_texture_float_linear'] } = {}) {
  return {
    RENDERBUFFER: 1,
    RGBA16F: 2,
    SAMPLES: 3,
    MAX_TEXTURE_SIZE: 4,
    MAX_ARRAY_TEXTURE_LAYERS: 5,
    getInternalformatParameter: (target, format, name) => (target === 1 && format === 2 && name === 3 ? samples : null),
    getParameter: (name) => ({ 4: maxTexture, 5: layers })[name],
    getExtension: (name) => (extensions.includes(name) ? {} : null),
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
    });
    expect(webgl2Capabilities(gl({ samples: [2], extensions: [] }))).toMatchObject({ msaaSamples: 2, sky: false });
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
    ]);
    // Resolving copies: the profile table stays as it was.
    expect(QUALITY_PROFILES.high.shadowMapSize).toBe(2048);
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
    applyQuality(lighting, high);
    expect(JSON.stringify(lighting)).toBe(before);
  });
});
