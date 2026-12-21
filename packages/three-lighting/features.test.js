// Material feature resolution (render-engine `features`, #399), as render-engine's
// tests/material_features.rs checks: `resolveFeatures` decides the shared cases in
// tests/fixtures/material-features.json as `features::resolve` does, and a LitMaterial asks for
// the features its parameters name, keeps what is active and draws nothing of what falls back.
import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { FEATURES, LitMaterial, resolveFeatures } from './dist/index.js';

const root = resolve(import.meta.dir, '../..');
const { cases } = JSON.parse(readFileSync(resolve(root, 'tests/fixtures/material-features.json'), 'utf8'));
const texture = (name) => ({ isTexture: true, name });
const sorted = (list) => FEATURES.filter((f) => list.includes(f));

test('resolveFeatures decides the shared cases as render-engine', () => {
  expect(cases.length).toBeGreaterThanOrEqual(15);
  for (const c of cases) {
    if (c.rejected) {
      expect(() => resolveFeatures(c.requested), c.name).toThrow(`a material cannot have both ${c.rejected[0]} and ${c.rejected[1]}`);
      continue;
    }
    const r = resolveFeatures(c.requested);
    expect(r.active, c.name).toEqual(sorted(c.active));
    expect(r.fallbacks, c.name).toEqual(c.fallbacks);
  }
  const seen = new Set(cases.flatMap((c) => c.requested));
  expect(FEATURES.filter((f) => !seen.has(f))).toEqual([]);
  expect(() => resolveFeatures(['glitter'])).toThrow();
});

/** LitMaterial parameters asking for exactly `requested`. */
const parameters = (requested) => {
  const has = (f) => requested.includes(f);
  const map = texture('map');
  const p = {};
  if (has('unlit')) p.unlit = true;
  if (has('cutOut')) p.alphaMode = 'mask';
  if (has('normalMap')) p.normalMapTexture = map;
  if (has('objectNormalMap')) Object.assign(p, { normalMapTexture: map, normalMapSpace: 'object' });
  if (has('occlusionMap')) p.occlusionTexture = map;
  if (has('layered')) p.layered = { library: { colors: texture('colors') }, base: { color: 0, metresPerTile: 1 }, masks: has('layeredAttributeMasks') ? 'attribute' : 'texture' };
  if (has('impostor')) p.impostor = { layout: 'hemi-octahedral', frames: 8, center: [0, 0, 0], radius: 1 };
  if (has('detailNormal')) p.detailNormal = { texture: map, uvScale: 4 };
  if (has('moss')) p.moss = true;
  if (has('wetness')) p.wetness = true;
  if (has('wear')) p.wear = { mask: map, kind: 'plaster', amount: 0.5 };
  if (has('sampling')) p.sampling = { hex: {} };
  if (has('parallax')) p.depthMap = map;
  if (has('cardFade')) p.cardFade = true;
  if (has('bakedOcclusion')) p.bakedOcclusion = true;
  if (has('foliageVolume')) p.foliageVolume = { centre: [0, 0, 0], radii: [1, 1, 1] };
  if (has('windAttribute')) p.wind = { sway: 0.1, weights: 'attribute' };
  return p;
};

/** Whether the material draws with `feature`. */
const draws = (m, feature) =>
  ({
    unlit: m.unlit,
    cutOut: m.defines.LIT_ALPHA_MASK !== undefined,
    normalMap: m.defines.LIT_NORMAL_MAP !== undefined && m.defines.LIT_OBJECT_NORMAL_MAP === undefined,
    objectNormalMap: m.defines.LIT_NORMAL_MAP !== undefined && m.defines.LIT_OBJECT_NORMAL_MAP !== undefined,
    occlusionMap: m.defines.LIT_OCCLUSION_TEXTURE !== undefined,
    layered: m.layered !== null && m.defines.LIT_LAYERED !== undefined,
    layeredAttributeMasks: m.layered !== null && (m.layered.masks ?? 'attribute') === 'attribute' && m.defines.LIT_LAYERED_MASK_WHITE === undefined,
    impostor: m.impostor !== null,
    detailNormal: m.detailNormal !== null && m.defines.LIT_DETAIL_NORMAL !== undefined,
    moss: m.moss !== null && m.defines.LIT_MOSS !== undefined,
    wetness: m.wetness !== null && m.defines.LIT_WETNESS !== undefined,
    wear: m.wearKind !== null && m.defines.LIT_WEAR !== undefined,
    sampling: m.sampling !== null && m.defines.LIT_SAMPLING !== undefined,
    parallax: m.parallax !== null,
    cardFade: m.cardFade !== null && m.defines.LIT_CARD_FADE !== undefined,
    bakedOcclusion: m.bakedOcclusion !== null && m.defines.LIT_MICRO_SHADOWING !== undefined,
    foliageVolume: m.foliageVolume !== null,
    windAttribute: m.defines.LIT_WIND_ATTRIBUTE !== undefined,
  })[feature];

test('a LitMaterial draws its active features and none that fall back', () => {
  for (const c of cases) {
    const p = parameters(c.requested);
    if (c.rejected) {
      expect(() => new LitMaterial(p), c.name).toThrow('cannot have both');
      continue;
    }
    const m = new LitMaterial(p);
    expect(m.features.active, c.name).toEqual(sorted(c.active));
    expect(m.features.fallbacks, c.name).toEqual(c.fallbacks);
    for (const f of FEATURES) expect(draws(m, f), `${c.name}: ${f}`).toBe(c.active.includes(f));
  }
  // Feature-off materials resolve to nothing.
  for (const p of [{}, { baseColor: [0.3, 0.5, 0.2], alphaMode: 'blend', doubleSided: true }]) {
    expect(new LitMaterial(p).features).toEqual({ active: [], fallbacks: {} });
  }
});
