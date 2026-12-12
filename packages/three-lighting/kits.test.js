// The kits module (render-engine-kits, #347) on the shared fixture kit: it reads the manifest and
// descriptor as the Rust reader does (`kits/tests/fixtures/expected.json`, written by
// `kits/tests/fixture.rs`), and its presets make the LitMaterial options render-engine's do.
import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  BARK_DETAIL_REPEATS,
  Kit,
  LOD_TIERS,
  bakedLevel,
  foliage,
  kitMaterialConventions,
  leafWind,
  levelEnd,
  lodSwitches,
  plantWind,
  screenSize,
  selectLevel,
} from './dist/kits.js';

const fixtures = resolve(import.meta.dir, '../../kits/tests/fixtures');
const json = (path) => JSON.parse(readFileSync(resolve(fixtures, path), 'utf8'));
const expected = json('expected.json');
const manifest = json('kit/manifest.json');
const kit = new Kit(manifest, json(`kit/${Kit.descriptorPaths(manifest)[0]}`));

/** `a` and `b` equal, numbers to five significant digits (Rust computes in f32). */
function same(a, b, at = 'expected') {
  if (typeof a === 'number' && typeof b === 'number') {
    if (Math.abs(a - b) > 1e-5 * Math.max(Math.abs(a), 1)) throw new Error(`${at}: ${a} != ${b}`);
  } else if (Array.isArray(a)) {
    expect(Array.isArray(b), at).toBe(true);
    expect(b.length, at).toBe(a.length);
    a.forEach((v, i) => same(v, b[i], `${at}[${i}]`));
  } else if (a && typeof a === 'object') {
    expect(Object.keys(b ?? {}).sort(), at).toEqual(Object.keys(a).sort());
    for (const k of Object.keys(a)) same(a[k], b[k], `${at}.${k}`);
  } else {
    expect(b, at).toEqual(a);
  }
}

const metres = (d) => (Number.isFinite(d) ? d : null);
const DISTANCES = [1, 30, 59, 61, 100, 250, 500];

function chainReading(chain) {
  const perTier = (view) =>
    Object.fromEntries(
      LOD_TIERS.map((tier) => {
        const v = { ...view(tier), tier };
        return [
          tier,
          {
            switches: lodSwitches(chain, v).map(([i, end]) => [i, metres(end)]),
            select: DISTANCES.map((d) => selectLevel(chain, d, v)),
          },
        ];
      }),
    );
  return {
    center: chain.center,
    radius: chain.radius,
    maxDistance: chain.maxDistance,
    levels: chain.levels.map((l) => ({
      level: l.level,
      variant: l.variant,
      baked: l.baked,
      triangles: l.triangles,
      minScreenSize: l.minScreenSize,
      tiers: l.tiers,
      silhouetteIoU: l.silhouetteIoU,
    })),
    reference: perTier(() => ({ fovY: chain.policy.referenceFovY, scale: 1 })),
    wide: perTier(() => ({ fovY: (50 * Math.PI) / 180, scale: 1.5 })),
  };
}

test('manifest and descriptor read as the Rust reader reads them', () => {
  same(expected.keys, kit.keys(), 'keys');
  same(expected.descriptorPaths, Kit.descriptorPaths(manifest), 'descriptorPaths');
  same(expected.filesOf, kit.filesOf('fixture.kit.rock', 'lod2.baked'), 'filesOf');
  same(expected.lodVariants, Object.fromEntries(kit.keys().map((k) => [k, kit.lodVariants(k)])), 'lodVariants');
  same(expected.individuals, {
    'fixture.kit.tree': kit.individuals('fixture.kit.tree'),
    'fixture.kit.rock': kit.individuals('fixture.kit.rock'),
  });
  same(expected.species, kit.species(), 'species');
  same(expected.crowns, Object.fromEntries(kit.keys().flatMap((k) => (kit.crown(k) ? [[k, kit.crown(k)]] : []))), 'crowns');
  same(expected.impostors, Object.fromEntries(kit.keys().flatMap((k) => (kit.impostor(k) ? [[k, kit.impostor(k)]] : []))), 'impostors');
  same(expected.pieces, {
    outcrop: kit.piece('fixture.kit.outcrop')?.kind ?? null,
    grassMaxDistance: kit.piece('fixture.kit.grass')?.maxDistance ?? null,
  });
});

test('a species model resolves its scene and projects its LOD sphere', () => {
  const key = kit.species().oak[0];
  const chain = kit.lodChain(key);
  expect(kit.scenePath(key, 'impostor')).toBe('scenes/fixture.kit.tree/impostor.gltf');
  expect(kit.scenePath(key, 'missing')).toBeNull();
  expect(kit.scenePath('missing', 'default')).toBeNull();
  const view = { fovY: Math.PI / 2, scale: 2 };
  expect(screenSize(chain, 4 * chain.radius, view)).toBeCloseTo(0.5, 10);
  expect(screenSize(chain, 0, view)).toBeCloseTo(2 * chain.radius / 1e-6, 6);
});

test('LOD chains switch and select alike', () => {
  const chains = Object.fromEntries(kit.keys().flatMap((k) => (kit.lodChain(k) ? [[k, chainReading(kit.lodChain(k))]] : [])));
  same(expected.chains, chains, 'chains');
});

test('direct selection includes each switch endpoint and the distance cap', () => {
  const chain = kit.lodChain('fixture.kit.rock');
  const view = { tier: 'mid' };
  chain.maxDistance = 1000;
  for (const scale of [1, 1e-9]) {
    const scaled = { ...view, scale };
    const switches = lodSwitches(chain, scaled);
    expect(switches.at(-1)).toEqual([2, 1000]);
    for (const [at, [index, end]] of switches.entries()) {
      expect(selectLevel(chain, end, scaled)).toBe(index);
      expect(selectLevel(chain, end + end * Number.EPSILON, scaled)).toBe(switches[at + 1]?.[0] ?? null);
    }
  }
  expect(selectLevel(chain, 1001, view)).toBeNull();
  for (const level of chain.levels) level.tiers = [];
  expect(selectLevel(chain, 0, view)).toBeNull();
  expect(lodSwitches(chain, view)).toEqual([]);
});

test('surface detail fields and material conventions', () => {
  const surface = (material, key) => {
    const f = kit.surfaceDetail(material, key);
    const moss = f.moss && { ...f.moss };
    const wetness = f.wetness && { amount: f.wetness.amount, darkening: f.wetness.darkening, perceptualRoughness: f.wetness.perceptualRoughness, mask: f.wetness.mask };
    return { map: f.map, key: f.key, ...f.detailNormal, moss, wetness };
  };
  same(expected.surfaceDetail, { kit: surface('fixture-rock'), rock: surface('fixture-rock', 'fixture.kit.rock') }, 'surfaceDetail');
  for (const [name, path] of [
    ['tree', 'kit/scenes/fixture.kit.tree/default.gltf'],
    ['baked', 'kit/scenes/fixture.kit.rock/lod2.baked.gltf'],
    ['impostor', 'kit/scenes/fixture.kit.tree/impostor.gltf'],
  ]) {
    const gltf = json(path);
    expected.materials[name].forEach((m, i) => {
      const c = kitMaterialConventions(gltf, i);
      same(
        { name: m.name, normalMapSpace: m.normalMapSpace, channels: m.channels, impostor: m.impostor },
        {
          name: c.name,
          normalMapSpace: c.normalMapSpace,
          impostor: c.impostor,
          channels: {
            baseColor: c.baseColorChannel,
            metallicRoughness: c.metallicRoughnessChannel,
            normal: c.normalMapChannel,
            occlusion: c.occlusionChannel,
            emissive: c.emissiveChannel,
          },
        },
        `materials.${name}[${i}]`,
      );
    });
  }
});

test('presets make render-engine’s materials', () => {
  same(expected.presets, {
    plantAttribute: plantWind(10, 'attribute'),
    plantHeight: plantWind(10, 'height'),
    leaves: leafWind(plantWind(10, 'height')),
    barkDetailRepeats: BARK_DETAIL_REPEATS,
  });
  const cards = foliage({ alphaMode: 'mask', alphaCutoff: 0.4 }, { height: 10, weights: 'height' });
  expect(cards.alphaMode).toBe('alphaToCoverage');
  expect(cards.backFaceNormals).toBe('keep');
  expect(cards.wind.flutter).toBe(0.03);
  const trunk = foliage({ alphaMode: 'opaque' }, { height: 10, weights: 'height' }, 'bark-texture');
  expect(trunk.wind.flutter).toBe(0);
  expect(trunk.detailNormal).toMatchObject({ texture: 'bark-texture', strength: 2.5, fadeStart: 15, fadeEnd: 40 });
  expect(trunk.moss.amount).toBe(0.7);
  expect(foliage({ alphaMode: 'opaque' }, { height: 10 }).moss).toBeNull();
  const impostor = foliage({ alphaMode: 'mask', impostor: { layout: 'hemi-octahedral', frames: 16, center: [0, 6, 0], radius: 7 } }, { height: 10, weights: 'height' });
  expect(impostor.alphaMode).toBe('alphaToCoverage');
  expect(impostor.wind).toMatchObject({ branch: 0, flutter: 0 });
  expect(impostor.translucency).toBeTruthy();
  expect(bakedLevel({}, 'uv1')).toEqual({ normalMapSpace: 'object', normalMapChannel: 'uv1', occlusionChannel: 'uv1' });
});

test('the crown volume: all of it on cards and hulls, its shade alone on the bark inside', () => {
  const crown = { centre: [0, 6, 0], radii: [3, 3, 3], nearShare: 0.15, farShare: 0.9, sheen: [0.02, 0.02, 0.01] };
  expect(foliage({ alphaMode: 'mask' }, { height: 10, crown }).foliageVolume).toEqual(crown);
  const inside = foliage({ alphaMode: 'opaque' }, { height: 10, crown }, 'bark-texture').foliageVolume;
  expect(inside).toMatchObject({ nearShare: 0, farShare: 0, sheen: [0, 0, 0], radii: [3, 3, 3] });
  expect(foliage({ alphaMode: 'opaque' }, { height: 10, crown }).foliageVolume).toEqual(crown);
});

test('species groups the first descriptor match for each shipped key', () => {
  const { keys, descriptor, expected } = json('species.json');
  const assets = keys.map((key) => ({ key, variant: 'default', path: 'model.gltf' }));
  const kit = new Kit({ assets }, descriptor);
  expect(kit.species()).toEqual(expected);
  descriptor.assets[1].kind = 'changed';
  expect(kit.species().changed).toEqual(['oak-a']);
});

test('species visits each descriptor entry at most once as the manifest grows', async () => {
  const samples = [];
  for (const models of [16, 64, 256]) {
    for (const entries of [32, 128, 512]) {
      const assets = Array.from({ length: models }, (_, i) => ({ key: 'model-' + i, variant: 'default', path: 'model.gltf' }));
      let keyReads = 0;
      const descriptor = { models: Array.from({ length: entries }, (_, i) => ({
        get key() { keyReads++; return 'model-' + (entries - 1 - i); }, kind: 'oak',
      })) };
      const kit = new Kit({ assets }, descriptor);
      const grouped = kit.species();
      expect(grouped.oak.length).toBe(Math.min(models, entries));
      samples.push({ dimensions: { models, entries }, metrics: { descriptor_reads: keyReads } });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'kit-species-js.jsonl'), samples.map((s) => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { entries }, metrics } of samples) expect(metrics.descriptor_reads).toBe(entries);
});

test('individual lookup orders numeric suffixes and observes manifest map edits', () => {
  const cases = json('individuals.json');
  const kit = new Kit({ assets: cases.keys.map(key => ({ key, path: 'model.gltf', variant: 'default' })) });
  expect(kit.individuals('oak')).toEqual(cases.js);
  expect(kit.individuals('oak-2')).toEqual(['oak-2', 'oak-2-4']);
  expect(kit.individuals('pine')).toEqual(['pine-2']);
  expect(kit.individuals('absent')).toEqual([]);
  const huge = 'pine-' + '9'.repeat(310);
  kit.entries.set(huge + '0', new Map());
  kit.entries.set(huge, new Map());
  expect(kit.individuals('pine')).toEqual(['pine-2', huge, huge + '0']);
  kit.entries.delete(huge);
  kit.entries.delete(huge + '0');
  kit.entries.delete('pine-2');
  kit.entries.set('pine-3', new Map());
  expect(kit.individuals('pine')).toEqual(['pine-3']);
});

test('individual lookup sorts only the matching models', async () => {
  const samples = [];
  for (const unrelated of [16, 256, 4096]) {
    for (const matches of [1, 8, 32]) {
      const keys = [...Array.from({ length: unrelated }, (_, i) => 'other-' + i),
        ...Array.from({ length: matches }, (_, i) => 'oak-' + (matches - i))];
      const kit = new Kit({ assets: keys.map(key => ({ key, variant: 'default', path: 'model.gltf' })) });
      const sort = Array.prototype.sort;
      let sorted = 0, visited = 0, found;
      const manifestKeys = kit.entries.keys.bind(kit.entries);
      kit.entries.keys = function* () {
        for (const key of manifestKeys()) {
          visited++;
          yield key;
        }
      };
      try {
        Array.prototype.sort = function (compare) {
          sorted += this.length;
          return sort.call(this, compare);
        };
        found = kit.individuals('oak');
      } finally {
        Array.prototype.sort = sort;
      }
      expect(found.length).toBe(matches);
      samples.push({ dimensions: { unrelated, matches }, metrics: { sorted_keys: sorted, keys_yielded: visited } });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'kit-individuals-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions, metrics } of samples) {
    expect(metrics.sorted_keys).toBeLessThanOrEqual(dimensions.matches);
    expect(metrics.keys_yielded).toBeLessThanOrEqual(dimensions.unrelated + dimensions.matches);
  }
});

test('baked levels use the first declaration and the current manifest on every load', () => {
  const descriptor = json('kit/attachments/descriptor.json');
  const current = new Kit(manifest, descriptor);
  const key = 'fixture.kit.rock';
  const rows = current.piece(key).lodBake.levels;
  const read = () => current.lodChain(key).levels.find(l => l.level === 'lod3').baked;
  rows.unshift({ level: 'lod3', variant: 'unshipped' });
  current.entries.get(key).set('lod3.atlas', { scene: 'listed.gltf', resources: [] });
  expect(read()).toBe('lod3.baked');
  current.entries.get(key).delete('lod3.baked');
  expect(read()).toBe(null);
  rows.shift();
  expect(read()).toBe('lod3.atlas');
});

test('a short chain stops at its first matching bake', () => {
  const descriptor = json('kit/attachments/descriptor.json');
  const current = new Kit(manifest, descriptor);
  const piece = current.piece('fixture.kit.rock');
  piece.lodChain.levels = [{ level: 'lod2', variant: 'lod2' }, { level: 'lod2', variant: 'lod2' }];
  let reads = 0;
  piece.lodBake.levels = Array.from({ length: 64 }, (_, i) => ({
    get level() { reads++; return i === 0 ? 'lod2' : 'unused'; },
    variant: 'lod2.baked',
  }));
  expect(current.lodChain(piece.key).levels.map(l => l.baked)).toEqual(['lod2.baked', 'lod2.baked']);
  expect(reads).toBe(1);
});

test('resolving a kit chain visits baked declarations at most once per row', async () => {
  const samples = [];
  for (const levels of [1, 8, 64]) {
    for (const bakes of [1, 8, 64]) {
      let reads = 0;
      const key = 'model';
      const source = Array.from({ length: levels }, (_, i) => ({ variant: 'lod' + i }));
      const rows = Array.from({ length: bakes }, (_, i) => ({
        get level() { reads++; return 'lod' + (bakes - i - 1); },
        variant: 'bake' + (bakes - i - 1),
      }));
      const assets = rows.map(({ variant }) => ({ key, variant, path: variant + '.gltf' }));
      const kit = new Kit({ assets }, { pieces: [{ key, lods: { levels: source,
        boundingSphere: { center: [0, 0, 0], radius: 2 } }, lodBake: { levels: rows } }] });
      const chain = kit.lodChain(key);
      expect(chain.levels.map(l => l.baked)).toEqual(source.map((_, i) => i < bakes ? 'bake' + i : null));
      let projections = 0;
      const model = { ...chain, get radius() { projections++; return chain.radius; } };
      expect(lodSwitches(model)).toHaveLength(levels);
      samples.push({ dimensions: { levels, bakes }, metrics: { baked_row_reads: reads, switch_projections: projections } });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'kit-lod-bakes-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const sample of samples) {
    expect(sample.metrics.baked_row_reads).toBeLessThanOrEqual(sample.dimensions.bakes);
    expect(sample.metrics.switch_projections).toBeLessThanOrEqual(1);
  }
});

test('each switch matches the individually queried level end', () => {
  const chain = kit.lodChain('fixture.kit.rock');
  for (const tier of LOD_TIERS) {
    for (const scale of [0.25, 1, 4]) {
      const view = { tier, scale, fovY: 0.9 };
      for (const [index, end] of lodSwitches(chain, view)) {
        expect(levelEnd(chain, index, view)).toBe(end);
      }
    }
  }
});
