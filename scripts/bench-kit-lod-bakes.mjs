// CPU time from a resident kit descriptor to the selected scene paths on three quality tiers.
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { Kit, LOD_TIERS, levelEnd, lodSwitches, selectLevel } from '../packages/three-lighting/dist/kits.js';

const fixture = file => JSON.parse(readFileSync(new URL('../kits/tests/fixtures/kit/' + file, import.meta.url), 'utf8'));
const manifest = fixture('manifest.json');
const kit = new Kit(manifest, fixture(Kit.descriptorPaths(manifest)[0]));

function measure(kit, key, iterations) {
  function load() {
    const chain = kit.lodChain(key);
    let paths = 0;
    for (const tier of LOD_TIERS) {
      const view = { tier };
      const switches = lodSwitches(chain, view);
      if (switches.length) {
        const [index, end] = switches[0];
        if (levelEnd(chain, index, view) !== end) throw new Error('Inconsistent LOD switch');
      }
      for (const distance of [1, 25, 100]) {
        const selected = selectLevel(chain, distance, view);
        if (selected === null) continue;
        const level = chain.levels[selected];
        const path = kit.scenePath(key, level.baked ?? level.variant);
        if (!path) throw new Error('Missing LOD scene');
        paths += path.length;
      }
    }
    return paths;
  }
  const times = [];
  let checksum = 0;
  for (let trial = 0; trial < 18; trial++) {
    const start = performance.now();
    for (let i = 0; i < iterations; i++) checksum += load();
    if (trial >= 7) times.push((performance.now() - start) * 1e6 / iterations);
  }
  if (!checksum) throw new Error('No selected scenes');
  console.log(JSON.stringify({ key, medianNs: times.sort((a, b) => a - b)[5], checksum }));
}
measure(kit, 'fixture.kit.rock', 2048);
measure(kit, 'fixture.kit.tree', 2048);

// Include incomplete bake lists and measure the same scene selection after resolution.
const key = 'extended-rock';
const levels = Array.from({ length: 64 }, (_, i) => ({ variant: 'lod' + i, minScreenSize: 1 / (i + 1) }));
const bakes = levels.filter((_, i) => i % 2).reverse().map(({ variant }) => ({ level: variant, variant: variant + '.atlas' }));
const assets = [...levels, ...bakes].map(({ variant }) => ({ key, variant, path: variant + '.gltf' }));
measure(new Kit({ assets }, { pieces: [{ key, lods: { levels, boundingSphere: { center: [0, 0, 0], radius: 2 } },
  lodBake: { levels: bakes } }] }), key, 64);

// Optionally exercise a consumer's unpacked kit, e.g. the MMORPG's limestone block.
if (process.argv.length > 2) {
  const [directory, key] = process.argv.slice(2);
  const read = path => JSON.parse(readFileSync(resolve(directory, path), 'utf8'));
  const manifest = read('manifest.json');
  measure(new Kit(manifest, read(Kit.descriptorPaths(manifest)[0])), key, 2048);
}
