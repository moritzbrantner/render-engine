// Build three-lighting first. Each lookup returns the same eight individuals.
import { Kit } from '../packages/three-lighting/dist/kits.js';

for (const unrelated of [16, 256, 4096]) {
  const keys = [...Array.from({ length: unrelated }, (_, i) => 'other-' + i),
    ...Array.from({ length: 8 }, (_, i) => 'oak-' + (8 - i))];
  const kit = new Kit({ assets: keys.map(key => ({ key, variant: 'default', path: 'model.gltf' })) });
  const times = [];
  for (let trial = 0; trial < 18; trial++) {
    const start = performance.now();
    for (let i = 0; i < 256; i++) {
      const found = kit.individuals('oak');
      if (found.length !== 8 || found[0] !== 'oak-1') throw new Error('unexpected individuals');
    }
    const ns = (performance.now() - start) * 1e6 / 256;
    if (trial >= 7) times.push(ns);
  }
  times.sort((a, b) => a - b);
  console.log('unrelated=' + unrelated, 'ns=' + times[5].toFixed(2));
}
