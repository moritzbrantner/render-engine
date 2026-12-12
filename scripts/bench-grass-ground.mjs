// CPU time to read a species' ground colour from a consumer palette.
import { GrassSpecies, grassGroundColor } from '../packages/three-lighting/dist/grass-place.js';

for (const metadata of [0, 32, 256]) {
  const extras = Object.fromEntries(Array.from({ length: metadata }, (_, i) => ['tag' + i, i]));
  const palette = Array.from({ length: 64 }, (_, i) => ({ ...GrassSpecies.MEADOW, dryness: i / 63, ...extras }));
  const trials = [];
  let checksum = 0;
  for (let trial = 0; trial < 14; trial++) {
    const start = performance.now();
    let sum = 0;
    for (let i = 0; i < 8192; i++) sum += grassGroundColor(palette[i % palette.length])[i % 3];
    const elapsed = performance.now() - start;
    if (trial > 2) trials.push(elapsed * 1e6 / 8192);
    checksum = sum;
  }
  console.log(JSON.stringify({ metadata, medianNs: trials.sort((a, b) => a - b)[5], checksum }));
}
