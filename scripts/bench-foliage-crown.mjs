// CPU geometry queries and tree kit material setup. GPU shading is outside these timers.
import { readFileSync } from 'node:fs';
import { LitMaterial, crownFromBounds, crownGradient, crownDepth, crownShare, crownLightPath, crownVolume } from '../packages/three-lighting/dist/index.js';
import { Kit, foliage } from '../packages/three-lighting/dist/kits.js';

const json = file => JSON.parse(readFileSync(new URL('../kits/tests/fixtures/kit/' + file, import.meta.url), 'utf8'));
const kit = new Kit(json('manifest.json'), json('attachments/descriptor.json'));
const key = 'fixture.kit.tree';
const declared = kit.crown(key);
const crown = crownVolume(declared.center, declared.radii);
const localPoints = Array.from({ length: 256 }, (_, i) => [
  crown.centre[0] + (i % 16 - 8) * 0.6,
  crown.centre[1] + (Math.floor(i / 16) - 8) * 0.55,
  crown.centre[2] + (i % 5 - 2) * 0.8,
]);
const light = [1, 2, -1];

function measure(label, iterations, query) {
  let checksum = 0;
  const times = [];
  for (let trial = 0; trial < 18; trial++) {
    const start = performance.now();
    for (let i = 0; i < iterations; i++) checksum += query(i);
    const ns = (performance.now() - start) * 1e6 / iterations;
    if (trial >= 7) times.push(ns);
  }
  if (!Number.isFinite(checksum) || checksum === 0) throw new Error('Empty crown workload');
  console.log(JSON.stringify({ label, medianNs: times.sort((a, b) => a - b)[5], checksum }));
}

measure('geometry', 32768, i => {
  const local = localPoints[i % localPoints.length];
  const normal = crownGradient(crown, local);
  return normal[0] + normal[1] + normal[2] + crownDepth(crown, local)
    + crownShare(crown, i % 64, local) + crownLightPath(crown, local, light);
});

const bounds = kit.piece(key).bounds;
measure('kit material', 512, i => {
  const volume = i % 2 ? crownVolume(declared.center, declared.radii) : crownFromBounds(bounds.min, bounds.max);
  const options = foliage({ alphaMode: 'mask' }, { height: bounds.max[1] - bounds.min[1], crown: volume });
  const material = new LitMaterial(options);
  const extent = material.uniforms.foliageVolume.value[1].x;
  material.dispose();
  return extent;
});
