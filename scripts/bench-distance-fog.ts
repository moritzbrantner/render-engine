// Run node scripts/bench-distance-fog.ts after bun run build.
import { Vector4 } from 'three';
import { FogFalloff, type Fog } from '../packages/three-lighting/dist/index.js';
import { writeDistanceFog } from '../packages/three-lighting/dist/distance-fog.js';

const vector = () => ({ value: new Vector4() });
const u = { fogColor: vector(), fogDirectionalLightColor: vector(), fogBe: vector(), fogBi: vector() };
const color: Fog['color'] = [0.2, 0.4, 0.7, 0.8];
const scatter: Fog['color'] = [0.6, 0.25, 0, 0.5];
const constructors = [
  (d: number) => FogFalloff.linear(1, d),
  (d: number) => FogFalloff.exponential(1 / d),
  (d: number) => FogFalloff.exponentialSquared(2 / d),
  (d: number) => FogFalloff.atmospheric([0.1, 0.2, 1 / d], [0.3, 0.2, 0.1]),
  (d: number) => FogFalloff.fromVisibility(d),
  (d: number) => FogFalloff.fromVisibilitySquared(d),
  (d: number) => FogFalloff.fromVisibilityColors(d, color, scatter),
];
const frames: (Fog | null)[] = [null, ...constructors.map(create => ({ falloff: create(50), color }))];

function measure(label: string, operation: (i: number) => number) {
  const iterations = 100_000;
  const times = [];
  for (let trial = 0; trial < 18; trial++) {
    let checksum = 0;
    const start = performance.now();
    for (let i = 0; i < iterations; i++) checksum += operation(i);
    const elapsed = performance.now() - start;
    if (!Number.isFinite(checksum) || checksum <= 0) throw new Error('invalid fog samples');
    if (trial >= 7) times.push(elapsed * 1e6 / iterations);
  }
  times.sort((a, b) => a - b);
  console.log(label, times[5].toFixed(2), 'ns/update');
}

measure('mixed fog packing', i => {
  writeDistanceFog(u, frames[i % frames.length]);
  return u.fogBi.value.w + u.fogBe.value.x;
});
measure('construct and pack', i => {
  const falloff = constructors[i % constructors.length](2 + i % 100);
  writeDistanceFog(u, { color, falloff });
  return u.fogBi.value.w + u.fogBe.value.x;
});
measure('visibility colors', i => {
  const falloff = FogFalloff.fromVisibilityColors(1 + i % 100, color, scatter);
  if (falloff.type !== 'atmospheric') throw new Error('expected atmospheric fog');
  return falloff.extinction[0] + falloff.inscattering[2];
});
