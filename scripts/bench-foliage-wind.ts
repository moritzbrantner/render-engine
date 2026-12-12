// Run bun run build, then bun scripts/bench-foliage-wind.ts.
import { grassWind, windDisplace } from '../packages/three-lighting/dist/wind.js';

const plant = grassWind(2);
const points = Array.from({ length: 4096 }, (_, i) => {
  const x = (i % 64) * 0.7;
  const z = Math.floor(i / 64) * -0.5;
  return { origin: [x, 0, z] as const, world: [x + 0.1, 2, z] as const };
});
for (const [name, strength, gustStrength] of [['calm', 0, 0.6], ['steady', 0.5, 0], ['gusting', 0.5, 0.6]] as const) {
  const wind = { strength, gustStrength };
  const measure = () => {
    let displacement = 0;
    const start = performance.now();
    for (const { world, origin } of points) {
      displacement += windDisplace(wind, plant, 3.25, world, origin, [0, 1, 0])[0] - world[0];
    }
    const ns = (performance.now() - start) * 1e6 / points.length;
    return { ns, displacement };
  };
  for (let i = 0; i < 10; i++) measure();
  const median = Array.from({ length: 15 }, measure).sort((a, b) => a.ns - b.ns)[7];
  console.log(JSON.stringify({ name, ns_per_vertex: median.ns, displacement: median.displacement }));
}
