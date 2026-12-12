// Build three-lighting with bun run build, then run bun scripts/bench-cloud-shadows.ts.
import { cloudCover, cloudShadowFrameFields, cloudShadowVisibility } from '../packages/three-lighting/dist/cloud-shadows.js';

const points = Array.from({ length: 4096 }, (_, i) => [i * 0.7, 0, i * -0.3] as const);
const layer = points.map(([x, , z]) => [x, z] as const);
const sun = [0, 1, 0] as const;
for (const [name, coverage, height] of [['partial', 0.5, 1200], ['overcast', 1, 50], ['above', 0.5, -1]] as const) {
  const clouds = { coverage, height };
  const measure = (sample: (index: number) => number) => {
    const run = () => {
      let sum = 0;
      const start = performance.now();
      for (let i = 0; i < points.length; i++) sum += sample(i);
      const elapsed = performance.now() - start;
      if (!Number.isFinite(sum) || sum <= 0) throw new Error('invalid cloud samples');
      return elapsed * 1e6 / points.length;
    };
    for (let warmup = 0; warmup < 5; warmup++) run();
    return Array.from({ length: 11 }, run).sort((a, b) => a - b)[5];
  };
  console.log(JSON.stringify({
    name,
    frame_ns: measure(i => cloudShadowFrameFields(clouds, i / 60).drift[0]),
    cover_ns: measure(i => cloudCover(clouds, layer[i], 47)),
    visibility_ns: measure(i => cloudShadowVisibility(clouds, points[i], sun, 47)),
  }));
}
