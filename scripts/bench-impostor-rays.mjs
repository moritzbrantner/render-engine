// Build three-lighting with bun run build, then run node scripts/bench-impostor-rays.mjs.
import { performance } from 'node:perf_hooks';
import { impostorFrameDirection, impostorParallaxUv } from '../packages/three-lighting/dist/impostor.js';

const atlas = { layout: 'octahedral', frames: 16, center: [0, 0, 0], radius: 2 };
const rays = Array.from({ length: 4096 }, (_, i) => {
  const col = i % 16, row = Math.floor(i / 16) % 16;
  const view = impostorFrameDirection(atlas, col, row);
  const point = [i % 31 / 31, 0.2, -0.5].map((p, k) => p + view[k] * 0.3);
  const ray = point.map((p, k) => p - view[k] * 20);
  const length = Math.hypot(...ray);
  return { col, row, point, ray: ray.map(v => v / length) };
});
const depth = ([s, t]) => 0.1 + s * 0.5 + t * 0.2;
for (const steps of [0, 2, 16, 32]) {
  const run = () => {
    const start = performance.now();
    let sum = 0;
    for (const { col, row, point, ray } of rays) {
      const uv = impostorParallaxUv(atlas, col, row, point, ray, 32, steps, depth);
      sum += uv[0] + uv[1];
    }
    const ns = (performance.now() - start) * 1e6 / rays.length;
    if (!Number.isFinite(sum) || sum <= 0) throw new Error('invalid projected UVs');
    return ns;
  };
  for (let i = 0; i < 5; i++) run();
  const times = Array.from({ length: 15 }, run).sort((a, b) => a - b);
  console.log(JSON.stringify({ steps, ns_per_ray: times[7] }));
}
