// Run bun run build, then node scripts/bench-particle-feed.mjs. CPU time per setParticles call
// on a warmed emitter. Typed-array allocation and WebGL buffer transfers are outside the timer.
import { performance } from 'node:perf_hooks';
import { ParticleEmitter, Spawner } from '../packages/three-lighting/dist/particles.js';

const states = [{ position: [1, 2, 3], lifetime: 1 }];
const capacities = [16, 1024, 65536];
for (const capacity of capacities) {
  const emitter = new ParticleEmitter({ capacity, spawner: Spawner.once(0) });
  for (const feed of [[], states]) {
    const batch = () => {
      const start = performance.now();
      for (let i = 0; i < 2048; i++) emitter.setParticles(feed);
      return (performance.now() - start) * 1000 / 2048;
    };
    for (let i = 0; i < 4; i++) batch();
    const samples = Array.from({ length: 11 }, batch).sort((a, b) => a - b);
    if (emitter.geometry.instanceCount !== feed.length) throw new Error('incomplete feed');
    console.log(JSON.stringify({ capacity, live: feed.length, medianUs: samples[5] }));
  }
  emitter.dispose();
}
