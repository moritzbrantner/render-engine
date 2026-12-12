// CPU time per fixed simulation step. Emitter construction and warm-up are outside the timer.
import { ParticleEmitter, Spawner } from '../packages/three-lighting/dist/particles.js';

for (const capacity of [64, 65536]) {
  for (const rate of [0, 60]) {
    const emitter = new ParticleEmitter({
      capacity, seed: 7, spawner: Spawner.rate(rate), active: rate > 0,
      init: [
        { kind: 'positionSphere', center: [0, 0, 0], radius: 2, dimension: 'volume' },
        { kind: 'velocityCone', direction: [0, 1, 0], spread: 0.4, speed: { min: 1, max: 2 } },
        { kind: 'lifetime', value: 0.5 },
        { kind: 'color', value: { min: [0.2, 0.4, 0.2, 0.5], max: [1, 1, 1, 1] } },
      ],
      sizeOverLife: [[0, [0.1, 0.2]], [1, [0, 0]]],
      colorOverLife: { blend: 'multiply', gradient: [[0, [1, 1, 1, 1]], [1, [1, 1, 1, 0]]] },
    });
    const batch = () => {
      const start = performance.now();
      for (let frame = 0; frame < 2048; frame++) emitter.step(1 / 60);
      return (performance.now() - start) * 1000 / 2048;
    };
    for (let warm = 0; warm < 4; warm++) batch();
    const samples = Array.from({ length: 11 }, batch).sort((a, b) => a - b);
    if (rate ? emitter.aliveCount < 28 || emitter.aliveCount > 30 : emitter.aliveCount !== 0) {
      throw new Error('Unexpected simulated particle count');
    }
    console.log(JSON.stringify({ capacity, rate, live: emitter.aliveCount, medianUs: samples[5] }));
    emitter.dispose();
  }
}
