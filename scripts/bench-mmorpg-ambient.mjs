// Run with Bun and a built MMORPG checkout. Its installed three-lighting selects the engine.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

if (!process.argv[2]) throw new Error('Pass the MMORPG checkout containing web/ and content/');
const game = resolve(process.argv[2]);
const web = join(game, 'web');
const generated = join(web, 'src/generated/mmorpg-wasm');
const wasm = await import(join(generated, 'mmorpg_wasm.js'));
wasm.initSync({ module: readFileSync(join(generated, 'mmorpg_wasm_bg.wasm')) });
wasm.seedNatureDressing(readFileSync(join(game, 'content/greyhaven/dressing/nature.json')));

const { AmbientLife } = await import(join(web, 'src/world/ambient-life.ts'));
const engine = import.meta.resolve('@moritzbrantner/three-lighting', join(web, 'package.json'));
const { ParticleEmitter } = await import(engine);
const ambient = new AmbientLife();
const eye = [0, 2, 0];
const update = () => ambient.update(eye, 14, 1 / 60, true, 1);
try {
  update();
  if (!ambient.root.children.length || !ambient.root.children.every(e => e instanceof ParticleEmitter)) {
    throw new Error('Expected ambient sites using the selected three-lighting build');
  }
  const times = [];
  const digest = createHash('sha256');
  let liveSamples = 0;
  for (let batch = 0; batch < 18; batch++) {
    const start = performance.now();
    for (let frame = 0; frame < 256; frame++) update();
    const us = (performance.now() - start) * 1000 / 256;
    if (batch >= 7) times.push(us);
    // Compare replay and the attributes sent to the renderer outside the timed interval.
    for (const emitter of ambient.root.children) {
      liveSamples += emitter.aliveCount;
      digest.update(String(emitter.seed) + '\n');
      for (const name of ['particlePosition', 'particleVelocity', 'particleSize', 'particleColor', 'particleSprite']) {
        const { array, itemSize } = emitter.geometry.getAttribute(name);
        digest.update(Buffer.from(array.buffer, array.byteOffset, emitter.aliveCount * itemSize * array.BYTES_PER_ELEMENT));
      }
    }
  }
  if (!liveSamples || ambient.work.steps !== 1) throw new Error('Expected live particles and a fixed step');
  console.log(JSON.stringify({ engine, emitters: ambient.work.emitters, liveSamples,
    digest: digest.digest('hex'), medianUs: times.sort((a, b) => a - b)[5] }));
} finally {
  ambient.clear();
}
