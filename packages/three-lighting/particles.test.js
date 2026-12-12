// The WebGL 2 particle simulation (particles.js) against render-engine's: the same random
// streams, spawner counts, slot allocation and update. Runs without a GPU.
import { describe, expect, test } from 'bun:test';
import { Matrix4 } from 'three';
import { ParticleEmitter, Spawner, nextSeed, pcgHash, sampleGradient, toFloat01 } from './dist/particles.js';

const DT = 1 / 64;

describe('random streams', () => {
  test('pcg_hash matches hanabi', () => {
    // render-engine `pcg_hash_matches_hanabi`.
    expect(pcgHash(0)).toBe(129_708_002);
    expect(pcgHash(1)).toBe(2_831_084_092);
    expect(toFloat01(0x3f80_0000)).toBe(0);
    expect(toFloat01(0xffff_ffff)).toBeLessThan(1);
  });

  test('the seed chain matches render-engine next_seed', () => {
    // render-engine `seed_chain_vectors` pins the same values: change both together.
    const vectors = [
      [0, 3_442_241_407],
      [1, 3_543_144_545],
      [7, 1_789_459_390],
      [42, 572_990_626],
      [0xdead_beef, 3_547_977_055],
      [0xffff_ffff, 2_331_729_548],
    ];
    for (const [seed, next] of vectors) expect(nextSeed(seed)).toBe(next);
  });
});

describe('spawner and gradients', () => {
  // render-engine `rate_spawner_carries_fractions_and_burst_spawns_once`, through emitters.
  const counts = (spawner, steps) => {
    const e = new ParticleEmitter({ capacity: 1024, spawner, init: [{ kind: 'lifetime', value: 100 }] });
    return Array.from({ length: steps }, () => (e.step(DT), e.spawnCount));
  };

  test('rate carries fractions, once spawns once', () => {
    expect(counts(Spawner.rate(96), 6)).toEqual([1, 2, 1, 2, 1, 2]);
    expect(counts(Spawner.rate(96), 64).reduce((a, b) => a + b)).toBe(96);
    expect(counts(Spawner.once(96), 3)).toEqual([96, 0, 0]);
  });

  test('gradients interpolate and clamp', () => {
    const g = [
      [0, [0.1]],
      [1, [0.02]],
    ];
    expect(sampleGradient(g, -1)).toEqual([0.1]);
    expect(sampleGradient(g, 0.5)[0]).toBeCloseTo(0.06, 6);
    expect(sampleGradient(g, 2)).toEqual([0.02]);
  });
});

describe('simulation', () => {
  const sparks = (extra = {}) =>
    new ParticleEmitter({
      capacity: 64,
      spawner: Spawner.once(8),
      seed: 0x5eed,
      init: [
        { kind: 'positionSphere', center: [0, 0, 0], radius: 0.5, dimension: 'volume' },
        { kind: 'velocitySphere', center: [0, 0, 0], speed: 2 },
        { kind: 'lifetime', value: 4 * DT },
      ],
      accel: [0, -9.81, 0],
      ...extra,
    });

  test('replays: the same seed gives the same particles, another seed others', () => {
    const [a, b, c] = [sparks(), sparks(), sparks({ seed: 1 })];
    for (const e of [a, b, c]) e.step(DT);
    const positions = (e) => Array.from(e.geometry.attributes.particlePosition.array.subarray(0, 24));
    expect(positions(a)).toEqual(positions(b));
    expect(positions(a)).not.toEqual(positions(c));
    // Spawn i takes slot i: its stream is pcg_hash(i ^ seed), the first spawn step's seed.
    expect(a.aliveCount).toBe(8);
    expect(a.geometry.instanceCount).toBe(8);
  });

  test('a ranged cone speed preserves the speed interval and cone angle', () => {
    const emitter = sparks({ accel: [0, 0, 0], init: [{ kind: 'velocityCone', direction: [0, 1, 0],
      spread: 0.4, speed: { min: 1, max: 2 } }] });
    emitter.step(DT);
    const velocity = emitter.geometry.attributes.particleVelocity.array;
    const speeds = [];
    for (let i = 0; i < emitter.aliveCount; i++) {
      const [x, y, z] = velocity.subarray(3 * i, 3 * i + 3);
      const speed = Math.hypot(x, y, z);
      expect(speed).toBeGreaterThanOrEqual(1);
      expect(speed).toBeLessThanOrEqual(2);
      expect(y / speed).toBeGreaterThanOrEqual(Math.cos(0.4));
      speeds.push(speed);
    }
    expect(new Set(speeds).size).toBe(8);
    emitter.dispose();
  });

  test('a particle spawned in a step is aged and moved in that step', () => {
    const e = new ParticleEmitter({
      capacity: 4,
      spawner: Spawner.once(1),
      init: [{ kind: 'velocity', value: [1, 0, 0] }],
      accel: [0, -2, 0],
    });
    e.step(DT);
    const p = e.geometry.attributes.particlePosition.array;
    expect(p[0]).toBeCloseTo(DT, 7);
    expect(p[1]).toBeCloseTo(-2 * DT * DT, 7);
  });

  test('reaps at the lifetime and reuses the slot from the dead stack', () => {
    const e = sparks({ spawner: Spawner.rate(64) });
    for (let i = 0; i < 4; i++) e.step(DT);
    // One per step, lifetime four steps: the first dies on step 4.
    expect(e.aliveCount).toBe(3);
    e.step(DT);
    // The next spawn takes dead row 3: slot 0 again.
    expect(e.aliveCount).toBe(3);
    expect(Array.from(e.current.subarray(0, 3))).toContain(0);
  });

  test('spawns beyond the capacity are dropped', () => {
    const e = sparks({ capacity: 5, spawner: Spawner.once(8) });
    e.step(DT);
    expect(e.spawnCount).toBe(8);
    expect(e.aliveCount).toBe(5);
  });

  test('bursts spawn at their own transform, inactive spawner or not', () => {
    const e = new ParticleEmitter({ capacity: 16, spawner: Spawner.rate(64), active: false, init: [{ kind: 'lifetime', value: 1 }] });
    e.burst(2, new Matrix4().makeTranslation(10, 0, 0));
    e.burst(3, new Matrix4().makeTranslation(0, 0, -5));
    e.step(DT);
    expect(e.spawnCount).toBe(5);
    expect(e.aliveCount).toBe(5);
    const p = e.geometry.attributes.particlePosition.array;
    expect([p[0], p[3], p[6], p[9], p[12]]).toEqual([10, 10, 0, 0, 0]);
    expect(p[14]).toBe(-5);
    e.step(DT);
    expect(e.spawnCount).toBe(0);
  });

  test('the seed chain advances whether the spawner runs or not', () => {
    const [a, b] = [sparks({ active: false }), sparks({ active: false })];
    a.step(DT);
    expect(a.seed).toBe(nextSeed(0x5eed));
    b.step(DT);
    b.step(DT);
    expect(b.seed).toBe(nextSeed(nextSeed(0x5eed)));
  });

  test('setParticles replaces the particles through the render modifiers', () => {
    const e = sparks({
      sizeOverLife: [
        [0, [1, 2]],
        [1, [3, 4]],
      ],
      colorOverLife: { gradient: [[0, [1, 0, 0, 1]]], blend: 'multiply' },
    });
    e.setParticles([
      { position: [1, 2, 3], age: 0.5, lifetime: 1, color: [0.5, 1, 1, 0.5] },
      { position: [0, 0, 0], age: 2, lifetime: 1 },
      { position: [4, 5, 6] },
    ]);
    expect(e.aliveCount).toBe(2);
    const a = e.geometry.attributes;
    expect(Array.from(a.particlePosition.array.subarray(0, 6))).toEqual([1, 2, 3, 4, 5, 6]);
    expect(Array.from(a.particleSize.array.subarray(0, 2))).toEqual([2, 3]);
    expect(Array.from(a.particleColor.array.subarray(0, 4))).toEqual([0.5, 0, 0, 0.5]);
    // Later steps animate them; spawns take the slots after them.
    e.step(DT);
    expect(e.aliveCount).toBe(2 + 8);
  });

  test('replacement discards recycled slots and later deaths refill in stack order', () => {
    const e = new ParticleEmitter({ capacity: 8, spawner: Spawner.once(0), active: false });
    const refill = () => {
      e.burst(3);
      e.step(0);
    };
    const slots = () => Array.from(e.current.subarray(0, e.aliveCount));
    const states = [1, 8, 1, 8].map((lifetime, i) => ({ lifetime, position: [i, 0, 0] }));
    e.setParticles(states);
    e.step(1);
    expect(slots()).toEqual([1, 3]);
    e.setTransform(new Matrix4().makeTranslation(9, 0, 0));
    refill();
    expect(slots()).toEqual([1, 3, 2, 0, 4]);
    const positions = () => Array.from(e.geometry.attributes.particlePosition.array
      .subarray(0, 3 * e.aliveCount)).filter((_, i) => i % 3 === 0);
    expect(positions()).toEqual([1, 3, 9, 9, 9]);
    e.step(1); // The three burst particles die together and leave a nonidentity free stack.
    e.setParticles([{ position: [7, 0, 0] }]);
    refill();
    expect(slots()).toEqual([0, 1, 2, 3]);
    expect(positions()).toEqual([7, 9, 9, 9]);
    e.step(1);
    e.setEmitter({ ...e.desc, capacity: 2 });
    refill();
    expect(slots()).toEqual([0, 1]);
    expect(positions()).toEqual([9, 9]);
  });

  test('random position, colour and cone velocity follow the spawn row across recycled slots', () => {
    const desc = {
      capacity: 4, spawner: Spawner.once(0), seed: 7,
      init: [
        { kind: 'position', value: { min: [0, 0, 0], max: [1, 2, 3] } },
        { kind: 'color', value: { min: [0, 0, 0, 0], max: [1, 1, 1, 1] } },
        { kind: 'velocityCone', direction: [0, 0, -1], speed: 3, spread: 0.4 },
      ],
    };
    const a = new ParticleEmitter(desc);
    const b = new ParticleEmitter(desc);
    a.setParticles([{ lifetime: 1 }, {}]); // Row one will respawn in slot zero.
    b.setParticles([{}]);
    for (const e of [a, b]) {
      e.step(1);
      e.burst(2);
      e.step(0);
    }
    const spawned = (emitter, name) => {
      const attr = emitter.geometry.attributes[name];
      return Array.from(attr.array.subarray(attr.itemSize, attr.itemSize * 3));
    };
    for (const name of ['particlePosition', 'particleVelocity', 'particleColor']) {
      const values = spawned(a, name);
      expect(values).toEqual(spawned(b, name));
      expect(values.slice(0, values.length / 2)).not.toEqual(values.slice(values.length / 2));
    }
    const velocity = spawned(a, 'particleVelocity');
    for (const offset of [0, 3]) {
      expect(Math.hypot(...velocity.slice(offset, offset + 3))).toBeCloseTo(3, 5);
      expect(-velocity[offset + 2] / 3).toBeGreaterThanOrEqual(Math.cos(0.4));
    }
  });

  test('flipbook sprite runs once over the life', () => {
    const e = new ParticleEmitter({
      capacity: 1,
      spawner: Spawner.once(1),
      init: [{ kind: 'lifetime', value: 8 * DT }],
      texture: { texture: null, mapping: 'modulate', flipbook: { grid: [2, 2], frames: 4 } },
    });
    const sprites = Array.from({ length: 7 }, () => (e.step(DT), e.geometry.attributes.particleSprite.array[0]));
    expect(sprites).toEqual([0, 1, 1, 2, 2, 3, 3]);
  });

  test('lighting, fog and soft edges select the shaded fragment stage', () => {
    const plain = sparks().material;
    expect(plain.fragmentShader).not.toContain('vec3 litRadiance(');
    expect(plain.readsSceneDepth).toBe(false);
    const e = sparks({ lighting: { perceptualRoughness: 1, metallic: 0.2, reflectance: 0.3 }, fog: true, depthFade: 0.2 });
    const m = e.material;
    expect(m.fragmentShader).toContain('vec3 litRadiance(');
    expect(Object.keys(m.defines)).toEqual(expect.arrayContaining(['PARTICLE_LIT', 'PARTICLE_FOG', 'PARTICLE_SOFT', 'LIT_POINT_LIGHTS']));
    expect(m.readsSceneDepth).toBe(true);
    expect([m.uniforms.perceptualRoughness.value, m.uniforms.metallic.value, m.uniforms.reflectance.value]).toEqual([1, 0.2, 0.3]);
    expect(m.uniforms.depthFade.value).toBe(0.2);
    // Back to hanabi's defaults.
    e.setEmitter({ ...e.desc, lighting: null, fog: false, depthFade: 0 });
    expect(m.fragmentShader).not.toContain('vec3 litRadiance(');
    expect(Object.keys(m.defines)).not.toEqual(expect.arrayContaining(['PARTICLE_LIT']));
    expect(m.readsSceneDepth).toBe(false);
    // Unlit but fogged: the shaded stage without lights.
    const fogged = sparks({ fog: true }).material;
    expect(fogged.fragmentShader).toContain('vec3 applyFog(');
    expect(Object.hasOwn(fogged.defines, 'PARTICLE_LIT')).toBe(false);
  });

  test('descriptions are validated', () => {
    expect(() => new ParticleEmitter({ capacity: 0, spawner: Spawner.once(1) })).toThrow(RangeError);
    expect(() => new ParticleEmitter({ capacity: 8, spawner: Spawner.burst(4, 0) })).toThrow(RangeError);
    expect(() => new ParticleEmitter({ capacity: 1 })).toThrow(TypeError);
    expect(() => sparks({ blend: 'multiply' })).toThrow(TypeError);
  });
});

describe('cosmetic particle budget', () => {
  // render-engine `the_cosmetic_budget_thins_bursts_then_the_spawner`: change both together.
  const emitter = (cosmetic) => new ParticleEmitter({ capacity: 64, spawner: Spawner.rate(64), init: [{ kind: 'lifetime', value: 100 }], cosmetic });

  test('thins bursts, then the spawner, of cosmetic emitters only', () => {
    const gameplay = emitter(false);
    gameplay.cosmeticScale = 0.25;
    gameplay.step(DT);
    expect(gameplay.spawnCount).toBe(1);
    const cosmetic = emitter(true);
    cosmetic.cosmeticScale = 0.25;
    expect(Array.from({ length: 8 }, () => (cosmetic.step(DT), cosmetic.spawnCount))).toEqual([0, 0, 0, 1, 0, 0, 0, 1]);
    cosmetic.cosmeticScale = 0.5;
    cosmetic.burst(10);
    cosmetic.burst(3);
    cosmetic.step(DT);
    // 5 + 1 from the bursts, 1 from the spawner.
    expect(cosmetic.spawnCount).toBe(7);
    expect(cosmetic.aliveCount).toBe(2 + 7);
  });

  test('at full scale, and for the seed chain, nothing changes', () => {
    const [a, b] = [emitter(true), emitter(false)];
    for (const e of [a, b]) {
      e.burst(10);
      e.step(DT);
    }
    expect([a.spawnCount, a.seed, a.aliveCount]).toEqual([b.spawnCount, b.seed, b.aliveCount]);
    const thinned = emitter(true);
    thinned.cosmeticScale = 0;
    thinned.step(DT);
    expect([thinned.spawnCount, thinned.seed]).toEqual([0, a.seed]);
  });
});

test('fixed steps replay two emitters independently across 256 frames', () => {
  // Native StdRng reference values in particles::tests::seed_chain_vectors.
  const a = new ParticleEmitter({ capacity: 16, seed: 7, spawner: Spawner.rate(4) });
  const b = new ParticleEmitter({ capacity: 64, seed: 0xffffffff, spawner: Spawner.once(0), active: false });
  for (let frame = 0; frame < 256; frame++) {
    a.step(DT);
    b.step(DT);
  }
  expect([a.seed, b.seed]).toEqual([3326461986, 1394480626]);
  expect(a.aliveCount).toBeGreaterThan(0);
  expect(b.aliveCount).toBe(0);
  a.dispose();
  b.dispose();
});

test('particle simulation visits live slots independently of reserved capacity', async () => {
  const samples = [];
  for (const capacity of [64, 1024, 65536]) {
    for (const live of [1, 8, 64]) {
      const emitter = new ParticleEmitter({ capacity, spawner: Spawner.once(0) });
      emitter.setParticles(Array.from({ length: live }, () => ({ velocity: [1, 0, 0] })));
      // Observe indexed reads of the actual simulation state, including work on any unused slots.
      let reads = 0;
      emitter.state = new Proxy(emitter.state, {
        get(target, key) {
          if (typeof key === 'string' && /^\d+$/.test(key)) reads++;
          return Reflect.get(target, key, target);
        },
      });
      // Count temporary u32 buffers created inside the step, after the slot pool is allocated.
      let bytes = 0;
      const U32 = Uint32Array;
      globalThis.Uint32Array = new Proxy(U32, {
        construct(target, args) {
          const array = Reflect.construct(target, args);
          bytes += array.byteLength;
          return array;
        },
      });
      try {
        emitter.step(DT);
      } finally {
        globalThis.Uint32Array = U32;
      }
      const positions = emitter.geometry.attributes.particlePosition.array;
      expect(emitter.geometry.instanceCount).toBe(live);
      expect(positions[(live - 1) * 3]).toBe(DT);
      expect(reads).toBeGreaterThanOrEqual(live);
      samples.push({ dimensions: { capacity, live }, metrics: { state_reads: reads, temporary_u32_bytes: bytes } });
      emitter.dispose();
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(`${process.env.RENDER_WORK_DIR}/webgl-particle-step.jsonl`, samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const sample of samples) expect(sample.metrics.temporary_u32_bytes).toBe(0);
});
