import { expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { Vector4 } from 'three';
import { FogFalloff } from './dist/index.js';
import { writeDistanceFog } from './dist/distance-fog.js';

function uniforms() {
  const vector = () => ({ value: new Vector4() });
  return { fogColor: vector(), fogDirectionalLightColor: vector(), fogBe: vector(), fogBi: vector() };
}

test('distance fog writes each falloff into reused frame uniforms', () => {
  const u = uniforms();
  const color = [0.2, 0.3, 0.5, 0.7];
  const glow = [1, 0.5, 0.25, 0.8];
  writeDistanceFog(u, { color, falloff: FogFalloff.atmospheric([0.3, 0.1, 0], [0.7, 0.5, 0.2]),
    directionalLightColor: glow, directionalLightExponent: 0 });
  expect(u.fogColor.value.toArray()).toEqual(color);
  expect(u.fogDirectionalLightColor.value.toArray()).toEqual(glow);
  expect(u.fogBe.value.toArray()).toEqual([0.3, 0.1, 0, 0]);
  expect(u.fogBi.value.toArray()).toEqual([0.7, 0.5, 0.2, 4]);
  for (const [falloff, be, mode] of [
    [FogFalloff.linear(3, 45), [3, 45, 0], 1],
    [FogFalloff.exponential(0.25), [0.25, 0, 0], 2],
    [FogFalloff.exponentialSquared(0.5), [0.5, 0, 0], 3],
  ]) {
    writeDistanceFog(u, { color, falloff });
    expect(u.fogBe.value.toArray()).toEqual([...be, 8]);
    expect(u.fogBi.value.toArray()).toEqual([0, 0, 0, mode]);
    expect(u.fogDirectionalLightColor.value.toArray()).toEqual([0, 0, 0, 0]);
  }
  // Plain JS callers can omit atmospheric inscattering.
  writeDistanceFog(u, { color, falloff: { type: 'atmospheric', extinction: [0.2, 0.3, 0.4] } });
  expect(u.fogBi.value.toArray()).toEqual([0, 0, 0, 4]);
  writeDistanceFog(u, null);
  expect(u.fogBi.value.toArray()).toEqual([0, 0, 0, 0]);
});

test('visibility constructors give 5% transmission at the visibility distance', () => {
  for (const distance of [2, 25, 800]) {
    const exp = FogFalloff.fromVisibility(distance);
    const squared = FogFalloff.fromVisibilitySquared(distance);
    expect(exp.type).toBe('exponential');
    expect(squared.type).toBe('exponentialSquared');
    expect(Math.exp(-exp.density * distance)).toBeCloseTo(0.05, 12);
    expect(Math.exp(-((squared.density * distance) ** 2))).toBeCloseTo(0.05, 12);
    const e = [0, 0.75, 1, 0.6], i = [1, 0.25, 0, 0.8];
    const colored = FogFalloff.fromVisibilityColors(distance, e, i);
    expect(colored.type).toBe('atmospheric');
    for (let c = 0; c < 3; c++) {
      expect(Math.exp(-colored.extinction[c] * distance)).toBeCloseTo(0.05 ** (((1 - e[c]) * e[3]) ** Math.E), 12);
      expect(Math.exp(-colored.inscattering[c] * distance)).toBeCloseTo(0.05 ** ((i[c] * i[3]) ** Math.E), 12);
    }
  }
});

test('fog packing reads only the active variant and visibility alpha once per color', async () => {
  const samples = [];
  const u = uniforms(), color = [1, 1, 1, 1];
  for (const updates of [1, 8, 64]) {
    const metrics = { inactive_reads: 0, alpha_reads: 0 };
    const countedColor = new Proxy(color, {
      get(target, key) {
        if (key === '3') metrics.alpha_reads++;
        return Reflect.get(target, key);
      },
    });
    for (let i = 0; i < updates; i++) {
      const atmospheric = FogFalloff.fromVisibilityColors(10 + i, countedColor, countedColor);
      for (const fl of [atmospheric, FogFalloff.linear(i, i + 1), FogFalloff.exponential(i), FogFalloff.exponentialSquared(i)]) {
        const falloff = new Proxy(fl, {
          get(target, key) {
            if (!(key in target)) metrics.inactive_reads++;
            return Reflect.get(target, key);
          },
        });
        writeDistanceFog(u, { color, falloff });
      }
    }
    samples.push({ dimensions: { updates }, metrics });
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'distance-fog-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { updates }, metrics } of samples) {
    expect(metrics).toEqual({ inactive_reads: 0, alpha_reads: 2 * updates });
  }
});
