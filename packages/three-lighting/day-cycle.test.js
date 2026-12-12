import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { DayCycle } from './dist/index.js';

const cases = JSON.parse(readFileSync(new URL('../../tests/fixtures/day_cycle/hours.json', import.meta.url), 'utf8'));

function reference(hour, noon) {
  const phase = hour * Math.PI / 12;
  return [Math.sin(phase), -Math.cos(phase) * Math.sin(noon), -Math.cos(phase) * Math.cos(noon)];
}

test('the sun and lagged moon follow the 24-hour orbit for signed clock values', () => {
  const cycle = new DayCycle();
  expect(cycle.noonElevation).toBeCloseTo(Math.PI / 3, 12);
  expect(cycle.moonLagHours).toBe(12);
  for (const noon of [cycle.noonElevation, 0.41]) {
    cycle.noonElevation = noon;
    for (const { hour, lag, sunHour, moonHour } of cases) {
      cycle.moonLagHours = lag;
      for (const [direction, h] of [[cycle.toSun(hour), sunHour], [cycle.toMoon(hour), moonHour]]) {
        const expected = reference(h, noon);
        direction.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 11));
        expect(Math.hypot(...direction)).toBeCloseTo(1, 12);
      }
    }
  }
});

test('the inverse selects the afternoon and clamps beyond its elevation range', () => {
  const cycle = new DayCycle({ noonElevation: 0.41, moonLagHours: 3 });
  expect(cycle.moonLagHours).toBe(3);
  for (const hour of [12, 15, 18, 21, 24]) {
    const elevation = Math.asin(reference(hour, 0.41)[1]);
    expect(cycle.afternoonHour(elevation)).toBeCloseTo(hour, 8);
  }
  expect(cycle.afternoonHour(1.5)).toBe(12);
  expect(cycle.afternoonHour(-1.5)).toBe(24);
});

test('day queries bound the angles passed to trigonometry independently of elapsed days', async () => {
  const cycle = new DayCycle();
  const samples = [];
  for (const days of [1, 1024, 1048576]) {
    for (const frames of [1, 8, 64]) {
      const metrics = { trig_calls: 0, large_angle_calls: 0 };
      const { sin, cos, asin } = Math;
      const count = fn => value => {
        metrics.trig_calls++;
        if (Math.abs(value) > 3 * Math.PI) metrics.large_angle_calls++;
        return fn(value);
      };
      try {
        Math.sin = count(sin);
        Math.cos = count(cos);
        Math.asin = count(asin);
        for (let i = 0; i < frames; i++) {
          const hour = days * 24 + i;
          cycle.toSun(hour);
          cycle.toMoon(hour);
          cycle.afternoonHour(0.3);
        }
      } finally {
        Object.assign(Math, { sin, cos, asin });
      }
      samples.push({ dimensions: { days, frames }, metrics });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(resolve(process.env.RENDER_WORK_DIR, 'day-cycle-js.jsonl'), samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { frames }, metrics } of samples) {
    expect(metrics.trig_calls).toBeLessThanOrEqual(11 * frames);
    expect(metrics.large_angle_calls).toBe(0);
  }
});
