// Colour grading (render-engine `grading`, #275): white balance at zero is the identity, a warm
// one reddens white, lerp runs from one grade to the other, and the flags follow Bevy's pipeline
// keys. The shader is checked against Bevy and render-engine by the oracle's color_grading_*
// scenarios on the three.js side.
import { expect, test } from 'bun:test';
import { DEFAULT_COLOR_GRADING, gradingFlags, lerpColorGrading, whiteBalance } from './dist/index.js';

test('white balance, lerp and flags', () => {
  whiteBalance(DEFAULT_COLOR_GRADING).forEach((v, i) => expect(Math.abs(v - (i % 4 === 0 ? 1 : 0))).toBeLessThan(2e-3));
  const warm = { global: { temperature: 0.02, exposure: 1 } };
  const m = whiteBalance(warm);
  const white = [0, 1, 2].map((r) => m[r] + m[3 + r] + m[6 + r]);
  expect(white[0]).toBeGreaterThan(white[2]);
  expect(lerpColorGrading(DEFAULT_COLOR_GRADING, warm, 0.5).global.exposure).toBe(0.5);
  expect(gradingFlags(DEFAULT_COLOR_GRADING, false)).toEqual([0, 0, 0, 0]);
  expect(gradingFlags({ global: { hue: 1 }, shadows: { lift: 0.1 } }, true)).toEqual([1, 0, 1, 1]);
});
