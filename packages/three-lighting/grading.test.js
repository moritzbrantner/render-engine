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

test('white balance depends only on the global grade and returns independent matrices', () => {
  const global = { temperature: -0.02, tint: 0.012 };
  let sectionReads = 0;
  const grade = { global, get midtones() { sectionReads++; return { gain: 1.2 }; } };
  const expected = whiteBalance({ global });
  const matrix = whiteBalance(grade);
  expect(matrix).toEqual(expected);
  matrix[0] = 100;
  expect(whiteBalance(grade)).toEqual(expected);
  expect(sectionReads).toBe(0);
});

test('crossfading preserves each section and blends every grading field independently', () => {
  const section = k => ({ saturation: k, contrast: k + 1, gamma: k + 2, gain: k + 3, lift: k + 4 });
  const grade = k => ({ global: { exposure: k, temperature: k + 1, tint: k + 2, hue: k + 3,
    postSaturation: k + 4, midtonesRange: [k + 5, k + 6] },
    shadows: section(k + 7), midtones: section(k + 12), highlights: section(k + 17) });
  expect(lerpColorGrading(grade(1), grade(5), 0.25)).toEqual(grade(2));
  expect(lerpColorGrading(null, {}, 0.5)).toEqual(DEFAULT_COLOR_GRADING);
});
