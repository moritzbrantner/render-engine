// Host-side day-to-night grading before the WebGL tone-mapping pass.
import { DEFAULT_COLOR_GRADING, gradingFlags, lerpColorGrading, whiteBalance } from '../packages/three-lighting/dist/index.js';

const night = { global: { temperature: -0.035, tint: 0.008, exposure: -1, postSaturation: 0.85 },
  shadows: { lift: 0.05, gamma: 1.1 }, highlights: { saturation: 0.9 } };
const samples = [];
let checksum = 0;
for (let trial = 0; trial < 18; trial++) {
  const start = performance.now();
  for (let i = 0; i < 32768; i++) {
    const grade = lerpColorGrading(DEFAULT_COLOR_GRADING, night, (i % 256) / 255);
    const balance = whiteBalance(grade);
    const flags = gradingFlags(grade, i % 2 === 0);
    checksum += balance[0] + grade.shadows.lift + grade.global.exposure + flags[2];
  }
  if (trial >= 7) samples.push((performance.now() - start) * 1e6 / 32768);
}
if (!Number.isFinite(checksum) || checksum === 0) throw new Error('Empty grading workload');
console.log(JSON.stringify({ transitionNs: samples.sort((a, b) => a - b)[5], checksum }));
