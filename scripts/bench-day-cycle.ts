// Build three-lighting first. Each sample updates both light directions and queries one elevation.
import { DayCycle } from '../packages/three-lighting/dist/index.js';

for (const days of [0, 1024, 1048576]) {
  const times = [];
  for (let trial = 0; trial < 18; trial++) {
    const cycle = new DayCycle();
    let checksum = 0;
    const start = performance.now();
    for (let i = 0; i < 65536; i++) {
      const hour = days * 24 + (i % 96) * 0.25;
      checksum += cycle.toSun(hour)[1] + cycle.toMoon(hour)[0] + cycle.afternoonHour((i % 61) * 0.01);
    }
    const ns = (performance.now() - start) * 1e6 / 65536;
    if (!Number.isFinite(checksum)) throw new Error('invalid day cycle sample');
    if (trial >= 7) times.push(ns);
  }
  times.sort((a, b) => a - b);
  console.log('days=' + days, 'ns=' + times[5].toFixed(2));
}
