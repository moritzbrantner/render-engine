// Run bun run build, then node scripts/bench-taa-history.ts.
import { InstancedMesh, ShaderMaterial } from 'three';
import { TAA_DEFAULT, TemporalPass, taaFrameUniforms } from '../packages/three-lighting/dist/taa.js';

for (const matrices of [3, 257, 4097, 65537]) {
  const mesh = new InstancedMesh(undefined, undefined, matrices);
  const material = new ShaderMaterial();
  const pass = new TemporalPass(TAA_DEFAULT);
  const uniforms = taaFrameUniforms();
  const objects = [mesh];
  const frames = Math.max(32, Math.min(16384, Math.ceil(262144 / matrices)));
  let checksum = 0;
  let translation = 0;
  const trials: number[] = [];
  for (let trial = 0; trial < 26; trial++) {
    const start = performance.now();
    for (let i = 0; i < frames; i++) {
      mesh.instanceMatrix.array[12] = ++translation;
      mesh.instanceMatrix.needsUpdate = true;
      pass.motion(mesh, material, uniforms);
      checksum += uniforms.taaPreviousInstances.value.image.data[12];
      pass.end(objects);
    }
    if (trial >= 5) trials.push((performance.now() - start) * 1000 / frames);
  }
  if (checksum !== 1 + translation * (translation - 1) / 2) throw new Error('Incorrect motion history');
  trials.sort((a, b) => a - b);
  console.log(JSON.stringify({ matrices, frameUs: trials[10] }));
  pass.dispose();
  mesh.dispose();
  material.dispose();
}
