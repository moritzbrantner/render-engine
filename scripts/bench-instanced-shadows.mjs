// Run bun run build, then node scripts/bench-instanced-shadows.mjs.
// CPU preparation of four partial shadow views. Mesh construction and edits are outside the timer.
import { performance } from 'node:perf_hooks';
import { BoxGeometry, InstancedMesh, Matrix4, MeshBasicMaterial, OrthographicCamera } from 'three';
import { ShadowCulling } from '../packages/three-lighting/dist/culling.js';

const geometry = new BoxGeometry();
geometry.computeBoundingSphere();
const material = new MeshBasicMaterial();
const matrix = new Matrix4();
for (const [capacity, active, visible] of [[128, 128, 8], [4096, 128, 8], [65536, 128, 8], [65536, 4096, 8], [65536, 4096, 2048]]) {
  const cameras = Array.from({ length: 4 }, (_, i) => {
    const cam = new OrthographicCamera(2 * i - 1, 2 * (i + visible) - 1, 2, -2, 0.1, 10);
    cam.position.z = 3;
    cam.updateMatrixWorld();
    return cam;
  });
  const samples = { cold: [], steady: [], offscreen: [], movingView: [] };
  for (let trial = 0; trial < 31; trial++) {
    const mesh = new InstancedMesh(geometry, material, capacity);
    mesh.count = active;
    for (let id = 0; id < active; id++) mesh.setMatrixAt(id, matrix.makeTranslation(2 * id, 0, 0));
    const culling = new ShadowCulling(material);
    const prepare = () => {
      culling.begin([mesh]);
      for (let i = 0; i < cameras.length; i++) culling.view(i, cameras[i]);
      culling.end();
    };
    const measure = (key, repetitions, edit) => {
      let elapsed = 0;
      for (let i = 0; i < repetitions; i++) {
        edit?.(i);
        const start = performance.now();
        prepare();
        elapsed += performance.now() - start;
      }
      if (trial >= 6) samples[key].push(1000 * elapsed / repetitions);
    };
    measure('cold', 1);
    measure('steady', 16);
    measure('offscreen', 8, (i) => {
      mesh.setMatrixAt(active - 1, matrix.makeTranslation(2 * active, i % 2, 0));
      mesh.instanceMatrix.needsUpdate = true;
    });
    measure('movingView', 8, (i) => {
      for (const cam of cameras) {
        cam.position.x = 2 * (1 - i % 2);
        cam.updateMatrixWorld();
      }
    });
    mesh.dispose();
  }
  const medians = Object.fromEntries(Object.entries(samples).map(([key, values]) =>
    [key, values.sort((a, b) => a - b)[Math.floor(values.length / 2)]]));
  console.log(JSON.stringify({ capacity, active, visible, medianUs: medians }));
}
geometry.dispose();
material.dispose();
