// Run bun run build, then node scripts/bench-batch-shadows.mjs.
// Time the CPU shadow-list preparation for four narrow views with and without a cached list.
import { performance } from 'node:perf_hooks';
import { BatchedMesh, BoxGeometry, Matrix4, MeshBasicMaterial, OrthographicCamera } from 'three';
import { ShadowCulling } from '../packages/three-lighting/dist/culling.js';

const cameras = Array.from({ length: 4 }, (_, i) => {
  const cam = new OrthographicCamera(2 * i - 1, 2 * i + 7, 2, -2, 0.1, 10);
  cam.position.z = 3;
  cam.updateMatrixWorld();
  return cam;
});
const material = new MeshBasicMaterial();
const box = new BoxGeometry();
function prepare(culling, mesh) {
  culling.begin([], null, [mesh]);
  for (const [view, cam] of cameras.entries()) culling.view(view, cam);
  culling.end();
}
function median(values) {
  return values.sort((a, b) => a - b)[Math.floor(values.length / 2)];
}
for (const [active, capacity, geometries] of [[16, 16, 1], [16, 1024, 1], [16, 65536, 1], [4096, 65536, 1], [4096, 65536, 256]]) {
  const first = [], repeated = [], afterDraw = [], moved = [];
  for (let sample = 0; sample < 31; sample++) {
    const mesh = new BatchedMesh(capacity, 24 * geometries, 36 * geometries, material);
    const ids = Array.from({ length: geometries }, () => mesh.addGeometry(box));
    for (let i = 0; i < active; i++) {
      mesh.setMatrixAt(mesh.addInstance(ids[i % geometries]), new Matrix4().makeTranslation(2 * i, 0, 0));
    }
    const culling = new ShadowCulling(material);
    const draw = () => mesh.onBeforeRender({}, null, cameras[0], mesh.geometry, material);
    draw();
    let start = performance.now();
    prepare(culling, mesh);
    const firstUs = (performance.now() - start) * 1000;
    start = performance.now();
    for (let i = 0; i < 32; i++) prepare(culling, mesh);
    const repeatedUs = (performance.now() - start) * 1000 / 32;
    let sortedUs = 0;
    for (let i = 0; i < 16; i++) {
      draw();
      start = performance.now();
      prepare(culling, mesh);
      sortedUs += (performance.now() - start) * 1000 / 16;
    }
    let movedUs = 0;
    for (let i = 0; i < 8; i++) {
      mesh.setMatrixAt(0, new Matrix4().makeTranslation(i % 2, 0, 0));
      start = performance.now();
      prepare(culling, mesh);
      movedUs += (performance.now() - start) * 1000 / 8;
    }
    if (sample >= 6) {
      first.push(firstUs);
      repeated.push(repeatedUs);
      afterDraw.push(sortedUs);
      moved.push(movedUs);
    }
    mesh.dispose();
  }
  console.log(JSON.stringify({ active, capacity, geometries, firstUs: median(first), repeatedUs: median(repeated), afterDrawUs: median(afterDraw), movedUs: median(moved) }));
}
box.dispose();
material.dispose();
