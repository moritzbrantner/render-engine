// CPU fitting, outside shadow map drawing. Use the same camera path for each configuration.
import { Data3DTexture, PerspectiveCamera } from 'three';
import { DEFAULT_SUN_SHADOWS, Lighting, singleCascade } from '../packages/three-lighting/dist/index.js';
import { StaggeredCascades } from '../packages/three-lighting/dist/cascades.js';

const lut = new Data3DTexture();
const lighting = new Lighting({ tonyMcMapface: lut, agx: lut });
const camera = new PerspectiveCamera(55, 1.6, 0.1, 1000);
camera.position.y = 3;
camera.updateMatrixWorld();
const direction = [-0.4, -0.8, -0.3];
for (const count of [1, 3, 4]) {
  const shadows = count === 1 ? singleCascade(160) : { ...DEFAULT_SUN_SHADOWS, numCascades: count, maxDistance: 160 };
  lighting.sun = { direction, illuminance: 10000, color: [1, 1, 1], shadows };
  for (const mode of ['steady', 'changing', 'reset', 'peek', 'public']) {
    const staggered = new StaggeredCascades();
    const frame = { shadows, mapSize: lighting.shadowMapSize, sunDirection: direction,
      fovY: camera.fov * Math.PI / 180, aspect: camera.aspect, worldFromView: camera.matrixWorld.elements,
      intervals: [1, 2, 2, 4].slice(0, count), peek: mode === 'peek' };
    const times = [];
    let last;
    for (let trial = 0; trial < 13; trial++) {
      const start = performance.now();
      for (let i = 0; i < 512; i++) {
        camera.matrixWorld.elements[14] = -0.1 * (i % 64);
        shadows.maxDistance = 160 + (mode === 'changing' ? i % 2 : 0);
        if (mode === 'reset') staggered.reset();
        last = mode === 'public' ? lighting.cascades(camera, camera.aspect) : staggered.update(frame);
      }
      if (trial >= 4) times.push((performance.now() - start) * 1000 / 512);
    }
    if (last.length !== count || Math.abs(last[count - 1].far - shadows.maxDistance) > 0.001) throw new Error('Bad cascade fit');
    console.log(JSON.stringify({ count, mode, medianUs: times.sort((a, b) => a - b)[4] }));
  }
}
lighting.dispose();
lut.dispose();
