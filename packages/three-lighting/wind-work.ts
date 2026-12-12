// Exercise the shipped GLSL vertex function at one point per pixel and read its motion and work.
import type { Page } from 'playwright';
import { windFrameFields, windVertex } from './dist/wind.js';

export function sampleWindVertices(page: Page) {
  const cases = [
    windFrameFields({ strength: 0 }),
    windFrameFields({ gustStrength: 0 }),
    windFrameFields({}),
  ];
  return page.evaluate(async ({ cases, shader }) => {
    const THREE = await import('three');
    const renderer = new THREE.WebGLRenderer();
    const target = new THREE.WebGLRenderTarget(64, 1, { type: THREE.FloatType });
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(
      Array.from({ length: 64 }, (_, i) => [i * 0.7, 0, i * -0.5]).flat(), 3,
    ));
    const uniforms = {
      windFrame: { value: new THREE.Vector4() },
      windGust: { value: new THREE.Vector4() },
      windMaterial: { value: new THREE.Vector4(0.4, 2, 0, 0.04) },
    };
    const material = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3, uniforms, defines: { LIT_WIND: '' },
      vertexShader: `precision highp float; precision highp int;
        in vec3 position;
        flat out vec4 result;
        int hashes;
        ${shader}
        void main() {
          hashes = 0;
          vec3 world = position + vec3(0.1, 2, 0);
          vec3 moved = windDisplaceAt(world, position, vec3(0, 1, 0), vec4(1), 3.25);
          result = vec4(moved - world, float(hashes));
          gl_Position = vec4((float(gl_VertexID) + 0.5) / 32.0 - 1.0, 0, 0, 1);
          gl_PointSize = 1.0;
        }`,
      fragmentShader: 'precision highp float; flat in vec4 result; out vec4 pixel; void main() { pixel = result; }',
    });
    const points = new THREE.Points(geometry, material);
    points.frustumCulled = false;
    const scene = new THREE.Scene();
    scene.add(points);
    renderer.setRenderTarget(target);
    const rows = [];
    for (const vertices of [1, 8, 64]) {
      geometry.setDrawRange(0, vertices);
      for (const [frame, gust] of cases) {
        uniforms.windFrame.value.fromArray(frame);
        uniforms.windGust.value.fromArray(gust);
        renderer.render(scene, new THREE.Camera());
        const results = new Float32Array(4 * vertices);
        renderer.readRenderTargetPixels(target, 0, 0, vertices, 1, results);
        rows.push(Array.from(results));
      }
    }
    const error = renderer.getContext().getError();
    material.dispose();
    geometry.dispose();
    target.dispose();
    renderer.dispose();
    if (error) throw new Error(`WebGL wind probe error ${error}`);
    return rows;
  }, { cases, shader: windVertex.replace('return float(windPcg3d', 'hashes++; return float(windPcg3d') });
}
