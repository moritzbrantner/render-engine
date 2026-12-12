// Staggered sun cascades (#149): which cascades a frame redraws, what a kept one holds, and when the
// view or the sun forces a redraw. Runs without a GPU.
import { expect, test } from 'bun:test';
import { Data3DTexture, PerspectiveCamera } from 'three';
import { DEFAULT_SUN_SHADOWS, Lighting, singleCascade } from './dist/index.js';
import { cascadeRanges, fitCascade, sliceInside, STAGGER_MARGIN, StaggeredCascades } from './dist/cascades.js';

const SHADOWS = {
  numCascades: 3,
  minDistance: 0.2,
  firstCascadeFarBound: 12,
  maxDistance: 160,
  overlapProportion: 0.2,
  depthBias: 0.02,
  normalBias: 1.8,
};
const MAP = 2048;
const SUN = [-0.4, -0.8, -0.3];
const FOV = (55 * Math.PI) / 180;
const ASPECT = 1.6;

function view(x, z, yaw = 0) {
  const camera = new PerspectiveCamera(55, ASPECT, 0.1, 1000);
  camera.position.set(x, 3, z);
  camera.rotation.set(-0.2, yaw, 0, 'YXZ');
  camera.updateMatrixWorld();
  return camera.matrixWorld.elements;
}

const frame = (cascades, worldFromView, extra = {}) =>
  cascades.update({ shadows: SHADOWS, mapSize: MAP, sunDirection: SUN, fovY: FOV, aspect: ASPECT, worldFromView, intervals: [1, 2, 2], ...extra });

const redraws = (frameCascades) => frameCascades.map((c) => c.redraw);

test('a margin widens the fit by whole metres on every side, and none is Bevy\'s fit', () => {
  const world = view(0, 0);
  const [near, far] = cascadeRanges(SHADOWS)[2];
  const plain = fitCascade(near, far, MAP, SUN, FOV, ASPECT, world);
  expect(fitCascade(near, far, MAP, SUN, FOV, ASPECT, world, 0)).toEqual(plain);
  const wide = fitCascade(near, far, MAP, SUN, FOV, ASPECT, world, STAGGER_MARGIN);
  const margin = Math.ceil(plain.diameter * STAGGER_MARGIN);
  expect(wide.diameter).toBe(plain.diameter + 2 * margin);
  expect(wide.texelSize).toBe(Math.fround(wide.diameter / MAP));
  expect(wide.depthRange).toBeCloseTo(plain.depthRange + 2 * margin, 3);
  expect(sliceInside(wide, near, far, FOV, ASPECT, world, MAP)).toBe(true);
  expect(sliceInside(wide, near, far, FOV, ASPECT, view(400, 0), MAP)).toBe(false);
});

test('cascades of one interval take turns, and a kept cascade keeps the matrices it was drawn with', () => {
  const cascades = new StaggeredCascades();
  const first = frame(cascades, view(0, 0));
  expect(redraws(first)).toEqual([true, true, true]);
  let last = first;
  // Walking on at about 6 m/s: no forced redraw, exactly two cascades a frame.
  for (let f = 1; f <= 60; f++) {
    const now = frame(cascades, view(0, -0.1 * f));
    expect(redraws(now)).toEqual(f % 2 === 1 ? [true, true, false] : [true, false, true]);
    for (let i = 0; i < 3; i++) {
      if (!now[i].redraw) expect(now[i].clipFromWorld).toEqual(last[i].clipFromWorld);
    }
    last = now;
  }
});

test('intervals of one redraw every cascade with Bevy\'s fit', () => {
  const cascades = new StaggeredCascades();
  const world = view(3, 4, 0.5);
  for (let f = 0; f < 4; f++) {
    const now = frame(cascades, world, { intervals: [] });
    expect(redraws(now)).toEqual([true, true, true]);
    cascadeRanges(SHADOWS).forEach(([near, far], i) => {
      expect(now[i].clipFromWorld).toEqual(fitCascade(near, far, MAP, SUN, FOV, ASPECT, world).clipFromWorld);
    });
  }
});

test('leaving a kept cascade, turning the sun or another scene redraws early', () => {
  const cascades = new StaggeredCascades();
  frame(cascades, view(0, 0));
  frame(cascades, view(0, 0));
  // A teleport: the view leaves both kept cascades.
  expect(redraws(frame(cascades, view(500, 0)))).toEqual([true, true, true]);
  frame(cascades, view(500, 0));
  // A turn of the camera on the spot moves the far slices across the map.
  expect(redraws(frame(cascades, view(500, 0, Math.PI)))).toEqual([true, true, true]);
  frame(cascades, view(500, 0, Math.PI));
  // The sun creeping (a tenth of a degree about the vertical) keeps them, three degrees do not.
  const turn = (deg) => {
    const a = (deg * Math.PI) / 180;
    return [SUN[0] * Math.cos(a) - SUN[2] * Math.sin(a), SUN[1], SUN[0] * Math.sin(a) + SUN[2] * Math.cos(a)];
  };
  const kept = frame(cascades, view(500, 0, Math.PI), { sunDirection: turn(0.1) });
  expect(kept.filter((c) => c.redraw).length).toBe(2);
  expect(redraws(frame(cascades, view(500, 0, Math.PI), { sunDirection: turn(3) }))).toEqual([true, true, true]);
  // What the maps hold belongs to one scene.
  frame(cascades, view(500, 0, Math.PI), { scene: 'a' });
  expect(redraws(frame(cascades, view(500, 0, Math.PI), { scene: 'b' }))).toEqual([true, true, true]);
});

test('a peek fits afresh and changes nothing kept', () => {
  const cascades = new StaggeredCascades();
  const first = frame(cascades, view(0, 0));
  const peek = frame(cascades, view(0, -0.1), { peek: true });
  expect(redraws(peek)).toEqual([true, true, true]);
  // The frame after the first, as if the peek had not been.
  const next = frame(cascades, view(0, -0.1));
  expect(redraws(next)).toEqual([true, true, false]);
  expect(next[2].clipFromWorld).toEqual(first[2].clipFromWorld);
});

test('a sun at the zenith fits finite cascades that hold their slice', () => {
  const world = view(0, 0);
  const [near, far] = cascadeRanges(SHADOWS)[1];
  for (const sun of [[0, -1, 0], [0, 1, 0], [0, -3, 0]]) {
    const c = fitCascade(near, far, MAP, sun, FOV, ASPECT, world, STAGGER_MARGIN);
    expect(c.clipFromWorld.every(Number.isFinite)).toBe(true);
    expect(sliceInside(c, near, far, FOV, ASPECT, world, MAP)).toBe(true);
  }
  // render-engine's `looking_to` at the zenith: right is -z, up is -x (the sun looks down).
  const c = fitCascade(near, far, MAP, [0, -1, 0], FOV, ASPECT, world);
  const m = c.clipFromWorld;
  expect(Math.abs(m[0])).toBe(0);
  expect(m[8]).toBeLessThan(0);
});

test('the public lighting query fits fresh cascades for the camera, including a single map', () => {
  const lut = new Data3DTexture();
  const lighting = new Lighting({ tonyMcMapface: lut, agx: lut }, { shadowMapSize: MAP });
  const camera = new PerspectiveCamera(55, ASPECT, 0.1, 1000);
  camera.position.set(1, 3, -2);
  camera.updateMatrixWorld();
  expect(lighting.cascades(camera, ASPECT)).toEqual([]);
  const shadows = singleCascade(96);
  expect(shadows).toEqual({ ...DEFAULT_SUN_SHADOWS, numCascades: 1, maxDistance: 96 });
  lighting.sun = { direction: SUN, illuminance: 10000, color: [1, 1, 1], shadows };
  for (const count of [1, 3]) {
    shadows.numCascades = count;
    const expected = cascadeRanges(shadows).map(([near, far]) => ({
      far, ...fitCascade(near, far, MAP, SUN, FOV, ASPECT, camera.matrixWorld.elements),
    }));
    expect(lighting.cascades(camera, ASPECT)).toEqual(expected);
  }
  lighting.dispose();
  lut.dispose();
});

test('peek, in-place settings edits and reset keep fitted ranges and maps in sync', () => {
  const cascades = new StaggeredCascades();
  const shadows = { ...SHADOWS };
  const intervals = [64, 64, 64];
  const input = { shadows, mapSize: MAP, sunDirection: SUN, fovY: FOV, aspect: ASPECT,
    worldFromView: view(0, 0), intervals };
  const first = cascades.update(input);
  const oldBound = shadows.maxDistance;
  shadows.maxDistance *= 2;
  const preview = cascades.update({ ...input, peek: true });
  expect(preview.at(-1).far).toBeCloseTo(shadows.maxDistance, 3);
  shadows.maxDistance = oldBound;
  const kept = cascades.update(input);
  expect(redraws(kept)).toEqual([false, false, false]);
  expect(kept[2].clipFromWorld).toBe(first[2].clipFromWorld);
  intervals[1] = 1;
  expect(redraws(cascades.update(input))).toEqual([true, true, true]);
  shadows.normalBias += 1;
  expect(redraws(cascades.update(input))).toEqual([true, true, true]);
  cascades.reset();
  expect(redraws(cascades.update(input))).toEqual([true, true, true]);
  shadows.numCascades = 5;
  expect(() => cascades.update(input)).toThrow('numCascades');
  shadows.numCascades = 1;
  expect(cascades.update(input).map(c => c.far)).toEqual([oldBound]);
});

test('cascade split work follows configuration changes across frames', async () => {
  const samples = [];
  for (const count of [2, 3, 4]) {
    for (const frames of [1, 8, 64]) {
      const cascades = new StaggeredCascades();
      const shadows = { ...SHADOWS, numCascades: count };
      const intervals = [1, 2, 2, 4];
      const input = { shadows, mapSize: MAP, sunDirection: SUN, fovY: FOV, aspect: ASPECT,
        worldFromView: view(0, 0), intervals };
      // farBounds uses one power for the base and one per bound. The fits use no powers.
      const power = Math.pow;
      let calls = 0;
      Math.pow = (a, b) => { calls++; return power(a, b); };
      let cold, steady, changed;
      try {
        cascades.update(input);
        cold = calls;
        calls = 0;
        for (let i = 0; i < frames; i++) cascades.update(input);
        steady = calls;
        shadows.maxDistance = 320;
        calls = 0;
        const result = cascades.update(input);
        changed = calls;
        expect(redraws(result)).toEqual(Array(count).fill(true));
        expect(result.at(-1).far).toBeCloseTo(320, 3);
      } finally {
        Math.pow = power;
      }
      samples.push({ dimensions: { cascades: count, frames }, metrics: {
        cold_split_powers: cold, steady_split_powers: steady, changed_split_powers: changed,
      } });
    }
  }
  if (process.env.RENDER_WORK_DIR) {
    await Bun.write(`${process.env.RENDER_WORK_DIR}/webgl-cascade-splits.jsonl`, samples.map(s => JSON.stringify(s)).join('\n'));
  }
  for (const { dimensions: { cascades }, metrics } of samples) {
    expect(metrics.cold_split_powers).toBeLessThanOrEqual(cascades + 1);
    expect(metrics.changed_split_powers).toBeLessThanOrEqual(cascades + 1);
    expect(metrics.steady_split_powers).toBe(0);
  }
});
