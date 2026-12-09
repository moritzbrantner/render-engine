// The grass scatter on WebGL 2 (#369, render-engine `grass::scatter`, #368): `placeScatter` keeps
// the plants render-engine's CPU reference keeps (tests/fixtures/grass/scatter.json, written by
// tests/grass_scatter.rs), at their placements, tints, levels and fades.
import { expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { BoxGeometry, Frustum, Matrix4, PerspectiveCamera, PlaneGeometry, Vector3 } from 'three';
import { GrassField, GrassView, LitMaterial, placeScatter, ScatterSpecies } from './dist/index.js';

const root = resolve(import.meta.dir, '../..');
const fixture = JSON.parse(await Bun.file(resolve(root, 'tests/fixtures/grass/scatter.json')).text());
const key = (species, [x, z]) => `${species},${x},${z}`;

test('placeScatter keeps the plants render-engine’s reference keeps', () => {
  const plants = placeScatter(fixture.tile, fixture.grass, fixture.species, fixture.view, fixture.eye);
  const ours = new Map(plants.map((p) => [key(p.species, p.cell), p]));
  const reference = fixture.plants;
  let missing = 0;
  const worst = { ground: 0, matrix: 0, tint: 0, fade: 0, level: 0 };
  for (const r of reference) {
    const p = ours.get(key(r[0], [r[1], r[2]]));
    if (!p) {
      missing++;
      continue;
    }
    worst.ground = Math.max(worst.ground, ...p.ground.map((v, i) => Math.abs(v - r[3 + i])));
    const m = p.worldFromLocal;
    const columns = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14].map((i) => m[i]);
    worst.matrix = Math.max(worst.matrix, ...columns.map((v, i) => Math.abs(v - r[9 + i])));
    worst.tint = Math.max(worst.tint, ...p.tint.map((v, i) => Math.abs(v - r[21 + i])));
    worst.fade = Math.max(worst.fade, Math.abs(p.rank - r[6]), Math.abs(p.threshold - r[7]), Math.abs(p.visibility - r[8]), Math.abs(p.blend - r[25]));
    if (p.level !== r[24]) worst.level++;
  }
  console.log(JSON.stringify({ reference: reference.length, ours: plants.length, missing, worst }));
  expect(reference.length).toBeGreaterThan(300);
  expect(missing * 1000).toBeLessThanOrEqual(reference.length * 3);
  expect(Math.abs(plants.length - reference.length) * 1000).toBeLessThanOrEqual(reference.length * 3);
  expect(worst.ground).toBeLessThan(1e-5);
  expect(worst.matrix).toBeLessThan(1e-5);
  expect(worst.tint).toBeLessThan(1e-5);
  expect(worst.fade).toBeLessThan(1e-4);
  expect(worst.level).toBe(0);
});

/** The fixture's species with parts: a box and a card a level, each through an instance-fading LitMaterial. */
function speciesWithParts() {
  const box = new BoxGeometry(0.2, 0.3, 0.2);
  const card = new PlaneGeometry(0.4, 0.4);
  const material = new LitMaterial({ instanceFade: true, alphaMode: 'mask', doubleSided: true });
  return fixture.species.map((s) => ({ ...s, levels: s.levels.map((distance, l) => ({ distance, parts: l === 0 ? [{ geometry: box, material }, { geometry: card, material }] : [{ geometry: box, material }] })) }));
}

/** A wide camera at `eye` looking at `target`, its matrices up to date. */
function camera(eye, target) {
  const c = new PerspectiveCamera(120, 2, 0.1, 500);
  c.position.set(...eye);
  c.lookAt(...target);
  c.updateMatrixWorld();
  return c;
}

/** An update that places everything in view: on the workers, then appended; or at once. */
async function settle(field, cam) {
  field.update(cam, 64);
  for (let k = 0; k < 50 && (field.work.pending > 0 || field.work.scatter.pending > 0); k++) {
    await field.settled();
    field.update(cam, 64);
  }
}

/** The instances a field draws, by species, level and origin (f32): their fades and tints. */
function instances(field) {
  const out = new Map();
  const group = field.children.find((c) => c.name === 'scatter');
  const seen = new Set();
  for (const mesh of group?.children ?? []) {
    if (!mesh.visible || seen.has(mesh.instanceMatrix)) continue;
    seen.add(mesh.instanceMatrix);
    const [k, l] = mesh.name.split(' ')[1].split('.').map(Number);
    const m = mesh.instanceMatrix.array;
    for (let i = 0; i < mesh.count; i++) {
      out.set(`${k},${l},${m[i * 16 + 12]},${m[i * 16 + 14]}`, {
        fade: mesh.geometry.attributes.instanceFade.array[i],
        tint: [...mesh.instanceColor.array.subarray(i * 3, i * 3 + 3)],
        matrix: [...m.subarray(i * 16, i * 16 + 16)],
      });
    }
  }
  return out;
}

/** The reference's draws with the eye at `eye`, keyed as `instances` keys them. */
function referenceDraws(view, eye) {
  const draws = new Map();
  for (const p of placeScatter(fixture.tile, fixture.grass, fixture.species, view, eye)) {
    const [x, z] = [Math.fround(p.worldFromLocal[12]), Math.fround(p.worldFromLocal[14])];
    for (const [level, fade] of p.draws) draws.set(`${p.species},${level},${x},${z}`, { fade, plant: p });
  }
  return draws;
}

for (const workers of [0, 2]) {
  test(`a field draws the reference’s plants as the camera comes and goes (${workers} workers)`, async () => {
    const view = { ...GrassView.HIGH, ...fixture.view, maxScatter: 1e9 };
    const field = new GrassField({ species: fixture.grass, scatter: speciesWithParts(), view, budgetMs: Infinity, workers });
    field.addTile(fixture.tile);
    const target = [8, 0, 0];
    for (const eye of [[-30, 5, 2], [-18, 3, 2], fixture.eye, [4, 1.2, -2], [-18, 3, 2]]) {
      const cam = camera(eye, target);
      await settle(field, cam);
      expect(field.work.workers).toBe(workers);
      expect(field.work.scatter.pending).toBe(0);
      const ours = instances(field);
      const reference = referenceDraws(view, eye);
      // The reference ignores the frustum: a plant well inside it must be drawn.
      const frustum = new Frustum().setFromProjectionMatrix(new Matrix4().multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
      const inside = (p) => frustum.planes.every((plane) => plane.distanceToPoint(new Vector3(p.worldFromLocal[12], p.worldFromLocal[13], p.worldFromLocal[14])) > 0.6);
      let [missing, wrong] = [0, 0];
      for (const [k, r] of reference) {
        const o = ours.get(k);
        if (!o) missing += inside(r.plant) ? 1 : 0;
        else if (Math.abs(o.fade - r.fade) > 1e-4 || o.tint.some((v, i) => Math.abs(v - r.plant.tint[i]) > 1e-5)) wrong++;
      }
      const extra = [...ours.keys()].filter((k) => !reference.has(k)).length;
      console.log(JSON.stringify({ workers, eye, reference: reference.size, ours: ours.size, missing, wrong, extra, work: field.work.scatter }));
      expect(missing * 1000).toBeLessThanOrEqual(reference.size * 3);
      expect(wrong * 1000).toBeLessThanOrEqual(reference.size * 3);
      expect(extra * 1000).toBeLessThanOrEqual(reference.size * 3);
      if (eye === fixture.eye) expect(reference.size).toBeGreaterThan(300);
    }
    // The instances stand still for temporal anti-aliasing and cast no shadow, as render-engine's.
    const meshes = field.children.find((c) => c.name === 'scatter').children;
    expect(meshes.every((m) => m.userData.stillInstances && m.userData.notShadowCaster)).toBe(true);
    // Out of view for long enough, squares free their plants.
    field.keepFrames = 0;
    field.update(camera([-60, 6, 2], [-120, 0, 2]), 64);
    field.update(camera([-60, 6, 2], [-120, 0, 2]), 64);
    expect(field.work.scatter.cached).toBe(0);
    expect(field.work.scatter.instances).toBe(0);
    field.dispose();
  });
}

test('over its cap the scatter thins evenly, as a lower scatterDensity would', async () => {
  const open = { ...GrassView.HIGH, ...fixture.view, maxScatter: 1e9 };
  const cam = camera(fixture.eye, [8, 0, 0]);
  const free = new GrassField({ species: fixture.grass, scatter: speciesWithParts(), view: open, workers: 0 });
  free.addTile(fixture.tile);
  await settle(free, cam);
  const all = free.work.scatter.instances;
  free.dispose();
  const view = { ...open, maxScatter: Math.floor(all / 3) };
  const field = new GrassField({ species: fixture.grass, scatter: speciesWithParts(), view, workers: 0 });
  field.addTile(fixture.tile);
  await settle(field, cam);
  const { thin, instances: drawn } = field.work.scatter;
  expect(drawn).toBeLessThanOrEqual(view.maxScatter);
  expect(drawn).toBeGreaterThan(0.8 * view.maxScatter);
  expect(thin).toBeGreaterThan(0.15);
  expect(thin).toBeLessThan(0.6);
  // The plants drawn are the reference's at that lower density, every species alike.
  const reference = referenceDraws({ ...view, scatterDensity: view.scatterDensity * thin }, fixture.eye);
  const ours = instances(field);
  let missing = 0;
  for (const k of reference.keys()) if (!ours.has(k)) missing++;
  console.log(JSON.stringify({ all, cap: view.maxScatter, drawn, thin, reference: reference.size, ours: ours.size, missing }));
  // The histogram's bins may keep a plant or two at the edge of the share.
  expect(missing).toBeLessThanOrEqual(Math.ceil(reference.size * 0.02));
  expect(Math.abs(ours.size - reference.size)).toBeLessThanOrEqual(Math.ceil(reference.size * 0.02));
  field.dispose();
});

test('a still view writes its instances once; scatter needs instance-fading materials', async () => {
  const view = { ...GrassView.HIGH, ...fixture.view };
  const field = new GrassField({ species: fixture.grass, scatter: speciesWithParts(), view, workers: 0 });
  field.addTile(fixture.tile);
  const cam = camera(fixture.eye, [8, 0, 0]);
  await settle(field, cam);
  field.update(cam, 64);
  expect(field.work.scatter.rebuilt).toBe(false);
  expect(field.work.scatter.instances).toBeGreaterThan(300);
  cam.position.x += 0.5;
  cam.updateMatrixWorld();
  field.update(cam, 64);
  expect(field.work.scatter.rebuilt).toBe(true);
  // No scatter: no scatter group, nothing drawn.
  field.setScatter([]);
  field.update(cam, 64);
  expect(field.children.some((c) => c.name === 'scatter')).toBe(false);
  expect(field.work.scatter.instances).toBe(0);
  const plain = new LitMaterial();
  const geometry = new BoxGeometry();
  expect(() => field.setScatter([ScatterSpecies.stones([{ distance: 30, parts: [{ geometry, material: plain }] }], 1)])).toThrow('instanceFade');
  field.dispose();
});
