// A mirrored World's batches without stalls on WebGL 2 (render-engine#558): given the renderer,
// `WorldMirror` holds a new batch out of `root` until `prepare` has compiled its programs in the
// background (`Lighting.prepare` on the batch's own object) and uploaded what it draws within the
// per-frame budget, and a shown batch whose material is set again draws the old one until the new
// one's programs are ready; edits to shown batches' instances go up in `prepare` within the same
// budget, as the rows written or the buffers grown into (#564). In headless Chromium: no
// `Lighting.render` compiles, first uses or looks up the blocks of a program, or uploads a
// buffer, row or texture of the world; no `prepare` uploads more than the budget allows, and a
// few moved rows upload only those rows; the edited batch never leaves the frame; and once nothing
// is pending the frames equal the mirror's drawn at once, at the start and after each edit.
// Uploads compute no bounding sphere and keep their vertex arrays (#569). A dropped batch's object
// draws a later batch, its own rows only (#571). Held, the grass field's pages go up in `prepare`
// within the budget, none in a render, and a field turning away and back places its blades again
// on the pages its squares let go of, creating no buffer, and draws as a field of new pages does.
// Programs link ahead of the batches (#575): materials registered before their batches warm up
// (in prepare or with warm()), and a kind compiles with its other fade, so the batches that
// arrive later, faded or not, link nothing and are used for the first time nowhere, and draw what
// the world drawn at once draws; and no grass page holds more than the budget sends whole.
import { afterAll, expect, test } from 'bun:test';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const root = resolve(import.meta.dir, '../..');

const page = String.raw`<!doctype html>
<script type="importmap">
  { "imports": { "three": "/node_modules/three/build/three.module.js", "three/addons/": "/node_modules/three/examples/jsm/" } }
</script>
<script type="module">
  import * as THREE from 'three';
  import { Lighting, loadToneMappingLuts } from '/packages/three-lighting/dist/index.js';
  import { WorldMirror, sceneCamera, sceneLightingOptions } from '/packages/three-lighting/dist/world-mirror.js';

  const luts = await loadToneMappingLuts();
  // The fixture's world without what uploads in the render by design: the grass field's blades,
  // and a shown batch's mesh set again (it draws the new one from the next frame).
  const skip = (op) => op.startsWith('grass') || op === 'dropGrassTile' || op === 'setMesh';
  const batchOps = ['batch', 'rows', 'count'];
  const get = async (name, without = skip) => {
    const commands = JSON.parse(await (await fetch('/tests/fixtures/mirror/' + name + '.json')).text());
    return {
      commands: JSON.stringify(commands.filter((c) => !without(c.op))),
      data: new Uint8Array(await (await fetch('/tests/fixtures/mirror/' + name + '.bin')).arrayBuffer()),
    };
  };
  // Instance edits beyond the fixture's (#564): rows of batches as render-engine sends them (u32
  // batch and row, then f32 matrix, tint and fade), each row a small instance on a grid near the
  // middle (moved by shift), and the batches' counts and spheres.
  const instanceEdits = (edits) => {
    const all = edits.flatMap(({ id, rows, shift = 0 }) => rows.map((row) => [id, row, shift]));
    const data = new ArrayBuffer(all.length * 22 * 4);
    const [u, f] = [new Uint32Array(data), new Float32Array(data)];
    all.forEach(([id, row, shift], r) => {
      const at = r * 22;
      u[at] = id;
      u[at + 1] = row;
      const [x, z] = [-3 + 0.4 * (row % 15) + shift, -2 + 0.4 * Math.floor(row / 15) + (id === 24 ? 0.2 : 0)];
      f.set([0.15, 0, 0, 0, 0, 0.15, 0, 0, 0, 0, 0.15, 0, x, 0.3, z, 1, 1, 1, 1, 1], at + 2);
    });
    const commands = [{ op: 'rows', rows: [0, all.length * 22] }];
    for (const { id, count } of edits) if (count !== undefined) commands.push({ op: 'count', id, count, sphere: [0, 0.3, 0, 6] });
    return { commands: JSON.stringify(commands), data: new Uint8Array(data) };
  };
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  const fixtures = {
    changes: await get('changes'),
    edits: await get('edits'),
    // Two shown batches grow to 150 instances: their buffers are replaced whole, each within the
    // budget, both together beyond it.
    grow: instanceEdits([
      { id: 22, rows: range(150), count: 150 },
      { id: 24, rows: range(150), count: 150 },
    ]),
    // Three rows of one move, far apart: three runs go up.
    scatter: instanceEdits([{ id: 22, rows: [3, 70, 140], shift: 0.1 }]),
    // Two new batches of mesh 5 after the edits dropped batches 26 (mesh 5) and 31 (mesh 6): they
    // take the dropped objects (#571), the second growing out of its buffers.
    reuse: (() => {
      const e = instanceEdits([
        { id: 40, rows: [0], count: 1, shift: 0.2 },
        { id: 41, rows: [0, 1, 2], count: 3, shift: 1.1 },
      ]);
      const batch = (id) => ({ op: 'batch', id, kind: 'instanced', mesh: 5, material: 11, skin: null, fade: false, mirrored: false, shadow: { casts: true, cascades: 4, proxies: [null, null, null, null] } });
      return { commands: JSON.stringify([batch(40), batch(41), ...JSON.parse(e.commands)]), data: e.data };
    })(),
    // With the grass field's blades (#571; its scatter uploads its instances as it draws them).
    grass: await get('changes', (op) => op === 'grassScatter' || op === 'setMesh'),
    // The world in two (#575): everything but the batches and their instances, as a consumer
    // registers its kits at startup; then the batches.
    materials: await get('changes', (op) => skip(op) || batchOps.includes(op)),
    batches: await get('changes', (op) => !batchOps.includes(op)),
    // New batches with the other fade (#575): kinds that drew faded or not until now.
    flipped: (() => {
      const e = instanceEdits([
        { id: 40, rows: [0, 1], count: 2, shift: 0.3 },
        { id: 41, rows: [0, 1], count: 2, shift: -0.4 },
        { id: 42, rows: [0], count: 1, shift: 0.8 },
      ]);
      const batch = (id, mesh, material, fade, proxies = [null, null, null, null]) => ({ op: 'batch', id, kind: 'instanced', mesh, material, skin: null, fade, mirrored: false, shadow: { casts: true, cascades: 4, proxies } });
      return { commands: JSON.stringify([batch(40, 8, 13, true), batch(41, 5, 11, false, [6, 6, 6, 6]), batch(42, 4, 10, true), ...JSON.parse(e.commands)]), data: e.data };
    })(),
  };
  const scene = JSON.parse(await (await fetch('/tests/fixtures/mirror/scene.json')).text());
  const [W, H] = [192, 128];

  // A context of its own (programs and buffers are per renderer), its uploads counted: the bytes
  // each buffer and texture upload call hands the driver.
  const context = () => {
    const renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
    renderer.setSize(W, H, false);
    const gl = renderer.getContext();
    // world: the bytes of textures and of the buffers in arrays (the world's, not the stand-ins
    // Lighting's shadow culling draws a view's instances through).
    // grass: the bytes of the grass pages' arrays, and their buffers created (three sends a new
    // buffer's array whole with bufferData; #571).
    const counter = { bytes: 0, world: 0, arrays: new WeakSet(), firstUses: 0, blocks: 0, vaosCreated: 0, vaosDeleted: 0, links: 0, grassArrays: new WeakSet(), grassBytes: 0, grassCreated: 0 };
    for (const name of ['bufferData', 'bufferSubData', 'texImage2D', 'texSubImage2D', 'texImage3D', 'texSubImage3D', 'compressedTexImage2D', 'compressedTexSubImage2D', 'compressedTexSubImage3D']) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        const view = args.find((a) => ArrayBuffer.isView(a));
        // Vertex, index and instance buffers (not the lighting's uniform block); a ranged
        // bufferSubData(target, offset, data, srcOffset, length) hands over length elements.
        const uniform = name.startsWith('buffer') && args[0] === gl.UNIFORM_BUFFER;
        if (view && !uniform) {
          const n = name === 'bufferSubData' && args.length >= 5 ? args[4] * view.BYTES_PER_ELEMENT : view.byteLength;
          counter.bytes += n;
          if (!name.startsWith('buffer') || counter.arrays.has(view)) counter.world += n;
          if (counter.grassArrays.has(view)) {
            counter.grassBytes += n;
            if (name === 'bufferData') counter.grassCreated++;
          }
        }
        return original(...args);
      };
    }
    // A program's first use (three reads its link's log) and its uniform blocks looked up: what
    // waits for a link (#564).
    // And vertex arrays created and deleted (#569).
    // And programs linked (#575).
    for (const [name, key] of [['getProgramInfoLog', 'firstUses'], ['getUniformBlockIndex', 'blocks'], ['createVertexArray', 'vaosCreated'], ['deleteVertexArray', 'vaosDeleted'], ['linkProgram', 'links']]) {
      const original = gl[name].bind(gl);
      gl[name] = (...args) => {
        counter[key]++;
        return original(...args);
      };
    }
    const target = new THREE.WebGLRenderTarget(W, H, { type: THREE.UnsignedByteType, colorSpace: THREE.SRGBColorSpace, depthBuffer: false });
    const view = new THREE.Scene();
    const lighting = new Lighting(luts, sceneLightingOptions(scene));
    const camera = sceneCamera(new THREE.PerspectiveCamera(), scene, W / H);
    camera.far = 1000;
    camera.updateProjectionMatrix();
    // Lighting's own passes and tables, compiled and uploaded by a first frame of nothing.
    lighting.render(renderer, view, camera, target);
    return { renderer, target, view, lighting, camera, counter };
  };
  const pixels = ({ renderer, target }) => {
    const out = new Uint8Array(W * H * 4);
    renderer.readRenderTargetPixels(target, 0, 0, W, H, out);
    return out;
  };
  // Bounding spheres computed (#569: a geometry's over its vertices, a batch's over its instances).
  let sphereCount = 0;
  for (const type of [THREE.BufferGeometry, THREE.InstancedMesh]) {
    const original = type.prototype.computeBoundingSphere;
    type.prototype.computeBoundingSphere = function (...args) {
      sphereCount++;
      return original.apply(this, args);
    };
  }
  const differing = (a, b) => a.reduce((n, v, i) => (i % 4 === 0 && (v !== b[i] || a[i + 1] !== b[i + 1] || a[i + 2] !== b[i + 2]) ? n + 1 : n), 0);

  // The mirror drawn at once: every batch from the apply that made it.
  const atOnce = (fixtureNames) => {
    const c = context();
    const mirror = new WorldMirror();
    c.view.add(mirror.root);
    const frames = fixtureNames.map((name) => {
      mirror.apply(fixtures[name]);
      mirror.prepare(c.lighting, c.camera, H);
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      return pixels(c);
    });
    return frames;
  };

  window.run = async (budget) => {
    const reference = atOnce(['changes', 'edits', 'grow', 'scatter']);
    // The same world with the reused batches made before anything dropped: new objects.
    const reuseReference = atOnce(['changes', 'reuse', 'edits', 'grow', 'scatter']).at(-1);
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, uploadBudget: budget });
    c.view.add(mirror.root);
    const log = [];
    const frame = async () => {
      const prepared = c.counter.bytes;
      const [vaosCreated, vaosDeleted, spheres] = [c.counter.vaosCreated, c.counter.vaosDeleted, sphereCount];
      const work = mirror.prepare(c.lighting, c.camera, H);
      const prepareWork = {
        prepareVaosCreated: c.counter.vaosCreated - vaosCreated,
        prepareVaosDeleted: c.counter.vaosDeleted - vaosDeleted,
        prepareSpheres: sphereCount - spheres,
      };
      const programs = c.renderer.info.programs.length;
      // The buffers of the batches it draws: their geometry's and their instances'.
      c.counter.arrays = new WeakSet();
      for (const o of mirror.root.children) {
        for (const a of Object.values(o.geometry.attributes)) c.counter.arrays.add(a.array);
        if (o.geometry.index) c.counter.arrays.add(o.geometry.index.array);
        if (o.isInstancedMesh) [o.instanceMatrix, o.instanceColor].forEach((a) => a && c.counter.arrays.add(a.array));
      }
      const [bytes, world, firstUses, blocks] = [c.counter.bytes, c.counter.world, c.counter.firstUses, c.counter.blocks];
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      const entry = {
        ...work,
        ...prepareWork,
        shownBatches: mirror.root.children.length,
        prepareBytes: bytes - prepared,
        renderPrograms: c.renderer.info.programs.length - programs,
        renderBytes: c.counter.world - world,
        // The shadow views' stand-ins (Lighting's culling), drawn and uploaded per view.
        renderOtherBytes: c.counter.bytes - bytes - (c.counter.world - world),
        renderFirstUses: c.counter.firstUses - firstUses,
        renderBlocks: c.counter.blocks - blocks,
      };
      log.push(entry);
      // A page's next frame comes later; here, after the programs that were compiling.
      await mirror.compiled();
      await new Promise((r) => setTimeout(r, 0));
      return entry;
    };
    const settle = async () => {
      for (let i = 0; i < 500 && (mirror.pending > 0 || log.length === 0); i++) await frame();
      await frame();
      return pixels(c);
    };

    const applied = mirror.apply(fixtures.changes);
    const firstFrames = log.length;
    const settled = await settle();
    const startFrames = log.length - firstFrames;

    // A fade-only edit of a live instance, an identical replay, then a tint on the same row.
    // Count actual GL transfers as well as what prepare charges against its budget.
    const tree = mirror.batch(26);
    const data = new ArrayBuffer(22 * 4);
    new Uint32Array(data).set([26, 0]);
    const values = new Float32Array(data);
    values.set(tree.instanceMatrix.array.subarray(0, 16), 2);
    values.set(tree.instanceColor.array.subarray(0, 3), 18);
    values[21] = tree.geometry.getAttribute('instanceFade').array[0];
    const original = values.slice();
    const update = async () => {
      mirror.apply({ commands: [{ op: 'rows', rows: [0, 22] }], data: new Uint8Array(data) });
      const { uploadBytes, prepareBytes } = await frame();
      return [uploadBytes, prepareBytes];
    };
    values[21] *= 0.5;
    const transfers = [await update(), await update()];
    values[18] += 0.125;
    transfers.push(await update());
    values.set(original);
    transfers.push(await update());

    // The edits set the materials of shown batches again (12 and 13): they keep drawing.
    const edited = mirror.batch(29);
    const before = edited.material;
    const toDrop = [mirror.batch(26), mirror.batch(31)];
    mirror.apply(fixtures.edits);
    const editFrom = log.length;
    const drawnDuringEdit = [];
    const watch = async () => {
      const entry = await frame();
      drawnDuringEdit.push(edited.parent === mirror.root);
      return entry;
    };
    for (let i = 0; i < 500 && (mirror.pending > 0 || log.length === editFrom); i++) await watch();
    await watch();
    const settledEdits = pixels(c);

    // Shown batches' instances edited (#564): both grow beyond the budget together, so the second
    // keeps drawing its buffers and count as they were until a later frame; then three rows move.
    mirror.apply(fixtures.grow);
    const growFrom = log.length;
    const grown = [mirror.batch(22), mirror.batch(24)];
    const before22 = grown[0].instanceMatrix;
    const growFirst = await frame();
    const countsAfterFirst = grown.map((o) => o.count);
    const pendingAfterFirst = mirror.pending;
    for (let i = 0; i < 500 && mirror.pending > 0; i++) await frame();
    await frame();
    const settledGrow = pixels(c);
    mirror.apply(fixtures.scatter);
    const scatterFrom = log.length;
    const scatterFirst = await frame();
    await frame();
    const settledScatter = pixels(c);
    // New batches take the dropped objects (#571) and draw only their own rows.
    mirror.apply(fixtures.reuse);
    const reuseFrom = log.length;
    const reused = [mirror.batch(40), mirror.batch(41)];
    for (let i = 0; i < 500 && (mirror.pending > 0 || log.length === reuseFrom); i++) await frame();
    await frame();
    const settledReuse = pixels(c);
    // Drop a batch between apply and prepare. Its CPU array already has the next batch's
    // transform, but the GPU still holds the old one. Compare with moving it in place.
    const move = instanceEdits([{ id: 40, rows: [0], count: 1, shift: 2.4 }]);
    mirror.apply(move);
    const moved = await settle();
    mirror.apply(instanceEdits([{ id: 40, rows: [0], count: 1, shift: 0.2 }]));
    await settle();
    mirror.apply(move);
    const batch = JSON.parse(fixtures.reuse.commands)[0];
    mirror.apply({ commands: [{ op: 'dropBatch', id: 40 }, batch, ...JSON.parse(move.commands)], data: move.data });
    const replaced = await settle();
    return {
      transfers,
      movedPixels: differing(moved, settledReuse),
      replacedVsMoved: differing(replaced, moved),
      reusedObjects: reused.filter((o) => toDrop.includes(o)).length,
      reuseVsFresh: differing(settledReuse, reuseReference),
      changedByReuse: differing(settledScatter, settledReuse),
      reusedCapacities: reused.map((o) => o.instanceMatrix.count),
      reuseFrom,
      log,
      editFrom,
      growFrom,
      scatterFrom,
      growFirst,
      countsAfterFirst,
      pendingAfterFirst,
      replaced: grown[0].instanceMatrix !== before22,
      capacities: grown.map((o) => o.instanceMatrix.count),
      growVsAtOnce: differing(settledGrow, reference[2]),
      changedByGrow: differing(reference[1], reference[2]),
      scatterFirst,
      scatterVsAtOnce: differing(settledScatter, reference[3]),
      changedByScatter: differing(reference[2], reference[3]),
      budget,
      applied: applied.uploadBytes,
      batches: mirror.batchCount,
      startFrames,
      startVsAtOnce: differing(settled, reference[0]),
      editsVsAtOnce: differing(settledEdits, reference[1]),
      changedByEdits: differing(reference[0], reference[1]),
      drawnDuringEdit,
      swapped: edited.material !== before,
      pending: mirror.pending,
      error: c.renderer.getContext().getError(),
    };
  };
  // The grass field's pages (#571): held, the camera turns away from the grass and back, so its
  // squares let go of their pages and place their blades again on later ones.
  window.grass = async (budget, turns) => {
    const settleGrass = async (c, mirror, camera) => {
      for (let i = 0; i < 400; i++) {
        mirror.prepare(c.lighting, camera, H);
        c.lighting.render(c.renderer, c.view, camera, c.target);
        await mirror.compiled();
        await new Promise((r) => setTimeout(r, 0));
        if (i > 2 && mirror.pending === 0 && mirror.grass.work.pending === 0) break;
      }
      return pixels(c);
    };
    // Drawn at once, without holding: a field whose pages are all new.
    const fresh = context();
    const reference = new WorldMirror({ grass: { workers: 0 } });
    fresh.view.add(reference.root);
    reference.apply(fixtures.grass);
    reference.grass.keepFrames = 0;
    const referencePixels = await settleGrass(fresh, reference, fresh.camera);

    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, uploadBudget: budget, grass: { workers: 0 } });
    c.view.add(mirror.root);
    const isGrass = (view) => {
      for (const m of mirror.grass?.children ?? []) {
        const g = m.geometry;
        if (!g) continue;
        if (g.index?.array === view) return true;
        for (const a of Object.values(g.attributes)) if (a.array === view) return true;
      }
      return false;
    };
    c.counter.grassArrays = { has: isGrass };
    // Looking the other way from the same eye: no square in view.
    const away = c.camera.clone();
    const eye = away.position.clone();
    away.lookAt(eye.clone().multiplyScalar(2));
    away.updateMatrixWorld();
    const visits = [];
    const frames = [];
    mirror.apply(fixtures.grass);
    mirror.grass.keepFrames = 0;
    for (let turn = 0; turn <= turns; turn++) {
      const visit = { created: 0, pagesCreated: 0, frames: 0 };
      for (const camera of turn === 0 ? [c.camera] : [away, c.camera]) {
        for (let i = 0; i < 400; i++) {
          const [bytes, created] = [c.counter.grassBytes, c.counter.grassCreated];
          const work = mirror.prepare(c.lighting, camera, H);
          const pages = mirror.grass.work.pages;
          const [prepared, preparedCreated] = [c.counter.grassBytes - bytes, c.counter.grassCreated - created];
          c.lighting.render(c.renderer, c.view, camera, c.target);
          frames.push({
            uploadBytes: work.uploadBytes,
            grassUploadBytes: pages.uploadBytes,
            grassPrepareBytes: prepared,
            renderGrassBytes: c.counter.grassBytes - bytes - prepared,
            renderGrassCreated: c.counter.grassCreated - created - preparedCreated,
          });
          visit.created += preparedCreated;
          visit.pagesCreated += pages.created;
          visit.frames++;
          await mirror.compiled();
          await new Promise((r) => setTimeout(r, 0));
          if (i > 2 && mirror.pending === 0 && mirror.grass.work.pending === 0) break;
        }
      }
      visit.live = mirror.grass.work.pages.live;
      visit.free = mirror.grass.work.pages.free;
      visits.push(visit);
    }
    const settled = await settleGrass(c, mirror, c.camera);
    return { visits, frames, vsFresh: differing(settled, referencePixels), drawn: mirror.grass.work.blades.near + mirror.grass.work.blades.far, error: c.renderer.getContext().getError() };
  };
  // Frames of a held mirror until nothing is pending, and one more: per frame, the programs
  // prepare started and what was linked or first used in it, in its render and between frames
  // (#575: where a link without KHR_parallel_shader_compile blocks the main thread).
  const holdFrames = async (c, mirror) => {
    const frames = [];
    for (let i = 0; i < 500 && (mirror.pending > 0 || i === 0); i++) {
      const [links, firstUses] = [c.counter.links, c.counter.firstUses];
      const work = mirror.prepare(c.lighting, c.camera, H);
      const [renderLinks, renderFirstUses, programs] = [c.counter.links, c.counter.firstUses, c.renderer.info.programs.length];
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      const entry = {
        programs: work.programs,
        shown: work.shown,
        pending: work.pending,
        prepareLinks: renderLinks - links,
        renderLinks: c.counter.links - renderLinks,
        renderFirstUses: c.counter.firstUses - renderFirstUses,
        renderPrograms: c.renderer.info.programs.length - programs,
      };
      await mirror.compiled();
      await new Promise((r) => setTimeout(r, 0));
      entry.links = c.counter.links - links;
      entry.firstUses = c.counter.firstUses - firstUses;
      frames.push(entry);
    }
    return frames;
  };
  // Materials registered before their batches (#575): held, they warm up (in prepare, a few a
  // frame, or at once with warm()), and their batches then link nothing.
  window.warm = async (explicit) => {
    const [reference] = atOnce(['changes']);
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer });
    c.view.add(mirror.root);
    const links = c.counter.links;
    mirror.apply(fixtures.materials);
    const pendingAfterApply = mirror.pending;
    const warmed = explicit ? await mirror.warm(c.lighting, c.camera) : null;
    const pendingAfterWarm = mirror.pending;
    const warmFrames = await holdFrames(c, mirror);
    const warmLinks = c.counter.links - links;
    const firstUses = c.counter.firstUses;
    mirror.apply(fixtures.batches);
    const batchFrames = await holdFrames(c, mirror);
    return {
      pendingAfterApply,
      warmed,
      pendingAfterWarm,
      warmFrames,
      warmLinks,
      batchFrames,
      shown: mirror.root.children.length,
      vsAtOnce: differing(pixels(c), reference),
      batchFirstUses: c.counter.firstUses - firstUses,
      error: c.renderer.getContext().getError(),
    };
  };
  // The grass field's programs (#595): warmed up with the materials, then the grass comes into view,
  // something moves through it, its trail fades and it is touched again.
  window.grassWarm = async (explicit) => {
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, grass: { workers: 0 } });
    c.view.add(mirror.root);
    const links = () => c.counter.links;
    const programs = () => c.renderer.info.programs.length;
    mirror.apply(fixtures.grass);
    const pendingAfterApply = mirror.pending;
    if (explicit) await mirror.warm(c.lighting, c.camera);
    // While its programs link the field is held; then it shows, linking and compiling nothing.
    const shows = [];
    for (let i = 0; i < 400; i++) {
      mirror.prepare(c.lighting, c.camera, H);
      const before = [links(), programs(), c.counter.firstUses];
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      shows.push({ visible: mirror.grass.visible, render: [links() - before[0], programs() - before[1], c.counter.firstUses - before[2]] });
      await mirror.compiled();
      await new Promise((r) => setTimeout(r, 0));
      if (i > 2 && mirror.pending === 0 && mirror.grass.work.pending === 0) break;
    }
    const pages = () => mirror.grass.children.filter((m) => m.isMesh && m.visible);
    const drawnPages = pages().length;
    const contacts = [];
    const step = async (interactors, seconds) => {
      const before = [links(), programs(), c.counter.firstUses];
      if (interactors) mirror.apply({ commands: JSON.stringify([{ op: 'grassInteractors', interactors }]), data: new Uint8Array(0) });
      mirror.scene.time += seconds;
      mirror.prepare(c.lighting, c.camera, H);
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      await new Promise((r) => setTimeout(r, 0));
      const { nearTrampleMaterial, farTrampleMaterial } = mirror.grass;
      const bent = pages().filter((m) => m.material === nearTrampleMaterial || m.material === farTrampleMaterial).length;
      contacts.push({ trample: mirror.grass.trample !== null, bent, links: links() - before[0], programs: programs() - before[1], firstUses: c.counter.firstUses - before[2] });
    };
    const ball = [{ start: [2, 0.2, 6], radius: 1.5 }];
    await step(ball, 0.1);
    await step([], 0.1);
    await step(null, 60);
    await step(null, 60);
    await step(ball, 0.1);
    return { pendingAfterApply, shows, drawnPages, contacts, error: c.renderer.getContext().getError() };
  };
  // Batches of kinds that drew with the other fade (#575): their programs linked with the kinds.
  window.twins = async () => {
    const [, reference] = atOnce(['changes', 'flipped']);
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer });
    c.view.add(mirror.root);
    mirror.apply(fixtures.changes);
    const startFrames = await holdFrames(c, mirror);
    const [links, firstUses] = [c.counter.links, c.counter.firstUses];
    mirror.apply(fixtures.flipped);
    const flipFrames = await holdFrames(c, mirror);
    return {
      startFrames,
      flipFrames,
      flipLinks: c.counter.links - links,
      flipFirstUses: c.counter.firstUses - firstUses,
      shown: mirror.root.children.length,
      vsAtOnce: differing(pixels(c), reference),
      error: c.renderer.getContext().getError(),
    };
  };
  // A world that arrives while one of its batches moves every frame, as a player who runs from the
  // start: the frames until nothing is held, at a budget most resources are larger than.
  window.moving = async (budget) => {
    const c = context();
    const mirror = new WorldMirror({ renderer: c.renderer, uploadBudget: budget });
    c.view.add(mirror.root);
    mirror.apply(fixtures.changes);
    const uploads = [];
    let moved = 0;
    for (let frame = 0; frame < 400; frame++) {
      const before = mirror.batch(22).instanceMatrix.version;
      mirror.apply(instanceEdits([{ id: 22, rows: [0], shift: frame * 0.001 }]));
      const work = mirror.prepare(c.lighting, c.camera, H);
      uploads.push(work.uploadBytes);
      if (mirror.batch(22).instanceMatrix.version > before) moved++;
      c.lighting.render(c.renderer, c.view, c.camera, c.target);
      if (work.pending === 0) return { frames: frame + 1, pending: 0, moved, uploads };
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    return { frames: 400, pending: mirror.pending, moved, uploads };
  };
  window.ready = true;
</script>`;

const server = Bun.serve({
  port: 0,
  hostname: '127.0.0.1',
  async fetch(request) {
    const path = decodeURIComponent(new URL(request.url).pathname);
    if (path === '/') return new Response(page, { headers: { 'content-type': 'text/html' } });
    const file = resolve(root, `.${path}`);
    if (!file.startsWith(`${root}/`)) return new Response(null, { status: 403 });
    const body = Bun.file(file);
    return (await body.exists()) ? new Response(body) : new Response(null, { status: 404 });
  },
});

// CI installs Chromium for this test; elsewhere it is skipped without one.
let browser = null;
try {
  browser = await chromium.launch({ headless: true, args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--use-gl=angle'] });
} catch (error) {
  if (process.env.CI) throw error;
  console.warn(`world-mirror-hold.test.js skipped: no Playwright Chromium (${error.message.split('\n')[0]})`);
}

afterAll(async () => {
  await browser?.close();
  server.stop(true);
});

// Above the fixture's largest resource (14 KB), well below what it holds.
const BUDGET = 16 * 1024;
// Bytes a row of a batch that does not fade uploads: its matrix and tint.
const ROW_BYTES = (16 + 3) * 4;

test.skipIf(!browser)('held batches draw once compiled and uploaded within the budget, and then as drawn at once', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate((budget) => window.run(budget), BUDGET);
  console.log(JSON.stringify({ ...r, log: r.log.map((e) => [e.shown, e.programs, e.uploadBytes, e.prepareBytes, e.pending, e.shownBatches, e.renderPrograms, e.renderFirstUses, e.renderBlocks, e.renderBytes, e.renderOtherBytes, e.uploads, e.prepareVaosCreated, e.prepareVaosDeleted, e.prepareSpheres]) }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  const [first] = r.log;
  // The frame that receives the batches draws none of them: their programs are compiling.
  expect(first.programs).toBeGreaterThan(0);
  expect(first.shownBatches).toBe(0);
  // No render compiles a program, uses one for the first time or looks up its uniform blocks
  // (what waits for a link, #564), or uploads a buffer, a row or a texture of the world.
  const zeros = r.log.map(() => 0);
  expect(r.log.map((e) => e.renderPrograms)).toEqual(zeros);
  expect(r.log.map((e) => e.renderFirstUses)).toEqual(zeros);
  expect(r.log.map((e) => e.renderBlocks)).toEqual(zeros);
  expect(r.log.map((e) => e.renderBytes)).toEqual(zeros);
  const start = r.log.slice(0, r.editFrom);
  // Uploads (#569) compute no bounding sphere and keep their vertex array: the buffers go up on
  // hidden stand-ins that make none, the indices on carriers sharing one, so every prepare
  // together creates one vertex array, and the startup's uploads delete none (the edits' frames
  // delete those of the batches' own geometry they replace).
  expect(r.log.map((e) => e.prepareSpheres)).toEqual(zeros);
  const startUploads = start.reduce((n, e) => n + e.uploads, 0);
  expect(startUploads).toBeGreaterThan(start.length);
  expect(start.map((e) => e.prepareVaosDeleted)).toEqual(start.map(() => 0));
  expect(r.log.reduce((n, e) => n + e.prepareVaosCreated, 0)).toBe(1);
  // Uploads spread over frames within the budget.
  const uploading = start.filter((e) => e.uploadBytes > 0);
  expect(uploading.length).toBeGreaterThan(1);
  expect(r.log.every((e) => e.uploadBytes <= BUDGET)).toBe(true);
  expect(r.log.reduce((n, e) => n + e.uploadBytes, 0)).toBeGreaterThan(r.applied);
  // Settled, the frames equal the mirror's drawn at once, before and after the edits.
  expect(r.pending).toBe(0);
  expect(r.startVsAtOnce).toBe(0);
  expect(r.changedByEdits).toBeGreaterThan(100);
  expect(r.editsVsAtOnce).toBe(0);
  // The batch whose material was set again never left the frame, and draws the new one.
  expect(r.drawnDuringEdit.every(Boolean)).toBe(true);
  expect(r.swapped).toBe(true);
  // Two shown batches grew (#564): into buffers a quarter larger than their 150 rows, each
  // replaced whole in a prepare within the budget; the second did not fit beside the first, so it
  // drew its old buffers and count a frame longer.
  expect(r.capacities).toEqual([187, 187]);
  expect(r.replaced).toBe(true);
  expect(r.growFirst.uploadBytes).toBe(187 * ROW_BYTES);
  expect(r.growFirst.prepareBytes).toBe(187 * ROW_BYTES);
  expect(r.countsAfterFirst[0]).toBe(150);
  expect(r.countsAfterFirst[1]).toBeLessThan(150);
  expect(r.pendingAfterFirst).toBe(1);
  expect(r.changedByGrow).toBeGreaterThan(100);
  expect(r.growVsAtOnce).toBe(0);
  expect(r.transfers).toEqual([[4, 4], [0, 0], [12, 12], [16, 16]]);
  // Three far-apart rows moved. Only the three matrices go up, with no tint changes.
  expect(r.scatterFirst.uploadBytes).toBe(3 * 16 * 4);
  expect(r.scatterFirst.prepareBytes).toBe(3 * 16 * 4);
  expect(r.scatterFirst.pending).toBe(0);
  expect(r.changedByScatter).toBeGreaterThan(0);
  expect(r.scatterVsAtOnce).toBe(0);
  // Dropped batches' objects drew the next batches (#571): the first in its buffers, the second
  // grown out of them (a quarter more than its 3 rows, at least twice 1); they draw what new
  // objects draw, and the frames since uploaded nothing in the render.
  expect(r.reusedObjects).toBe(2);
  expect(r.reusedCapacities).toEqual([1, 3]);
  expect(r.changedByReuse).toBeGreaterThan(0);
  expect(r.reuseVsFresh).toBe(0);
  expect(r.movedPixels).toBeGreaterThan(0);
  expect(r.replacedVsMoved).toBe(0);
}, 180_000);

// A grass page holds 1024 blades at least (36 KiB): two fit beside the world's uploads.
const GRASS_BUDGET = 96 * 1024;

test.skipIf(!browser)('held grass pages go up in prepare within the budget, and a field turning around reuses them', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(([budget, turns]) => window.grass(budget, turns), [GRASS_BUDGET, 3]);
  console.log(JSON.stringify({ ...r, frames: r.frames.map((f) => [f.uploadBytes, f.grassUploadBytes, f.grassPrepareBytes, f.renderGrassBytes, f.renderGrassCreated]) }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(r.drawn).toBeGreaterThan(1000);
  const zeros = r.frames.map(() => 0);
  // No render uploads a grass page's buffers or creates one (#571): they go up in prepare, which
  // counts what it sends exactly.
  expect(r.frames.map((f) => f.renderGrassBytes)).toEqual(zeros);
  expect(r.frames.map((f) => f.renderGrassCreated)).toEqual(zeros);
  expect(r.frames.map((f) => f.grassPrepareBytes)).toEqual(r.frames.map((f) => f.grassUploadBytes));
  // Within the budget, new pages too (#575): none holds more than the budget sends whole.
  expect(r.frames.every((f) => f.uploadBytes <= GRASS_BUDGET)).toBe(true);
  expect(r.frames.filter((f) => f.grassUploadBytes > 0).length).toBeGreaterThan(1);
  // The first visit makes the pages (each three buffers, the blade's index and positions once);
  // each later one places the blades again on the pages the squares let go of: no new buffer.
  const [first, ...later] = r.visits;
  expect(first.pagesCreated).toBeGreaterThan(0);
  expect(first.created).toBe(3 * first.pagesCreated + 2);
  for (const v of later) {
    expect(v.pagesCreated).toBe(0);
    expect(v.created).toBe(0);
    expect(v.live).toBe(first.live);
  }
  // Settled, reused pages draw the frame a field of new ones draws.
  expect(r.vsFresh).toBe(0);
}, 180_000);

// Program links outside warm-up (#575). Without `KHR_parallel_shader_compile` (headless Chromium
// on ANGLE has none) a link blocks the main thread at the program's first use.
const linked = (frames) => frames.reduce((n, f) => n + f.links, 0);

for (const explicit of [false, true]) {
  test.skipIf(!browser)(`materials registered before their batches warm up ${explicit ? 'with warm()' : 'in prepare'}, and their batches link nothing`, async () => {
    const tab = await browser.newPage();
    const errors = [];
    tab.on('pageerror', (e) => errors.push(e.message));
    tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
    const r = await tab.evaluate((e) => window.warm(e), explicit);
    console.log(JSON.stringify({ ...r, warmFrames: r.warmFrames.map((f) => [f.programs, f.links, f.pending]), batchFrames: r.batchFrames.map((f) => [f.programs, f.links, f.firstUses, f.shown, f.pending]) }));
    expect(errors).toEqual([]);
    expect(r.error).toBe(0);
    // The materials wait to warm up: a still waits for them.
    expect(r.pendingAfterApply).toBeGreaterThan(0);
    if (explicit) {
      // warm() compiled and linked them at once.
      expect(r.warmed).toBeGreaterThan(0);
      expect(r.pendingAfterWarm).toBe(0);
    }
    expect(r.warmLinks).toBeGreaterThan(0);
    // Then the batches arrive: no program links or is used for the first time, in prepare, in a
    // render or between frames; and no render compiles one (#564).
    const zeros = r.batchFrames.map(() => 0);
    expect(r.batchFrames.map((f) => f.links)).toEqual(zeros);
    expect(r.batchFrames.map((f) => f.programs)).toEqual(zeros);
    expect(r.batchFirstUses).toBe(0);
    expect(r.batchFrames.map((f) => f.renderPrograms)).toEqual(zeros);
    // They show at once (their uploads permitting) and draw what the world drawn at once draws.
    expect(r.shown).toBe(13);
    expect(r.vsAtOnce).toBe(0);
  }, 180_000);
}

for (const explicit of [true, false]) {
  test.skipIf(!browser)(`the grass field warms up ${explicit ? 'with warm()' : 'in prepare'}: its first blade and its contacts link nothing`, async () => {
    const tab = await browser.newPage();
    const errors = [];
    tab.on('pageerror', (e) => errors.push(e.message));
    tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
    await tab.goto(`http://127.0.0.1:${server.port}/`);
    await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
    const r = await tab.evaluate((e) => window.grassWarm(e), explicit);
    console.log(JSON.stringify({ ...r, shows: r.shows.map((f) => [f.visible, ...f.render]) }));
    expect(errors).toEqual([]);
    expect(r.error).toBe(0);
    // A still waits for the grass too.
    expect(r.pendingAfterApply).toBeGreaterThan(0);
    expect(r.drawnPages).toBeGreaterThan(0);
    expect(r.shows.at(-1).visible).toBe(true);
    // No render compiles, links or first uses a grass program, the frame it shows included.
    const drawn = r.shows.slice(r.shows.findIndex((f) => f.visible));
    expect(drawn.map((f) => f.render)).toEqual(drawn.map(() => [0, 0, 0]));
    // Touched, faded, touched again (#590): drawn through the trample variant, nothing compiled.
    const [touch, , , faded, again] = r.contacts;
    expect([touch.trample, faded.trample, again.trample]).toEqual([true, false, true]);
    expect(touch.bent).toBeGreaterThan(0);
    expect(faded.bent).toBe(0);
    expect(r.contacts.map((f) => [f.links, f.programs, f.firstUses])).toEqual(r.contacts.map(() => [0, 0, 0]));
  }, 180_000);
}

test.skipIf(!browser)('a kind compiles with its other fade: batches that fade where their kind did not (or the reverse) link nothing', async () => {
  const tab = await browser.newPage();
  const errors = [];
  tab.on('pageerror', (e) => errors.push(e.message));
  tab.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const r = await tab.evaluate(() => window.twins());
  console.log(JSON.stringify({ ...r, startFrames: r.startFrames.map((f) => [f.programs, f.links, f.pending]), flipFrames: r.flipFrames.map((f) => [f.programs, f.links, f.firstUses, f.shown, f.pending]) }));
  expect(errors).toEqual([]);
  expect(r.error).toBe(0);
  expect(linked(r.startFrames)).toBeGreaterThan(0);
  // The new batches' kinds linked with the fixture's: nothing links, nothing is first used.
  expect(r.flipLinks).toBe(0);
  expect(r.flipFirstUses).toBe(0);
  expect(r.flipFrames.map((f) => f.renderPrograms)).toEqual(r.flipFrames.map(() => 0));
  expect(r.shown).toBe(16);
  expect(r.vsAtOnce).toBe(0);
}, 180_000);

// A player who runs from the start edits its rows every frame: what is larger than the budget goes
// up all the same, or the ground's textures wait until everything stands still.
test.skipIf(!browser)('resources larger than the budget go up while instances move every frame', async () => {
  const tab = await browser.newPage();
  await tab.goto(`http://127.0.0.1:${server.port}/`);
  await tab.waitForFunction(() => window.ready || null, null, { timeout: 60_000 });
  const budget = 2 * 1024;
  const r = await tab.evaluate((budget) => window.moving(budget), budget);
  console.log(JSON.stringify({ ...r, uploads: Math.max(...r.uploads) }));
  expect(r.pending).toBe(0);
  expect(r.moved).toBeGreaterThan(5);
  // One larger resource a frame at most: the fixture's largest beside the edits.
  expect(Math.max(...r.uploads)).toBeLessThan(BUDGET + budget);
}, 180_000);
