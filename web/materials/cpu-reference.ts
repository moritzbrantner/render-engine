// The CPU side of the GPU generation evaluation (#214): asset-tooling's own generator
// and the kit's height packing at the pinned asset-tooling commit run in
// Bun on the evaluated presets at each size, timed, checked against the descriptor's canonical
// RGBA8 SHA-256 and written as raw RGBA8 (`<key>.<size>.<map>.rgba`, rows top first) for
// `examples/material_gpu_gen.rs` and the browser pages to compare their output with.
//
//   bun web/materials/cpu-reference.ts <generator.ts> <descriptor.json> <out dir> [runs]
//
// `scripts/material-gpu-gen.sh` fetches the generator and runs this. Prints one JSON object.

import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';

const [generator, descriptorPath, out, runsArg = '3'] = process.argv.slice(2);
if (!generator || !descriptorPath || !out) throw new Error('usage: cpu-reference.ts <generator.ts> <descriptor.json> <out dir> [runs]');
const runs = Number(runsArg);
const gen = await import(resolve(generator));
const { withHeightAlpha } = await import(join(dirname(resolve(generator)), 'material-sampling.ts'));
const descriptor = JSON.parse(readFileSync(descriptorPath, 'utf8'));
if (gen.PROCEDURAL_MATERIALS_GENERATOR !== descriptor.generator.name ||
    gen.PROCEDURAL_MATERIALS_VERSION !== descriptor.generator.version) {
  throw new Error('the CPU generator does not match the pinned kit descriptor');
}
mkdirSync(out, { recursive: true });

// The materials the GPU port covers and the kit variant whose maps are all at each size.
const KEYS = ['procedural.stone.rock', 'procedural.stone.cobble'];
const SIZES = [
  [1024, '1024'],
  [2048, '2048-normal'],
];
const MAPS = ['baseColor', 'normal', 'orm'];
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const median = (v) => [...v].sort((a, b) => a - b)[Math.floor(v.length / 2)];

const results = [];
for (const key of KEYS) {
  const material = descriptor.materials.find((m) => m.key === key);
  if (!material) throw new Error(`the descriptor has no ${key}`);
  for (const [size, variant] of SIZES) {
    const preset = gen.normalizeMaterialPreset({ ...material.preset, size });
    const times = [];
    let maps;
    for (let r = 0; r < runs; r += 1) {
      const t0 = performance.now();
      maps = gen.generateMaterial(preset);
      maps.baseColor = withHeightAlpha(maps.baseColor, maps.height).pixels;
      times.push(performance.now() - t0);
    }
    const canonical = material.variants[variant].canonicalRgba8Sha256;
    const hashes = Object.fromEntries(MAPS.map((m) => [m, sha(maps[m])]));
    for (const m of MAPS) {
      if (hashes[m] !== canonical[m]) throw new Error(`${key} ${size} ${m}: ${hashes[m]}, the descriptor pins ${canonical[m]}`);
      writeFileSync(join(out, `${key}.${size}.${m}.rgba`), maps[m]);
    }
    results.push({
      material: key,
      size,
      // Every channel generateMaterial builds (colour, normal, roughness, metallic, height, ORM).
      cold_ms: Math.round(times[0] * 1000) / 1000,
      warm_ms: Math.round(median(times.slice(1).length ? times.slice(1) : times) * 1000) / 1000,
      runs,
      sha256: hashes,
      matches_descriptor: true,
    });
    console.error(`${key} ${size}: ${times.map((t) => t.toFixed(0)).join(', ')} ms`);
  }
}
console.log(
  JSON.stringify({
    runtime: `bun ${Bun.version}`,
    generator: { name: gen.PROCEDURAL_MATERIALS_GENERATOR, version: gen.PROCEDURAL_MATERIALS_VERSION, sourceSha256: sha(readFileSync(generator)) },
    results,
  }),
);
