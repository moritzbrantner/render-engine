// Build with bun run build and cargo build -p render-engine-kits --release --example kit_species.
// Pass a kit directory to time that kit, or omit it to vary the number of models.
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { Kit } from '../packages/three-lighting/dist/kits.js';

function measure(directory) {
  const read = (file) => JSON.parse(readFileSync(join(directory, file), 'utf8'));
  const manifest = read('manifest.json');
  const descriptor = Kit.descriptorPaths(manifest)[0];
  const kit = new Kit(manifest, descriptor ? read(descriptor) : null);
  const samples = [];
  let species;
  const warmUntil = performance.now() + 150;
  for (let warm = 0; warm < 6 || performance.now() < warmUntil; warm++) kit.species();
  for (let trial = 0; trial < 25; trial++) {
    const start = performance.now();
    species = kit.species();
    const us = (performance.now() - start) * 1000;
    samples.push(us);
  }
  samples.sort((a, b) => a - b);
  const nativeUs = Number(execFileSync('target/release/examples/kit_species', [directory], { encoding: 'utf8' }));
  console.log(JSON.stringify({ models: kit.keys().length, species: Object.keys(species).length, jsUs: samples[12], nativeUs }));
}

if (process.argv[2]) {
  measure(process.argv[2]);
} else {
  const directory = mkdtempSync(join(tmpdir(), 'bench-kit-species-'));
  try {
    for (const n of [8, 128, 512, 2048]) {
      const assets = Array.from({ length: n }, (_, i) => ({ key: 'model-' + i, variant: 'default', path: i + '.gltf' }));
      assets[0].attachments = [{ name: 'kit-descriptor', mediaType: 'application/json', path: 'descriptor.json' }];
      const entries = assets.map(({ key }, i) => ({ key, individual: i % 11 + 1, kind: 'kind-' + (i % 5) })).reverse();
      writeFileSync(join(directory, 'manifest.json'), JSON.stringify({ assets }));
      writeFileSync(join(directory, 'descriptor.json'), JSON.stringify({ models: { entries } }));
      measure(directory);
    }
  } finally {
    rmSync(directory, { force: true, recursive: true });
  }
}
