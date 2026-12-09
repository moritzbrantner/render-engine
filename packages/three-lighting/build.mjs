// Builds three-lighting (#345): `tsc` compiles the TypeScript in `src/` into ES modules and their
// declarations in `dist/`, which everything in this repository loads (the tests, the oracle's
// three.js side, the web examples) and which CI publishes on the `dist/three-lighting` branch.
//
//   node packages/three-lighting/build.mjs   (also `bun run build`; `bun test` runs it first)
//
// The runners that serve the package to a browser call `buildThreeLighting()` before they start.
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = resolve(here, '../..');

/** Compiles `src/` into `dist/`; throws with tsc's diagnostics on a type error. */
export function buildThreeLighting() {
  const tsc = resolve(root, 'node_modules/.bin/tsc');
  if (!existsSync(tsc)) throw new Error(`three-lighting: no ${tsc} (run \`bun install --frozen-lockfile\`)`);
  const run = spawnSync(tsc, ['-p', here], { cwd: root, encoding: 'utf8' });
  if (run.status !== 0) {
    throw new Error(`three-lighting: tsc failed (${run.status ?? run.signal})\n${run.stdout}${run.stderr}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    buildThreeLighting();
  } catch (error) {
    console.error(error.message);
    process.exit(1);
  }
}
