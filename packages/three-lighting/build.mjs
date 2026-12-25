// Builds three-lighting (#345): `tsc` compiles the TypeScript in `src/` into ES modules and their
// declarations in `dist/`, which everything in this repository loads (the tests, the oracle's
// three.js side, the web examples) and which CI publishes on the `dist/three-lighting` branch.
//
//   node packages/three-lighting/build.mjs   (also `bun run build`: from a clean dist/; `bun test` runs it first)
//
// The runners that serve the package to a browser call `buildThreeLighting()` before they start.
import { spawnSync } from 'node:child_process';
import { existsSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = resolve(here, '../..');

/**
 * Compiles `src/` into `dist/`; throws with tsc's diagnostics on a type error. `clean` empties
 * `dist/` first, so it holds nothing a removed module left (the published build).
 *
 * THREE_LIGHTING_BUILT=1: the caller has just built it. For processes that run side by side, which
 * would otherwise write `dist/` while another one loads it.
 */
export function buildThreeLighting({ clean = false } = {}) {
  if (process.env.THREE_LIGHTING_BUILT === '1' && !clean) return;
  if (clean) rmSync(resolve(here, 'dist'), { recursive: true, force: true });
  const tsc = resolve(root, 'node_modules/.bin/tsc');
  if (!existsSync(tsc)) throw new Error(`three-lighting: no ${tsc} (run \`bun install --frozen-lockfile\`)`);
  const run = spawnSync(tsc, ['-p', here], { cwd: root, encoding: 'utf8' });
  if (run.status !== 0) {
    throw new Error(`three-lighting: tsc failed (${run.status ?? run.signal})\n${run.stdout}${run.stderr}`);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    buildThreeLighting({ clean: true });
  } catch (error) {
    console.error(error.message);
    process.exit(1);
  }
}
