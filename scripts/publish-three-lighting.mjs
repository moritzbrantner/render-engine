// Publishes three-lighting (#345) on the `dist/three-lighting` branch, which consumers follow:
// `"@moritzbrantner/three-lighting": "github:moritzbrantner/render-engine#dist/three-lighting"`.
//
// It builds the package from a clean `packages/three-lighting/dist`, assembles it in `--out`
// (default `target/three-lighting-dist`) with the paths it has in this repository, so the
// compiled modules find the tone-mapping LUTs at `../../../src/luts` as they do here:
//
//   package.json                              (name, version, exports: the root package.json's)
//   packages/three-lighting/dist/*.js, *.d.ts
//   packages/three-lighting/quality-profiles.json
//   src/luts/*.ktx2, LICENSE-*, README.md
//
// and makes it one commit on the branch, with a `SOURCE_SHA` file naming the commit it was built
// from. Like the settings repository's `browser-dist`: a package manager installs a Git
// dependency from the repository root, the branch only fast-forwards (never forced, so a commit
// a consumer's lockfile pins stays reachable), and a commit is made only when the package's
// contents change. Without `--push` it prepares the commit and pushes nothing (CI's dry run).
//
//   node scripts/publish-three-lighting.mjs [--out <dir>] [--source <sha>] [--remote origin]
//     [--branch dist/three-lighting] [--assemble-only] [--push]
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildThreeLighting } from '../packages/three-lighting/build.mjs';

export const REPOSITORY = 'moritzbrantner/render-engine';
export const BRANCH = 'dist/three-lighting';
const SOURCE_FILE = 'SOURCE_SHA';
const BOT = {
  GIT_AUTHOR_NAME: 'github-actions[bot]',
  GIT_AUTHOR_EMAIL: '41898282+github-actions[bot]@users.noreply.github.com',
  GIT_COMMITTER_NAME: 'github-actions[bot]',
  GIT_COMMITTER_EMAIL: '41898282+github-actions[bot]@users.noreply.github.com',
};

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));

/** Builds the package and assembles it in `out`; returns its package.json. */
export function assemble(out) {
  buildThreeLighting({ clean: true });
  rmSync(out, { recursive: true, force: true });
  const copy = (path) => {
    mkdirSync(dirname(join(out, path)), { recursive: true });
    copyFileSync(join(root, path), join(out, path));
  };
  const files = (dir, keep) =>
    readdirSync(join(root, dir), { recursive: true, withFileTypes: true })
      .filter((e) => e.isFile() && keep(e.name))
      .map((e) => relative(root, join(e.parentPath, e.name)));
  for (const path of files('packages/three-lighting/dist', (n) => n.endsWith('.js') || n.endsWith('.d.ts'))) copy(path);
  copy('packages/three-lighting/quality-profiles.json');
  for (const path of files('src/luts', (n) => n.endsWith('.ktx2') || n.startsWith('LICENSE-') || n === 'README.md')) copy(path);

  // The root package.json is the package's manifest: everything but the repository's own tooling.
  const source = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
  const { scripts, devDependencies, ...manifest } = source;
  const pkg = {
    ...manifest,
    repository: { type: 'git', url: `git+https://github.com/${REPOSITORY}.git` },
  };
  writeFileSync(join(out, 'package.json'), `${JSON.stringify(pkg, null, 2)}\n`);
  writeFileSync(
    join(out, 'README.md'),
    [
      `# ${pkg.name}`,
      '',
      `${pkg.description}.`,
      '',
      `Built from [${REPOSITORY}](https://github.com/${REPOSITORY}) (\`packages/three-lighting\`, the`,
      `commit in \`${SOURCE_FILE}\`) by \`scripts/publish-three-lighting.mjs\`; do not edit this branch.`,
      '',
      '```json',
      `"${pkg.name}": "github:${REPOSITORY}#${BRANCH}"`,
      '```',
      '',
    ].join('\n'),
  );
  check(out, pkg);
  return pkg;
}

/** Every export resolves, and the compiled modules find the LUTs where they look for them. */
function check(out, pkg) {
  for (const [entry, targets] of Object.entries(pkg.exports)) {
    for (const target of Object.values(targets)) {
      if (!existsSync(join(out, target))) throw new Error(`export ${entry}: ${target} is missing`);
    }
  }
  const index = join(out, pkg.exports['.'].import);
  const text = readFileSync(index, 'utf8');
  const luts = [...text.matchAll(/new URL\('([^']+\.ktx2)', import\.meta\.url\)/g)].map((m) => m[1]);
  if (luts.length === 0) throw new Error(`${index}: no LUT URLs`);
  for (const lut of luts) {
    if (!existsSync(resolve(dirname(index), lut))) throw new Error(`${index}: ${lut} does not resolve`);
  }
  const grass = join(out, 'packages/three-lighting/dist/grass.js');
  if (!readFileSync(grass, 'utf8').includes("new URL('./grass-worker.js', import.meta.url)")) {
    throw new Error(`${grass}: the grass worker's URL changed`);
  }
  if (!existsSync(join(dirname(grass), 'grass-worker.js'))) throw new Error('grass-worker.js is missing');
}

/** The next commit of `branch` holding `out` (pushed with `push`); a summary. */
export function publish({ out, sourceCommit, remote = 'origin', branch = BRANCH, push = false }) {
  if (!/^[0-9a-f]{40}$/.test(sourceCommit)) throw new Error(`expected a full commit, got ${sourceCommit}`);
  const pkg = JSON.parse(readFileSync(join(out, 'package.json'), 'utf8'));
  const gitDir = git(root, ['rev-parse', '--absolute-git-dir']);
  const parent = branchTip(remote, branch);
  const scratch = mkdtempSync(join(tmpdir(), 'three-lighting-dist-'));
  try {
    const env = { GIT_DIR: gitDir, GIT_INDEX_FILE: join(scratch, 'index'), GIT_WORK_TREE: out };
    git(out, ['add', '--all', '--force', '.'], env);
    addFile(out, env, '.nojekyll', '');
    // Unchanged contents keep the previous commit, though the source moved on.
    let changed = true;
    if (parent) {
      const previous = spawnSync('git', ['cat-file', 'blob', `${parent}:${SOURCE_FILE}`], { cwd: root, encoding: 'utf8' });
      if (previous.status === 0) {
        addFile(out, env, SOURCE_FILE, previous.stdout);
        changed = git(out, ['write-tree'], env) !== git(root, ['rev-parse', `${parent}^{tree}`]);
      }
    }
    let commit = parent;
    if (changed) {
      addFile(out, env, SOURCE_FILE, `${sourceCommit}\n`);
      const tree = git(out, ['write-tree'], env);
      const message = `Publish ${pkg.name} ${pkg.version} from ${sourceCommit}\n\nSource: https://github.com/${REPOSITORY}/commit/${sourceCommit}`;
      commit = git(root, ['commit-tree', tree, ...(parent ? ['-p', parent] : []), '-m', message], BOT);
      // Never forced: the push fails unless it fast-forwards the branch.
      if (push) git(root, ['push', '--quiet', remote, `${commit}:refs/heads/${branch}`]);
    }
    return { name: pkg.name, version: pkg.version, source: sourceCommit, branch, parent, commit, changed, pushed: changed && push };
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
}

function branchTip(remote, branch) {
  const listing = git(root, ['ls-remote', '--heads', remote, `refs/heads/${branch}`]);
  if (!listing) return null;
  const [tip] = listing.split(/\s+/);
  git(root, ['fetch', '--no-tags', '--quiet', remote, `refs/heads/${branch}`]);
  if (git(root, ['rev-parse', 'FETCH_HEAD']) !== tip) throw new Error(`${branch} moved while it was fetched`);
  return tip;
}

function addFile(cwd, env, path, contents) {
  const blob = run('git', ['hash-object', '-w', '--stdin'], cwd, env, contents).trim();
  git(cwd, ['update-index', '--add', '--cacheinfo', `100644,${blob},${path}`], env);
}

function git(cwd, args, env = {}) {
  return run('git', args, cwd, env).trim();
}

function run(command, args, cwd, env = {}, input = undefined) {
  const result = spawnSync(command, args, { cwd, encoding: 'utf8', env: { ...process.env, ...env }, input });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} ${args.join(' ')} failed:\n${result.stderr}`);
  return result.stdout;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const argv = process.argv.slice(2);
  const option = (name, fallback) => (argv.includes(name) ? argv[argv.indexOf(name) + 1] : fallback);
  const out = resolve(option('--out', join(root, 'target/three-lighting-dist')));
  const pkg = assemble(out);
  if (argv.includes('--assemble-only')) {
    console.error(`assembled ${pkg.name} ${pkg.version} in ${out}`);
  } else {
    const report = publish({
      out,
      sourceCommit: option('--source', git(root, ['rev-parse', 'HEAD'])),
      remote: option('--remote', 'origin'),
      branch: option('--branch', BRANCH),
      push: argv.includes('--push'),
    });
    const state = report.changed ? (report.pushed ? 'published' : 'prepared') : 'unchanged';
    console.error(`${state} ${report.name} ${report.version}: ${report.branch} at ${report.commit}`);
    console.log(JSON.stringify(report, null, 2));
  }
}
