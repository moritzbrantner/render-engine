import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { instrument } from './instrument.mjs';

const [plain, dist, output, marker] = process.argv.slice(2);
const modules = {};
const definitions = [];
mkdirSync(dist, { recursive: true });
for (const file of readdirSync(plain).filter(f => f.endsWith('.js')).sort()) {
  const source = readFileSync(join(plain, file), 'utf8');
  modules[file] = createHash('sha256').update(source).digest('hex');
  writeFileSync(join(dist, file), instrument(source, file, definitions, marker));
}
writeFileSync(output, JSON.stringify({ modules, definitions }));
