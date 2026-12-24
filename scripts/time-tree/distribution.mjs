import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve } from 'node:path';

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm', '.json': 'application/json', '.svg': 'image/svg+xml' };

// A distribution owns its browser and server until its last recording. Close
// the browser first so no page can keep an HTTP connection open during shutdown.
export async function withDistribution(dir, launch, record, path = '') {
  const root = resolve(dir);
  await readFile(join(root, path, 'index.html'));
  const server = createServer(async (req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const file = normalize(join(root, path.endsWith('/') ? `${path}index.html` : path));
    if (!file.startsWith(root)) return res.writeHead(403).end();
    try {
      const body = await readFile(file);
      res.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'max-age=3600' }).end(body);
    } catch {
      res.writeHead(404).end();
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const context = await launch();
    try {
      return await record(context, `http://127.0.0.1:${server.address().port}/`);
    } finally {
      await context.close();
    }
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}
