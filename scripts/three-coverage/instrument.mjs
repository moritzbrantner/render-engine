// Insert one entry probe per authored function in a compiled ES module.
import { parse } from 'acorn';

export function instrument(source, file, definitions, marker) {
  const tree = parse(source, { ecmaVersion: 'latest', sourceType: 'module', locations: true });
  const edits = [];
  function visit(node, parent) {
    if (['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression'].includes(node.type)) {
      const method = parent.type === 'MethodDefinition' || (parent.type === 'Property' && (parent.method || ['get', 'set'].includes(parent.kind)));
      const start = method ? parent : node;
      const name = node.id?.name ?? parent.key?.name ?? parent.id?.name ?? '<anonymous>';
      const id = definitions.length;
      definitions.push({ file, name, line: start.loc.start.line, start: start.start, end: node.end });
      if (node.body.type === 'BlockStatement') {
        const first = node.body.body.find(statement => !statement.directive);
        edits.push([first?.start ?? node.body.end - 1, `;__renderTraceHit(${id});`]);
      } else {
        edits.push([node.body.start, `(__renderTraceHit(${id}),`], [node.body.end, ')']);
      }
    }
    for (const child of Object.values(node)) {
      if (Array.isArray(child)) {
        for (const item of child) if (item?.type) visit(item, node);
      } else if (child?.type) visit(child, node);
    }
  }
  visit(tree, null);
  // Apply edits backwards so offsets continue to refer to the uninstrumented UTF-16 source.
  for (const [at, text] of edits.sort((a, b) => b[0] - a[0])) {
    source = source.slice(0, at) + text + source.slice(at);
  }
  // One message per definition per realm. Bun exposes postMessage on its main thread too.
  // Function declarations are hoisted in modules, including when a cyclic import calls one early.
  return source + `
function __renderTraceHit(id) {
  const seen = globalThis[Symbol.for(${JSON.stringify(marker)})] ??= new Set();
  if (seen.has(id)) return;
  seen.add(id);
  const realm = typeof Bun !== 'undefined' ? (Bun.isMainThread ? 'host' : 'bun-worker')
    : typeof WorkerGlobalScope !== 'undefined' && globalThis instanceof WorkerGlobalScope ? 'browser-worker'
    : typeof document !== 'undefined' ? 'page' : 'host';
  console.debug(${JSON.stringify(marker)} + ' ' + realm + ' ' + id);
}
`;
}
