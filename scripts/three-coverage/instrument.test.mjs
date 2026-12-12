import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { instrument } from './instrument.mjs';

test('function probes preserve directive bodies, nested expression arrows and getters', async () => {
  const text = `
export const make = a => b => ({ total: a + b });
export class Sample { get active() { return true; } unused() {} }
export function strict() { 'use strict'; return this; }`;
  const definitions = [];
  const source = instrument(text, 'probe.js', definitions, 'fixture-probes');
  const log = [];
  const debug = console.debug;
  console.debug = message => log.push(message);
  try {
    const module = await import('data:text/javascript,' + encodeURIComponent(source));
    assert.deepEqual(module.make(2)(3), { total: 5 });
    assert.equal(new module.Sample().active, true);
    assert.deepEqual(module.make(4)(1), { total: 5 });
    assert.equal(module.strict.call(null), null);
  } finally {
    console.debug = debug;
  }
  assert.equal(definitions.length, 5);
  assert.deepEqual(log, [0, 1, 2, 4].map(id => 'fixture-probes host ' + id));
  assert.match(text.slice(definitions[2].start, definitions[2].end), /^get active/);
});
