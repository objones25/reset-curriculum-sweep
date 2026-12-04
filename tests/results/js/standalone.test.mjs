// The standalone runtime's core (src/resetsweep/results/dashboard/standalone.js): data loading,
// calcs and filters, without a DOM.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../src/resetsweep/results/dashboard/standalone.js', import.meta.url), 'utf8');
const sandbox = { console };
sandbox.globalThis = sandbox;
vm.runInNewContext(source, sandbox);
const { createCore, createVisibilityWatch } = sandbox.ResetSweepStandalone;

const settle = () => new Promise((resolve) => { setTimeout(resolve, 0); });

function coreWith(files) {
  const asked = [];
  let changes = 0;
  const core = createCore((id) => {
    asked.push(id);
    if (!(id in files)) return Promise.reject(new Error(`no ${id}`));
    return Promise.resolve(files[id]);
  }, () => { changes += 1; });
  return { core, asked, changes: () => changes };
}

test('a dataset is loading until its file arrives, then ok with its rows', async () => {
  const { core, asked, changes } = coreWith({ runs: { rows: [{ a: 1 }, { a: 2 }], meta: [] } });
  assert.equal(core.data('runs').status, 'loading');
  assert.equal(core.data('runs').data.length, 0);
  await settle();
  assert.equal(core.data('runs').status, 'ok');
  assert.deepEqual(core.data('runs').data, [{ a: 1 }, { a: 2 }]);
  assert.deepEqual([...core.data('runs').columns], ['a']);
  assert.deepEqual([...asked], ['runs']); // fetched once
  assert.equal(changes(), 1);
});

test('a missing file is an error, never an empty ok', async () => {
  const { core } = coreWith({});
  core.data('nope');
  await settle();
  assert.equal(core.data('nope').status, 'error');
  assert.match(core.data('nope').message, /no nope/);
});

test('a calc waits for its inputs, then runs once until something changes', async () => {
  const { core } = coreWith({ a: { rows: [{ v: 2 }] }, b: { rows: [{ v: 3 }] } });
  let calls = 0;
  core.calc('sum', { inputs: ['a', 'b'], fn: (a, b) => { calls += 1; return [{ total: a[0].v + b[0].v + (core.params().extra ?? 0) }]; } });
  assert.equal(core.data('sum').status, 'loading');
  await settle();
  assert.deepEqual(core.data('sum').data, [{ total: 5 }]);
  core.data('sum');
  assert.equal(calls, 1); // cached
  core.setParams({ extra: 10 });
  assert.deepEqual(core.data('sum').data, [{ total: 15 }]);
  assert.equal(calls, 2);
});

test('a calc whose input failed reports the failure', async () => {
  const { core } = coreWith({ a: { rows: [] } });
  core.calc('c', { inputs: ['a', 'gone'], fn: () => [] });
  core.data('c');
  await settle();
  assert.equal(core.data('c').status, 'error');
});

test('a calc that throws is an error, not a crash', async () => {
  const { core } = coreWith({ a: { rows: [] } });
  core.calc('bad', { inputs: ['a'], fn: () => { throw new Error('boom'); } });
  core.data('bad');
  await settle();
  const errors = console.error;
  console.error = () => {};
  try {
    assert.equal(core.data('bad').status, 'error');
  } finally {
    console.error = errors;
  }
});

// A drawing host as the visibility watch sees it: `closest('[hidden]')` is all it calls.
const host = (hidden) => ({ hidden, closest() { return this.hidden ? this : null; } });

test('the visibility watch reports a change only when a drawing is shown or hidden', () => {
  const a = host(false);
  const b = host(true);
  let hosts = [a, b];
  const watch = createVisibilityWatch(() => hosts);
  assert.equal(watch.changed(), true); // first look: nothing seen yet
  assert.equal(watch.changed(), false); // hidden written again with the same value
  b.hidden = false;
  assert.equal(watch.changed(), true);
  assert.equal(watch.changed(), false);
  hosts = [a, b, host(false)]; // a new drawing appeared
  assert.equal(watch.changed(), true);
});

test('params merge, and reset clears them', () => {
  const { core } = coreWith({});
  core.setParams({ a: 1 });
  core.setParams({ b: 2 });
  assert.deepEqual({ ...core.params() }, { a: 1, b: 2 });
  core.resetParams();
  assert.deepEqual({ ...core.params() }, {});
});
