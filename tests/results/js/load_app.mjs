// Loads the dashboard page's script (src/resetsweep/results/dashboard/app.js) in node with a
// stand-in `dash` and a fake `document`, and hands out what it registered.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const pagePath = (name) => fileURLToPath(
  new URL(`../../../src/resetsweep/results/dashboard/${name}`, import.meta.url),
);

export const calcs = {};
export const hooks = []; // the functions given to dash.onData
export const state = {
  params: {},
  data: () => ({ status: 'loading', data: [] }), // (id) => what dash.data(id) returns
  elements: () => [], // (selector) => what document.querySelectorAll(selector) returns
};

globalThis.dash = {
  colors: ['var(--c0)', 'var(--c1)', 'var(--c2)'],
  draw() {},
  onData(fn) { hooks.push(fn); },
  calc(id, spec) { calcs[id] = spec; },
  data: (id) => state.data(id),
  params: () => state.params,
  setParams() {},
  setLink() {},
};
globalThis.window = globalThis;
globalThis.location = { hash: '' };
globalThis.document = {
  activeElement: null,
  querySelectorAll: (selector) => state.elements(selector),
  addEventListener() {},
};
globalThis.addEventListener = () => {};

createRequire(import.meta.url)(pagePath('app.js'));

export const H = globalThis.ResetSweepHelpers;
export const indexHtml = readFileSync(pagePath('index.html'), 'utf8');
