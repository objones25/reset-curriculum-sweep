// Standalone runtime for the sweep dashboard: the small part of the claude.ai Data-type
// runtime that app.js uses (`dash.data`, `dash.calc`, `dash.draw`, `dash.onData`,
// `dash.params`, `dash.setParams`, `dash.resetParams`, `dash.setLink`, `dash.colors`), so the
// same index.html and app.js run as a static site that needs no account. Load it before app.js.
//
// - Data: each dataset is `data/<id>.json`, `{"rows": [...], "meta": [...]}`, fetched the first
//   time `dash.data(id)` asks for it; until then its status is "loading".
// - Calcs: `dash.calc(id, {inputs, fn})` is read like a dataset; `fn` runs once its inputs are
//   all "ok", and again only after a dataset arrives or a filter changes.
// - Drawings: `dash.draw(name, fn)` runs `fn(el)` on every `[data-draw="name"]` that is not
//   inside a `hidden` element, after `dash.onData` hooks, once per animation frame in which
//   data, filters or the page width changed, or a drawing was shown or hidden. `{mount, update, unmount}`
//   drawings are supported. A drawing that throws is logged and left as it was.

(function standaloneDash(global) {
  'use strict';

  const COLORS = ['#2f6fdb', '#d9622b', '#1f9e74', '#8a5cc7', '#c2416b', '#7a8a1f', '#2b8fb3', '#9c6b30'];

  /** The data and filter core, with no DOM: `fetchJson(id)` returns a promise of the file's
   *  JSON, and `changed()` is called after anything a drawing could read has changed. */
  function createCore(fetchJson, changed) {
    const datasets = new Map();
    const calcs = new Map();
    const cache = new Map();
    let version = 0;
    let params = {};

    const bump = () => {
      version += 1;
      changed();
    };

    function load(id) {
      if (datasets.has(id)) return;
      datasets.set(id, { status: 'loading', data: [], refreshing: false, truncated: false, meta: [] });
      Promise.resolve()
        .then(() => fetchJson(id))
        .then((json) => {
          const rows = Array.isArray(json && json.rows) ? json.rows : [];
          datasets.set(id, {
            status: 'ok',
            data: rows,
            columns: rows.length ? Object.keys(rows[0]) : [],
            refreshing: false,
            truncated: false,
            meta: Array.isArray(json && json.meta) ? json.meta : [],
          });
          bump();
        })
        .catch((error) => {
          datasets.set(id, { status: 'error', data: [], message: String(error), refreshing: false, truncated: false, meta: [] });
          bump();
        });
    }

    function calcValue(id) {
      const hit = cache.get(id);
      if (hit && hit.version === version) return hit.value;
      const calc = calcs.get(id);
      const inputs = calc.inputs.map((input) => data(input));
      const failed = inputs.find((d) => d.status !== 'ok');
      let value;
      if (failed) {
        value = { status: failed.status, data: null, refreshing: false, truncated: false, message: failed.message };
      } else {
        try {
          const out = calc.fn(...inputs.map((d) => d.data));
          value = { status: 'ok', data: out, refreshing: false, truncated: false };
          if (Array.isArray(out)) value.columns = out.length ? Object.keys(out[0]) : [];
        } catch (error) {
          console.error(`calc ${id} failed`, error); // eslint-disable-line no-console
          value = { status: 'error', data: null, message: String(error), refreshing: false, truncated: false };
        }
      }
      cache.set(id, { version, value });
      return value;
    }

    function data(id) {
      if (calcs.has(id)) return calcValue(id);
      load(id);
      return datasets.get(id);
    }

    return {
      data,
      calc(id, spec) {
        if (!spec || !Array.isArray(spec.inputs) || typeof spec.fn !== 'function') {
          throw new Error(`dash.calc('${id}') needs {inputs: [...], fn}`);
        }
        calcs.set(id, spec);
      },
      params: () => ({ ...params }),
      setParams(values) {
        params = { ...params, ...values };
        bump();
      },
      resetParams() {
        params = {};
        bump();
      },
    };
  }

  /** Whether any drawing host was shown or hidden since the last call. `hosts()` returns the
   *  `[data-draw]` elements. A `hidden` write that shows or hides no drawing is not a change:
   *  the page writes `hidden` on every redraw (often to the value it already has) and charts
   *  create hidden tooltips, so redrawing on every write would redraw every frame. */
  function createVisibilityWatch(hosts) {
    let seen = null;
    return {
      changed() {
        const now = hosts().map((el) => [el, !el.closest('[hidden]')]);
        const same = seen !== null && seen.length === now.length
          && now.every(([el, shown], i) => seen[i][0] === el && seen[i][1] === shown);
        seen = now;
        return !same;
      },
    };
  }

  function createDom(document, win) {
    const draws = new Map();
    const hooks = [];
    const made = new WeakMap();
    let pending = false;

    const schedule = () => {
      if (pending) return;
      pending = true;
      win.requestAnimationFrame(run);
    };
    const core = createCore(
      (id) => win.fetch(`data/${encodeURIComponent(id)}.json`).then((r) => {
        if (!r.ok) throw new Error(`data/${id}.json: HTTP ${r.status}`);
        return r.json();
      }),
      schedule,
    );

    function runOne(name, draw, el) {
      try {
        if (typeof draw === 'function') {
          draw(el);
          return;
        }
        if (!made.has(el)) made.set(el, draw.mount ? draw.mount(el) : undefined);
        if (draw.update) draw.update(el, made.get(el));
      } catch (error) {
        console.error(`drawing ${name} failed`, error); // eslint-disable-line no-console
      }
    }

    function run() {
      pending = false;
      for (const hook of hooks) {
        try {
          hook();
        } catch (error) {
          console.error('onData hook failed', error); // eslint-disable-line no-console
        }
      }
      for (const [name, draw] of draws) {
        for (const el of document.querySelectorAll(`[data-draw="${name}"]`)) {
          if (!el.closest('[hidden]')) runOne(name, draw, el);
        }
      }
    }

    const dash = {
      data: core.data,
      calc: core.calc,
      params: core.params,
      setParams: core.setParams,
      resetParams: core.resetParams,
      colors: COLORS,
      draw(name, draw) {
        if (draw !== undefined) draws.set(name, draw);
        schedule();
      },
      onData(fn) {
        hooks.push(fn);
        schedule();
      },
      setLink(name) {
        if (name) win.history.replaceState(null, '', `#${name}`);
      },
    };

    // Redraw when a drawing is shown or hidden, and when the width changes.
    const visibility = createVisibilityWatch(() => [...document.querySelectorAll('[data-draw]')]);
    new win.MutationObserver(() => {
      if (visibility.changed()) schedule();
    }).observe(document.documentElement, {
      attributes: true, attributeFilter: ['hidden'], subtree: true,
    });
    let width = win.innerWidth;
    win.addEventListener('resize', () => {
      if (win.innerWidth !== width) {
        width = win.innerWidth;
        schedule();
      }
    });
    return dash;
  }

  global.ResetSweepStandalone = { createCore, createVisibilityWatch, COLORS };
  if (global.document && global.requestAnimationFrame) global.dash = createDom(global.document, global);
}(typeof globalThis !== 'undefined' ? globalThis : this));
