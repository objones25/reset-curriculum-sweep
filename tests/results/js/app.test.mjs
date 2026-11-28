// Pure helpers of the dashboard page (src/resetsweep/results/dashboard/app.js), loaded with a
// stub `dash` and no `d3`: drawing code is not exercised here.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const calcs = {};
let params = {};
globalThis.dash = {
  colors: ['var(--c0)', 'var(--c1)', 'var(--c2)'],
  draw() {},
  onData() {},
  calc(id, spec) { calcs[id] = spec; },
  data() { return { status: 'loading', data: [] }; },
  params: () => params,
  setParams() {},
  setLink() {},
};
globalThis.window = globalThis;
globalThis.location = { hash: '' };
globalThis.document = { querySelectorAll: () => [], addEventListener() {} };
globalThis.addEventListener = () => {};

const app = fileURLToPath(
  new URL('../../../src/resetsweep/results/dashboard/app.js', import.meta.url),
);
createRequire(import.meta.url)(app);
const H = globalThis.ResetSweepHelpers;

test('iqm matches the values pinned from Python stats.iqm', () => {
  // uv run python: resetsweep.sweep.stats.iqm(np.array(x)), printed with repr().
  const pinned = [
    [[0.5], 0.5],
    [[0.1, 0.9], 0.5],
    [[0.1, 0.2, 0.3], 0.20000000000000004],
    [[0.0, 0.2, 0.4, 1.0], 0.30000000000000004],
    [[0.05, 0.1, 0.2, 0.4, 0.9], 0.23333333333333336],
    [[0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4], 0.475],
  ];
  for (const [x, expected] of pinned) assert.equal(H.iqm(x), expected, JSON.stringify(x));
  assert.equal(H.iqm([]), null);
  const input = [0.9, 0.1, 0.5];
  H.iqm(input);
  assert.deepEqual(input, [0.9, 0.1, 0.5], 'the input is not sorted in place');
});

test('median of an even and an odd count', () => {
  assert.equal(H.median([3, 1, 2]), 2);
  assert.equal(H.median([4, 1, 2, 3]), 2.5);
  assert.equal(H.median([]), null);
});

const arm = (group, method, score, round, extra = {}) => ({
  arm: `${group}/${method}/${score ?? '-'}`,
  group,
  task: group.split('[')[0],
  method,
  score,
  config: `${method}/${score ?? '-'}`,
  round,
  round_name: ['Round 1', 'Round 2', 'Final round'][round],
  normalised: null,
  verdict: null,
  claim: false,
  ...extra,
});

const ROWS = [
  arm('maze', 'uniform', null, 2, { normalised: 0 }),
  arm('maze', 'walk', 'rnd', 2, { normalised: 1, verdict: 'better', claim: true }),
  arm('maze', 'walk', 'slope', 2, { normalised: 0.4, verdict: 'better', claim: false }),
  arm('maze', 'ball', 'rnd', 2, { normalised: -0.2, verdict: 'worse', claim: true }),
  arm('claw', 'walk', 'rnd', 2, { normalised: 0.5, verdict: 'no clear difference' }),
  arm('claw', 'ball', 'rnd', 2, { verdict: '1 seed — no verdict' }),
  arm('claw', 'point', null, 2, { verdict: 'no signal' }),
  arm('maze', 'walk', 'rnd', 1, { normalised: 0.9, verdict: 'better', claim: false }),
  arm('maze', 'walk', 'rnd', 0),
];

test('groupArms throws without a round', () => {
  for (const round of [undefined, null, '', 'x']) {
    assert.throws(() => H.groupArms(ROWS, ['method'], round), /round/);
  }
});

test('groupArms partitions the arms of one round without loss', () => {
  for (const keys of [[], ['method'], ['task', 'method'], ['method', 'score'], ['config']]) {
    for (const round of [0, 1, 2, '2']) {
      const groups = H.groupArms(ROWS, keys, round);
      const atRound = ROWS.filter((r) => r.round === Number(round));
      assert.equal(groups.reduce((n, g) => n + g.n_arms, 0), atRound.length);
      assert.equal(new Set(groups.map((g) => g.group_key)).size, groups.length);
      for (const g of groups) {
        const counted = g.n_better + g.n_better_unconfirmed + g.n_worse + g.n_worse_unconfirmed
          + g.n_no_clear_difference + g.n_no_signal + g.n_no_verdict + g.n_not_compared;
        assert.equal(counted, g.n_arms, g.group_key);
        assert.equal(g.round, Number(round));
      }
    }
  }
});

test('groupArms aggregates the normalised score and counts verdicts by claim', () => {
  const [ball, point, uniform, walk] = H.groupArms(ROWS, ['method'], 2);
  assert.deepEqual([ball.method, point.method, uniform.method, walk.method],
    ['ball', 'point', 'uniform', 'walk']);
  assert.equal(walk.group_key, 'walk');
  assert.equal(walk.round_name, 'Final round');
  assert.equal(walk.n_arms, 3);
  assert.equal(walk.n_scored, 3);
  assert.equal(walk.iqm_normalised, H.iqm([1, 0.4, 0.5]));
  assert.equal(walk.median_normalised, 0.5);
  assert.equal(walk.n_better, 1);
  assert.equal(walk.n_better_unconfirmed, 1);
  assert.equal(walk.n_no_clear_difference, 1);
  assert.equal(walk.best_arm, 'maze/walk/rnd');
  assert.equal(walk.best_normalised, 1);
  assert.equal(ball.n_arms, 2);
  assert.equal(ball.n_scored, 1);
  assert.equal(ball.n_worse, 1);
  assert.equal(ball.n_no_verdict, 1);
  assert.equal(point.n_no_signal, 1);
  assert.equal(point.iqm_normalised, null);
  assert.equal(point.best_arm, null);
  assert.equal(uniform.n_not_compared, 1);
  const [all] = H.groupArms(ROWS, [], 2);
  assert.equal(all.group_key, 'all arms');
  assert.equal(all.n_arms, 7);
  const two = H.groupArms(ROWS, ['task', 'method'], 2);
  assert.ok(two.some((g) => g.group_key === 'maze · walk' && g.n_arms === 2));
});

test('verdictText maps every verdict string and never states a non-claim as a finding', () => {
  const plain = [
    'no clear difference', 'no signal', '1 seed — no verdict',
    'fewer than 3 seeds — no verdict', 'not tested', 'inconclusive',
  ];
  for (const v of plain) {
    for (const claim of [true, false]) assert.equal(H.verdictText(v, claim, 'claim'), v);
  }
  for (const v of ['better', 'worse', "doesn't hurt", 'hurts']) {
    assert.equal(H.verdictText(v, true, 'claim'), v);
    assert.equal(H.verdictText(v, false, 'claim'), `${v} (provisional)`);
    assert.equal(H.verdictText(v, false, 'suggestive'), `${v} (suggestive)`);
    assert.equal(H.verdictText(v, false, 'descriptive'), `${v} (descriptive)`);
  }
  assert.equal(H.verdictText(null, false, 'claim'), '—');
  assert.throws(() => H.verdictText('excellent', true, 'claim'), /verdict/);
  assert.deepEqual([...H.VERDICTS].sort(), [...plain, 'better', 'worse', "doesn't hurt", 'hurts'].sort());
});

test('fmtAuc and fmtPct format as their docstrings say', () => {
  assert.equal(H.fmtAuc(0.41249), '0.412');
  assert.equal(H.fmtAuc(1), '1.000');
  assert.equal(H.fmtAuc(0), '0.000');
  assert.equal(H.fmtAuc(-0.05), '−0.050');
  assert.equal(H.fmtAuc(null), '—');
  assert.equal(H.fmtAuc(undefined), '—');
  assert.equal(H.fmtAuc(NaN), '—');
  assert.equal(H.fmtPct(0.4149), '41%');
  assert.equal(H.fmtPct(1), '100%');
  assert.equal(H.fmtPct(0), '0%');
  assert.equal(H.fmtPct(0.004), '0.4%');
  assert.equal(H.fmtPct(null), '—');
  assert.equal(H.fmtSigned(0.1234), '+0.123');
  assert.equal(H.fmtSigned(-0.1234), '−0.123');
  assert.equal(H.fmtSigned(0), '0.000');
  assert.equal(H.fmtSigned(null), '—');
});

test('nameParts splits an arm label into linked task, method and score names', () => {
  const parts = H.nameParts({
    group: 'maze_trap[trap_scale=2.0]',
    method: 'buffer_scored',
    score: 'success_band',
    config: 'buffer_scored[p_task=0.5]/success_band[order=asc]',
  });
  assert.deepEqual(parts, [
    { text: 'maze_trap', key: 'task:maze_trap' },
    { text: '[trap_scale=2.0]', key: null },
    { text: ' / ', key: null },
    { text: 'buffer_scored', key: 'method:buffer_scored' },
    { text: '[p_task=0.5]', key: null },
    { text: ' / ', key: null },
    { text: 'success_band', key: 'score:success_band' },
    { text: '[order=asc]', key: null },
  ]);
  assert.deepEqual(H.nameParts({ method: 'uniform', score: null, config: 'uniform/-' }), [
    { text: 'uniform', key: 'method:uniform' },
  ]);
});

test('the explorer calc reads its keys and round from the filters', () => {
  const calc = calcs.explorer_groups;
  assert.deepEqual(calc.inputs, ['arm_rounds']);
  params = {};
  assert.deepEqual(calc.fn(ROWS), []);  // no round chosen: nothing is aggregated
  params = { ex_round: '2', ex_by: ['method'], ex_method: 'walk' };
  const rows = calc.fn(ROWS);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].n_arms, 3);
});

test('forestRows keeps the top arms and always the controls, in rank order', () => {
  const rows = [
    { rank: 3, method: 'walk' }, { rank: 1, method: 'ball' }, { rank: 2, method: 'genetic' },
    { rank: 9, method: 'uniform' }, { rank: 7, method: 'point' }, { rank: 8, method: 'walk' },
  ];
  assert.deepEqual(H.forestRows(rows, '2').map((r) => r.rank), [1, 2, 7, 9]);
  assert.deepEqual(H.forestRows(rows, 'all').map((r) => r.rank), [1, 2, 3, 7, 8, 9]);
});

test('jsonList reads a JSON list cell and nothing else', () => {
  assert.deepEqual(H.jsonList('[0.1, null, 0.3]'), [0.1, null, 0.3]);
  assert.deepEqual(H.jsonList(null), []);
  assert.deepEqual(H.jsonList('not json'), []);
  assert.deepEqual(H.jsonList('{"a": 1}'), []);
});
