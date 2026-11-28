// Pure helpers of the dashboard page (src/resetsweep/results/dashboard/app.js), loaded with a
// stub `dash` and no `d3`: drawing code is not exercised here.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { H, calcs, hooks, indexHtml, state } from './load_app.mjs';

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
  state.params = {};
  assert.deepEqual(calc.fn(ROWS), []);  // no round chosen: nothing is aggregated
  state.params = { ex_round: '2', ex_by: ['method'], ex_method: 'walk' };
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

test('a claim must be the boolean true: a number is never a finding', () => {
  assert.equal(H.verdictText('better', true, 'claim', 'authoritative'), 'better');
  assert.equal(H.verdictText('better', 1, 'claim', 'inferred'), 'better (provisional)');
});

test('a final-round verdict under authoritative statuses that is no claim says why', () => {
  // Only a paired contrast can be here: one of its two arms is not live.
  assert.equal(
    H.verdictText('better', false, 'claim', 'authoritative', false),
    'better (not a finding: arm not live)',
  );
  assert.equal(H.verdictText('worse', false, 'claim', 'inferred', false), 'worse (provisional)');
  assert.equal(H.verdictText('better', false, 'suggestive', 'authoritative', false), 'better (suggestive)');
  assert.equal(H.liveArms({ a_status: 'final', b_status: 'pruned' }), false);
  assert.equal(H.liveArms({ a_status: 'final', b_status: 'promoted' }), true);
  assert.equal(H.liveArms({ status: 'final' }), true); // not a contrast row
});

test('flagsText says a group flag in plain words', () => {
  assert.equal(H.flagsText('["unscaled"]'), 'no arm beats uniform');
  assert.equal(H.flagsText('["anchorless"]'), 'no uniform at this round');
  assert.equal(H.flagsText('["insufficient_seeds"]'), 'fewer than 2 common seeds');
  assert.equal(
    H.flagsText('["unscaled","insufficient_seeds"]'),
    'no arm beats uniform; fewer than 2 common seeds',
  );
  assert.equal(H.flagsText('[]'), '—');
  assert.equal(H.flagsText(null), '—');
  assert.throws(() => H.flagsText('["new_flag"]'), /flag/);
});

test('hasBestArm is false where no arm can be called best', () => {
  assert.equal(H.hasBestArm({ group_flags: '[]' }), true);
  assert.equal(H.hasBestArm({ group_flags: '["insufficient_seeds"]' }), true);
  assert.equal(H.hasBestArm({ group_flags: '["unscaled"]' }), false);
  assert.equal(H.hasBestArm({ group_flags: '["anchorless","insufficient_seeds"]' }), false);
});

test('evidenceText names the evidence level of a row in reader words', () => {
  // (evidence, statuses, sweepFinished, verdict, k); test_dashboard.py pins every combination
  // to common.evidence_words.
  assert.equal(H.evidenceText('descriptive', 'inferred', false, null, null), 'descriptive');
  assert.equal(H.evidenceText('suggestive', 'authoritative', true, 'better', 3), 'suggestive');
  assert.equal(H.evidenceText('claim', 'inferred', true, 'better', 5), 'provisional (statuses inferred)');
  assert.equal(H.evidenceText('claim', 'authoritative', false, 'better', 5), 'provisional (sweep unfinished)');
  assert.equal(H.evidenceText('claim', 'authoritative', 1, 'better', 5), 'provisional (sweep unfinished)');
  assert.equal(H.evidenceText('claim', 'authoritative', true, 'better', 5), 'can support a finding');
  assert.equal(H.evidenceText('claim', 'authoritative', true, 'better', 2), 'too few seeds for a finding');
  assert.equal(H.evidenceText('claim', 'authoritative', true, null, 5), '');
  assert.equal(H.evidenceText(null, 'inferred', true, 'better', 5), '');
  assert.throws(() => H.evidenceText('proof', 'inferred', true, 'better', 5), /evidence/);
});

test('wandbRunUrl accepts only a run page of the W&B deployment', () => {
  const ok = 'https://forge.coreweave.com/wandb/some-one/reset.sweep_1/runs/g0hr77xc';
  assert.equal(H.wandbRunUrl(ok), ok);
  for (const bad of [
    'http://forge.coreweave.com/wandb/a/b/runs/c',
    'https://forge.coreweave.com.evil.example/wandb/a/b/runs/c',
    'https://evil.example/wandb/a/b/runs/c',
    'https://forge.coreweave.com/wandb/a/b/runs/c?x=1',
    'https://forge.coreweave.com/wandb/a/b/c/runs/d',
    'javascript:alert(1)',
    null,
  ]) assert.equal(H.wandbRunUrl(bad), null, String(bad));
});

test('nearestIndex finds each curve its own closest checkpoint', () => {
  assert.equal(H.nearestIndex([0, 100, 200], 140), 1);
  assert.equal(H.nearestIndex([0, 100, 200], 160), 2);
  assert.equal(H.nearestIndex([0, 100, 200], -5), 0);
  assert.equal(H.nearestIndex([0, 100, 200], 900), 2);
  assert.equal(H.nearestIndex([0, 150, 400], 140), 1); // another series, other steps
});

test('cappedText points to the way to narrow a capped table', () => {
  assert.equal(
    H.cappedText(300, 814),
    'Showing the first 300 of 814 — use the filters above or the explorer to narrow it.',
  );
});

test('matrix_cells carries the seed count and evidence behind each cell', () => {
  const rows = [
    { arm: 'maze/walk/rnd', group: 'maze', method: 'walk', score: 'rnd', round: 2,
      round_name: 'Final round', normalised: 0.8, k: 5, evidence: 'claim', statuses: 'inferred' },
    { arm: 'maze/walk[p=1]/rnd', group: 'maze', method: 'walk', score: 'rnd', round: 2,
      round_name: 'Final round', normalised: 0.3, k: 5, evidence: 'claim', statuses: 'inferred' },
    { arm: 'maze/ball/rnd', group: 'maze', method: 'ball', score: 'rnd', round: 1,
      round_name: 'Round 2', normalised: 0.5, k: 3, evidence: 'suggestive', statuses: 'inferred' },
    { arm: 'maze/point/-', group: 'maze', method: 'point', score: null, round: 0,
      round_name: 'Round 1', normalised: null, k: null, evidence: null, statuses: null },
  ];
  state.params = { mx_group: 'maze' };
  const cells = Object.fromEntries(calcs.matrix_cells.fn(rows).map((c) => [c.method, c]));
  assert.equal(cells.walk.best_normalised, 0.8);
  assert.equal(cells.walk.k, 5);
  assert.equal(cells.walk.evidence, 'claim');
  assert.equal(cells.walk.statuses, 'inferred');
  assert.equal(cells.ball.best_normalised, null); // never reached the final round
  assert.equal(cells.ball.k, null);
  assert.equal(cells.ball.evidence, 'suggestive');
  assert.equal(cells.point.evidence, null);
});

// --- the provisional banner (dash.onData) ----------------------------------------------------------

function bannerAfter(snapshot) {
  const made = {};
  const element = (selector) => {
    made[selector] ??= { hidden: false, dataset: {}, style: {} };
    return made[selector];
  };
  state.params = {};
  state.data = (id) => (id === 'snapshot' ? snapshot : { status: 'loading', data: [] });
  state.elements = (selector) => (selector.startsWith('#') ? [element(selector)] : []);
  for (const hook of hooks) hook();
  return {
    banner: !made['#provisional-banner'].hidden,
    inferred: !made['#banner-inferred'].hidden,
    unfinished: !made['#banner-unfinished'].hidden,
  };
}
const snap = (finished, authoritative) => ({
  status: 'ok', data: [{ sweep_finished: finished, statuses_authoritative: authoritative }],
});

test('the banner hides only when the snapshot proves finished and authoritative', () => {
  assert.deepEqual(bannerAfter(snap(true, true)), { banner: false, inferred: false, unfinished: false });
  assert.deepEqual(bannerAfter(snap(false, false)), { banner: true, inferred: true, unfinished: true });
  assert.deepEqual(bannerAfter(snap(false, true)), { banner: true, inferred: false, unfinished: true });
  assert.deepEqual(bannerAfter(snap(true, false)), { banner: true, inferred: true, unfinished: false });
});

test('the banner stays up when the snapshot is loading, failed, empty or not boolean', () => {
  const all = { banner: true, inferred: true, unfinished: true };
  assert.deepEqual(bannerAfter({ status: 'loading', data: [] }), all);
  assert.deepEqual(bannerAfter({ status: 'error', data: [] }), all);
  assert.deepEqual(bannerAfter({ status: 'ok', data: [] }), all);
  assert.deepEqual(bannerAfter(snap(1, 1)), all);
  // A banner hidden by an earlier good snapshot comes back when the data stops proving it.
  bannerAfter(snap(true, true));
  assert.deepEqual(bannerAfter({ status: 'error', data: [] }), all);
});

// --- every field the page marks exists -------------------------------------------------------------

test('every field marked on a calc is a column the calc returns', () => {
  const samples = {
    headline: () => calcs.headline.fn([
      { group: 'maze', verdict: 'better', claim: true },
      { group: 'claw', verdict: null, claim: false },
    ]),
    explorer_groups: () => {
      state.params = { ex_round: '2', ex_by: ['method'] };
      return calcs.explorer_groups.fn(ROWS);
    },
    cost_shares: () => calcs.cost_shares.fn([{
      row_id: 'r0', kind: 'method', key: 'walk', env_steps_total: 10, env_steps_walk: 2,
      env_steps_screen: 1, env_steps_scout: 0,
    }]),
    health_by_method: () => {
      state.params = {};
      return calcs.health_by_method.fn([{
        kind: 'sweep', status: 'ok', round: 2, round_name: 'Final round', method: 'walk',
        ppo_approx_kl: 0.01, ppo_clip_frac: 0.1, ppo_explained_var: 0.9, steps_per_s: 5e5,
      }]);
    },
  };
  const marks = [];
  for (const [, attrs, body] of indexHtml.matchAll(/<table\b([^>]*)>([\s\S]*?)<\/table>/g)) {
    const tableSource = /data-source="([^"]+)"/.exec(attrs)[1];
    for (const [, th] of body.matchAll(/<th\b([^>]*)>/g)) {
      const source = (/data-source="([^"]+)"/.exec(th) ?? [null, tableSource])[1];
      marks.push([source, /data-field="([^"]+)"/.exec(th)[1]]);
    }
  }
  const outside = indexHtml.replace(/<table\b[\s\S]*?<\/table>/g, '');
  for (const [tag] of outside.matchAll(/<[a-z0-9]+\b[^>]*data-field="[^"]+"[^>]*>/g)) {
    marks.push([/data-source="([^"]+)"/.exec(tag)[1], /data-field="([^"]+)"/.exec(tag)[1]]);
  }
  const checked = new Set();
  for (const [source, field] of marks) {
    if (!samples[source]) continue; // a dataset, or task_board: checked against the export
    const rows = samples[source]();
    assert.ok(rows.length > 0, source);
    assert.ok(field in rows[0], `${source} has no column ${field}`);
    checked.add(source);
  }
  assert.deepEqual([...checked].sort(), Object.keys(samples).sort());
});

// --- final-review fix wave, theme A ----------------------------------------------------------------

test('a final-round verdict of an unfinished sweep is provisional, whatever the statuses', () => {
  for (const v of ['better', 'worse', "doesn't hurt", 'hurts']) {
    const label = `${v}: provisional (sweep unfinished)`;
    assert.equal(H.verdictText(v, false, 'claim', 'authoritative', true, false), label);
    // Anything but the boolean true is "not shown to be finished".
    assert.equal(H.verdictText(v, false, 'claim', 'authoritative', true, undefined), label);
    assert.equal(H.verdictText(v, false, 'claim', 'authoritative', true, 1), label);
    assert.equal(H.verdictText(v, true, 'claim', 'authoritative', true, true), v);
    assert.equal(H.verdictText(v, false, 'claim', 'authoritative', true, true), `${v} (not a finding)`);
    assert.equal(H.verdictText(v, false, 'claim', 'inferred', true, false), `${v} (provisional)`);
    assert.equal(H.verdictText(v, false, 'suggestive', 'authoritative', true, false), `${v} (suggestive)`);
  }
  assert.equal(H.verdictText('no clear difference', false, 'claim', 'authoritative', true, false), 'no clear difference');
});
