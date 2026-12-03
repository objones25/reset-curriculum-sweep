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

test('groupArms gives the best and median success of each group, with the best arm and its runs', () => {
  const rows = [
    { arm: 'maze/genetic/a', group: 'maze', method: 'genetic', round: 2, round_name: 'Final round', iqm_auc: 0.6, seeds_ok: 2 },
    { arm: 'maze/genetic/b', group: 'maze', method: 'genetic', round: 2, round_name: 'Final round', iqm_auc: 0.8, seeds_ok: 1 },
    { arm: 'maze/genetic/c', group: 'maze', method: 'genetic', round: 2, round_name: 'Final round', iqm_auc: 0.1, seeds_ok: 2 },
    { arm: 'maze/genetic/d', group: 'maze', method: 'genetic', round: 1, round_name: 'Round 2', iqm_auc: 0.99, seeds_ok: 3 },
  ];
  const [g] = H.groupArms(rows, ['method'], 2);
  assert.equal(g.best_success, 0.8); // this round only
  assert.equal(g.best_success_arm, 'maze/genetic/b');
  assert.equal(g.best_success_runs, 1);
  assert.equal(g.median_success, 0.6);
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
  assert.equal(H.flagsText('["unscaled"]'), 'no arm with as many runs as plain PPO beats it');
  assert.equal(H.flagsText('["anchorless"]'), 'no uniform at this round');
  assert.equal(H.flagsText('["insufficient_seeds"]'), 'fewer than 2 common seeds');
  assert.equal(
    H.flagsText('["unscaled","insufficient_seeds"]'),
    'no arm with as many runs as plain PPO beats it; fewer than 2 common seeds',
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

// --- who leads each task (leaders) ------------------------------------------------------------------

const lb = (group, method, score, rank, iqm, n, extra = {}) => ({
  row_id: `${group}-${method}`, arm: `${group}/${method}/${score ?? '-'}`, group, method, score, rank, iqm_k: iqm, n_iqm: n,
  config: `${method}/${score ?? '-'}`, raw_diff_vs_uniform: null, group_flags: '[]', ...extra,
});
const LEADER_ROWS = [
  // maze: the leader has 2 seeds, plain PPO 5; the analysis flags the group `unscaled`.
  lb('maze', 'uniform', null, 9, 0.0, 5, { group_flags: '["unscaled"]' }),
  lb('maze', 'genetic', 'slope', 1, 0.75, 2, { raw_diff_vs_uniform: 0.75, group_flags: '["unscaled"]' }),
  lb('maze', 'walk', 'rnd', 2, 0.5, 2, { group_flags: '["unscaled"]' }),
  // claw: the leader has as many seeds as plain PPO.
  lb('claw', 'uniform', null, 2, 0.9, 5),
  lb('claw', 'walk', 'rnd', 1, 0.95, 5, { raw_diff_vs_uniform: 0.04 }),
  // arm_dense: no plain-PPO run.
  lb('arm_dense', 'buffer_scored', 'slope', 1, 0.7, 1, { group_flags: '["anchorless"]' }),
];

// The final-round cost rows of the same arms (arm_rounds): run time against plain PPO, and
// success when the arm gets only plain PPO's run time.
const ar = (group, method, score, extra) => ({ arm: `${group}/${method}/${score ?? '-'}`, group, round: 2, ...extra });
const COST_ROWS = [
  ar('maze', 'uniform', null, { wall_vs_uniform: 1, auc_equal_wall: 0.0 }),
  ar('maze', 'genetic', 'slope', { wall_vs_uniform: 1.25, auc_equal_wall: 0.7 }),
  ar('maze', 'genetic', 'slope', { round: 1, wall_vs_uniform: 9, auc_equal_wall: 0.1 }),
  ar('claw', 'uniform', null, { wall_vs_uniform: 1, auc_equal_wall: 0.9 }),
  ar('claw', 'walk', 'rnd', { wall_vs_uniform: 1.1, auc_equal_wall: 0.93 }),
];

test('a run-time ratio reads as a multiple, a missing one as a dash', () => {
  assert.equal(H.fmtTimes(1.2367), '1.24×');
  assert.equal(H.fmtTimes(1), '1.00×');
  assert.equal(H.fmtTimes(null), '—');
});

test('leaders gives the run time against plain PPO and success at plain PPO\'s run time', () => {
  const rows = Object.fromEntries(calcs.leaders.fn(LEADER_ROWS, COST_ROWS).map((r) => [r.group, r]));
  assert.equal(rows.maze.time_vs_ppo, 1.25); // the final-round row, never another round's
  assert.equal(rows.maze.auc_equal_time, 0.7);
  assert.equal(rows.maze.ppo_auc_equal_time, 0.0);
  assert.equal(rows.claw.time_vs_ppo, 1.1);
  assert.equal(rows.claw.ppo_auc_equal_time, 0.9);
  assert.equal(rows.arm_dense.time_vs_ppo, null); // no cost row for it
  assert.equal(rows.arm_dense.auc_equal_time, null);
});

test('leaders names the rank-1 arm of every task, even in a group flagged unscaled', () => {
  const rows = Object.fromEntries(calcs.leaders.fn(LEADER_ROWS, COST_ROWS).map((r) => [r.group, r]));
  assert.deepEqual(Object.keys(rows).sort(), ['arm_dense', 'claw', 'maze']);
  assert.equal(rows.maze.method, 'genetic');
  assert.equal(rows.maze.config, 'genetic/slope');
  assert.equal(rows.maze.auc, 0.75);
  assert.equal(rows.maze.seeds, 2);
});

test('leaders gives plain PPO, both gaps, and its seed count', () => {
  const rows = Object.fromEntries(calcs.leaders.fn(LEADER_ROWS, COST_ROWS).map((r) => [r.group, r]));
  assert.equal(rows.maze.ppo_auc, 0.0);
  assert.equal(rows.maze.ppo_seeds, 5);
  assert.equal(rows.maze.gap_vs_ppo, 0.75); // against plain PPO's own score on its seeds
  assert.equal(rows.maze.gap_same_seeds, 0.75); // paired, on the leader's seeds only
  assert.ok(Math.abs(rows.claw.gap_vs_ppo - 0.05) < 1e-12);
  assert.equal(rows.claw.gap_same_seeds, 0.04);
  assert.equal(rows.arm_dense.ppo_auc, null);
  assert.equal(rows.arm_dense.gap_vs_ppo, null);
});

test('leaders stars a leader on fewer seeds than plain PPO, or with no plain PPO to compare', () => {
  const rows = Object.fromEntries(calcs.leaders.fn(LEADER_ROWS, COST_ROWS).map((r) => [r.group, r]));
  assert.equal(rows.maze.starred, true);
  assert.equal(rows.claw.starred, false);
  assert.equal(rows.arm_dense.starred, true);
});

test('a "not tested" verdict says nothing and is never shown', () => {
  assert.equal(H.shownVerdict('not tested'), false);
  assert.equal(H.shownVerdict(null), false);
  assert.equal(H.shownVerdict('1 seed — no verdict'), false);
  assert.equal(H.shownVerdict('better'), true);
});

test('leaders puts the largest gap over plain PPO first, tasks without one last', () => {
  assert.deepEqual(calcs.leaders.fn(LEADER_ROWS, COST_ROWS).map((r) => r.group), ['maze', 'claw', 'arm_dense']);
});

test('the method-by-score grid gives the best final-round success of a pair and its runs', () => {
  const rows = [
    { arm: 'maze/genetic/slope', group: 'maze', method: 'genetic', score: 'slope', round: 2, round_name: 'Final round', iqm_auc: 0.6, seeds_ok: 2 },
    { arm: 'maze/genetic[p]/slope', group: 'maze', method: 'genetic', score: 'slope', round: 2, round_name: 'Final round', iqm_auc: 0.8, seeds_ok: 1 },
    { arm: 'maze/genetic/slope', group: 'maze', method: 'genetic', score: 'slope', round: 1, round_name: 'Round 2', iqm_auc: 0.99, seeds_ok: 3 },
    { arm: 'maze/walk/rnd', group: 'maze', method: 'walk', score: 'rnd', round: 1, round_name: 'Round 2', iqm_auc: 0.4, seeds_ok: 3 },
  ];
  state.params = { mx_group: 'maze' };
  const cells = Object.fromEntries(calcs.matrix_cells.fn(rows).map((c) => [c.method, c]));
  assert.equal(cells.genetic.best_success, 0.8); // final round only, never Round 2's 0.99
  assert.equal(cells.genetic.best_success_runs, 1);
  assert.equal(cells.walk.best_success, null); // never reached the final round
  assert.equal(cells.walk.best_success_runs, null);
});

// --- the per-task dot plot: readable names and merged copies --------------------------------------

const fr = (rank, method, score, methodKw, scoreKw, aucs) => ({
  rank, method, score, method_kw: JSON.stringify(methodKw), score_kw: JSON.stringify(scoreKw),
  aucs_iqm: JSON.stringify(aucs), arm: `t/${method}${JSON.stringify(methodKw)}/${score}${JSON.stringify(scoreKw)}`,
});

test('readableArm names the method with its settings, then the score in words', () => {
  assert.deepEqual(
    H.readableArm(fr(1, 'genetic', 'inverted', { p_task: 0.8 }, { inner: 'slope', inner_kw: { form: 'signed' } }, [])),
    { title: 'genetic, p_task 0.8', detail: 'inverted slope (signed)' },
  );
  assert.deepEqual(H.readableArm(fr(1, 'walk', 'rnd', { p_task: 0.5 }, {}, [])), { title: 'walk, p_task 0.5', detail: 'rnd' });
  assert.deepEqual(H.readableArm(fr(1, 'own_success', 'steps_to_reward', { order: 'uniform', p_task: 0.2 }, {}, [])),
    { title: 'own_success, order uniform, p_task 0.2', detail: 'steps_to_reward' });
  assert.deepEqual(H.readableArm(fr(1, 'visited', null, { p_task: 0.5 }, {}, [])), { title: 'visited, p_task 0.5', detail: 'no score' });
  assert.deepEqual(H.readableArm(fr(9, 'uniform', null, {}, {}, [])), { title: 'plain PPO', detail: 'no curriculum' });
  assert.deepEqual(H.readableArm(fr(9, 'point', null, {}, {}, [])), { title: 'point', detail: 'one fixed start' });
});

test('mergeSameRuns joins arms of one method and settings whose runs match to 3 decimals', () => {
  const rows = [
    fr(1, 'genetic', 'slope', { p_task: 0.8 }, {}, [0.92422, 0.92412]),
    fr(2, 'genetic', 'rnd', { p_task: 0.8 }, {}, [0.92412, 0.92418]), // same runs, other order
    fr(3, 'genetic', 'slope', { p_task: 0.5 }, {}, [0.92422, 0.92412]), // other settings
    fr(4, 'walk', 'slope', { p_task: 0.8 }, {}, [0.92422, 0.92412]), // other method
    fr(5, 'genetic', 'critic_loss', { p_task: 0.8 }, {}, [0.9, 0.92412]), // other runs
    fr(9, 'uniform', null, {}, {}, [0, 0]),
    fr(10, 'point', null, {}, {}, [0, 0]), // controls are never merged
  ];
  const groups = H.mergeSameRuns(rows);
  assert.deepEqual(groups.map((g) => g.rows.map((r) => r.rank)), [[1, 2], [3], [4], [5], [9], [10]]);
});

// --- time to a trained policy ----------------------------------------------------------------------

const timeArm = (group, config, fields) => ({
  group,
  round: 2,
  arm: `${group}/${config}`,
  method: config.split('/')[0].split('[')[0],
  score: config.split('/')[1] === '-' ? null : config.split('/')[1].split('[')[0],
  n_runs: 5,
  n_trained: 5,
  median_trained_s: 50,
  median_trained_steps: 7_264_556,
  median_stability: 1,
  n_reached: 5,
  n_dipped: 0,
  median_first_reach_s: 50,
  ppo_n_runs: 5,
  ppo_n_trained: 0,
  ppo_bar_median_s: 200,
  wins: 5,
  losses: 0,
  contender: 1, // SQLite result tables store booleans as 1 / 0
  confidence: 'high',
  time_saved_s: 150,
  rank: 1,
  ...fields,
});
const PPO_FIELDS = { n_trained: 0, median_trained_s: null, median_trained_steps: null, n_reached: 0, median_first_reach_s: null, wins: null, losses: null, contender: null, confidence: null, time_saved_s: null, rank: null };
const TIME_ARMS = [
  timeArm('maze', 'uniform/-', PPO_FIELDS),
  timeArm('maze', 'genetic[p_task=0.5]/rnd', {}),
  timeArm('maze', 'walk[p_task=0.5]/rnd', { rank: 2, median_trained_s: 90, time_saved_s: 110, confidence: 'medium', wins: 3, losses: 2 }),
  timeArm('maze', 'ball[p_task=0.5]/rnd', { contender: 0, confidence: null, rank: null, n_trained: 1, median_trained_s: null }),
  timeArm('claw', 'uniform/-', { ...PPO_FIELDS, n_trained: 5, median_trained_s: 47, ppo_n_trained: 5, ppo_bar_median_s: 47 }),
  timeArm('claw', 'genetic[p_task=0.8]/rnd', { contender: 0, confidence: null, rank: null, median_trained_s: 60, ppo_n_trained: 5, ppo_bar_median_s: 47 }),
  timeArm('claw', 'point/-', { contender: 0, confidence: null, rank: null, n_trained: 4, median_trained_s: 40, ppo_n_trained: 5, ppo_bar_median_s: 47 }),
  timeArm('claw', 'walk[p_task=0.5]/rnd', { contender: 0, confidence: null, rank: null, n_trained: 0, median_trained_s: null, ppo_n_trained: 5, ppo_bar_median_s: 47 }),
  { ...timeArm('maze', 'genetic[p_task=0.5]/rnd', {}), round: 1, rank: null, contender: null },
];
const VERDICTS = [
  { key: 'task.maze', section: 'task', name: 'maze', tier: 'short' },
  { key: 'task.claw', section: 'task', name: 'claw', tier: 'case' },
];

test('task_times gives each final task plain PPO, its fastest contender and the depth', () => {
  const rows = calcs.task_times.fn(TIME_ARMS, VERDICTS);
  assert.deepEqual(rows.map((r) => r.group), ['maze', 'claw']); // short before case
  const [maze, claw] = rows;
  assert.equal(maze.ppo_trained, '0 of 5');
  assert.equal(maze.ppo_time, 'never (whole run 200 s)');
  assert.equal(maze.top_config, 'genetic[p_task=0.5]/rnd');
  assert.equal(maze.saved, 'at least 150 s'); // plain PPO never trained: a lower bound
  assert.equal(maze.confidence, 'high');
  assert.equal(maze.contenders, '2 (1 high, 1 medium, 0 low)');
  assert.equal(claw.ppo_time, '47 s');
  assert.equal(claw.top_config, null);
  assert.equal(claw.contenders, 'none');
  assert.equal(claw.tier, 'case');
});

test('task_times says when plain PPO trained in some runs but its median is never', () => {
  const ramp = timeArm('ramp', 'uniform/-', { ...PPO_FIELDS, n_trained: 2, ppo_n_trained: 2, ppo_bar_median_s: 161 });
  const top = timeArm('ramp', 'genetic[p_task=0.8]/rnd', { median_trained_s: 21, ppo_n_trained: 2, ppo_bar_median_s: 161, time_saved_s: 140 });
  const [row] = calcs.task_times.fn([ramp, top], []);
  assert.equal(row.ppo_time, 'never (median: 3 of 5 runs never trained)');
  // A median saving against a plain PPO that trained in some runs misleads: say so instead.
  assert.equal(row.saved, 'mixed: see Details');
});

test('task_contenders lists plain PPO, then contenders by rank', () => {
  state.params = { task_group: 'maze' };
  const rows = calcs.task_contenders.fn(TIME_ARMS, [], []);
  assert.deepEqual(rows.map((r) => [r.place, r.config]), [
    ['plain PPO', 'uniform/-'],
    ['1', 'genetic[p_task=0.5]/rnd'],
    ['2', 'walk[p_task=0.5]/rnd'],
  ]);
  assert.equal(rows[2].wins, '3 won, 2 lost');
  assert.equal(rows[1].stability, '1.00');
  assert.equal(rows[1].steps, '7.3M');
  assert.equal(rows[0].time, 'never');
});

test('task_contenders shows the three closest arms when none beats plain PPO', () => {
  state.params = { task_group: 'claw' };
  const rows = calcs.task_contenders.fn(TIME_ARMS, [], []);
  // most runs trained first, then median time: genetic (5, 60 s), point (4), walk (0)
  assert.deepEqual(rows.map((r) => [r.place, r.config]), [
    ['plain PPO', 'uniform/-'],
    ['closest (slower)', 'genetic[p_task=0.8]/rnd'],
    ['closest (slower)', 'point/-'],
    ['closest (slower)', 'walk[p_task=0.5]/rnd'],
  ]);
});

test('combo_counts counts the tasks where a method and score beat plain PPO', () => {
  const rows = calcs.combo_counts.fn(TIME_ARMS);
  const genetic = rows.find((r) => r.method === 'genetic' && r.score === 'rnd');
  assert.deepEqual([genetic.tasks_final, genetic.tasks_won, genetic.tasks_high, genetic.where], [2, 1, 1, 'maze']);
  assert.equal(rows.find((r) => r.method === 'point').score, '-');
  assert.equal(rows[0].method, 'genetic'); // most tasks won first
});

const METHOD_PRICE = [
  { group: 'maze', round: 2, method: 'genetic', price_vs_ppo: 1.2 },
  { group: 'claw', round: 2, method: 'genetic', price_vs_ppo: 1.4 },
  { group: 'pend', round: 2, method: 'genetic', price_vs_ppo: 1.3 },
  { group: 'maze', round: 1, method: 'genetic', price_vs_ppo: 9 }, // not the final round
  { group: 'maze', round: 2, method: 'uniform', price_vs_ppo: 1 },
];

test('price_summary takes the median over tasks and its break-even share', () => {
  const [row, ...rest] = calcs.price_summary.fn(METHOD_PRICE);
  assert.equal(rest.length, 0); // plain PPO left out
  assert.deepEqual([row.method, row.tasks, row.price, row.price_low, row.price_high], ['genetic', 3, 1.3, 1.2, 1.4]);
  assert.ok(Math.abs(row.break_even - 1 / 1.3) < 1e-12);
});

const SCORE_PAIRS = [
  { method: 'genetic', control: 'inverted', control_arm: 'i1', outcome: 'score' },
  { method: 'genetic', control: 'inverted', control_arm: 'i2', outcome: 'control' },
  { method: 'genetic', control: 'random', control_arm: 'r1', outcome: 'control' },
  { method: 'genetic', control: 'random', control_arm: 'r1', outcome: 'control' },
  { method: 'genetic', control: 'random', control_arm: 'r1', outcome: 'score' },
  { method: 'walk', control: 'random', control_arm: 'r2', outcome: 'equal' },
];

test('pair_summary and random_groups count score pairs, random arms once each', () => {
  const rows = calcs.pair_summary.fn(SCORE_PAIRS);
  const inv = rows.find((r) => r.control === 'inverted' && r.method === 'genetic');
  assert.deepEqual([inv.pairs, inv.score_better, inv.control_better, inv.equal], [2, 1, 1, 0]);
  const rnd = rows.find((r) => r.control === 'random' && r.method === 'genetic');
  assert.deepEqual([rnd.pairs, rnd.score_better, rnd.control_better], [3, 1, 2]);
  assert.deepEqual({ ...calcs.random_groups.fn(SCORE_PAIRS)[0] }, { row_id: 'rg', groups: 2, above: 1, below: 0, tie: 1 });
});

test('dense_cost sorts the dense task arms against plain PPO', () => {
  const [claw] = calcs.dense_cost.fn(TIME_ARMS);
  assert.deepEqual(
    [claw.group, claw.arms, claw.faster, claw.as_often_slower, claw.fewer, claw.never, claw.ppo_time],
    ['claw', 3, 0, 1, 2, 1, '47 s'],
  );
});

test('dense_cost puts each arm in exactly one column', () => {
  const faster = timeArm('claw', 'ball[p_task=0.8]/rnd', { median_trained_s: 30, ppo_n_trained: 5, ppo_bar_median_s: 47 });
  const rows = [...TIME_ARMS, faster];
  const [claw] = calcs.dense_cost.fn(rows);
  assert.equal(claw.faster, 1);
  assert.equal(claw.faster + claw.as_often_slower + claw.fewer, claw.arms);
});

test('below_floor counts arms trained in all, some and none of their runs', () => {
  const finals = [{ arm: 'claw/walk[p_task=0.5]/rnd', round: 2, iqm_final_success: 0.6 }];
  const claw = calcs.below_floor.fn(TIME_ARMS, finals).find((r) => r.group === 'claw');
  assert.deepEqual([claw.all, claw.some, claw.none, claw.none_best_final], [1, 1, 1, 0.6]);
});

const ROUND_ROWS = [
  { round: 1, seeds: '[100, 101, 102]', seeds_ok: 3 },
  { round: 1, seeds: '[100, 101]', seeds_ok: 2 }, // dropped after 2
  { round: 1, seeds: '[100, 101, 102, 1102]', seeds_ok: 2 }, // a retry failed too
  { round: 2, seeds: '[200, 201, 202, 203, 204]', seeds_ok: 5 },
];

test('round_runs tells arms that stopped early from arms that lost a run', () => {
  const rows = calcs.round_runs.fn(ROUND_ROWS);
  assert.deepEqual([rows[1].planned, rows[1].arms, rows[1].full, rows[1].stopped, rows[1].failed], [3, 3, 1, 1, 1]);
  assert.deepEqual([rows[2].full, rows[2].stopped, rows[2].failed], [1, 0, 0]);
  assert.equal(rows[0].arms, 0);
});

// --- every field the page marks exists -------------------------------------------------------------

test('every field marked on a calc is a column the calc returns', () => {
  const samples = {
    leaders: () => calcs.leaders.fn(LEADER_ROWS, COST_ROWS),
    explorer_groups: () => {
      state.params = { ex_round: '2', ex_by: ['method'] };
      return calcs.explorer_groups.fn(ROWS);
    },
    task_times: () => calcs.task_times.fn(TIME_ARMS, VERDICTS),
    task_contenders: () => {
      state.params = { task_group: 'maze' };
      return calcs.task_contenders.fn(TIME_ARMS, [], []);
    },
    combo_counts: () => calcs.combo_counts.fn(TIME_ARMS),
    price_summary: () => calcs.price_summary.fn(METHOD_PRICE),
    pair_summary: () => calcs.pair_summary.fn(SCORE_PAIRS),
    random_groups: () => calcs.random_groups.fn(SCORE_PAIRS),
    dense_cost: () => calcs.dense_cost.fn(TIME_ARMS),
    below_floor: () => calcs.below_floor.fn(TIME_ARMS, []),
    round_runs: () => calcs.round_runs.fn(ROUND_ROWS),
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

// --- final audit: readable cells -------------------------------------------------------------------

test('readableSetting writes an inverted score and its form in words', () => {
  assert.equal(H.readableSetting('inverted[inner=critic_loss,inner_kw={form=abs_gae}]'), 'critic_loss (abs_gae), inverted');
  assert.equal(H.readableSetting('inverted[inner=rnd,inner_kw={}]'), 'rnd, inverted');
  assert.equal(H.readableSetting('slope[form=abs]'), 'slope (abs)');
  assert.equal(H.readableSetting('random'), 'random');
  assert.equal(H.readableSetting('0.2'), '0.2');
});

test('statusText names a run status in words', () => {
  assert.equal(H.statusText('ok'), 'finished');
  assert.equal(H.statusText('not_ok'), 'did not finish');
  assert.equal(H.statusText('running'), 'still running');
});

test('dense_cost gives plain PPO\'s whole run when it never trained', () => {
  const rows = [timeArm('arm_dense', 'uniform/-', { ...PPO_FIELDS, ppo_bar_median_s: 263 })];
  assert.equal(calcs.dense_cost.fn(rows)[0].ppo_time, 'never (whole run 263 s)');
});
