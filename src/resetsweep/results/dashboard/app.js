// Reset-curriculum sweep results: the page's script (a claude.ai Data-type page, one writer per
// part). index.html holds every word known when the page was written; this file draws what the
// data decides, inside elements marked data-draw, and outside them only listens and sets
// hidden, class, value, checked, style and aria attributes.
//
// Rules this file keeps:
// - Results of different rounds are never combined: every table and chart reads one round.
// - "better" / "worse" are printed as findings only where the row's `claim` is true; anything
//   else carries its evidence label (verdictText). A claim needs the final round, authoritative
//   arm statuses and a finished sweep.
// - Data reaches the page through textContent / d3 .text() only.
'use strict';

// The reader's name for round 0, 1, 2. A test pins this list to common.ROUND_NAMES.
const ROUND_NAMES = ['Round 1', 'Round 2', 'Final round'];
const FINAL_ROUND = ROUND_NAMES.length - 1;
const CONTROL_METHODS = ['uniform', 'point'];
const DECIDED = ['better', 'worse', "doesn't hurt", 'hurts'];
const MIN_SEEDS_VERDICT = 3; // analysis.MIN_SEEDS_VERDICT
const LIVE_STATUSES = ['active', 'promoted', 'final'];
const FLAG_WORDS = {
  unscaled: 'no arm beats uniform',
  anchorless: 'no uniform at this round',
  insufficient_seeds: 'fewer than 2 common seeds',
};
const NO_VERDICT = ['1 seed — no verdict', 'fewer than 3 seeds — no verdict'];
const VERDICTS = [
  ...DECIDED, 'no clear difference', 'no signal', ...NO_VERDICT, 'not tested', 'inconclusive',
];
const DASH = '—';
const MINUS = '−';
const ROWS_MAX = 300;
const HEAT_ALPHA = [0.12, 0.28, 0.48];
const DEFAULTS = {
  task_group: null, task_round: '2', task_top: '15',
  mx_group: '', mx_method: null, mx_score: null,
  q_group: '', q_round: '2', q_family: 'score_vs_random',
  ex_round: '', ex_by: ['method'], ex_group: '', ex_method: '', ex_score: '',
  ex_pick: null, ex_arm: null, cost_round: '2',
};

// --- pure helpers (also on globalThis.ResetSweepHelpers, for the node tests) ----------------------

const isNum = (x) => typeof x === 'number' && Number.isFinite(x);

/** Interquartile mean as resetsweep.sweep.stats.iqm: sort, drop floor(n/4) values from each
 *  end, average the rest. null for no values. The input is not changed. */
function iqm(values) {
  const n = values.length;
  if (n === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const kept = sorted.slice(Math.floor(0.25 * n), Math.ceil(0.75 * n));
  return kept.reduce((sum, v) => sum + v, 0) / kept.length;
}

/** Median; null for no values. */
function median(values) {
  const n = values.length;
  if (n === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return n % 2 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
}

function fixed(x, digits) {
  if (!isNum(x)) return DASH;
  const text = Math.abs(x).toFixed(digits);
  return x < 0 && Number(text) !== 0 ? MINUS + text : text;
}

/** An AUC or success value (0 to 1) with 3 decimals: 0.41249 -> "0.412". A negative value
 *  takes a real minus sign; null, undefined and NaN give "—". */
const fmtAuc = (x) => fixed(x, 3);

/** A difference with its sign and 3 decimals: "+0.123", "−0.123", "0.000"; "—" for none. */
function fmtSigned(x) {
  const text = fixed(x, 3);
  return isNum(x) && x > 0 && Number(text) !== 0 ? `+${text}` : text;
}

/** A share (0 to 1) as a whole percent: 0.4149 -> "41%". A share under 1% that is not 0
 *  keeps one decimal ("0.4%"); "—" for none. */
function fmtPct(x) {
  if (!isNum(x)) return DASH;
  const pct = x * 100;
  return `${fixed(pct, pct !== 0 && Math.abs(pct) < 1 ? 1 : 0)}%`;
}

/** A p-value with 3 decimals, "<0.001" below that; "—" for none. */
function fmtP(p) {
  if (!isNum(p)) return DASH;
  return p < 0.001 ? '<0.001' : p.toFixed(3);
}

const fmtInt = (x) => (isNum(x) ? Math.round(x).toLocaleString('en-US') : DASH);
const fmtUsd = (x) => (isNum(x) ? `$${x.toFixed(2)}` : DASH);
const fmtHours = (s) => (isNum(s) ? `${(s / 3600).toFixed(1)} h` : DASH);
const fmtSeconds = (s) => (isNum(s) ? `${fmtInt(s)} s` : DASH);

/** A large count in short form: 72645561 -> "72.6M". Sources keeps the exact value. */
function fmtCompact(x) {
  if (!isNum(x)) return DASH;
  return new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 }).format(x);
}

/** A cell that holds a JSON list (the datasets store lists as JSON text), as an array. */
function jsonList(value) {
  if (Array.isArray(value)) return value;
  if (typeof value !== 'string' || value === '') return [];
  try {
    const parsed = JSON.parse(value);
    return Array.isArray(parsed) ? parsed : [];
  } catch (error) {
    if (error instanceof SyntaxError) return [];
    throw error;
  }
}

/** What the page prints for a verdict. A decided verdict ("better", "worse", "doesn't hurt",
 *  "hurts") is printed bare only when `claim` is the boolean true; otherwise it carries the
 *  reason it is no finding: "(suggestive)" for Round 2, "(descriptive)" for Round 1,
 *  "(provisional)" for a final-round verdict whose arm statuses are still inferred, and, under
 *  authoritative statuses, "(not a finding: arm not live)" for a paired contrast one of whose
 *  arms the sweep dropped (`live` false), else ": provisional (sweep unfinished)" unless
 *  `sweepFinished` is the boolean true. Every other verdict is printed as it is; none (a
 *  control, or a group without uniform) is "—". Throws on an unknown one. */
function verdictText(verdict, claim, evidence, statuses, live, sweepFinished) {
  if (verdict === null || verdict === undefined) return DASH;
  if (!VERDICTS.includes(verdict)) throw new Error(`unknown verdict: ${verdict}`);
  if (!DECIDED.includes(verdict) || claim === true) return verdict;
  if (evidence === 'suggestive' || evidence === 'descriptive') return `${verdict} (${evidence})`;
  if (statuses !== 'authoritative') return `${verdict} (provisional)`;
  if (live === false) return `${verdict} (not a finding: arm not live)`;
  if (sweepFinished !== true) return `${verdict}: provisional (sweep unfinished)`;
  return `${verdict} (not a finding)`;
}

/** Whether both arms of a paired-contrast row are still live in the sweep (the statuses of
 *  scheduler.LIVE_STATUSES); true for a row that is not a contrast. */
function liveArms(row) {
  if (!('a_status' in row)) return true;
  return LIVE_STATUSES.includes(row.a_status) && LIVE_STATUSES.includes(row.b_status);
}

/** A group's flags (a JSON list cell) in plain words, joined by "; "; "—" for none. Throws
 *  on a flag this page has no words for. */
function flagsText(value) {
  const flags = jsonList(value);
  const unknown = flags.find((f) => !(f in FLAG_WORDS));
  if (unknown !== undefined) throw new Error(`unknown group flag: ${unknown}`);
  return flags.map((f) => FLAG_WORDS[f]).join('; ') || DASH;
}

/** False for a group where no arm can be called best: no arm beats uniform (every arm may be
 *  tied with it, often at zero), or the group has no uniform to compare with. */
function hasBestArm(row) {
  const flags = jsonList(row.group_flags);
  return !flags.includes('unscaled') && !flags.includes('anchorless');
}

/** The evidence behind a row, in the reader's words: the page's copy of common.evidence_words
 *  (a test pins the two for every combination). "descriptive" and "suggestive" for Round 1 and
 *  Round 2. A final-round row with no verdict compared nothing and gets ''; with one it is
 *  "provisional (statuses inferred)", "provisional (sweep unfinished)" unless `sweepFinished`
 *  is the boolean true, "too few seeds for a finding" below 3 compared seeds, and otherwise
 *  "can support a finding". '' for no evidence level; throws on an unknown one. */
function evidenceText(evidence, statuses, sweepFinished, verdict, k) {
  if (evidence === null || evidence === undefined) return '';
  if (evidence === 'descriptive' || evidence === 'suggestive') return evidence;
  if (evidence !== 'claim') throw new Error(`unknown evidence level: ${evidence}`);
  if (verdict === null || verdict === undefined) return '';
  if (statuses !== 'authoritative') return 'provisional (statuses inferred)';
  if (sweepFinished !== true) return 'provisional (sweep unfinished)';
  if (typeof k !== 'number' || k < MIN_SEEDS_VERDICT) return 'too few seeds for a finding';
  return 'can support a finding';
}

/** The value when it is a run page of the sweep's W&B deployment
 *  (https://forge.coreweave.com/wandb/<entity>/<project>/runs/<id>), else null: the page
 *  links to nothing else. */
function wandbRunUrl(value) {
  const part = '[A-Za-z0-9_.%-]+';
  const page = new RegExp(`^https://forge\\.coreweave\\.com/wandb/${part}/${part}/runs/${part}$`);
  return typeof value === 'string' && page.test(value) ? value : null;
}

/** The index of the value in the ascending list `steps` that is closest to `x`. */
function nearestIndex(steps, x) {
  let best = 0;
  for (let i = 1; i < steps.length; i += 1) {
    if (Math.abs(steps[i] - x) < Math.abs(steps[best] - x)) best = i;
  }
  return best;
}

/** The line under a table that shows only its first rows. */
function cappedText(shown, total) {
  return `Showing the first ${fmtInt(shown)} of ${fmtInt(total)} — use the filters above or the explorer to narrow it.`;
}

/** The arms of ONE round, grouped by the columns in `keys` (none = one group of all arms).
 *  `rows` are arm_rounds rows; rows of other rounds are ignored. Throws without a round:
 *  rounds have different training budgets and are never combined. Per group: `n_arms`;
 *  `n_scored`, the arms with a normalised score, and the IQM and median of those scores;
 *  the verdicts against uniform, counted so they add up to `n_arms` (`n_better` / `n_worse`
 *  only where the row is a claim, else `*_unconfirmed`); and the arm with the highest
 *  normalised score. Groups are sorted by their key. */
function groupArms(rows, keys, round) {
  if (round === undefined || round === null || round === '' || !Number.isInteger(Number(round))) {
    throw new Error('groupArms needs a round: results of different rounds are never combined');
  }
  const at = Number(round);
  const groups = new Map();
  for (const row of rows) {
    if (row.round !== at) continue;
    const values = keys.map((k) => row[k] ?? '-');
    const groupKey = keys.length ? values.join(' · ') : 'all arms';
    if (!groups.has(groupKey)) groups.set(groupKey, { values, rows: [] });
    groups.get(groupKey).rows.push(row);
  }
  return [...groups.entries()]
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    .map(([groupKey, { values, rows: members }], i) => {
      const out = { row_id: `g${i}`, group_key: groupKey };
      keys.forEach((k, j) => { out[k] = values[j]; });
      const scored = members.filter((r) => isNum(r.normalised));
      const count = (test) => members.filter(test).length;
      const best = scored.reduce(
        (top, r) => (top === null || r.normalised > top.normalised
          || (r.normalised === top.normalised && r.arm < top.arm) ? r : top),
        null,
      );
      const known = (r) => r.verdict === null || r.verdict === undefined
        || VERDICTS.includes(r.verdict);
      const unknown = members.find((r) => !known(r));
      if (unknown) throw new Error(`unknown verdict: ${unknown.verdict}`);
      return Object.assign(out, {
        round: at,
        round_name: members[0].round_name,
        n_arms: members.length,
        n_scored: scored.length,
        iqm_normalised: iqm(scored.map((r) => r.normalised)),
        median_normalised: median(scored.map((r) => r.normalised)),
        n_better: count((r) => r.verdict === 'better' && r.claim === true),
        n_better_unconfirmed: count((r) => r.verdict === 'better' && r.claim !== true),
        n_worse: count((r) => r.verdict === 'worse' && r.claim === true),
        n_worse_unconfirmed: count((r) => r.verdict === 'worse' && r.claim !== true),
        n_no_clear_difference: count((r) => r.verdict === 'no clear difference'),
        n_no_signal: count((r) => r.verdict === 'no signal'),
        n_no_verdict: count((r) => NO_VERDICT.includes(r.verdict)),
        n_not_compared: count((r) => r.verdict === null || r.verdict === undefined
          || ['not tested', 'inconclusive', "doesn't hurt", 'hurts'].includes(r.verdict)),
        best_arm: best ? best.arm : null,
        best_normalised: best ? best.normalised : null,
      });
    });
}

/** A label split into the name of its settings-free part and the rest: "a[x=1]" -> ["a", "[x=1]"]. */
function splitLabel(label, name) {
  const text = String(label);
  if (name && text.startsWith(name)) return [name, text.slice(name.length)];
  const cut = text.indexOf('[');
  return cut < 0 ? [text, ''] : [text.slice(0, cut), text.slice(cut)];
}

/** The parts of an arm's name, each with the glossary key its name links to (null for
 *  settings and separators): the task of `group`, then the method and the score of `config`
 *  ("method[...]/score[...]"; the score label is "-" when the method takes none). A row
 *  without `group`, or without `config`, gives the parts it has. */
function nameParts(row) {
  const parts = [];
  const add = (label, kind, name) => {
    const [head, rest] = splitLabel(label, name);
    parts.push({ text: head, key: `${kind}:${head}` });
    if (rest) parts.push({ text: rest, key: null });
  };
  if (row.group) add(row.group, 'task', null);
  if (row.config) {
    const cut = String(row.config).indexOf('/');
    const methodLabel = cut < 0 ? String(row.config) : String(row.config).slice(0, cut);
    const scoreLabel = cut < 0 ? '-' : String(row.config).slice(cut + 1);
    if (parts.length) parts.push({ text: ' / ', key: null });
    add(methodLabel, 'method', row.method);
    if (row.score && scoreLabel !== '-') {
      parts.push({ text: ' / ', key: null });
      add(scoreLabel, 'score', row.score);
    }
  }
  return parts;
}

/** The rows a leaderboard plot shows: the `top` best by rank ("all" = every arm) and, always,
 *  the controls (uniform, point); in rank order. */
function forestRows(rows, top) {
  const limit = top === 'all' ? Infinity : Number(top);
  return rows
    .filter((r) => r.rank <= limit || CONTROL_METHODS.includes(r.method))
    .sort((a, b) => a.rank - b.rank);
}

/** The task group the Task view opens on before a choice: one that ran from Round 1 (not a
 *  final-round-only check), whose final round has an arm above uniform, with the most
 *  final-round arms (ties: by name), so the first view has a leaderboard worth reading. `board` is the final-round
 *  leaderboard. The same rule is written out in the task_board calc, where readers see it. */
const firstGroup = (rows, board = []) => {
  const above = new Set(board.filter((r) => r.raw_diff_vs_uniform > 0).map((r) => r.group));
  return [...rows].sort((a, b) => ((b.arms_r0 > 0) - (a.arms_r0 > 0)) || (above.has(b.group) - above.has(a.group))
    || ((b.arms_r2 ?? 0) - (a.arms_r2 ?? 0)) || (a.group < b.group ? -1 : a.group > b.group ? 1 : 0))[0]?.group ?? null;
};
const pick = (params, name) => {
  const value = params[name];
  return value === undefined || value === null ? DEFAULTS[name] : value;
};
/** The explorer's group-by columns: a list, or "none" when every box is unticked. */
const byKeys = (value) => (value === 'none' ? [] : Array.isArray(value) ? value : [value]);

globalThis.ResetSweepHelpers = {
  ROUND_NAMES, VERDICTS, iqm, median, fmtAuc, fmtSigned, fmtPct, fmtP, fmtCompact, jsonList,
  verdictText, liveArms, flagsText, hasBestArm, evidenceText, wandbRunUrl, nearestIndex,
  cappedText, groupArms, nameParts, forestRows,
};

// --- values worked out from the datasets (readers see each formula in Sources) -------------------

dash.calc('headline', {
  title: 'Task groups with a finding',
  description: 'Of the task groups on the final-round leaderboard: how many have an arm that is better than uniform as a finding, how many more have one that looks better but is not a finding yet, how many have a front-runner (a rank-1 arm in a group where some arm beats uniform), and how many of those front-runners rest on a single seed.',
  inputs: ['leaderboard_r2'],
  fn: (leaderboard_r2) => {
    const groups = new Map();
    for (const row of leaderboard_r2) {
      const seen = groups.get(row.group) ?? { finding: false, unconfirmed: false, leader: false, oneSeed: false };
      if (row.verdict === 'better' && row.claim === true) seen.finding = true;
      if (row.verdict === 'better' && row.claim !== true) seen.unconfirmed = true;
      // A front-runner: the rank-1 arm of a group where some arm beats uniform and uniform ran.
      const flags = JSON.parse(row.group_flags || '[]');
      if (row.rank === 1 && !flags.includes('unscaled') && !flags.includes('anchorless')) {
        seen.leader = true;
        seen.oneSeed = (row.n_iqm ?? 0) < 2;
      }
      groups.set(row.group, seen);
    }
    const all = [...groups.values()];
    return [{
      row_id: 'h0',
      groups: all.length,
      groups_with_finding: all.filter((g) => g.finding).length,
      groups_with_unconfirmed: all.filter((g) => !g.finding && g.unconfirmed).length,
      groups_with_leader: all.filter((g) => g.leader).length,
      leaders_one_seed: all.filter((g) => g.leader && g.oneSeed).length,
    }];
  },
});

dash.calc('counts', {
  title: 'How many methods, scores and task groups ran',
  description: 'Distinct methods, scores (a method without a score counts for none) and task groups among all arms in the snapshot, any round.',
  inputs: ['arm_rounds'],
  fn: (arm_rounds) => [{
    row_id: 'c0',
    methods: new Set(arm_rounds.map((r) => r.method)).size,
    scores: new Set(arm_rounds.map((r) => r.score).filter((s) => s !== null && s !== undefined)).size,
    groups: new Set(arm_rounds.map((r) => r.group)).size,
  }],
});

dash.calc('evidence_summary', {
  title: 'How far the evidence has got',
  description: 'Of the task groups on the final-round leaderboard, how many compare their arms on 3 or more common seeds (n_iqm), and the final round\'s runs per arm (runs_final_round / arms_final_round from the snapshot).',
  inputs: ['leaderboard_r2', 'snapshot'],
  fn: (leaderboard_r2, snapshot) => {
    const seeds = new Map();
    for (const row of leaderboard_r2) seeds.set(row.group, Math.max(seeds.get(row.group) ?? 0, row.n_iqm ?? 0));
    const snap = snapshot[0] ?? {};
    return [{
      row_id: 'e0',
      groups: seeds.size,
      groups_ready: [...seeds.values()].filter((k) => k >= 3).length,
      runs_per_arm: snap.arms_final_round ? snap.runs_final_round / snap.arms_final_round : null,
    }];
  },
});

dash.calc('help_summary', {
  title: 'Where only a curriculum succeeded',
  description: 'Final round, per task group: groups where uniform\'s AUC (iqm_k) is 0; of those, groups where some non-control arm has AUC above 0; and groups where no arm, controls included, has AUC above 0.',
  inputs: ['leaderboard_r2'],
  fn: (leaderboard_r2) => {
    const groups = new Map();
    for (const row of leaderboard_r2) {
      const g = groups.get(row.group) ?? { uniform: null, curriculum: 0, any: 0 };
      if (row.method === 'uniform') g.uniform = row.iqm_k;
      else if (row.method !== 'point') g.curriculum = Math.max(g.curriculum, row.iqm_k ?? 0);
      g.any = Math.max(g.any, row.iqm_k ?? 0);
      groups.set(row.group, g);
    }
    const named = [...groups.entries()].filter(([, g]) => g.uniform !== null).sort(([a], [b]) => (a < b ? -1 : 1));
    const zero = named.filter(([, g]) => g.uniform === 0);
    const curriculumOnly = zero.filter(([, g]) => g.curriculum > 0).map(([name]) => name);
    const none = named.filter(([, g]) => g.any === 0).map(([name]) => name);
    return [{
      row_id: 'h0',
      groups: named.length,
      uniform_zero: zero.length,
      curriculum_only: curriculumOnly.length,
      curriculum_only_groups: curriculumOnly.join(', ') || 'none',
      none_learned: none.length,
      none_learned_groups: none.join(', ') || 'none',
    }];
  },
});

dash.calc('score_summary', {
  title: 'Score against the random score, by round',
  description: 'Rows of the score_vs_random comparisons per round: how many pairs, how many were tested (verdict other than "not tested"), and the count of each verdict.',
  inputs: ['contrasts'],
  fn: (contrasts) => [0, 1, 2].map((round) => {
    const rows = contrasts.filter((r) => r.family === 'score_vs_random' && r.round === round);
    const count = (v) => rows.filter((r) => r.verdict === v).length;
    return {
      row_id: `s${round}`,
      round,
      round_name: ['Round 1', 'Round 2', 'Final round'][round],
      pairs: rows.length,
      tested: rows.filter((r) => r.verdict !== 'not tested').length,
      better: count('better'),
      worse: count('worse'),
      no_clear_difference: count('no clear difference'),
      no_signal: count('no signal'),
    };
  }),
});

dash.calc('trap_summary', {
  title: 'Trap against its escapable twin',
  description: 'Final round, configurations run on both maze_trap and maze_trap_twin: how many, and on how many each maze has an IQM AUC above 0.',
  inputs: ['diagnostics'],
  fn: (diagnostics) => {
    const rows = diagnostics.filter((r) => r.kind === 'trap_vs_twin' && r.round === 2);
    return [{
      row_id: 't0',
      configs: rows.length,
      twin_learned: rows.filter((r) => r.twin_iqm_auc > 0).length,
      trap_learned: rows.filter((r) => r.trap_iqm_auc > 0).length,
    }];
  },
});

dash.calc('dense_summary', {
  title: 'Curricula on the dense-reward checks',
  description: 'Final round: finalist arms on the dense tasks, how many had a verdict other than "not tested", the margin used, and uniform\'s own AUC on each dense task group.',
  inputs: ['dense_check', 'leaderboard_r2'],
  fn: (dense_check, leaderboard_r2) => {
    const rows = dense_check.filter((r) => r.round === 2);
    const groups = [...new Set(rows.map((r) => r.group))].sort();
    const uniform = groups.map((g) => {
      const u = leaderboard_r2.find((r) => r.group === g && r.method === 'uniform');
      return `${g} ${u && typeof u.iqm_k === 'number' ? u.iqm_k.toFixed(2) : '—'}`;
    });
    return [{
      row_id: 'd0',
      arms: rows.length,
      tested: rows.filter((r) => r.verdict !== 'not tested').length,
      margin_abs: rows.length ? Math.abs(rows[0].margin) : null,
      uniform_aucs: uniform.join(', ') || 'none',
    }];
  },
});

dash.calc('pruning_summary', {
  title: 'Round 1 leader against the final front-runner',
  description: 'Task groups where both the Round 1 leader and the final-round leader can be named (leader_same is true or false), and how many of those have the same arm.',
  inputs: ['pruning_audit'],
  fn: (pruning_audit) => [{
    row_id: 'p0',
    comparable: pruning_audit.filter((r) => r.leader_same === true || r.leader_same === false).length,
    same: pruning_audit.filter((r) => r.leader_same === true).length,
  }],
});

dash.calc('task_board', {
  title: 'Leaderboard of the chosen task group and round',
  description: 'The rows of one round\'s leaderboard for the task group chosen in the Task view (before a choice: a group that ran from Round 1, with an arm above uniform in the final round and the most final-round arms). Nothing is recomputed: the rows are picked, not changed.',
  inputs: ['leaderboard_r0', 'leaderboard_r1', 'leaderboard_r2', 'funnel'],
  fn: (leaderboard_r0, leaderboard_r1, leaderboard_r2, funnel) => {
    const params = dash.params();
    const round = Number(params.task_round ?? 2);
    // No group chosen yet: prefer groups that ran from Round 1, then those whose final round
    // has an arm above uniform, then the most final-round arms (ties: by name).
    const above = new Set(leaderboard_r2.filter((r) => r.raw_diff_vs_uniform > 0).map((r) => r.group));
    const opening = [...funnel].sort((a, b) => ((b.arms_r0 > 0) - (a.arms_r0 > 0)) || (above.has(b.group) - above.has(a.group))
      || ((b.arms_r2 ?? 0) - (a.arms_r2 ?? 0)) || (a.group < b.group ? -1 : a.group > b.group ? 1 : 0))[0];
    const group = params.task_group ?? opening?.group;
    return [leaderboard_r0, leaderboard_r1, leaderboard_r2][round].filter((r) => r.group === group);
  },
});

dash.calc('matrix_cells', {
  title: 'Method by score: how far each pair got',
  description: 'Per method and score, over the arms of the chosen task group (or of all groups): the furthest round any of them ran in, how many arms and task groups, in how many groups the pair ran in the final round, and, for one task group only, the best final-round normalised score among its arms with `k`, the seeds that arm was compared with uniform on. `evidence`, `statuses` and `sweep_finished` are the evidence level of the furthest round, as the leaderboard of that round states it, with the verdict (`evidence_verdict`) and compared seeds (`evidence_k`) of the first arm there that was compared with uniform.',
  inputs: ['arm_rounds'],
  fn: (arm_rounds) => {
    const group = dash.params().mx_group || '';
    const final = 2;
    const cells = new Map();
    for (const row of arm_rounds) {
      if (group && row.group !== group) continue;
      const score = row.score ?? '-';
      const key = `${row.method} | ${score}`;
      if (!cells.has(key)) {
        cells.set(key, {
          method: row.method, score, arms: new Set(), groups: new Set(), finalGroups: new Set(),
          finalArms: 0, furthest: -1, furthestName: null, best: null, k: null,
          evidence: null, statuses: null, evidenceVerdict: null, evidenceK: null, sweepFinished: null,
        });
      }
      const cell = cells.get(key);
      cell.arms.add(row.arm);
      cell.groups.add(row.group);
      if (row.round > cell.furthest) {
        cell.furthest = row.round;
        cell.furthestName = row.round_name;
        cell.evidence = null;
        cell.statuses = null;
        cell.evidenceVerdict = null;
      }
      // The first arm at the furthest round that is on its leaderboard, or, when there is
      // one, the first that was compared with uniform (it has a verdict).
      const compared = row.verdict !== null && row.verdict !== undefined;
      if (row.round === cell.furthest && row.evidence
          && (cell.evidence === null || (cell.evidenceVerdict === null && compared))) {
        cell.evidence = row.evidence;
        cell.statuses = row.statuses;
        cell.evidenceVerdict = compared ? row.verdict : null;
        cell.evidenceK = row.k ?? null;
        cell.sweepFinished = row.sweep_finished ?? null;
      }
      if (row.round === final) {
        cell.finalGroups.add(row.group);
        cell.finalArms += 1;
        const value = row.normalised;
        if (group && typeof value === 'number' && (cell.best === null || value > cell.best)) {
          cell.best = value;
          cell.k = row.k;
        }
      }
    }
    return [...cells.values()].map((cell, i) => ({
      row_id: `m${i}`,
      scope: group || 'all task groups',
      method: cell.method,
      score: cell.score,
      n_arms: cell.arms.size,
      n_groups: cell.groups.size,
      n_groups_final: cell.finalGroups.size,
      n_final_arms: cell.finalArms,
      furthest_round: cell.furthest,
      furthest_round_name: cell.furthestName,
      best_normalised: cell.best,
      k: cell.k,
      evidence: cell.evidence,
      statuses: cell.statuses,
      evidence_verdict: cell.evidenceVerdict,
      evidence_k: cell.evidenceK,
      sweep_finished: cell.sweepFinished,
    }));
  },
});

dash.calc('explorer_groups', {
  title: 'Arms grouped in the explorer',
  description: 'The arms of the chosen round that pass the explorer\'s filters, grouped by the ticked columns. Per group: the number of arms, the IQM (mean of the middle half) and the median of their normalised scores, their verdicts against uniform counted so they add up to the number of arms, and the arm with the highest normalised score. Empty until a round is chosen; no interval is computed.',
  inputs: ['arm_rounds'],
  fn: (arm_rounds) => {
    const params = dash.params();
    const round = params.ex_round;
    if (round === undefined || round === null || round === '') return [];
    const rows = arm_rounds.filter((r) => (!params.ex_group || r.group === params.ex_group)
      && (!params.ex_method || r.method === params.ex_method)
      && (!params.ex_score || (r.score ?? '-') === params.ex_score));
    return groupArms(rows, byKeys(params.ex_by ?? ['method']), round);
  },
});

dash.calc('cost_shares', {
  title: 'Share of env steps not spent training',
  description: 'Per method and per score: env steps charged for walks, screening and scouting, divided by all env steps charged to the runs.',
  inputs: ['cost'],
  fn: (cost) => cost
    .filter((r) => r.kind === 'method' || r.kind === 'score')
    .map((r) => ({
      row_id: r.row_id,
      kind: r.kind,
      key: r.key,
      extra_step_share: r.env_steps_total > 0
        ? (r.env_steps_walk + r.env_steps_screen + r.env_steps_scout) / r.env_steps_total
        : null,
    })),
});

dash.calc('health_by_method', {
  title: 'PPO health by method, one round',
  description: 'Per method, over the ok sweep runs of the chosen round: the median of the last logged approximate KL, clip fraction and explained variance (over the runs that have them) and the median env steps per second.',
  inputs: ['runs'],
  fn: (runs) => {
    const round = Number(dash.params().cost_round ?? 2);
    const mid = (values) => {
      const found = values.filter((v) => typeof v === 'number').sort((a, b) => a - b);
      const n = found.length;
      if (n === 0) return null;
      return n % 2 ? found[(n - 1) / 2] : (found[n / 2 - 1] + found[n / 2]) / 2;
    };
    const methods = new Map();
    for (const run of runs) {
      if (run.kind !== 'sweep' || run.status !== 'ok' || run.round !== round) continue;
      if (!methods.has(run.method)) methods.set(run.method, []);
      methods.get(run.method).push(run);
    }
    return [...methods.entries()].sort(([a], [b]) => (a < b ? -1 : 1)).map(([method, rows], i) => ({
      row_id: `p${i}`,
      method,
      round,
      round_name: rows[0].round_name,
      n_runs: rows.length,
      n_with_health: rows.filter((r) => typeof r.ppo_approx_kl === 'number').length,
      approx_kl_median: mid(rows.map((r) => r.ppo_approx_kl)),
      clip_frac_median: mid(rows.map((r) => r.ppo_clip_frac)),
      explained_var_median: mid(rows.map((r) => r.ppo_explained_var)),
      steps_per_s_median: mid(rows.map((r) => r.steps_per_s)),
    }));
  },
});

// --- page state: tabs, filters, banner ------------------------------------------------------------

const param = (name) => pick(dash.params(), name);
let currentTab = 'summary';

function showTab(name, link) {
  const sections = [...document.querySelectorAll('.rs-section')];
  if (!sections.some((s) => s.id === name)) return false;
  sections.forEach((s) => { s.hidden = s.id !== name; });
  document.querySelectorAll('.rs-tab').forEach((tab) => {
    const on = tab.dataset.tab === name;
    tab.classList.toggle('rs-tab-on', on);
    if (on) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  });
  currentTab = name;
  if (link) {
    dash.setLink(name);
    // Opened from further down the page: bring the new section's start into view under the
    // sticky tabs instead of leaving the reader partway down it.
    const tabs = document.getElementById('tabs');
    const section = document.getElementById(name);
    if (tabs && section && tabs.getBoundingClientRect().top <= 1) section.scrollIntoView({ block: 'start' });
  }
  return true;
}

const glossaryId = (key) => `g-${String(key).replace(/[^A-Za-z0-9_]+/g, '-')}`;
// The entry a glossary link asked for: {key} or {title}. It stays marked through redraws;
// `scrolled` makes the page move to it once.
let glossaryTarget = null;

function focusGlossary() {
  if (!glossaryTarget) return;
  const entries = [...document.querySelectorAll('.rs-gloss-entry, .rs-entry')];
  const found = entries.find((e) => (glossaryTarget.key
    ? e.id === glossaryId(glossaryTarget.key)
    : e.dataset.title === glossaryTarget.title));
  if (!found) return;
  entries.forEach((e) => e.classList.toggle('rs-gloss-hit', e === found));
  if (found.tagName === 'DETAILS') found.open = true;
  if (!glossaryTarget.scrolled) found.scrollIntoView({ block: 'center' });
  glossaryTarget.scrolled = true;
}

function setHidden(selector, hidden) {
  document.querySelectorAll(selector).forEach((el) => { el.hidden = hidden; });
}

const RESETS = {
  ex_round: { ex_pick: null, ex_arm: null },
  ex_group: { ex_pick: null, ex_arm: null },
  ex_method: { ex_pick: null, ex_arm: null },
  ex_score: { ex_pick: null, ex_arm: null },
  ex_by: { ex_pick: null, ex_arm: null },
  mx_group: { mx_method: null, mx_score: null },
};

document.addEventListener('click', (event) => {
  const target = event.target.closest('[data-tab], [data-g], [data-gt], [data-set]');
  if (!target) return;
  if (target.dataset.tab) {
    showTab(target.dataset.tab, true);
  } else if (target.dataset.set) {
    dash.setParams(JSON.parse(target.dataset.set));
  } else {
    event.preventDefault();
    glossaryTarget = target.dataset.g ? { key: target.dataset.g } : { title: target.dataset.gt };
    // Methods, scores and tasks are explained on What was tested; everything else in Reference.
    showTab(/^(method|score|task):/.test(target.dataset.g ?? '') ? 'tested' : 'reference', true);
    focusGlossary();
  }
});

document.addEventListener('change', (event) => {
  const el = event.target;
  if (el.matches('select[data-param]')) {
    const name = el.dataset.param;
    dash.setParams({ ...RESETS[name], [name]: el.value === '' ? null : el.value });
  } else if (el.matches('input[data-param-list]')) {
    const name = el.dataset.paramList;
    const ticked = [...document.querySelectorAll(`input[data-param-list="${name}"]`)]
      .filter((box) => box.checked).map((box) => box.value);
    dash.setParams({ ...RESETS[name], [name]: ticked.length ? ticked : 'none' });
  }
});

window.addEventListener('beforeprint', () => {
  // Every section prints, each on a page of its own (index.html, @media print).
  document.querySelectorAll('.rs-section').forEach((s) => { s.hidden = false; });
});
window.addEventListener('afterprint', () => { showTab(currentTab, false); });

dash.onData(() => {
  // The provisional banner is stored visible and stays up unless the snapshot itself proves
  // otherwise: hidden only when the sweep finished AND the statuses are authoritative, and
  // each of its two reasons only when its own flag is true. Loading, a failed load, no row
  // or a value that is not a boolean all leave it showing.
  const snapshot = dash.data('snapshot');
  const s = snapshot.status === 'ok' && snapshot.data.length ? snapshot.data[0] : {};
  const [finished, authoritative] = [s.sweep_finished === true, s.statuses_authoritative === true];
  setHidden('#provisional-banner', finished && authoritative);
  const headline = dash.data('headline');
  const findings = headline.status === 'ok' && headline.data.length ? headline.data[0].groups_with_finding : 0;
  setHidden('#lede-findings', !(findings > 0));
  setHidden('#lede-none', findings > 0);
  setHidden('#banner-unfinished', finished);
  setHidden('#banner-inferred', authoritative);
  document.querySelectorAll('select[data-param]:not([data-draw])').forEach((sel) => {
    if (document.activeElement !== sel) sel.value = String(param(sel.dataset.param) ?? '');
  });
  document.querySelectorAll('input[data-param-list]').forEach((box) => {
    box.checked = byKeys(param(box.dataset.paramList)).includes(box.value);
  });
  document.querySelectorAll('[data-evidence]').forEach((el) => {
    el.hidden = el.dataset.evidence !== String(param('task_round'));
  });
  setHidden('#explorer-need-round', param('ex_round') !== '');
  document.querySelectorAll('[data-swatch]').forEach((el) => {
    const which = el.dataset.swatch;
    el.style.background = which === 'muted' ? 'var(--cds-chart-muted)' : dash.colors[Number(which)];
    if (el.dataset.heat) el.style.opacity = String(HEAT_ALPHA[Number(el.dataset.heat)]);
  });
});

if (location.hash.length > 1) showTab(location.hash.slice(1), false);

// --- drawing helpers ------------------------------------------------------------------------------

function message(el, text) {
  const p = document.createElement('p');
  p.className = 'rs-msg';
  p.textContent = text;
  el.replaceChildren(p);
}

/** False (after writing the placeholder or the failure in the element's own place) unless
 *  every source is loaded. While one is loading the element keeps its skeleton. */
function ready(el, ...sources) {
  const statuses = sources.map((id) => dash.data(id).status);
  if (statuses.includes('loading')) return false;
  el.classList.remove('dash-skeleton');
  if (statuses.every((s) => s === 'ok')) return true;
  message(el, statuses.includes('error') ? 'This part did not load.' : DASH);
  return false;
}

function glossaryLink(text, target) {
  const a = document.createElement('a');
  a.className = 'rs-g';
  a.href = '#glossary';
  if (target.key) a.dataset.g = target.key;
  else a.dataset.gt = target.title;
  a.textContent = text;
  return a;
}


/** Settings as a reader reads them: "[a=1,b=2]" -> "a=1, b=2". */
const settingsText = (text) => text.replace(/^\[|\]$/g, '').replace(/,(?=\S)/g, ', ');

/** An arm's name as chips: the method (filled) and the score (outlined), each followed by its
 *  settings in quiet type; a task name in medium weight with its settings muted. */
function appendArm(el, parts) {
  const box = document.createElement('span');
  box.className = 'rs-arm';
  let last = null;
  for (const part of parts) {
    if (part.key) {
      const kind = part.key.slice(0, part.key.indexOf(':'));
      const chip = document.createElement('span');
      chip.className = kind === 'method' ? 'rs-chip rs-chip-m' : kind === 'score' ? 'rs-chip rs-chip-s' : 'rs-task';
      chip.append(glossaryLink(part.text, { key: part.key }));
      box.append(chip);
      last = kind;
    } else if (part.text.trim() !== '/') {
      const kw = document.createElement('span');
      kw.className = last === 'task' ? 'rs-task-kw' : 'rs-kw';
      kw.textContent = settingsText(part.text);
      box.append(kw);
    }
  }
  el.append(box);
}

const armText = (row) => nameParts(row).map((p) => p.text).join('');
const configText = (row) => nameParts({ ...row, group: null }).map((p) => p.text).join('');
const seedsText = (n) => `${fmtInt(n)} ${n === 1 ? 'seed' : 'seeds'}`;

function fmtDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : d3.utcFormat('%Y-%m-%d %H:%M UTC')(date);
}

const TEXT_FORMATS = {
  text: (v) => (v === null || v === undefined || v === '' ? DASH : String(v)),
  int: fmtInt,
  auc: fmtAuc,
  signed: fmtSigned,
  pct: fmtPct,
  p: fmtP,
  num: (v) => fixed(v, 3),
  num1: (v) => fixed(v, 1),
  num2: (v) => fixed(v, 2),
  num4: (v) => fixed(v, 4),
  usd: fmtUsd,
  hours: fmtHours,
  seconds: fmtSeconds,
  compact: fmtCompact,
  date: (v) => (v ? fmtDate(v) : DASH),
  bool: (v) => (v === true || v === 1 ? 'yes' : v === false || v === 0 ? 'no' : DASH),
  list: (v) => jsonList(v).map(fmtAuc).join(', ') || DASH,
  flags: flagsText,
};

function pickButton(text, params) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'rs-linkbtn';
  button.dataset.set = JSON.stringify(params);
  button.textContent = text;
  return button;
}

function fillCell(td, fmt, field, row) {
  const value = row[field];
  if (TEXT_FORMATS[fmt]) {
    td.textContent = TEXT_FORMATS[fmt](value);
  } else if (value === null || value === undefined) {
    td.textContent = DASH;
  } else if (fmt === 'group') {
    appendArm(td, nameParts({ group: value }));
  } else if (fmt === 'config') {
    appendArm(td, nameParts({ config: value, method: row.method, score: row.score }));
  } else if (fmt === 'task' || fmt === 'method') {
    td.append(glossaryLink(String(value), { key: `${fmt}:${value}` }));
  } else if (fmt === 'score' || fmt === 'scorekey') {
    const [name, rest] = splitLabel(value, row.score);
    if (name === '-') td.textContent = '- (no score)';
    else td.append(glossaryLink(name, { key: `score:${name}` }), rest);
  } else if (fmt === 'verdict') {
    const claim = row[field.replace('verdict', 'claim')] === true;
    const tag = document.createElement('span');
    const decided = DECIDED.includes(value);
    const good = value === 'better' || value === "doesn't hurt";
    tag.className = `rs-tag${decided ? (claim ? (good ? ' rs-tag-ok' : ' rs-tag-bad') : ' rs-tag-warn') : ''}`;
    tag.append(glossaryLink(verdictText(value, claim, row.evidence, row.statuses, liveArms(row), row.sweep_finished), { title: value }));
    td.append(tag);
  } else if (fmt === 'interval') {
    td.textContent = isNum(row.ci_low) && isNum(row.ci_high) ? `${fmtAuc(row.ci_low)} to ${fmtAuc(row.ci_high)}` : DASH;
  } else if (fmt === 'leader') {
    if (hasBestArm(row)) appendArm(td, nameParts({ config: value, method: row.method, score: row.score }));
    else td.textContent = jsonList(row.group_flags).includes('anchorless') ? 'none: no plain-PPO run to compare with' : 'none: no run beat plain PPO';
  } else if (fmt === 'bestarm') {
    td.textContent = hasBestArm(row) ? String(value) : DASH;
  } else if (fmt === 'pick') {
    td.append(pickButton(String(value), { ex_pick: value, ex_arm: null }));
  } else if (fmt === 'pickarm') {
    td.append(pickButton(String(value), { ex_arm: value }));
  } else if (fmt === 'link') {
    const url = wandbRunUrl(value);
    if (url) {
      const a = document.createElement('a');
      a.className = 'rs-g';
      a.href = url;
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
      a.textContent = row.wandb_id ?? 'open';
      td.append(a);
    } else {
      td.textContent = String(value);
    }
  } else {
    throw new Error(`unknown cell format: ${fmt}`);
  }
}

function messageRow(table, text) {
  const tr = document.createElement('tr');
  const td = document.createElement('td');
  td.colSpan = table.querySelectorAll('thead th').length;
  td.className = 'rs-rowmsg';
  td.textContent = text;
  tr.append(td);
  return tr;
}

/** Fill a table body from one source. The columns are the table's own header cells
 *  (data-field, data-fmt; a header with its own data-source reads that calc by row_id).
 *  Each row carries data-key = its row_id, which is how the page type finds its cells. */
function drawTable(tbody, source, options = {}) {
  const table = tbody.closest('table');
  const wrap = tbody.closest('.rs-tablewrap');
  const heads = [...table.querySelectorAll('thead th')];
  const others = [...new Set(heads.map((th) => th.dataset.source).filter(Boolean))];
  const statuses = [source, ...others].map((id) => dash.data(id).status);
  if (statuses.includes('loading')) return;
  if (wrap) wrap.classList.remove('dash-skeleton');
  if (!statuses.every((s) => s === 'ok')) {
    tbody.replaceChildren(messageRow(table, statuses.includes('error') ? 'This table did not load.' : DASH));
    return;
  }
  const lookups = new Map(others.map((id) => [id, new Map(dash.data(id).data.map((r) => [r.row_id, r]))]));
  let rows = dash.data(source).data.filter(options.filter ?? (() => true));
  if (options.sort) rows = [...rows].sort(options.sort);
  if (rows.length === 0) {
    tbody.replaceChildren(messageRow(table, options.empty ?? 'No rows.'));
    return;
  }
  const shown = rows.slice(0, ROWS_MAX);
  const trs = shown.map((row) => {
    const tr = document.createElement('tr');
    tr.dataset.key = row.row_id;
    if (options.selected && options.selected(row)) tr.className = 'rs-row-on';
    for (const th of heads) {
      const td = document.createElement('td');
      if (th.classList.contains('rs-num')) td.className = 'rs-num';
      const from = th.dataset.source ? lookups.get(th.dataset.source).get(row.row_id) ?? {} : row;
      fillCell(td, th.dataset.fmt ?? 'text', th.dataset.field, from);
      tr.append(td);
    }
    return tr;
  });
  if (rows.length > shown.length) {
    trs.push(messageRow(table, cappedText(shown.length, rows.length)));
  }
  tbody.replaceChildren(...trs);
}

const byText = (field) => (a, b) => (String(a[field]) < String(b[field]) ? -1 : String(a[field]) > String(b[field]) ? 1 : 0);
const chain = (...sorts) => (a, b) => sorts.reduce((order, sort) => order || sort(a, b), 0);
const desc = (field) => (a, b) => (isNum(b[field]) ? b[field] : -Infinity) - (isNum(a[field]) ? a[field] : -Infinity);
const inGroup = (name) => (row) => !param(name) || row.group === param(name);

/** A chart's drawing surface inside `el`: an svg sized to the element's own width, labelled
 *  for screen readers, and a tooltip kept inside the same box. */
function chartSvg(el, height, label, minWidth = 220) {
  const style = getComputedStyle(el);
  const inner = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  const width = Math.max(inner, minWidth);
  const plot = d3.select(el).append('div').attr('class', 'rs-plot');
  const svg = plot.append('svg')
    .attr('class', 'rs-svg')
    .attr('role', 'img')
    .attr('aria-label', label)
    .attr('width', width)
    .attr('height', height)
    .attr('viewBox', `0 0 ${width} ${height}`);
  const tipNode = plot.append('div').attr('class', 'rs-tip').attr('hidden', '').node();
  const tip = {
    show(event, lines) {
      tipNode.replaceChildren(...lines.map((line, i) => {
        const div = document.createElement('div');
        if (i > 0) div.className = 'rs-tip-dim';
        div.textContent = line;
        return div;
      }));
      tipNode.hidden = false;
      const box = plot.node();
      let [x, y] = [box.clientWidth / 2, 0];
      if (event && event.clientX !== undefined) [x, y] = d3.pointer(event, box);
      else if (event && event.target && event.target.getBBox) {
        const b = event.target.getBBox();
        [x, y] = [b.x + b.width / 2, b.y + b.height];
      }
      const left = Math.max(0, Math.min(x + 12, box.clientWidth - tipNode.offsetWidth));
      tipNode.style.left = `${left}px`;
      tipNode.style.top = `${y + 14}px`;
    },
    hide() { tipNode.hidden = true; },
  };
  const resize = (h) => svg.attr('height', h).attr('viewBox', `0 0 ${width} ${h}`);
  return { svg, width, tip, resize };
}

/** The widest of `texts` as drawn in the svg, in px (0 until the svg is in the page). */
function textWidth(svg, texts, cls) {
  const probe = svg.append('text').attr('class', cls ?? null).attr('x', -9999).attr('y', -9999);
  let widest = 0;
  for (const text of texts) {
    probe.text(text);
    widest = Math.max(widest, probe.node().getComputedTextLength());
  }
  probe.remove();
  return widest;
}

/** Hover and keyboard focus on a mark both show the same tooltip. */
function hover(selection, tip, lines) {
  selection
    .attr('tabindex', 0)
    .on('pointerenter pointermove focus', (event, d) => tip.show(event, lines(d)))
    .on('pointerleave blur', () => tip.hide());
}

/** A horizontal bar from x0 with a rounded data end and a square baseline. */
function barPath(x0, y, width, height) {
  const r = Math.min(4, width, height / 2);
  return `M${x0},${y}h${width - r}a${r},${r} 0 0 1 ${r},${r}v${height - 2 * r}a${r},${r} 0 0 1 ${-r},${r}h${-(width - r)}z`;
}

function horizontalBars(el, bars, label) {
  // bars: [{name, value, text, tip: [lines]}], drawn in the order given.
  const rowH = 30;
  const { svg, width, tip } = chartSvg(el, bars.length * rowH + 4, label);
  const left = textWidth(svg, bars.map((b) => b.name)) + 10;
  const right = textWidth(svg, bars.map((b) => b.text)) + 10;
  const x = d3.scaleLinear()
    .domain([0, d3.max(bars, (b) => b.value) || 1])
    .range([0, Math.max(10, width - left - right)]);
  const row = svg.selectAll('g').data(bars).join('g')
    .attr('transform', (b, i) => `translate(0,${i * rowH + 2})`);
  row.append('text').attr('x', left - 8).attr('y', rowH / 2).attr('dy', '0.32em')
    .attr('text-anchor', 'end').text((b) => b.name);
  row.append('path').attr('d', (b) => barPath(left, 5, Math.max(1, x(b.value)), rowH - 10))
    .style('fill', dash.colors[0]);
  row.append('text').attr('class', 'rs-dim').attr('x', (b) => left + Math.max(1, x(b.value)) + 6)
    .attr('y', rowH / 2).attr('dy', '0.32em').text((b) => b.text);
  hover(
    row.append('rect').attr('class', 'rs-hit rs-focus').attr('width', width).attr('height', rowH),
    tip,
    (b) => b.tip,
  );
}

// --- drawings: values and controls -----------------------------------------------------------------

function drawValue(source) {
  return (el) => {
    const got = dash.data(source);
    if (got.status === 'loading') return;
    el.classList.remove('dash-skeleton');
    const row = got.status === 'ok' ? got.data[0] : null;
    el.textContent = row ? TEXT_FORMATS[el.dataset.fmt ?? 'text'](row[el.dataset.field]) : DASH;
  };
}

dash.draw('snap', drawValue('snapshot'));
dash.draw('headline', drawValue('headline'));

function drawSelect(source, options) {
  return (sel) => {
    const got = dash.data(source);
    const name = sel.dataset.param;
    const choices = got.status === 'ok' ? options(got.data, sel) : [];
    sel.replaceChildren(...choices.map(([text, value]) => new Option(text, value)));
    const wanted = param(name);
    const board = dash.data('leaderboard_r2');
    const fallback = name === 'task_group' && got.status === 'ok'
      ? firstGroup(got.data, board.status === 'ok' ? board.data : []) : choices[0]?.[1];
    sel.value = wanted === null && choices.length ? fallback : String(wanted ?? '');
  };
}

dash.draw('group-select', drawSelect('funnel', (rows, sel) => [
  ...(sel.dataset.all ? [[sel.dataset.all, '']] : []),
  ...rows.map((r) => r.group).sort().map((g) => [g, g]),
]));
dash.draw('method-select', drawSelect('overall', (rows) => [
  ['All methods', ''],
  ...[...new Set(rows.map((r) => r.method))].sort().map((m) => [m, m]),
]));
dash.draw('score-select', drawSelect('overall', (rows) => [
  ['All scores', ''],
  ['- (no score)', '-'],
  ...[...new Set(rows.map((r) => r.score).filter(Boolean))].sort().map((s) => [s, s]),
]));

dash.draw('explorer-pick', (el) => {
  el.textContent = param('ex_pick') ?? 'none yet: select a group above';
});
dash.draw('task-flags', (el) => {
  const got = dash.data('task_board');
  if (got.status === 'loading') return;
  const row = got.status === 'ok' ? got.data[0] : null;
  if (!row) el.textContent = DASH;
  else el.textContent = jsonList(row.group_flags).length ? flagsText(row.group_flags) : 'none';
});
dash.draw('explorer-arm', (el) => {
  el.textContent = param('ex_arm') ?? 'none yet: select an arm above';
});

// --- drawings: tables ------------------------------------------------------------------------------

const taskGroup = () => {
  const chosen = param('task_group');
  if (chosen) return chosen;
  const [funnel, board] = [dash.data('funnel'), dash.data('leaderboard_r2')];
  return funnel.status === 'ok' ? firstGroup(funnel.data, board.status === 'ok' ? board.data : []) : null;
};
const atRound = (name) => (row) => row.round === Number(param(name));

dash.draw('tbl-board', (el) => drawTable(el, 'task_board', {
  sort: (a, b) => a.rank - b.rank,
  empty: 'No arm of this task group has an ok run in this round.',
}));
dash.draw('tbl-overall', (el) => drawTable(el, 'overall', {
  filter: (r) => r.n_groups_final > 0,
  sort: chain(desc('iqm_normalised'), byText('config')),
  empty: 'No configuration has final-round results yet.',
}));
dash.draw('tbl-method-effect', (el) => drawTable(el, 'method_effect', {
  filter: inGroup('q_group'),
  sort: chain(byText('group'), desc('best_normalised'), byText('method')),
}));
dash.draw('tbl-score-effect', (el) => drawTable(el, 'score_effect', {
  filter: inGroup('q_group'),
  sort: chain(byText('group'), byText('method'), desc('best_normalised'), byText('score_label')),
}));
dash.draw('tbl-contrasts', (el) => drawTable(el, 'contrasts', {
  filter: (r) => r.family === param('q_family') && inGroup('q_group')(r),
  sort: chain(byText('group'), byText('method'), byText('contrast')),
  empty: 'No pair of this kind for this choice.',
}));
dash.draw('tbl-variants', (el) => drawTable(el, 'task_variants', {
  filter: atRound('q_round'),
  sort: chain(byText('task'), byText('config'), byText('group')),
  empty: 'No configuration is on the leaderboard of two variants of one task in this round.',
}));
dash.draw('tbl-trap', (el) => drawTable(el, 'diagnostics', {
  filter: (r) => r.kind === 'trap_vs_twin' && atRound('q_round')(r),
  sort: desc('diff_trap_minus_twin'),
  empty: 'No configuration ran on both mazes in this round.',
}));
dash.draw('tbl-ic', (el) => drawTable(el, 'diagnostics', {
  filter: (r) => r.kind === 'ic' && atRound('q_round')(r) && inGroup('q_group')(r),
  sort: chain(byText('group'), byText('config')),
  empty: 'No ok run on a diagnostic maze for this choice.',
}));
dash.draw('tbl-dense', (el) => drawTable(el, 'dense_check', {
  filter: inGroup('q_group'),
  sort: chain(byText('group'), desc('mean_diff_vs_uniform')),
  empty: 'No finalist on a dense task for this choice yet.',
}));
dash.draw('tbl-pruning', (el) => drawTable(el, 'pruning_audit', { sort: byText('group') }));
dash.draw('tbl-agreement', (el) => drawTable(el, 'metric_agreement', {
  sort: byText('group'),
  empty: 'No task group has three finalists and a scale yet.',
}));
dash.draw('tbl-explorer-groups', (el) => drawTable(el, 'explorer_groups', {
  selected: (r) => r.group_key === param('ex_pick'),
  empty: param('ex_round') === '' ? 'Choose a round first.' : 'No arm passes these filters in this round.',
}));

const explorerArm = (row) => {
  if (param('ex_round') === '' || param('ex_pick') === null) return false;
  if (row.round !== Number(param('ex_round'))) return false;
  if (param('ex_group') && row.group !== param('ex_group')) return false;
  if (param('ex_method') && row.method !== param('ex_method')) return false;
  if (param('ex_score') && (row.score ?? '-') !== param('ex_score')) return false;
  const keys = byKeys(param('ex_by'));
  const key = keys.length ? keys.map((k) => row[k] ?? '-').join(' · ') : 'all arms';
  return key === param('ex_pick');
};
dash.draw('tbl-explorer-arms', (el) => drawTable(el, 'arm_rounds', {
  filter: explorerArm,
  sort: chain(desc('normalised'), desc('iqm_auc'), byText('arm')),
  selected: (r) => r.arm === param('ex_arm'),
  empty: 'Select a group in the table above.',
}));
dash.draw('tbl-explorer-runs', (el) => drawTable(el, 'runs', {
  filter: (r) => param('ex_arm') !== null && param('ex_round') !== ''
    && r.arm === param('ex_arm') && r.round === Number(param('ex_round')),
  sort: (a, b) => a.seed - b.seed,
  empty: 'Select an arm in the table above.',
}));
dash.draw('tbl-cost-method', (el) => drawTable(el, 'cost', {
  filter: (r) => r.kind === 'method', sort: desc('worker_s'),
}));
dash.draw('tbl-cost-score', (el) => drawTable(el, 'cost', {
  filter: (r) => r.kind === 'score', sort: desc('worker_s'),
}));
dash.draw('tbl-health', (el) => drawTable(el, 'health_by_method', {
  empty: 'No ok run in this round yet.',
}));
dash.draw('tbl-notok', (el) => drawTable(el, 'cost', {
  filter: (r) => r.kind === 'not_ok',
  sort: desc('n_runs'),
  empty: 'Every sweep run in this snapshot is ok.',
}));

// --- drawings: charts ------------------------------------------------------------------------------

dash.draw('forest', (el) => {
  if (!ready(el, 'task_board')) return;
  const rows = forestRows(dash.data('task_board').data, param('task_top'));
  if (rows.length === 0) {
    message(el, 'No arm of this task group has an ok run in this round.');
    return;
  }
  el.replaceChildren();
  const control = (r) => CONTROL_METHODS.includes(r.method);
  const names = rows.map((r) => `${r.rank}. ${configText(r)}${control(r) ? ' (control)' : ''}`);
  // The verdict is printed only when there is one: "1 seed — no verdict" on every row says nothing.
  const values = rows.map((r) => `${fmtAuc(r.iqm_k)} · ${seedsText(r.n_iqm)}${r.verdict && !NO_VERDICT.includes(r.verdict) ? ` · ${verdictText(r.verdict, r.claim, r.evidence, r.statuses, true, r.sweep_finished)}` : ''}`);
  const top = rows[0];
  const { svg, width, tip, resize } = chartSvg(
    el, 100,
    `Leaderboard of ${top.group} in the ${top.round_name}: IQM AUC, 95% interval and per-seed AUC of ${rows.length} arms. ${hasBestArm(top) ? `Leading: ${configText(top)} at ${fmtAuc(top.iqm_k)} over ${seedsText(top.n_iqm)}` : `No leading arm: ${flagsText(top.group_flags)}`}.`,
  );
  const oneLine = textWidth(svg, names) + textWidth(svg, values, 'rs-dim') + 16 <= width;
  const [labelH, marksH, gap, topPad, axisH] = [oneLine ? 16 : 32, 18, 8, 20, 26];
  const rowH = labelH + marksH + gap;
  const height = topPad + rows.length * rowH + axisH;
  resize(height);
  const seeds = rows.map((r) => jsonList(r.aucs_iqm).filter(isNum));
  const all = rows.flatMap((r, i) => [r.iqm_k, r.ci_low, r.ci_high, ...seeds[i]]).filter(isNum);
  let [low, high] = d3.extent(all);
  if (low === high) [low, high] = [Math.max(0, low - 0.05), Math.max(0, low - 0.05) + 0.1];
  const edge = textWidth(svg, [d3.format('.3f')(high)], 'rs-dim') / 2 + 4;
  const x = d3.scaleLinear().domain([low, high]).nice().range([edge, width - edge]);
  const ticks = x.ticks(Math.max(2, Math.floor((width - 2 * edge) / 80)));
  // As many decimals as the tick step needs, so no two ticks print the same number.
  const tickFormat = d3.format(`.${Math.max(2, d3.precisionFixed(ticks.length > 1 ? ticks[1] - ticks[0] : 0.01))}f`);
  const bottom = topPad + rows.length * rowH;
  svg.append('g').selectAll('line').data(ticks).join('line').attr('class', 'rs-gridline')
    .attr('x1', x).attr('x2', x).attr('y1', topPad).attr('y2', bottom);
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${bottom})`)
    .call(d3.axisBottom(x).tickValues(ticks).tickFormat(tickFormat).tickSizeOuter(0));
  const uniform = rows.find((r) => r.method === 'uniform');
  if (uniform && isNum(uniform.iqm_k)) {
    const ux = x(uniform.iqm_k);
    svg.append('line').attr('x1', ux).attr('x2', ux).attr('y1', topPad - 4).attr('y2', bottom)
      .style('stroke', 'var(--cds-chart-reference)');
    svg.append('text').attr('class', 'rs-dim').attr('y', topPad - 8)
      .attr('x', Math.min(Math.max(ux, 30), width - 30)).attr('text-anchor', 'middle')
      .text('uniform');
  }
  const row = svg.append('g').selectAll('g').data(rows).join('g')
    .attr('transform', (r, i) => `translate(0,${topPad + i * rowH})`);
  row.append('text').attr('class', 'rs-halo').attr('x', 0).attr('y', 12).text((r, i) => names[i]);
  row.append('text').attr('class', 'rs-dim rs-halo').text((r, i) => values[i])
    .attr('x', oneLine ? width : 0).attr('y', oneLine ? 12 : 28)
    .attr('text-anchor', oneLine ? 'end' : 'start');
  const mid = labelH + marksH / 2;
  const colour = (r) => (control(r) ? dash.colors[1] : dash.colors[0]);
  row.filter((r) => isNum(r.ci_low) && isNum(r.ci_high)).append('line')
    .attr('x1', (r) => x(r.ci_low)).attr('x2', (r) => x(r.ci_high)).attr('y1', mid).attr('y2', mid)
    .attr('stroke-width', 2).attr('stroke-linecap', 'round').style('stroke', colour);
  row.each(function drawSeeds(r, i) {
    d3.select(this).selectAll('circle.rs-seed').data(seeds[i]).join('circle')
      .attr('class', 'rs-seed').attr('cx', x).attr('cy', mid).attr('r', 3)
      .style('fill', 'var(--cds-chart-muted)').style('stroke', 'var(--color-bg)');
  });
  row.append('circle').attr('cx', (r) => x(r.iqm_k)).attr('cy', mid).attr('r', 5)
    .style('fill', colour).style('stroke', 'var(--color-bg)').attr('stroke-width', 2);
  hover(
    row.append('rect').attr('class', 'rs-hit rs-focus').attr('width', width).attr('height', rowH - 2),
    tip,
    (r) => [
      armText(r),
      `IQM AUC ${fmtAuc(r.iqm_k)} over ${seedsText(r.n_iqm)}`,
      isNum(r.ci_low) ? `95% interval ${fmtAuc(r.ci_low)} to ${fmtAuc(r.ci_high)}` : 'no interval: one seed',
      `each seed: ${TEXT_FORMATS.list(r.aucs_iqm)}`,
      r.verdict
        ? `vs uniform: ${verdictText(r.verdict, r.claim, r.evidence, r.statuses, true, r.sweep_finished)} (${seedsText(r.k)} compared${isNum(r.p_bh) ? `, adjusted p ${fmtP(r.p_bh)}` : ''})`
        : control(r) ? 'a control' : 'not compared with uniform',
    ],
  );
});

dash.draw('curves', (el) => {
  if (!ready(el, 'curves', 'task_board')) return;
  const board = dash.data('task_board').data;
  const control = (r) => CONTROL_METHODS.includes(r.method);
  const ranked = [...board].sort((a, b) => a.rank - b.rank);
  const chosen = [...ranked.filter((r) => !control(r)).slice(0, 3), ...ranked.filter(control)];
  const curves = new Map(dash.data('curves').data.map((c) => [`${c.arm} | ${c.round}`, c]));
  let nextColour = 0;
  const series = chosen.map((r) => ({ row: r, curve: curves.get(`${r.arm} | ${r.round}`) }))
    .filter((s) => s.curve)
    .map(({ row: r, curve }) => {
      const steps = jsonList(curve.env_steps);
      const y = jsonList(curve.iqm_success);
      const [lo, hi] = [jsonList(curve.ci_low), jsonList(curve.ci_high)];
      return {
        name: `${configText(r)}${control(r) ? ' (control)' : ''}, ${seedsText(curve.n_seeds)}`,
        colour: control(r) ? 'var(--cds-chart-muted)' : dash.colors[nextColour++],
        dashed: r.method === 'point',
        points: steps.map((s, i) => ({ step: s, y: y[i], lo: lo[i], hi: hi[i] })),
        // A bootstrap band over 2 to 4 seeds is wider than it is informative.
        band: curve.n_seeds >= 5 && lo.length === steps.length && hi.length === steps.length,
        thin: curve.n_seeds < 2,
      };
    });
  if (series.length === 0) {
    message(el, 'No learning curve is stored for these arms in this round.');
    return;
  }
  el.replaceChildren();
  const legend = d3.select(el).append('ul').attr('class', 'rs-legend');
  const item = legend.selectAll('li').data(series).join('li').attr('class', 'rs-legend-item');
  item.append('span').attr('class', (s) => `rs-sw rs-sw-line${s.dashed ? ' rs-sw-dash' : ''}`)
    .style('border-top-color', (s) => s.colour);
  item.append('span').text((s) => s.name);
  const height = 280;
  const { svg, width, tip } = chartSvg(
    el, height,
    `Learning curves, eval success against env steps charged: ${series.map((s) => `${s.name}, ends at ${fmtAuc(s.points[s.points.length - 1].y)}`).join('; ')}.`,
  );
  const yTicks = [0, 0.25, 0.5, 0.75, 1];
  const yFormat = d3.format('.2f');
  const left = textWidth(svg, yTicks.map(yFormat), 'rs-dim') + 10;
  const [topPad, bottomPad, rightPad] = [22, 40, 16];
  const maxStep = d3.max(series, (s) => d3.max(s.points, (p) => p.step)) || 1;
  const x = d3.scaleLinear().domain([0, maxStep]).range([left, width - rightPad]);
  const y = d3.scaleLinear().domain([0, 1]).range([height - bottomPad, topPad]);
  svg.append('g').selectAll('line').data(yTicks).join('line').attr('class', 'rs-gridline')
    .attr('x1', left).attr('x2', width - rightPad).attr('y1', y).attr('y2', y);
  svg.append('g').attr('class', 'rs-axis').selectAll('text').data(yTicks).join('text')
    .attr('x', left - 6).attr('y', y).attr('dy', '0.32em').attr('text-anchor', 'end').text(yFormat);
  svg.append('text').attr('class', 'rs-dim').attr('x', 0).attr('y', 12)
    .text('eval success, IQM over seeds');
  const xTicks = x.ticks(Math.max(2, Math.floor((width - left - rightPad) / 90)));
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${height - bottomPad})`)
    .call(d3.axisBottom(x).tickValues(xTicks).tickFormat(d3.format('~s')).tickSizeOuter(0));
  svg.append('text').attr('class', 'rs-dim').attr('x', width - rightPad).attr('y', height - 4)
    .attr('text-anchor', 'end').text('env steps charged');
  const area = d3.area().defined((p) => isNum(p.lo) && isNum(p.hi))
    .x((p) => x(p.step)).y0((p) => y(p.lo)).y1((p) => y(p.hi));
  const line = d3.line().defined((p) => isNum(p.y)).x((p) => x(p.step)).y((p) => y(p.y));
  const drawn = svg.append('g').selectAll('g').data(series).join('g');
  drawn.filter((s) => s.band).append('path').attr('d', (s) => area(s.points))
    .attr('fill-opacity', 0.1).style('fill', (s) => s.colour);
  drawn.append('path').attr('d', (s) => line(s.points)).attr('fill', 'none')
    .attr('stroke-width', (s) => (s.thin ? 1.25 : 2.25)).attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round')
    .attr('stroke-dasharray', (s) => (s.dashed ? '6 4' : null)).style('stroke', (s) => s.colour);
  const rule = svg.append('line').attr('y1', topPad).attr('y2', height - bottomPad)
    .style('stroke', 'var(--cds-chart-axis)').attr('visibility', 'hidden');
  const stepText = d3.format('.3~s');
  const show = (event) => {
    const px = event.clientX === undefined ? width - rightPad : d3.pointer(event, svg.node())[0];
    const at = Math.max(0, Math.min(maxStep, x.invert(px)));
    rule.attr('x1', x(at)).attr('x2', x(at)).attr('visibility', 'visible');
    tip.show(event, [
      `nearest checkpoint to ${stepText(at)} env steps charged`,
      // Arms are charged different steps for the same checkpoint: each line names its own.
      ...series.map((s) => {
        const p = s.points[nearestIndex(s.points.map((q) => q.step), at)];
        return `${s.name}: ${fmtAuc(p.y)} at ${stepText(p.step)}${isNum(p.lo) ? ` (95% ${fmtAuc(p.lo)} to ${fmtAuc(p.hi)})` : ''}`;
      }),
    ]);
  };
  svg.append('rect').attr('class', 'rs-hit rs-focus').attr('tabindex', 0)
    .attr('x', left).attr('y', topPad).attr('width', width - left - rightPad)
    .attr('height', height - topPad - bottomPad)
    .on('pointerenter pointermove focus', show)
    .on('pointerleave blur', () => { rule.attr('visibility', 'hidden'); tip.hide(); });
});

dash.draw('cost-bars', (el) => {
  if (!ready(el, 'cost')) return;
  const kind = el.dataset.kind;
  const rows = dash.data('cost').data.filter((r) => r.kind === kind)
    .sort((a, b) => b.worker_s - a.worker_s);
  if (rows.length === 0) {
    message(el, 'No run with a wall time yet.');
    return;
  }
  el.replaceChildren();
  const bars = rows.map((r) => {
    const text = `${fmtHours(r.worker_s)}${isNum(r.attributed_usd) ? `, about ${fmtUsd(r.attributed_usd)}` : ''}`;
    return {
      name: String(r.key),
      value: r.worker_s,
      text,
      tip: [`${r.key}: ${text}`, `${fmtPct(r.worker_share)} of the timed worker time`, `${fmtInt(r.n_runs_timed)} of ${fmtInt(r.n_runs)} runs have a wall time`],
    };
  });
  horizontalBars(el, bars, `Worker time by ${kind}, largest first: ${bars.slice(0, 5).map((b) => `${b.name} ${b.text}`).join('; ')}.`);
});

dash.draw('heatmap', (el) => {
  if (!ready(el, 'matrix_cells')) return;
  const cells = dash.data('matrix_cells').data;
  if (cells.length === 0) {
    message(el, 'No arm of this task group is in the snapshot.');
    return;
  }
  el.replaceChildren();
  const oneGroup = param('mx_group') !== '';
  const methods = [...new Set(cells.map((c) => c.method))].sort();
  const scores = [...new Set(cells.map((c) => c.score))].sort();
  const byKey = new Map(cells.map((c) => [`${c.method} | ${c.score}`, c]));
  const second = (c) => (oneGroup
    ? (isNum(c.best_normalised) ? fixed(c.best_normalised, 2) : DASH)
    : `${fmtInt(c.n_groups_final)} of ${fmtInt(c.n_groups)}`);
  const { svg, width, tip, resize } = chartSvg(
    el, 100,
    `Furthest round reached by each of ${cells.length} method and score pairs, for ${cells[0].scope}: ${ROUND_NAMES.map((name, r) => `${cells.filter((c) => c.furthest_round === r).length} stopped at ${name}`).join(', ')}.`,
  );
  const left = textWidth(svg, scores.map((s) => (s === '-' ? 'no score' : s))) + 10;
  const cellMin = Math.max(textWidth(svg, [...methods, ...ROUND_NAMES]), textWidth(svg, cells.map(second), 'rs-dim')) + 12;
  const perBand = Math.max(1, Math.min(methods.length, Math.floor((width - left) / cellMin)));
  const cw = Math.min(150, (width - left) / perBand);
  const [ch, headH, bandGap] = [40, 22, 16];
  const bands = d3.range(0, methods.length, perBand).map((i) => methods.slice(i, i + perBand));
  const bandH = headH + scores.length * ch + bandGap;
  resize(bands.length * bandH);
  const selected = (c) => c.method === param('mx_method') && c.score === (param('mx_score') ?? '-');
  bands.forEach((band, b) => {
    const g = svg.append('g').attr('transform', `translate(0,${b * bandH})`);
    g.selectAll('text.rs-col').data(band).join('text').attr('class', 'rs-col')
      .attr('x', (m, i) => left + i * cw + cw / 2).attr('y', 14).attr('text-anchor', 'middle')
      .text((m) => m);
    g.selectAll('text.rs-rowname').data(scores).join('text').attr('class', 'rs-rowname')
      .attr('x', left - 8).attr('y', (s, j) => headH + j * ch + ch / 2).attr('dy', '0.32em')
      .attr('text-anchor', 'end').text((s) => (s === '-' ? 'no score' : s));
    const here = band.flatMap((m, i) => scores.map((s, j) => ({ cell: byKey.get(`${m} | ${s}`), i, j })))
      .filter((d) => d.cell);
    const cell = g.selectAll('g.rs-cell').data(here).join('g').attr('class', 'rs-cell')
      .attr('transform', (d) => `translate(${left + d.i * cw},${headH + d.j * ch})`);
    cell.append('rect').attr('x', 1).attr('y', 1).attr('width', cw - 2).attr('height', ch - 2)
      .attr('rx', 3).attr('fill-opacity', (d) => HEAT_ALPHA[d.cell.furthest_round])
      .style('fill', dash.colors[0])
      .style('stroke', (d) => (selected(d.cell) ? 'var(--color-fg)' : 'none')).attr('stroke-width', 2);
    cell.append('text').attr('x', cw / 2).attr('y', 16).attr('text-anchor', 'middle')
      .text((d) => d.cell.furthest_round_name);
    cell.append('text').attr('class', 'rs-dim').attr('x', cw / 2).attr('y', 32)
      .attr('text-anchor', 'middle').text((d) => second(d.cell));
    const hit = cell.append('rect').attr('class', 'rs-hit rs-focus').attr('width', cw).attr('height', ch)
      .style('cursor', 'pointer');
    const choose = (d) => dash.setParams({ mx_method: d.cell.method, mx_score: d.cell.score });
    hover(hit, tip, (d) => [
      `${d.cell.method} / ${d.cell.score === '-' ? 'no score' : d.cell.score}`,
      `furthest round: ${d.cell.furthest_round_name}`,
      `${fmtInt(d.cell.n_arms)} arms in ${fmtInt(d.cell.n_groups)} task groups`,
      `in the final round in ${fmtInt(d.cell.n_groups_final)} task groups (${fmtInt(d.cell.n_final_arms)} arms)`,
      `evidence at that round: ${evidenceText(d.cell.evidence, d.cell.statuses, d.cell.sweep_finished, d.cell.evidence_verdict, d.cell.evidence_k) || DASH}`,
      ...(oneGroup ? [`best final-round normalised score: ${fixed(d.cell.best_normalised, 3)}${isNum(d.cell.k) ? `, compared with uniform on ${seedsText(d.cell.k)}` : ''}`] : []),
    ]);
    hit.on('click', (event, d) => choose(d))
      .on('keydown', (event, d) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          choose(d);
        }
      });
  });
});

// --- drawings: summary, what was tested, analysis -------------------------------------------------

/** A value from row `data-row` (default 0) of the element's `data-source`, formatted by
 *  `data-fmt`. Used for the numbers inside sentences. */
function drawValueAt(el) {
  const got = dash.data(el.dataset.source);
  if (got.status === 'loading') return;
  el.classList.remove('dash-skeleton');
  const row = got.status === 'ok' ? got.data[Number(el.dataset.row ?? 0)] : null;
  el.textContent = row ? TEXT_FORMATS[el.dataset.fmt ?? 'text'](row[el.dataset.field]) : DASH;
}
dash.draw('calc-value', drawValueAt);
dash.draw('calc-list', drawValueAt);
dash.draw('counts', drawValueAt);

/** Glossary rows by key, and each task's family and place in the glossary's order. */
function glossaryIndex() {
  const got = dash.data('glossary');
  const rows = got.status === 'ok' ? got.data : [];
  return { byKey: new Map(rows.map((r, i) => [r.key, { ...r, order: i }])), rows };
}
const pointsOf = (entry) => jsonList(entry.points).map((p) => {
  const text = String(p);
  const cut = text.indexOf(': ');
  return cut < 0 ? { label: '', text } : { label: text.slice(0, cut), text: text.slice(cut + 2) };
});

/** Text with `code` spans: backtick-quoted names are drawn as code, the rest as plain text. */
function appendTicked(el, text) {
  String(text).split('`').forEach((part, i) => {
    if (!part) return;
    if (i % 2 === 1) {
      const code = document.createElement('code');
      code.className = 'rs-code';
      code.textContent = part;
      el.append(code);
    } else {
      el.append(part);
    }
  });
}

function appendPoints(box, entry) {
  const points = pointsOf(entry);
  if (points.length === 0) {
    const p = document.createElement('p');
    appendTicked(p, entry.explain);
    box.append(p);
  }
  for (const point of points) {
    const p = document.createElement('p');
    if (point.label) {
      const b = document.createElement('b');
      b.textContent = `${point.label}: `;
      p.append(b);
    }
    appendTicked(p, point.text);
    box.append(p);
  }
}

dash.draw('tested-list', (el) => {
  if (!ready(el, 'glossary')) return;
  const entries = dash.data('glossary').data.filter((e) => e.kind === el.dataset.kind);
  const families = [];
  for (const entry of entries) {
    const name = entry.family ?? '';
    let block = families.find((f) => f.name === name);
    if (!block) families.push(block = { name, entries: [] });
    block.entries.push(entry);
  }
  el.replaceChildren(...families.map((family) => {
    const block = document.createElement('div');
    block.className = 'rs-family-block';
    if (family.name) {
      const h = document.createElement('p');
      h.className = 'rs-family-name';
      h.textContent = family.name;
      block.append(h);
    }
    for (const entry of family.entries) {
      const details = document.createElement('details');
      details.className = 'rs-entry';
      details.id = glossaryId(entry.key);
      details.dataset.title = entry.title;
      const summary = document.createElement('summary');
      const name = document.createElement('span');
      name.className = 'rs-entry-name';
      name.textContent = entry.title;
      const short = document.createElement('span');
      short.className = 'rs-entry-short';
      appendTicked(short, entry.short);
      summary.append(name, short);
      const body = document.createElement('div');
      body.className = 'rs-entry-body';
      appendPoints(body, entry);
      if (entry.source) {
        const src = document.createElement('p');
        src.className = 'rs-entry-source';
        src.textContent = `Source: ${entry.source}`;
        body.append(src);
      }
      details.append(summary, body);
      block.append(details);
    }
    return block;
  }));
  focusGlossary();
});

dash.draw('task-card', (el) => {
  if (!ready(el, 'glossary', 'funnel')) return;
  const group = taskGroup();
  const funnel = dash.data('funnel').data.find((r) => r.group === group);
  const task = funnel ? funnel.task : group;
  const entry = glossaryIndex().byKey.get(`task:${task}`);
  const line = (cls, text) => {
    const p = document.createElement('p');
    if (cls) p.className = cls;
    p.textContent = text;
    return p;
  };
  const title = document.createElement('p');
  title.className = 'rs-taskcard-title';
  title.textContent = group ?? DASH;
  const parts = [title];
  if (entry) {
    const short = document.createElement('p');
    appendTicked(short, entry.short);
    parts.push(short);
    const box = document.createDocumentFragment();
    appendPoints(box, entry);
    parts.push(...box.childNodes);
  }
  if (group && task && group !== task) parts.push(line('rs-taskcard-meta', `A variant of ${task} with the settings ${settingsText(group.slice(task.length))}.`));
  if (funnel) {
    parts.push(line('rs-taskcard-meta', `Arms that ran: ${ROUND_NAMES.map((n, r) => `${n} ${fmtInt(funnel[`arms_r${r}`])}`).join(', ')}.${funnel.arms_r0 === 0 ? ' This task ran only in the final round, for finalists and the controls.' : ''}`));
  }
  el.replaceChildren(...parts);
});

dash.draw('tbl-leaders', (el) => drawTable(el, 'leaderboard_r2', {
  filter: (r) => r.rank === 1,
  sort: (a, b) => (hasBestArm(b) - hasBestArm(a)) || ((b.raw_diff_vs_uniform ?? -Infinity) - (a.raw_diff_vs_uniform ?? -Infinity)),
  empty: 'No task group has final-round results yet.',
}));
dash.draw('tbl-score-summary', (el) => drawTable(el, 'score_summary', {
  sort: (a, b) => b.round - a.round,
}));

dash.draw('field-strip', (el) => {
  if (!ready(el, 'leaderboard_r2', 'glossary')) return;
  const rows = dash.data('leaderboard_r2').data;
  if (rows.length === 0) {
    message(el, 'No task group has final-round results yet.');
    return;
  }
  el.replaceChildren();
  const { byKey } = glossaryIndex();
  const byGroup = d3.group(rows, (r) => r.group);
  const info = [...byGroup.keys()].map((group) => {
    const arms = byGroup.get(group);
    const entry = byKey.get(`task:${arms[0].task}`);
    return {
      group,
      arms,
      family: entry?.family ?? 'Tasks',
      order: entry ? entry.order : Infinity,
      seeds: d3.max(arms, (r) => r.n_iqm ?? 0),
      uniform: arms.find((r) => r.method === 'uniform'),
      point: arms.find((r) => r.method === 'point'),
    };
  }).sort((a, b) => (a.order - b.order) || (a.group < b.group ? -1 : 1));
  const familyOrder = [...new Set(info.map((g) => g.family))];
  const lines = familyOrder.flatMap((family) => [{ header: true, family }, ...info.filter((g) => g.family === family)]);
  const [rowH, famH, axisH, slots] = [28, 26, 28, 5];
  const height = lines.reduce((h, l) => h + (l.header ? famH : rowH), 0) + axisH;
  const { svg, width, tip } = chartSvg(
    el, height,
    `AUC of every final-round arm in ${info.length} task groups, with plain PPO and a fixed start marked. ${info.map((g) => `${g.group}: best ${fmtAuc(d3.max(g.arms, (r) => r.iqm_k))}, plain PPO ${fmtAuc(g.uniform?.iqm_k)}`).join('; ')}.`,
  );
  const left = textWidth(svg, info.map((g) => g.group), 'rs-strong') + 16;
  const slotW = 9;
  const right = slots * slotW + 16;
  const x = d3.scaleLinear().domain([0, 1]).range([left, width - right - 8]);
  let y = 0;
  const placed = lines.map((l) => {
    const at = y;
    y += l.header ? famH : rowH;
    return { ...l, y: at };
  });
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  svg.append('g').selectAll('line').data(ticks).join('line').attr('class', 'rs-gridline')
    .attr('x1', x).attr('x2', x).attr('y1', 0).attr('y2', height - axisH);
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${height - axisH})`)
    .call(d3.axisBottom(x).tickValues(ticks).tickFormat(d3.format('.2f')).tickSizeOuter(0));
  svg.append('text').attr('class', 'rs-dim').attr('x', width - right - 8).attr('y', height - 2)
    .attr('text-anchor', 'end').text('AUC: area under the success curve');
  svg.selectAll('text.rs-family').data(placed.filter((l) => l.header)).join('text').attr('class', 'rs-family')
    .attr('x', 0).attr('y', (l) => l.y + famH - 8).text((l) => l.family);
  const open = (g) => {
    dash.setParams({ task_group: g.group });
    showTab('task', true);
  };
  const row = svg.append('g').selectAll('g').data(placed.filter((l) => !l.header)).join('g')
    .attr('transform', (l) => `translate(0,${l.y})`);
  row.append('rect').attr('class', 'rs-row-hit').attr('x', 0).attr('width', width).attr('height', rowH).attr('rx', 4)
    .on('click', (event, l) => open(l));
  row.append('text').attr('class', 'rs-strong').attr('x', left - 12).attr('y', rowH / 2).attr('dy', '0.32em')
    .attr('text-anchor', 'end').text((l) => l.group);
  row.append('line').attr('x1', x(0)).attr('x2', x(1)).attr('y1', rowH / 2).attr('y2', rowH / 2)
    .style('stroke', 'var(--cds-chart-grid)');
  const tick = (sel, which, open_) => sel.filter((l) => l[which] && isNum(l[which].iqm_k)).append('rect')
    .attr('x', (l) => x(l[which].iqm_k) - (open_ ? 2.5 : 1.5)).attr('y', rowH / 2 - 9)
    .attr('width', open_ ? 5 : 3).attr('height', 18).attr('rx', 1)
    .style('fill', open_ ? 'var(--color-bg)' : 'var(--color-fg)')
    .style('stroke', open_ ? 'var(--color-fg)' : 'none');
  const arms = (l) => l.arms.filter((r) => !CONTROL_METHODS.includes(r.method) && isNum(r.iqm_k));
  const dots = row.selectAll('circle').data((l) => arms(l).map((r, i) => ({ r, l, i }))).join('circle')
    .attr('cx', (d) => x(d.r.iqm_k))
    .attr('cy', (d) => rowH / 2 + (((d.i * 7) % 11) - 5) * 0.9)
    .attr('r', 3.6)
    .style('fill', (d) => ((d.r.n_iqm ?? 0) >= 3 ? dash.colors[0] : 'var(--color-bg)'))
    .style('stroke', dash.colors[0]).attr('stroke-width', 1.2).attr('fill-opacity', 0.85)
    .style('cursor', 'pointer');
  dots.on('click', (event, d) => open(d.l));
  hover(dots, tip, (d) => [
    configText(d.r),
    `${d.l.group}: AUC ${fmtAuc(d.r.iqm_k)} on ${seedsText(d.r.n_iqm)}`,
    `plain PPO ${fmtAuc(d.l.uniform?.iqm_k)}, ${fmtSigned(d.r.raw_diff_vs_uniform)} against it`,
  ]);
  tick(row, 'point', true);
  tick(row, 'uniform', false);
  const slot = row.selectAll('rect.rs-slot').data((l) => d3.range(slots).map((i) => ({ i, filled: i < l.seeds })))
    .join('rect').attr('class', 'rs-slot')
    .attr('x', (d) => width - right + 8 + d.i * slotW).attr('y', rowH / 2 - 4).attr('width', slotW - 3).attr('height', 8).attr('rx', 1.5)
    .style('fill', (d) => (d.filled ? 'var(--color-fg-muted)' : 'none'))
    .style('stroke', 'var(--color-fg-muted)').attr('stroke-width', 0.8);
  slot.append('title').text('seeds per arm, of 5 planned');
});

/** How close to the front-runner counts as "close" in the seen-once list, in AUC. */
const CLOSE_AUC = 0.05;

dash.draw('seen-once', (el) => {
  const got = dash.data('leaderboard_r2');
  if (got.status === 'loading') return;
  if (got.status !== 'ok') {
    message(el, 'This part did not load.');
    return;
  }
  const items = [];
  for (const [group, arms] of d3.group(got.data, (r) => r.group)) {
    const leader = arms.find((r) => r.rank === 1);
    if (!leader || !hasBestArm(leader) || (leader.n_iqm ?? 0) >= 3) continue;
    const point = arms.find((r) => r.method === 'point');
    const uniform = arms.find((r) => r.method === 'uniform');
    if (leader.score === 'random' || leader.score === 'inverted') {
      const what = leader.score === 'random' ? 'which ranks starts at random' : "which reverses another score's ranking";
      items.push(`${group}: the front-runner, ${configText(leader)}, uses the ${leader.score} control score, ${what}.`);
    }
    if (point && leader.method !== 'point' && isNum(point.iqm_k) && point.iqm_k > 0 && point.iqm_k >= leader.iqm_k - CLOSE_AUC) {
      items.push(`${group}: point, one fixed start that never changes, scored ${fmtAuc(point.iqm_k)} against the front-runner's ${fmtAuc(leader.iqm_k)}.`);
    }
    if (uniform && isNum(uniform.iqm_k) && uniform.iqm_k > 0 && isNum(leader.raw_diff_vs_uniform) && leader.raw_diff_vs_uniform < CLOSE_AUC) {
      items.push(`${group}: plain PPO scored ${fmtAuc(uniform.iqm_k)}, within ${fixed(CLOSE_AUC, 2)} of the front-runner.`);
    }
  }
  if (items.length === 0) {
    el.replaceChildren(Object.assign(document.createElement('li'), { textContent: 'Nothing stands out in this snapshot.' }));
    return;
  }
  el.replaceChildren(...items.sort().map((text) => Object.assign(document.createElement('li'), { textContent: text })));
});

// --- drawing: glossary -----------------------------------------------------------------------------

dash.draw('glossary', (el) => {
  if (!ready(el, 'glossary')) return;
  const entries = dash.data('glossary').data.filter((e) => e.kind === el.dataset.kind);
  const line = (cls, lead, text) => {
    const p = document.createElement('p');
    p.className = cls;
    p.textContent = lead ? `${lead} ${text}` : text;
    return p;
  };
  el.replaceChildren(...entries.map((entry) => {
    const box = document.createElement('div');
    box.className = 'rs-gloss-entry';
    box.id = glossaryId(entry.key);
    box.dataset.title = entry.title;
    box.append(line('rs-gloss-term', '', entry.title), line('rs-gloss-short', '', entry.short), line('rs-gloss-more', '', entry.explain));
    if (entry.tests_for) box.append(line('rs-gloss-more', 'What it shows:', entry.tests_for));
    if (entry.source) box.append(line('rs-gloss-more', 'Source:', entry.source));
    return box;
  }));
  focusGlossary();
});
