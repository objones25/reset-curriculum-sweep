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
  unscaled: 'no arm with as many runs as plain PPO beats it',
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
/** A ratio such as a run time against plain PPO's: "1.24×". */
function fmtTimes(x) {
  return isNum(x) ? `${fixed(x, 2)}×` : DASH;
}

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

/** False for a group the analysis did not scale: no arm with as many runs as uniform beats it
 *  (an arm with fewer runs may still lead), or the group has no uniform to compare with. */
/** Whether a verdict says something worth showing: never "not tested" or a no-verdict label,
 *  which is every verdict while no arm has the seeds a test needs. */
function shownVerdict(verdict) {
  return typeof verdict === 'string' && verdict !== 'not tested' && !NO_VERDICT.includes(verdict);
}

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
      const topSuccess = members.filter((r) => isNum(r.iqm_auc)).reduce(
        (top, r) => (top === null || r.iqm_auc > top.iqm_auc
          || (r.iqm_auc === top.iqm_auc && r.arm < top.arm) ? r : top),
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
        best_success: topSuccess ? topSuccess.iqm_auc : null,
        best_success_arm: topSuccess ? topSuccess.arm : null,
        best_success_runs: topSuccess ? topSuccess.seeds_ok ?? null : null,
        median_success: median(members.map((r) => r.iqm_auc).filter(isNum)),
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
/** A JSON settings object as text, or {} when it is missing or not an object. */
function settingsOf(value) {
  try {
    const parsed = typeof value === 'string' ? JSON.parse(value) : value;
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

/** Settings as plain words: {p_task: 0.8, order: 'uniform'} -> "order uniform, p_task 0.8". */
const kwWords = (kw) => Object.keys(kw).sort().map((k) => `${k} ${kw[k]}`).join(', ');

/** Two lines for an arm a reader can scan: the method with its settings, then the score. */
function readableArm(row) {
  if (row.method === 'uniform') return { title: 'plain PPO', detail: 'no curriculum' };
  if (row.method === 'point') return { title: 'point', detail: 'one fixed start' };
  const methodKw = kwWords(settingsOf(row.method_kw));
  const title = methodKw ? `${row.method}, ${methodKw}` : String(row.method);
  if (!row.score) return { title, detail: 'no score' };
  const kw = settingsOf(row.score_kw);
  const values = (o) => Object.keys(o).sort().map((k) => o[k]).join(', ');
  if (row.score === 'inverted' && kw.inner) {
    const inner = values(settingsOf(kw.inner_kw));
    return { title, detail: `inverted ${kw.inner}${inner ? ` (${inner})` : ''}` };
  }
  const own = values(kw);
  return { title, detail: `${row.score}${own ? ` (${own})` : ''}` };
}

/** Arms of one method and settings whose runs match to 3 decimals, joined into one group, in
 *  the order given; plain PPO and point are never joined. Each group is {rows}. */
function mergeSameRuns(rows) {
  const groups = [];
  const byKey = new Map();
  for (const row of rows) {
    const runs = jsonList(row.aucs_iqm).filter(isNum).map((v) => v.toFixed(3)).sort().join(',');
    const key = CONTROL_METHODS.includes(row.method) || runs === ''
      ? null : `${row.method}|${JSON.stringify(settingsOf(row.method_kw))}|${runs}`;
    if (key !== null && byKey.has(key)) {
      byKey.get(key).rows.push(row);
      continue;
    }
    const group = { rows: [row] };
    if (key !== null) byKey.set(key, group);
    groups.push(group);
  }
  return groups;
}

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

/** A score setting in words: `inverted[inner=slope,inner_kw={form=abs}]` reads
 *  "slope (abs), inverted"; `slope[form=abs]` reads "slope (abs)"; anything else as it is. */
function readableSetting(value) {
  const text = String(value);
  const inv = /^inverted\[inner=([^,\]]+),inner_kw=\{([^}]*)\}\]$/.exec(text);
  const form = (kw) => (kw ? ` (${kw.split(',').map((p) => p.split('=')[1]).join(', ')})` : '');
  if (inv) return `${inv[1]}${form(inv[2])}, inverted`;
  const plain = /^([a-z_]+)\[([^\]]*)\]$/.exec(text);
  if (plain) return `${plain[1]}${form(plain[2])}`;
  return text;
}

/** A run status in words. */
function statusText(status) {
  return { ok: 'finished', not_ok: 'did not finish', running: 'still running' }[status] ?? String(status);
}

globalThis.ResetSweepHelpers = {
  readableSetting, statusText,
  ROUND_NAMES, VERDICTS, iqm, median, fmtAuc, fmtSigned, fmtPct, fmtP, fmtCompact, jsonList,
  verdictText, liveArms, flagsText, hasBestArm, evidenceText, wandbRunUrl, nearestIndex,
  cappedText, groupArms, nameParts, forestRows, shownVerdict, fmtTimes, readableArm, mergeSameRuns,
};

// --- values worked out from the datasets (readers see each formula in Sources) -------------------

dash.calc('leaders', {
  title: 'Who leads each task',
  description: 'Per task group, the final-round arm ranked first by its own AUC, beside plain PPO (uniform). gap_vs_ppo: its AUC minus plain PPO\'s AUC over all of plain PPO\'s seeds. gap_same_seeds: the mean difference on the seeds both ran. starred: the leader ran fewer seeds than plain PPO, or there is no plain PPO to compare with. time_vs_ppo: its median run time divided by plain PPO\'s (arm_rounds.wall_vs_uniform). auc_equal_time and ppo_auc_equal_time: success when each gets only plain PPO\'s run time (arm_rounds.auc_equal_wall).',
  inputs: ['leaderboard_r2', 'arm_rounds'],
  fn: (leaderboard_r2, arm_rounds) => {
    const cost = new Map(arm_rounds.filter((r) => r.round === FINAL_ROUND).map((r) => [r.arm, r]));
    const num = (x) => (isNum(x) ? x : null);
    const byGroup = new Map();
    for (const row of leaderboard_r2) byGroup.set(row.group, [...(byGroup.get(row.group) ?? []), row]);
    const out = [];
    for (const [group, arms] of byGroup) {
      const leader = arms.find((r) => r.rank === 1);
      if (!leader) continue;
      const ppo = arms.find((r) => r.method === 'uniform');
      const ppoAuc = ppo && isNum(ppo.iqm_k) ? ppo.iqm_k : null;
      out.push({
        row_id: `lead-${group}`,
        group,
        config: leader.config,
        method: leader.method,
        score: leader.score,
        auc: leader.iqm_k,
        seeds: leader.n_iqm,
        ppo_auc: ppoAuc,
        ppo_seeds: ppo ? ppo.n_iqm : null,
        gap_vs_ppo: ppoAuc === null || !isNum(leader.iqm_k) ? null : leader.iqm_k - ppoAuc,
        gap_same_seeds: isNum(leader.raw_diff_vs_uniform) ? leader.raw_diff_vs_uniform : null,
        starred: ppo === undefined || (leader.n_iqm ?? 0) < (ppo.n_iqm ?? 0),
        time_vs_ppo: num(cost.get(leader.arm)?.wall_vs_uniform),
        auc_equal_time: num(cost.get(leader.arm)?.auc_equal_wall),
        ppo_auc_equal_time: ppo ? num(cost.get(ppo.arm)?.auc_equal_wall) : null,
      });
    }
    return out.sort((a, b) => (b.gap_vs_ppo ?? -Infinity) - (a.gap_vs_ppo ?? -Infinity));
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

/** The task group the Task view opens on before a choice: groups that ran from Round 1 first,
 *  then those whose final round has an arm above uniform, then the most final-round arms
 *  (ties: by name). */
function openingGroup(funnel, leaderboard_r2) {
  const above = new Set(leaderboard_r2.filter((r) => r.raw_diff_vs_uniform > 0).map((r) => r.group));
  return [...funnel].sort((a, b) => ((b.arms_r0 > 0) - (a.arms_r0 > 0)) || (above.has(b.group) - above.has(a.group))
    || ((b.arms_r2 ?? 0) - (a.arms_r2 ?? 0)) || (a.group < b.group ? -1 : a.group > b.group ? 1 : 0))[0]?.group;
}

dash.calc('task_board', {
  title: 'Leaderboard of the chosen task group and round',
  description: 'The rows of one round\'s leaderboard for the task group chosen in the Task view (before a choice: a group that ran from Round 1, with an arm above uniform in the final round and the most final-round arms). Nothing is recomputed: the rows are picked, not changed.',
  inputs: ['leaderboard_r0', 'leaderboard_r1', 'leaderboard_r2', 'funnel'],
  fn: (leaderboard_r0, leaderboard_r1, leaderboard_r2, funnel) => {
    const params = dash.params();
    const round = Number(params.task_round ?? 2);
    const group = params.task_group ?? openingGroup(funnel, leaderboard_r2);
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
          finalArms: 0, furthest: -1, furthestName: null, best: null, k: null, bestAuc: null, bestRuns: null,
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
        if (isNum(row.iqm_auc) && (cell.bestAuc === null || row.iqm_auc > cell.bestAuc)) {
          cell.bestAuc = row.iqm_auc;
          cell.bestRuns = row.seeds_ok ?? null;
        }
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
      best_success: cell.bestAuc,
      best_success_runs: cell.bestRuns,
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
  if (target.dataset.tab || target.dataset.set) {
    // A link may do both: pick a task, then open the tab that shows it.
    if (target.dataset.set) dash.setParams(JSON.parse(target.dataset.set));
    if (target.dataset.tab) showTab(target.dataset.tab, true);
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
      const link = glossaryLink(part.text, { key: part.key });
      // A long task name may break after an underscore, never inside a word.
      if (kind === 'task' && part.text.includes('_')) {
        link.replaceChildren(...part.text.split('_').flatMap((w, i, all) => (
          i < all.length - 1 ? [document.createTextNode(`${w}_`), document.createElement('wbr')] : [document.createTextNode(w)])));
      }
      chip.append(link);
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
  times: fmtTimes,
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
  } else if (fmt === 'leadername') {
    appendArm(td, nameParts({ config: value, method: row.method, score: row.score }));
    if (row.starred === true) {
      const star = document.createElement('span');
      star.className = 'rs-star';
      star.title = 'Fewer runs than plain PPO';
      star.textContent = ' *';
      td.append(star);
    }
  } else if (fmt === 'confidence') {
    const tag = document.createElement('span');
    tag.className = `rs-tag ${value === 'high' ? 'rs-tag-ok' : value === 'medium' ? 'rs-tag-warn' : ''}`;
    tag.append(glossaryLink(`${value} confidence`, { key: 'concept:confidence' }));
    td.append(tag);
  } else if (fmt === 'tierlink') {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'rs-linkbtn';
    button.dataset.tab = TIER_TAB[value] ?? 'task';
    button.dataset.set = JSON.stringify({ task_group: row.group });
    button.textContent = TIER_WORDS[value] ?? 'Results by task';
    td.append(button);
  } else if (fmt === 'setting') {
    td.textContent = readableSetting(value);
  } else if (fmt === 'status') {
    td.textContent = statusText(value);
  } else if (fmt === 'armlabel') {
    td.textContent = configOf(value);
  } else if (fmt === 'bestarm') {
    td.textContent = value === null || value === undefined ? DASH : String(value);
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
dash.draw('tbl-method-effect', (el) => drawTable(el, 'method_effect', {
  filter: inGroup('q_group'),
  sort: chain(byText('group'), desc('best_normalised'), byText('method')),
}));
dash.draw('tbl-score-effect', (el) => drawTable(el, 'score_effect', {
  filter: inGroup('q_group'),
  sort: chain(byText('group'), byText('method'), desc('best_normalised'), byText('score_label')),
}));
dash.draw('tbl-contrasts', (el) => drawTable(el, 'contrasts', {
  // Rows with no round compared nothing (the pair never shared a round): leave them out. The
  // inverted view sets real scores against their inverted copy, so the random control is not one.
  filter: (r) => r.family === param('q_family') && inGroup('q_group')(r) && r.round !== null
    && !(r.family === 'score_vs_inverted' && r.a_value === 'random'),
  sort: chain(byText('group'), byText('method'), byText('contrast')),
  empty: 'No pair of this kind for this choice.',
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

// --- drawings: charts ------------------------------------------------------------------------------

/** `text` cut with an ellipsis so it fits in `maxWidth` px as drawn in the svg. */
function fitText(svg, text, maxWidth, cls) {
  if (textWidth(svg, [text], cls) <= maxWidth) return text;
  let cut = text.length;
  while (cut > 1 && textWidth(svg, [`${text.slice(0, cut)}…`], cls) > maxWidth) cut -= 1;
  return `${text.slice(0, cut)}…`;
}

const runsWord = (n) => `${fmtInt(n)} run${n === 1 ? '' : 's'}`;

dash.draw('forest', (el) => {
  if (!ready(el, 'task_board')) return;
  const board = dash.data('task_board').data;
  const rows = forestRows(board, param('task_top'));
  if (rows.length === 0) {
    message(el, 'No arm of this task has a finished run in this round.');
    return;
  }
  el.replaceChildren();
  const groups = mergeSameRuns(rows).map((g) => {
    const rep = g.rows[0];
    const name = readableArm(rep);
    const ranks = g.rows.map((r) => r.rank);
    const rankText = ranks.length > 1 ? `${Math.min(...ranks)}–${Math.max(...ranks)}.` : `${rep.rank}.`;
    const control = CONTROL_METHODS.includes(rep.method);
    const scores = g.rows.map((r) => readableArm(r).detail);
    return {
      rep,
      control,
      title: `${control ? '' : `${rankText} `}${name.title}`,
      detail: g.rows.length > 1 ? `${g.rows.length} scores, same result (hover to list them)` : name.detail,
      scores,
      runs: jsonList(rep.aucs_iqm).filter(isNum),
    };
  });
  const ppo = board.find((r) => r.method === 'uniform');
  const ppoRuns = ppo ? jsonList(ppo.aucs_iqm).filter(isNum) : [];
  const { svg, width, tip, resize } = chartSvg(
    el, 100,
    `AUC of each arm in the ${rows[0].round_name} of ${rows[0].group}, each run and the interquartile mean of its runs, on a 0 to 1 scale. ${groups.filter((g) => !g.control).slice(0, 3).map((g) => `${g.title}: ${fmtAuc(g.rep.iqm_k)} over ${runsWord(g.runs.length)}`).join('; ')}.${ppo ? ` Plain PPO: ${fmtAuc(ppo.iqm_k)} over ${runsWord(ppoRuns.length)}.` : ''}`,
  );
  const wide = width >= 640;
  const values = groups.map((g) => `${fmtAuc(g.rep.iqm_k)} · ${runsWord(g.runs.length)}`);
  const valueW = textWidth(svg, values, 'rs-dim') + 12;
  const labelW = wide
    ? Math.min(width * 0.36, Math.max(...groups.map((g) => Math.max(textWidth(svg, [g.title]), textWidth(svg, [g.detail], 'rs-dim')))) + 16)
    : 0;
  const [left, right] = [labelW + 8, width - valueW - 8];
  const rowH = wide ? 42 : 62;
  const markY = wide ? 21 : 46;
  const topPad = 46;
  const bottom = topPad + groups.length * rowH;
  resize(bottom + 34);
  const x = d3.scaleLinear().domain([0, 1]).range([left, right]);
  const ticks = [0, 0.25, 0.5, 0.75, 1];

  svg.append('g').selectAll('line').data(ticks).join('line').attr('class', 'rs-gridline')
    .attr('x1', x).attr('x2', x).attr('y1', topPad).attr('y2', bottom);
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${topPad})`)
    .call(d3.axisTop(x).tickValues(ticks).tickFormat(d3.format('.2f')).tickSizeOuter(0));
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${bottom})`)
    .call(d3.axisBottom(x).tickValues(ticks).tickFormat(d3.format('.2f')).tickSizeOuter(0));
  svg.append('text').attr('class', 'rs-dim').attr('x', right).attr('y', bottom + 30)
    .attr('text-anchor', 'end').text('AUC (0 = never succeeded, 1 = succeeded from the first step)');
  if (ppo && isNum(ppo.iqm_k)) {
    const px = x(ppo.iqm_k);
    svg.append('line').attr('x1', px).attr('x2', px).attr('y1', topPad - 6).attr('y2', bottom)
      .style('stroke', 'var(--cds-chart-reference)').attr('stroke-width', 1.5);
    svg.append('text').attr('class', 'rs-dim').attr('y', 12)
      .attr('x', Math.min(Math.max(px, left + 60), right - 60)).attr('text-anchor', 'middle')
      .text(`plain PPO ${fmtAuc(ppo.iqm_k)}`);
  }

  const row = svg.append('g').selectAll('g').data(groups).join('g')
    .attr('transform', (g, i) => `translate(0,${topPad + i * rowH})`);
  row.filter((g, i) => i % 2 === 1).append('rect').attr('x', 0).attr('width', width).attr('height', rowH)
    .style('fill', 'var(--rs-tint)').style('opacity', 0.5);
  const textX = wide ? 0 : left;
  const textMax = wide ? labelW - 8 : right - left;
  row.append('text').attr('class', 'rs-halo').attr('x', textX).attr('y', wide ? 17 : 16)
    .text((g) => fitText(svg, g.title, textMax));
  row.append('text').attr('class', 'rs-dim').attr('x', textX).attr('y', wide ? 33 : 31)
    .text((g) => fitText(svg, g.detail, textMax, 'rs-dim'));
  row.append('text').attr('class', 'rs-dim').attr('x', width).attr('y', markY + 4)
    .attr('text-anchor', 'end').text((g, i) => values[i]);
  const colour = (g) => (g.control ? 'var(--cds-chart-muted)' : dash.colors[0]);
  row.filter((g) => g.runs.length > 1).append('line')
    .attr('x1', (g) => x(d3.min(g.runs))).attr('x2', (g) => x(d3.max(g.runs)))
    .attr('y1', markY).attr('y2', markY).attr('stroke-width', 2).attr('stroke-linecap', 'round')
    .style('stroke', colour).style('opacity', 0.45);
  row.each(function drawRuns(g) {
    d3.select(this).selectAll('circle.rs-seed').data(g.runs).join('circle')
      .attr('class', 'rs-seed').attr('cx', x).attr('cy', markY).attr('r', 3.5)
      .style('fill', 'var(--color-bg)').style('stroke', colour(g)).attr('stroke-width', 1.5);
  });
  row.filter((g) => isNum(g.rep.iqm_k)).append('circle')
    .attr('cx', (g) => x(g.rep.iqm_k)).attr('cy', markY).attr('r', 6)
    .style('fill', colour).style('stroke', 'var(--color-bg)').attr('stroke-width', 2);
  hover(
    row.append('rect').attr('class', 'rs-hit rs-focus').attr('width', width).attr('height', rowH),
    tip,
    (g) => [
      g.title,
      ...(g.scores.length > 1 ? [`scores with the same result: ${g.scores.join(', ')}`] : [g.detail]),
      `AUC ${fmtAuc(g.rep.iqm_k)} (interquartile mean) over ${runsWord(g.runs.length)}; each run: ${g.runs.map(fmtAuc).join(', ') || DASH}`,
      g.control ? 'a control'
        : isNum(g.rep.raw_diff_vs_uniform) ? `lead over plain PPO on the same seeds: ${fmtSigned(g.rep.raw_diff_vs_uniform)}`
          : 'no seed in common with plain PPO',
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
        name: (() => { const n = readableArm(r); return `${n.title}${control(r) ? '' : `, ${n.detail}`}, ${runsWord(curve.n_seeds)}`; })(),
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
    `Learning curves, success rate against environment steps: ${series.map((s) => `${s.name}, ends at ${fmtAuc(s.points[s.points.length - 1].y)}`).join('; ')}.`,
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
    .text('success rate');
  const xTicks = x.ticks(Math.max(2, Math.floor((width - left - rightPad) / 90)));
  svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${height - bottomPad})`)
    .call(d3.axisBottom(x).tickValues(xTicks).tickFormat(d3.format('~s')).tickSizeOuter(0));
  svg.append('text').attr('class', 'rs-dim').attr('x', width - rightPad).attr('y', height - 4)
    .attr('text-anchor', 'end').text('environment steps');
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
      `nearest checkpoint to ${stepText(at)} environment steps`,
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
    ? (isNum(c.best_success) ? `best AUC ${fmtAuc(c.best_success)}, ${fmtInt(c.best_success_runs)} run${c.best_success_runs === 1 ? '' : 's'}` : 'not in final')
    : `${fmtInt(c.n_groups_final)} of ${fmtInt(c.n_groups)} tasks`);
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
      ...(oneGroup && isNum(d.cell.best_success) ? [`best final-round AUC: ${fmtAuc(d.cell.best_success)} over ${runsWord(d.cell.best_success_runs)}`] : []),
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

dash.draw('tbl-leaders', (el) => drawTable(el, 'leaders', {
  empty: 'No task group has final-round results yet.',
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
  slot.append('title').text('most runs any arm of this task has, of 5 planned');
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

// --- time to a trained policy (the sweep's question) ---------------------------------------------
// "Trained": eval success held >= 0.95 through the end of a run (results/training_time.py).
// Times are training seconds; plain PPO's bar on a seed is its time to trained, else its whole
// run, a lower bound. Every number below is read from time_arms, time_curves, score_pairs and
// method_price; nothing is recomputed from the AUC tables.

const TRAINED_FLOOR = 0.95; // training_time.TRAINED_FLOOR
const DENSE_TASKS = ['pendulum_dense', 'arm_dense', 'claw']; // sweep.arms.DENSE_TASKS
const TIER_ORDER = { short: 0, reasoned: 1, case: 2 };
const TIER_TAB = { short: 'task', reasoned: 'task', case: 'cases' };
const TIER_WORDS = { short: 'Results by task', reasoned: 'Results by task', case: 'Case studies' };
const fmtTime = (s) => (isNum(s) ? `${fmtInt(Math.round(s))} s` : 'never');
const fmtMsteps = (x) => (isNum(x) ? `${(x / 1e6).toFixed(1)}M` : 'never');
const configOf = (arm) => String(arm).split('/').slice(1).join('/');
// Result tables come back from SQLite with booleans as 1 / 0.
const isYes = (v) => v === true || v === 1;
const finalOf = (rows) => rows.filter((r) => r.round === FINAL_ROUND);
const byGroupOf = (rows) => {
  const out = new Map();
  for (const r of rows) out.set(r.group, [...(out.get(r.group) ?? []), r]);
  return out;
};

/** The task the Task view shows: the chosen one, else the one it opens on. */
function shownGroup(funnel, leaderboard_r2) {
  return dash.params().task_group ?? openingGroup(funnel, leaderboard_r2);
}

/** Contenders of one task in rank order; with none, the 3 arms that came closest (most runs
 *  trained, then median time), flagged `closest`. */
function contendersOf(arms) {
  const others = arms.filter((a) => a.method !== 'uniform');
  const ranked = others.filter((a) => isYes(a.contender)).sort((a, b) => a.rank - b.rank);
  if (ranked.length) return ranked;
  return others.sort((a, b) => (b.n_trained - a.n_trained)
    || ((isNum(a.median_trained_s) ? a.median_trained_s : Infinity) - (isNum(b.median_trained_s) ? b.median_trained_s : Infinity)))
    .slice(0, 3).map((a) => ({ ...a, closest: true }));
}

function timeRow(a, extra) {
  return {
    row_id: `t-${a.arm}`,
    arm: a.arm,
    config: configOf(a.arm),
    method: a.method,
    score: a.score,
    trained: `${fmtInt(a.n_trained)} of ${fmtInt(a.n_runs)}`,
    time: fmtTime(a.median_trained_s),
    steps: fmtMsteps(a.median_trained_steps),
    first_reach: fmtTime(a.median_first_reach_s),
    dipped: a.n_reached ? `${fmtInt(a.n_dipped)} of ${fmtInt(a.n_reached)}` : DASH,
    wins: isNum(a.wins) ? `${a.wins} won, ${a.losses} lost` : DASH,
    stability: isNum(a.median_stability) ? fixed(a.median_stability, 2) : DASH,
    confidence: a.confidence ?? null,
    ...extra,
  };
}

/** Median time an arm saves against plain PPO. Against a plain PPO that never trained the
 *  saving is a lower bound ("at least"); against one that trained in some runs but whose
 *  median run never did, a median saving hides seeds where the arm was slower: say so. */
function savedText(ppo, top) {
  if (isNum(ppo.median_trained_s)) return fmtTime(top.time_saved_s);
  if (ppo.n_trained > 0) return 'mixed: see Details';
  return `at least ${fmtTime(top.time_saved_s)}`;
}

/** Plain PPO's median time to trained, and when that is never, why. */
function ppoTimeText(ppo) {
  if (ppo.n_trained === 0) return `never (whole run ${fmtTime(ppo.ppo_bar_median_s)})`;
  if (!isNum(ppo.median_trained_s)) return `never (median: ${fmtInt(ppo.n_runs - ppo.n_trained)} of ${fmtInt(ppo.n_runs)} runs never trained)`;
  return fmtTime(ppo.median_trained_s);
}

dash.calc('task_times', {
  title: 'Time to a trained policy, task by task',
  description: 'Per final-round task: plain PPO\'s runs trained (eval success held >= 0.95 to the end) and median time to trained, its bar (median of: time to trained, or the whole run when never trained), the rank-1 contender (an arm trained on at least as many runs as plain PPO whose median time is below that bar), the time it saves, its confidence, the number of contenders by confidence, and where the page discusses the task (the hand-written tier).',
  inputs: ['time_arms', 'verdicts'],
  fn: (time_arms, verdicts) => {
    const tier = new Map(verdicts.filter((v) => v.section === 'task').map((v) => [v.name, v.tier]));
    const out = [];
    for (const [group, arms] of byGroupOf(finalOf(time_arms))) {
      const ppo = arms.find((a) => a.method === 'uniform');
      if (!ppo) continue;
      const cont = arms.filter((a) => isYes(a.contender));
      const top = cont.find((a) => a.rank === 1);
      const n = (c) => cont.filter((a) => a.confidence === c).length;
      out.push({
        row_id: `tt-${group}`,
        group,
        tier: tier.get(group) ?? null,
        ppo_trained: `${fmtInt(ppo.n_trained)} of ${fmtInt(ppo.n_runs)}`,
        ppo_time: ppoTimeText(ppo),
        top_config: top ? configOf(top.arm) : null,
        method: top?.method ?? null,
        score: top?.score ?? null,
        top_trained: top ? `${fmtInt(top.n_trained)} of ${fmtInt(top.n_runs)}` : DASH,
        top_time: top ? fmtTime(top.median_trained_s) : DASH,
        saved: top ? savedText(ppo, top) : DASH,
        confidence: top?.confidence ?? null,
        contenders: cont.length ? `${cont.length} (${n('high')} high, ${n('medium')} medium, ${n('low')} low)` : 'none',
      });
    }
    return out.sort((a, b) => ((TIER_ORDER[a.tier] ?? 9) - (TIER_ORDER[b.tier] ?? 9)) || byText('group')(a, b));
  },
});

dash.calc('task_contenders', {
  title: 'Arms faster than plain PPO on the chosen task',
  description: 'Final round of the task chosen in the Task view: plain PPO, then its contenders in rank order (runs trained, then median time to trained); with no contender, the 3 arms that came closest, marked as such. Times are training seconds; "dipped" counts runs that fell below 0.95 after first reaching it.',
  inputs: ['time_arms', 'funnel', 'leaderboard_r2'],
  fn: (time_arms, funnel, leaderboard_r2) => {
    const group = shownGroup(funnel, leaderboard_r2);
    const arms = finalOf(time_arms).filter((a) => a.group === group);
    const ppo = arms.find((a) => a.method === 'uniform');
    return [
      ...(ppo ? [timeRow(ppo, { place: 'plain PPO' })] : []),
      ...contendersOf(arms).map((a) => timeRow(a, { place: a.closest ? 'closest (slower)' : String(a.rank) })),
    ];
  },
});

dash.calc('combo_counts', {
  title: 'Which method and score beat plain PPO on the most tasks',
  description: 'Per method and score (any settings), over the final round: the tasks where any of its arms ran, where one was a contender (faster to trained than plain PPO), and where one was a high-confidence contender. A pair can only win where it reached the final round.',
  inputs: ['time_arms'],
  fn: (time_arms) => {
    const pairs = new Map();
    for (const a of finalOf(time_arms)) {
      if (a.method === 'uniform') continue;
      const key = `${a.method} | ${a.score ?? '-'}`;
      const p = pairs.get(key) ?? { method: a.method, score: a.score ?? '-', ran: new Set(), won: new Set(), high: new Set() };
      p.ran.add(a.group);
      if (isYes(a.contender)) p.won.add(a.group);
      if (a.confidence === 'high') p.high.add(a.group);
      pairs.set(key, p);
    }
    return [...pairs.values()].map((p) => ({
      row_id: `cc-${p.method}-${p.score}`,
      method: p.method,
      score: p.score,
      tasks_final: p.ran.size,
      tasks_won: p.won.size,
      tasks_high: p.high.size,
      where: [...p.won].sort().join(', ') || DASH,
    })).sort((a, b) => (b.tasks_won - a.tasks_won) || (b.tasks_high - a.tasks_high) || byText('method')(a, b));
  },
});

dash.calc('price_summary', {
  title: 'What a step costs, by method',
  description: 'Final round, per method: the median over tasks of its median training seconds per env step divided by plain PPO\'s on the same task (method_price.price_vs_ppo), the lowest and highest task, and the break-even: the share of plain PPO\'s steps the method must reach trained within to save time (1 / price).',
  inputs: ['method_price'],
  fn: (method_price) => {
    const byMethod = new Map();
    for (const r of finalOf(method_price)) byMethod.set(r.method, [...(byMethod.get(r.method) ?? []), r.price_vs_ppo]);
    return [...byMethod].filter(([m]) => m !== 'uniform').map(([method, prices]) => {
      const mid = median(prices);
      return {
        row_id: `ps-${method}`,
        method,
        tasks: prices.length,
        price: mid,
        price_low: Math.min(...prices),
        price_high: Math.max(...prices),
        break_even: 1 / mid,
      };
    }).sort(desc('price'));
  },
});

dash.calc('pair_summary', {
  title: 'Does the score matter?',
  description: 'score_pairs counted per method and control: arms whose real score did better than the same arm with the score inverted or replaced by random (more runs trained, or as many and sooner), worse, or the same. Random-score pairs share one random arm per task, method and settings, so they are not independent; random_groups counts those random arms once each.',
  inputs: ['score_pairs'],
  fn: (score_pairs) => {
    const out = [];
    for (const control of ['inverted', 'random']) {
      const mine = score_pairs.filter((p) => p.control === control);
      for (const method of [...new Set(mine.map((p) => p.method))].sort()) {
        const m = mine.filter((p) => p.method === method);
        const n = (o) => m.filter((p) => p.outcome === o).length;
        out.push({ row_id: `sp-${control}-${method}`, control, method, pairs: m.length, score_better: n('score'), control_better: n('control'), equal: n('equal') });
      }
    }
    return out;
  },
});

dash.calc('random_groups', {
  title: 'Random score against the real scores, once per group',
  description: 'Each random-score arm of the final round (one per task, method and settings) against the real-score arms of its group: above when it did better than most of them, below when worse than most, else tied.',
  inputs: ['score_pairs'],
  fn: (score_pairs) => {
    const by = new Map();
    for (const p of score_pairs.filter((q) => q.control === 'random')) by.set(p.control_arm, [...(by.get(p.control_arm) ?? []), p.outcome]);
    let above = 0; let below = 0; let tie = 0;
    for (const outs of by.values()) {
      const up = outs.filter((o) => o === 'control').length;
      const down = outs.filter((o) => o === 'score').length;
      if (up > down) above += 1; else if (down > up) below += 1; else tie += 1;
    }
    return [{ row_id: 'rg', groups: by.size, above, below, tie }];
  },
});

dash.calc('dense_cost', {
  title: 'Does a curriculum cost time on the dense tasks?',
  description: 'Final round, per dense task: its curriculum arms (not plain PPO), those faster to trained than plain PPO (contenders), those trained on as many runs but not sooner, those trained on fewer runs than plain PPO, and those never trained.',
  inputs: ['time_arms'],
  fn: (time_arms) => [...byGroupOf(finalOf(time_arms).filter((a) => DENSE_TASKS.includes(a.group)))].map(([group, arms]) => {
    const others = arms.filter((a) => a.method !== 'uniform');
    const ppo = arms.find((a) => a.method === 'uniform');
    const ppoN = ppo ? ppo.n_trained : 0;
    return {
      row_id: `dc-${group}`,
      group,
      arms: others.length,
      faster: others.filter((a) => isYes(a.contender)).length,
      as_often_slower: others.filter((a) => !isYes(a.contender) && a.n_trained >= ppoN && a.n_trained > 0).length,
      fewer: others.filter((a) => a.n_trained < ppoN).length,
      never: others.filter((a) => a.n_trained === 0).length,
      ppo_trained: ppo ? `${fmtInt(ppo.n_trained)} of ${fmtInt(ppo.n_runs)}` : DASH,
      ppo_time: ppo ? ppoTimeText(ppo) : DASH,
    };
  }).sort(byText('group')),
});

dash.calc('below_floor', {
  title: 'Arms that did not train in every run',
  description: 'Final round, per task: arms (not plain PPO) trained in every run, in some, and in none, and for the arms trained in none the best IQM of their final evaluation success (arm_rounds.iqm_final_success): how far they got by the end of the budget.',
  inputs: ['time_arms', 'arm_rounds'],
  fn: (time_arms, arm_rounds) => {
    const finalSuccess = new Map(finalOf(arm_rounds).map((r) => [r.arm, r.iqm_final_success]));
    return [...byGroupOf(finalOf(time_arms))].map(([group, arms]) => {
      const others = arms.filter((a) => a.method !== 'uniform');
      const none = others.filter((a) => a.n_trained === 0);
      const best = none.map((a) => finalSuccess.get(a.arm)).filter(isNum);
      return {
        row_id: `bf-${group}`,
        group,
        all: others.filter((a) => a.n_trained === a.n_runs && a.n_runs > 0).length,
        some: others.filter((a) => a.n_trained > 0 && a.n_trained < a.n_runs).length,
        none: none.length,
        none_best_final: best.length ? Math.max(...best) : null,
      };
    }).sort(byText('group'));
  },
});

const PLANNED_RUNS = [2, 3, 5]; // sweep.scheduler SEEDS_PER_RUNG
dash.calc('round_runs', {
  title: 'Runs per arm in each round',
  description: 'Per round: arms, arms with every planned run finished ok, arms stopped before all planned runs started (dropped early as clearly behind the task leader, or their task halted), and arms whose runs all started but some failed. Seeds are matched by seed % 1000, so a retry counts as its seed.',
  inputs: ['arm_rounds'],
  fn: (arm_rounds) => [0, 1, 2].map((round) => {
    const rows = arm_rounds.filter((r) => r.round === round);
    const planned = PLANNED_RUNS[round];
    const started = (r) => new Set(jsonList(r.seeds).map((s) => s % 1000)).size;
    return {
      row_id: `rr-${round}`,
      round,
      planned,
      arms: rows.length,
      full: rows.filter((r) => r.seeds_ok >= planned).length,
      stopped: rows.filter((r) => r.seeds_ok < planned && started(r) < planned).length,
      failed: rows.filter((r) => r.seeds_ok < planned && started(r) >= planned).length,
    };
  }),
});

// --- drawing: hand-written text, case studies ----------------------------------------------------------

/** Paragraphs and lists from a verdict's blocks, built with textContent only. */
function verdictNodes(row) {
  const spans = (list) => list.map((s) => {
    const node = document.createElement(s.style === 'b' ? 'b' : s.style === 'code' ? 'code' : 'span');
    if (s.style === 'code') node.className = 'rs-code';
    node.textContent = s.text;
    return node;
  });
  return jsonList(row.blocks).map((b) => {
    if (b.kind === 'ul') {
      const ul = document.createElement('ul');
      ul.className = 'rs-limits';
      ul.append(...b.items.map((item) => { const li = document.createElement('li'); li.append(...spans(item)); return li; }));
      return ul;
    }
    const p = document.createElement('p');
    p.className = 'rs-p';
    p.append(...spans(b.spans));
    return p;
  });
}

dash.draw('verdict', (el) => {
  if (!ready(el, 'verdicts', 'funnel', 'leaderboard_r2')) return;
  const key = el.dataset.key === 'task'
    ? `task.${shownGroup(dash.data('funnel').data, dash.data('leaderboard_r2').data)}`
    : el.dataset.key;
  const row = dash.data('verdicts').data.find((v) => v.key === key);
  if (!row) {
    el.replaceChildren();
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const nodes = verdictNodes(row);
  if (el.dataset.key === 'task') {
    const head = document.createElement('h3');
    head.className = 'rs-h3';
    head.textContent = row.tier === 'case' ? row.title : `Takeaway for ${row.title}`;
    nodes.unshift(head);
    if (row.tier === 'case') {
      const more = document.createElement('button');
      more.type = 'button';
      more.className = 'rs-linkbtn';
      more.dataset.tab = 'cases';
      more.textContent = 'Read the case study, with its graph';
      nodes.push(more);
    }
  }
  el.replaceChildren(...nodes);
});

dash.draw('case-studies', (el) => {
  if (!ready(el, 'verdicts', 'time_curves')) return;
  const cases = dash.data('verdicts').data.filter((v) => v.tier === 'case');
  if (!cases.length) {
    message(el, 'No case studies were written for this sweep.');
    return;
  }
  el.replaceChildren();
  for (const row of cases) {
    const article = document.createElement('article');
    article.className = 'rs-q';
    article.id = `case-${row.name}`;
    const head = document.createElement('h3');
    head.className = 'rs-q-title';
    head.textContent = row.title;
    const chart = document.createElement('div');
    chart.className = 'rs-chart';
    article.append(head, ...verdictNodes(row), chart);
    el.append(article);
    timeChart(chart, dash.data('time_curves').data.filter((p) => p.group === row.name));
  }
});

/** Success against training seconds: one small panel per arm (plain PPO first, in grey), one
 *  line per run, all panels on the same time axis, a dashed line at the 0.95 floor. */
function timeChart(el, points) {
  const runs = new Map();
  for (const p of points) runs.set(p.wandb_id, [...(runs.get(p.wandb_id) ?? []), p]);
  if (!runs.size) {
    message(el, 'No evaluations are stored for this task.');
    return;
  }
  const arms = new Map();
  for (const ps of runs.values()) {
    const first = ps[0];
    const a = arms.get(first.arm) ?? { arm: first.arm, place: first.place, contender: first.contender, runs: [] };
    a.runs.push({ slot: first.slot, ps: [...ps].sort((x, y) => x.train_s - y.train_s) });
    arms.set(first.arm, a);
  }
  const order = [...arms.values()].sort((a, b) => a.place - b.place);
  const colour = (place) => (place === 0 ? 'var(--cds-chart-muted)' : dash.colors[place - 1]);
  const nameOf = (a) => (a.place === 0 ? 'plain PPO' : configOf(a.arm));
  const noteOf = (a) => (a.place === 0 ? 'the baseline' : isYes(a.contender) ? 'faster than plain PPO' : 'not faster than plain PPO');
  const maxS = d3.max(points, (p) => p.train_s) || 1;
  const grid = d3.select(el).append('div').attr('class', 'rs-panels');
  for (const a of order) {
    const panel = grid.append('div').attr('class', 'rs-panel');
    panel.append('p').attr('class', 'rs-panel-title').text(nameOf(a));
    panel.append('p').attr('class', 'rs-panel-note').text(noteOf(a));
    const box = panel.append('div').node();
    const height = 170;
    const { svg, width, tip } = chartSvg(box, height, `${nameOf(a)}: success rate against training seconds for each of its ${a.runs.length} runs; the dashed line is the 0.95 floor a run must hold to count as trained.`, 200);
    const left = textWidth(svg, ['1.00'], 'rs-dim') + 8;
    const [topPad, bottomPad, rightPad] = [8, 30, 10];
    const x = d3.scaleLinear().domain([0, maxS]).range([left, width - rightPad]);
    const y = d3.scaleLinear().domain([0, 1]).range([height - bottomPad, topPad]);
    svg.append('g').selectAll('line').data([0, 0.5, 1]).join('line').attr('class', 'rs-gridline')
      .attr('x1', left).attr('x2', width - rightPad).attr('y1', y).attr('y2', y);
    svg.append('g').attr('class', 'rs-axis').selectAll('text').data([0, 0.5, 1]).join('text')
      .attr('x', left - 5).attr('y', y).attr('dy', '0.32em').attr('text-anchor', 'end').text(d3.format('.2f'));
    svg.append('g').attr('class', 'rs-axis').attr('transform', `translate(0,${height - bottomPad})`)
      .call(d3.axisBottom(x).ticks(Math.max(2, Math.floor((width - left - rightPad) / 70))).tickFormat((s) => `${s} s`).tickSizeOuter(0));
    svg.append('line').attr('x1', left).attr('x2', width - rightPad).attr('y1', y(TRAINED_FLOOR)).attr('y2', y(TRAINED_FLOOR))
      .attr('stroke-dasharray', '4 4').style('stroke', 'var(--color-fg-muted)');
    const line = d3.line().x((p) => x(p.train_s)).y((p) => y(p.success));
    const paths = svg.append('g').selectAll('path').data(a.runs).join('path')
      .attr('d', (r) => line(r.ps)).attr('fill', 'none').attr('stroke-width', 1.6)
      .attr('stroke-linejoin', 'round').style('stroke', colour(a.place)).attr('stroke-opacity', 0.9);
    hover(paths, tip, (r) => [`${nameOf(a)}, seed ${r.slot}`, `ends at ${fmtAuc(r.ps[r.ps.length - 1].success)} after ${fmtTime(r.ps[r.ps.length - 1].train_s)} of training`]);
  }
}

dash.draw('tbl-task-times', (el) => drawTable(el, 'task_times'));
dash.draw('tbl-task-contenders', (el) => drawTable(el, 'task_contenders', { empty: 'No final-round arm of this task could be timed.' }));
dash.draw('tbl-combos', (el) => drawTable(el, 'combo_counts', { filter: (r) => r.tasks_won > 0 }));
dash.draw('tbl-price', (el) => drawTable(el, 'price_summary'));
dash.draw('tbl-pairs', (el) => drawTable(el, 'pair_summary'));
dash.draw('tbl-dense-cost', (el) => drawTable(el, 'dense_cost'));
dash.draw('tbl-below-floor', (el) => drawTable(el, 'below_floor'));
dash.draw('tbl-method-price', (el) => drawTable(el, 'method_price', {
  filter: (r) => r.method !== 'uniform' && inGroup('q_group')(r),
  sort: chain(byText('group'), (a, b) => a.round - b.round, desc('price_vs_ppo')),
}));
