// Prints, for every row of an exported dataset file (argv[2]) that has a verdict, what the page
// would print for it: [{row_id, text}]. Used by tests/results/test_dashboard.py.
import { readFileSync } from 'node:fs';
import { H } from './load_app.mjs';

const { rows } = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = rows
  .filter((r) => r.verdict !== null && r.verdict !== undefined)
  .map((r) => ({
    row_id: r.row_id,
    text: H.verdictText(r.verdict, r.claim, r.evidence, r.statuses, H.liveArms(r), r.sweep_finished),
  }));
process.stdout.write(JSON.stringify(out));
