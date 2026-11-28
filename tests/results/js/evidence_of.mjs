// Prints what the page's evidenceText returns for every case in a JSON file (argv[2]):
// [{evidence, statuses, sweep_finished, verdict, k}] -> [text]. tests/results/test_dashboard.py
// pins the list to common.evidence_words.
import { readFileSync } from 'node:fs';
import { H } from './load_app.mjs';

const cases = JSON.parse(readFileSync(process.argv[2], 'utf8'));
const out = cases.map((c) => H.evidenceText(c.evidence, c.statuses, c.sweep_finished, c.verdict, c.k));
process.stdout.write(JSON.stringify(out));
