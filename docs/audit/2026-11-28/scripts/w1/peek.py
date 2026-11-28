import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.results.store import read_history_rows
C = conn()
r = C.execute("select * from runs where kind='sweep' and status='ok' and method='walk' and round=1 limit 1").fetchone()
print(r["name"], r["config_json"]); print(r["summary_json"][:3000])
h = read_history_rows(C, r["wandb_id"]); print(len(h)); 
for row in h[:4] + h[-3:]: print({k: v for k, v in row.items() if v is not None})
ev = [row for row in h if row.get("eval/success") is not None]; print(len(ev), [ (e["step"], e.get("_step")) for e in ev])
