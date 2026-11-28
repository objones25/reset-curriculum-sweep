import sys, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
S = sched(); R = results(); C = conn()
ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}; arms = S["arms"]
status_at = pickle.load(open(f"{A}/w1/status_at.pkl", "rb"))
res_n = collections.defaultdict(list)  # (i, rung) -> [(n, status, seed)]
for n, r in enumerate(R, 1): res_n[ids[r["arm_id"]]].append((n, r["status"], r["seed"]))
def g(a): return a["arm"]["task"] + (str(kwd(a["arm"]["task_kw"])) if a["arm"]["task_kw"] else "")
need = S["config"]["seeds_per_rung"]
print("FINAL arms: ok seeds at rung 2 (need 5)")
tab = collections.defaultdict(collections.Counter)
for i, a in enumerate(arms):
    if a["status"] == "final": tab[g(a)][sum(1 for n, s, sd in res_n[(i, 2)] if s == "ok")] += 1
tot = collections.Counter()
for k in sorted(tab): print("  ", k, dict(sorted(tab[k].items()))); tot.update(tab[k])
print("   ALL", dict(sorted(tot.items())), "final arms with <5 ok seeds:", sum(v for k, v in tot.items() if k < 5), "of", sum(tot.values()))
print("\nPRUNED arms: ok seeds at their rung when pruned, and whether prune came with the arm's own-rung seeds complete")
pk = collections.Counter(); pk_g = collections.defaultdict(collections.Counter); late = []
for i, a in enumerate(arms):
    if a["status"] != "pruned": continue
    hist = status_at[i]; n_p = next(n for n, s, r in hist if s == "pruned"); rung = a["rung"]
    before = [x for x in res_n[(i, rung)] if x[0] <= n_p]; after = [x for x in res_n[(i, rung)] if x[0] > n_p]
    if after: late.append((i, after))
    nok = sum(1 for x in before if x[1] == "ok")
    pk[(rung, nok)] += 1
    if rung == 2: pk_g[g(a)][nok] += 1
print("  (rung, ok seeds at prune): n arms", dict(sorted(pk.items())))
print("  results recorded after the arm's prune:", late)
print("  rung-2 prunes by group:", {k: dict(v) for k, v in sorted(pk_g.items())})
print("  protected arms pruned:", [a for a in arms if a["status"] == "pruned" and a["arm"]["method"] in ("uniform", "point")])
print("\nARMS with more results than the rung needs, or seeds outside range:")
for (i, rung), xs in res_n.items():
    base = collections.Counter(sd % 1000 for n, s, sd in xs if s == "ok")
    if any(v > 1 for v in base.values()) or any(sd % 1000 >= need[rung] for n, s, sd in xs) or any(sd // 1000 > (3 if arms[i]["arm"]["method"] in ("uniform", "point") else 1) for n, s, sd in xs): print("  ", i, rung, xs)
print("  (none above = clean)")
# retries: every seed>=1000 has a failed predecessor
bykey = {(ids[r["arm_id"]], r["seed"]): (n, r["status"]) for n, r in enumerate(R, 1)}
badretry = [(k, v) for k, v in bykey.items() if k[1] >= 1000 and not (bykey.get((k[0], k[1] - 1000), (10**9, ""))[1] == "failed" and bykey[(k[0], k[1] - 1000)][0] < v[0])]
print("retries without an earlier failed attempt:", badretry)
unretried = [(arms[k[0][0]]["arm"]["task"], arms[k[0][0]]["arm"]["method"], arms[k[0][0]]["status"], k) for k, v in bykey.items() if v[1] == "failed" and (k[0], k[1] + 1000) not in bykey]
print("failed attempts with no retry recorded:", len(unretried), collections.Counter((u[2], u[3][1] // 1000) for u in unretried)); print("   ", [u for u in unretried if u[2] != "failed"])
# arms 'failed' but with ok seeds; share of failed arms that had an ok seed (information discarded)
fa = [(i, a) for i, a in enumerate(arms) if a["status"] == "failed"]
print("failed arms with >=1 ok result at their rung:", sum(1 for i, a in fa if any(s == "ok" for n, s, sd in res_n[(i, a["rung"])])), "of", len(fa))
# the report's ranking rung
REP = report(); print("report: groups with common_seeds==1:", sum(gr["common_seeds"] == 1 for gr in REP["groups"]), "of", len(REP["groups"]), "provisional:", REP["provisional"])
# uniform seeds at final per group
print("uniform ok seeds at rung 2 by group:", {g(a): sum(1 for n, s, sd in res_n[(i, 2)] if s == "ok") for i, a in enumerate(arms) if a["arm"]["method"] == "uniform"})
# wall-clock order sanity: results.jsonl order vs W&B end timestamps
rows = {(r["arm_id"], r["seed"]): r for r in C.execute("select arm_id, seed, created_at, summary_json from runs where kind='sweep'")}
ends = [json.loads(rows[(r["arm_id"], r["seed"])]["summary_json"]).get("_timestamp") for r in R]
inv = sum(1 for a, b in zip(ends, ends[1:]) if a and b and b < a - 30); print("results.jsonl order vs W&B end time: inversions >30s:", inv, "of", len(ends))
starts = sorted(rows[(r["arm_id"], r["seed"])]["created_at"] for r in R); print("first run created", starts[0], "last", starts[-1])
# run created before its arm reached that rung? (start time vs promotion result index)
import datetime as dt
def ts(s): return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
viol = 0
for n, r in enumerate(R, 1):
    i, rung = ids[r["arm_id"]]; hist = status_at[i]
    n_enter = next((nn for nn, s, rg in hist if rg == rung), None)   # result index after which the arm was at this rung
    if n_enter and n_enter > 0:
        t_enter = ends[n_enter - 1]; t_start = ts(rows[(r["arm_id"], r["seed"])]["created_at"])
        if t_enter and t_start < t_enter - 5: viol += 1
    n_out = next((nn for nn, s, rg in hist if s in ("pruned", "failed") ), None)
    if n_out and n_out < n: 
        t_out = ends[n_out - 1]; t_start = ts(rows[(r["arm_id"], r["seed"])]["created_at"])
        if t_out and t_start > t_out + 5: print("   RUN STARTED AFTER ARM STOPPED", r["arm_id"], r["seed"])
print("runs created >5 s before their arm entered the rung:", viol)
