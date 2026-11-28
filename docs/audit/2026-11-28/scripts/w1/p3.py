import sys, pickle, re
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
per = pickle.load(open(f"{A}/w1/per.pkl", "rb")); S = sched(); C = conn()
bad = [p for p in per if p["status"] != "ok"]
def cls(e):
    if e is None: return "KILLED (no result line)"
    e2 = re.sub(r"tensor\(\[.*", "tensor(...)", e, flags=re.S)
    e2 = re.sub(r"\d+", "N", e2)
    return e2[:170]
print(len(bad)); 
for k, v in collections.Counter(cls(p["err"]) for p in bad).most_common(): print(v, "|", k)
def tab(keyf, title):
    print("\n" + title)
    tot = collections.Counter(keyf(p) for p in per); f = collections.Counter(keyf(p) for p in bad)
    for k in sorted(tot, key=str): 
        if f[k]: print(f"  {k}: {f[k]}/{tot[k]} = {f[k]/tot[k]:.1%}")
tab(lambda p: p["task"], "by task"); tab(lambda p: p["method"], "by method"); tab(lambda p: p["round"], "by round"); tab(lambda p: (p["task"], p["round"]), "by task,round")
tab(lambda p: (p["task"], p["method"]), "by task,method")
print("\nfailure progress (fraction of budget at last row), by task:")
for t in sorted({p["task"] for p in bad}):
    fr = sorted(round(p["frac"], 3) if p["frac"] is not None else None for p in bad if p["task"] == t and p["err"]); print("  ", t, len(fr), fr[:6], "...", fr[-3:], "evals", collections.Counter(p["n_ev"] for p in bad if p["task"] == t))
# arm-level: failed arms
arms = S["arms"]; ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}
fa = [a for a in arms if a["status"] == "failed"]
print("\nfailed arms", len(fa), collections.Counter((a["arm"]["task"], a["rung"]) for a in fa))
print("failed arms by method x task:"); c = collections.Counter((a["arm"]["task"], a["arm"]["method"]) for a in fa); ct = collections.Counter((a["arm"]["task"], a["arm"]["method"]) for a in arms)
for k in sorted(c): print("  ", k, f"{c[k]}/{ct[k]} arms")
# per arm failure pattern
R = results(); byarm = collections.defaultdict(list)
for r in R: byarm[ids[r["arm_id"]]].append(r)
pat = collections.Counter()
for (i, rung), rs in byarm.items():
    f = sorted(r["seed"] for r in rs if r["status"] == "failed")
    if f: pat[(arms[i]["arm"]["task"], rung, tuple(f), tuple(sorted(r["seed"] for r in rs if r["status"] == "ok")), arms[i]["status"], arms[i]["arm"]["method"] in ("uniform", "point"))] += 1
print("\n(task, rung, failed seeds, ok seeds, arm status now, protected): n arms")
for k, v in sorted(pat.items(), key=str): print("  ", k, v)
# acrobot: share of all arms failed
for t in ("acrobot_swingup_sparse", "claw"):
    a_t = [a for a in arms if a["arm"]["task"] == t]; print(t, "arms", len(a_t), collections.Counter((a["status"], a["rung"]) for a in a_t))
    print("   runs:", collections.Counter((p["round"], p["status"]) for p in per if p["task"] == t))
    print("   failed by method:", collections.Counter(a["arm"]["method"] for a in a_t if a["status"] == "failed"), "total by method:", collections.Counter(a["arm"]["method"] for a in a_t))
print("\nnot-ok runs: W&B summary status field:", collections.Counter(str(p["s_status"]) for p in bad), "summary auc present:", sum(p["s_auc"] is not None for p in bad))
print("wall_s of failed (results.jsonl): sum", sum(p["wall"] or 0 for p in bad), "of total", sum(r["wall_s"] for r in R))
print("res_cost_not_ok:"); [print("  ", dict(r)["n_runs"], dict(r)["status"], dict(r)["status_source"], str(dict(r)["error"])[:120]) for r in C.execute("select * from res_cost_not_ok")]
# full distinct errors (first 400 chars) one per class
seen = set()
for p in bad:
    k = cls(p["err"])
    if k not in seen: seen.add(k); print("\nEXAMPLE", p["name"], "\n", (p["err"] or "")[:500])
