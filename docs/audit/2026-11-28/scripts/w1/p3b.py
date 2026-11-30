import sys, re, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.results.store import read_history_rows
R = results(); S = sched(); C = conn(); ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}
nanerr = [r for r in R if r["status"] == "failed" and "Expected parameter loc" in r["error"]]
print("NaN-loc errors:", len(nanerr), "| visible tensor values contain 'nan':", sum("nan" in r["error"].split("invalid values:")[1] for r in nanerr), "| shape first dim:", collections.Counter(re.search(r"shape \((\d+)", r["error"]).group(1) for r in nanerr))
# acrobot: failure rate by method and round incl. zero-failure methods
per = pickle.load(open(f"{A}/w1/per.pkl", "rb"))
ac = [p for p in per if p["task"] == "acrobot_swingup_sparse"]
print("acrobot runs by method (failed/total):", {m: f"{sum(p['status'] != 'ok' for p in ac if p['method'] == m)}/{sum(1 for p in ac if p['method'] == m)}" for m in sorted({p['method'] for p in ac})})
print("acrobot by round:", {r: f"{sum(p['status'] != 'ok' for p in ac if p['round'] == r)}/{sum(1 for p in ac if p['round'] == r)}" for r in (0, 1, 2)})
# same seed 0, round 0: fail rate; retry (seed 1000) fail rate
r0 = [r for r in R if ids[r["arm_id"]][1] == 0 and S["arms"][ids[r["arm_id"]][0]]["arm"]["task"] == "acrobot_swingup_sparse"]
print("acrobot round 0: seed 0 failed", sum(r["status"] == "failed" for r in r0 if r["seed"] == 0), "/", sum(r["seed"] == 0 for r in r0), "; retry seed 1000 failed", sum(r["status"] == "failed" for r in r0 if r["seed"] == 1000), "/", sum(r["seed"] == 1000 for r in r0))
# acrobot survivors: AUC of ok runs
print("acrobot ok AUCs: max", max(r["auc"] for r in R if r["status"] == "ok" and S["arms"][ids[r["arm_id"]][0]]["arm"]["task"] == "acrobot_swingup_sparse"), "n>0:", sum(r["auc"] > 0 for r in R if r["status"] == "ok" and S["arms"][ids[r["arm_id"]][0]]["arm"]["task"] == "acrobot_swingup_sparse"))
# last history row of a failed acrobot run: any NaN/huge diagnostics before the crash?
w = C.execute("select wandb_id, name from runs where kind='sweep' and status='not_ok' and task='acrobot_swingup_sparse' limit 3").fetchall()
for x in w:
    h = read_history_rows(C, x["wandb_id"]); last = h[-1]
    print(x["name"], "rows", len(h), {k: last.get(k) for k in ("step", "ppo/value_loss", "ppo/approx_kl", "ppo/entropy", "train/curriculum_return", "ppo/explained_var")})
# acrobot final-rung arms and the selection effect
print("acrobot final arms:", [(a["arm"]["method"], kwd(a["arm"]["method_kw"]), a["arm"]["score"]) for a in S["arms"] if a["arm"]["task"] == "acrobot_swingup_sparse" and a["status"] == "final"])
# InvalidStartState
for r in R:
    if r["status"] == "failed" and "InvalidStartState" in r["error"]:
        i, rung = ids[r["arm_id"]]; a = S["arms"][i]; print("InvalidStartState:", a["arm"]["task"], a["arm"]["method"], kwd(a["arm"]["method_kw"]), a["arm"]["score"], kwd(a["arm"]["score_kw"]), "seed", r["seed"], "arm status", a["status"], "wall", round(r["wall_s"]))
