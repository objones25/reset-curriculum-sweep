from common import *
C = conn(); R = results(); S = sched()
print("results lines", len(R), "n_results", S["n_results"])
keys = collections.Counter((r["arm_id"], r["seed"]) for r in R)
print("dup result keys", sum(v > 1 for v in keys.values()))
print("result status", collections.Counter(r["status"] for r in R))
runs = C.execute("select * from runs where kind='sweep'").fetchall()
wk = collections.Counter((r["arm_id"], r["seed"]) for r in runs)
print("wandb sweep runs", len(runs), "distinct keys", len(wk), "dups", {k: v for k, v in wk.items() if v > 1})
print("in results not in wandb:", [k for k in keys if k not in wk])
extra = [k for k in wk if k not in keys]
print("in wandb not in results:", extra)
ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}
print("arm_ids", len(ids), "distinct (i,rung)", len({v for v in ids.values()}))
for k in extra:
    i, rung = ids[k[0]]
    r = [x for x in runs if (x["arm_id"], x["seed"]) == k][0]
    print("  ", k, S["arms"][i], "idrung", rung, "| wandb state", r["state"], r["status"], r["status_source"], "auc", r["auc"], "env_steps_total", r["env_steps_total"], "created", r["created_at"], "name", r["name"])
    sj = json.loads(r["summary_json"]); print("    summary keys", len(sj), {k2: sj[k2] for k2 in list(sj)[:8]})
    h = C.execute("select n_rows from run_history where wandb_id=?", (r["wandb_id"],)).fetchone(); print("    history rows", h[0], "curve pts", C.execute("select count(*) from curve_points where wandb_id=?", (r["wandb_id"],)).fetchone()[0])
print("running in scheduler:", [(S["arms"][j["arm"]]["arm"], j, [a for a,(i,rg) in ids.items() if i==j["arm"] and rg==j["rung"]]) for j in S["running"]])
# arm ids unknown
print("wandb arm_ids not in scheduler:", len({r["arm_id"] for r in runs} - set(ids)), "result arm_ids not in scheduler:", len({r["arm_id"] for r in R} - set(ids)))
# arm_ids in scheduler with no run at all
used = {r["arm_id"] for r in runs}
norun = [(aid, ids[aid]) for aid in ids if aid not in used]
print("scheduler arm_ids with no wandb run:", len(norun))
c = collections.Counter((S["arms"][i]["status"], S["arms"][i]["rung"], rung) for aid, (i, rung) in norun); print("   by (arm status, arm rung, id rung):", c)
for aid,(i,rung) in norun[:60]: print("    ", aid, rung, S["arms"][i])
# arms with no results at all
has = collections.Counter(ids[r["arm_id"]][0] for r in R)
print("arms with zero results:", [(i, S["arms"][i]) for i in range(len(S["arms"])) if i not in has])
# state_arms vs scheduler
sa = {r["arm_id"]: r for r in C.execute("select * from state_arms")}
bad = [aid for aid, (i, rung) in ids.items() if aid not in sa or sa[aid]["status"] != S["arms"][i]["status"] or sa[aid]["rung"] != S["arms"][i]["rung"]]
print("state_arms rows", len(sa), "mismatch vs scheduler", len(bad), "extra", len(set(sa) - set(ids)))
print("arm status", collections.Counter(a["status"] for a in S["arms"]), "by rung", sorted(collections.Counter((a["status"], a["rung"]) for a in S["arms"]).items()))
# run status vs results
rs = {(r["arm_id"], r["seed"]): r for r in R}
mm = collections.Counter()
for r in runs:
    k = (r["arm_id"], r["seed"])
    if k in rs:
        exp = "ok" if rs[k]["status"] == "ok" else "not_ok"
        mm[(exp == r["status"], r["status_source"], rs[k]["status"], r["state"], (rs[k]["error"] == r["error"]))] += 1
    else: mm[("noresult", r["status"], r["status_source"], r["state"])] += 1
print("run status vs results:", mm)
# retries
print("seeds >=1000 in results:", collections.Counter((r["seed"] // 1000, r["status"]) for r in R))
print("wandb state x status:", collections.Counter((r["state"], r["status"]) for r in runs))
print("wandb attempt/base_seed consistent:", all(r["seed"] % 1000 == r["base_seed"] and r["seed"] // 1000 == r["attempt"] for r in runs))
