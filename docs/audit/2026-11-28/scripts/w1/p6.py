import sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
C = conn(); cal = json.load(open(f"{A}/state/calibration.json"))
T = [dict(r) for r in C.execute("select * from runs where kind='tuning' order by created_at")]
print("tuning runs", len(T), "created", T[0]["created_at"], "..", T[-1]["created_at"], "| first sweep run:", C.execute("select min(created_at) from runs where kind='sweep'").fetchone()[0])
print("calibration keys", len(cal["batches"]), "entries", sum(len(v) for v in cal["batches"].values()), {k: v for k, v in cal.items() if k != "batches"}.keys())
print("key families:", collections.Counter(k.split("/")[0] for k in cal["batches"]), "entries by family:", collections.Counter(k.split("/")[0] for k, v in cal["batches"].items() for _ in v))
e0 = next(iter(cal["batches"].values()))[0]; print("entry fields:", list(e0))
ent = [dict(e, _key=k) for k, v in cal["batches"].items() for e in v]
print("entry status:", collections.Counter((e["key"].split("/")[0], e["family"], e["status"]) for e in ent))
print("tuning run by (task, method, state, status):", collections.Counter((t["task"], t["method"], t["score"], t["status"]) for t in T))
cfgs = [json.loads(t["config_json"]) for t in T]
print("tuning (task,num_envs,lr,budget,seed) x n:"); c = collections.Counter((c["task"], c["num_envs"], c["ppo"]["lr"], c["step_budget"], c["seed"], c["rollout_len"]) for c in cfgs)
print("  distinct", len(c), "max multiplicity", max(c.values()))
# match entries to runs: (task, num_envs, lr, seed)
ek = collections.Counter((e["family"], e["num_envs"], e["lr"], e["seed"], e["status"] == "ok") for e in ent)
tk = collections.Counter((c["task"], c["num_envs"], c["ppo"]["lr"], c["seed"], t["status"] == "ok") for c, t in zip(cfgs, T))
print("entries", sum(ek.values()), "runs", sum(tk.values()), "| identical multisets:", ek == tk)
print("  only in calibration:", sorted((ek - tk).items())[:12]); print("  only in W&B:", sorted((tk - ek).items())[:12])
# numeric: final_return / steps_per_s vs summary
sm = [json.loads(t["summary_json"]) for t in T]
print("tuning summary keys sample:", sorted(sm[0])[:40])
by = collections.defaultdict(list)
for c_, t, s_ in zip(cfgs, T, sm): by[(c_["task"], c_["num_envs"], c_["ppo"]["lr"], c_["seed"], c_["step_budget"])].append((t, s_))
print("entry step-budget fields?", {k: e0.get(k) for k in e0 if "step" in k or "iters" in k})
# tuning runs in sweep tables?
tids = {t["wandb_id"] for t in T}
used = set()
for r in C.execute("select wandb_ids, duplicate_wandb_ids from res_arm_rounds"): used |= set(json.loads(r[0])) | set(json.loads(r[1]))
print("tuning wandb ids in res_arm_rounds:", len(tids & used), "| arm_rounds ids:", len(used), "= sweep runs:", C.execute("select count(*) from runs where kind='sweep'").fetchone()[0])
print("tuning runs with status_source=state:", sum(t["status_source"] == "state" for t in T), "| tuning arm_ids that are also sweep arm_ids:", len({t["arm_id"] for t in T} & {r[0] for r in C.execute("select distinct arm_id from runs where kind='sweep'")}), "| in state_arms:", len({t["arm_id"] for t in T} & {r[0] for r in C.execute("select arm_id from state_arms")}))
print("tuning round/ step budgets:", collections.Counter((t["round"], t["step_budget"]) for t in T))
print("sum over res_arm_rounds seeds_total:", C.execute("select sum(seeds_total), sum(seeds_ok), sum(seeds_not_ok), sum(seeds_running), sum(duplicate_runs) from res_arm_rounds").fetchone()[:])
print("cost tables n_runs:", C.execute("select sum(n_runs) from res_cost_by_method").fetchone()[0], C.execute("select sum(n_runs) from res_cost_by_score").fetchone()[0], C.execute("select sum(n_runs) from res_cost_not_ok").fetchone()[0], [tuple(r) for r in C.execute("select distinct kind from res_cost_by_method")])
print("tuning errors:", collections.Counter((t["task"], (json.loads(t["summary_json"]).get("status"))) for t in T if t["status"] != "ok"))
print("calibration failed entries:", collections.Counter((e["family"], e["error"][:60]) for e in ent if e["status"] != "ok"))
# chosen settings: calibration plan vs sweep configs
plan_keys = [k for k in cal if k != "batches"]; print({k: cal[k] for k in plan_keys})
sw = collections.defaultdict(set)
for r in C.execute("select task, config_json from runs where kind='sweep'"):
    c_ = json.loads(r[1]); sw[r[0]].add((c_["num_envs"], c_["ppo"]["lr"]))
print("sweep (num_envs, lr) per task:", dict(sw))
# which calibration config entries exist per family: lr choices and results
for fam in sorted({e["family"] for e in ent}):
    rows = [(e["key"].split("/")[0], e["num_envs"], e["n_workers"], e["lr"], e["status"], None if e["final_return"] is None else round(e["final_return"], 2), None if e["steps_per_s"] is None else round(e["steps_per_s"])) for e in ent if e["family"] == fam and e["key"].startswith("config")]
    print(fam, rows)
