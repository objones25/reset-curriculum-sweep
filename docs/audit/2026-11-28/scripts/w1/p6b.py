import sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
C = conn(); cal = json.load(open(f"{A}/state/calibration.json"))
T = [dict(r) for r in C.execute("select * from runs where kind='tuning' order by created_at")]
ent = [e for v in cal["batches"].values() for e in v]
print("probe entries:", [(e["key"], e["label"], e["num_envs"], e["lr"], e["status"], e["final_return"], e["steps_per_s"]) for e in ent if e["key"].startswith("probe")])
def lab(t): return f"{t['task']}/{t['method']}/{t['score'] or '-'}"
# multiset match on (label, num_envs, lr, seed, status, final_return)
def r6(x): return None if x is None else round(float(x), 6)
ek = collections.Counter((e["label"], e["num_envs"], e["lr"], e["seed"], e["status"] == "ok", r6(e["final_return"])) for e in ent)
tk = collections.Counter()
for t in T:
    c = json.loads(t["config_json"]); s = json.loads(t["summary_json"])
    fr = s.get("eval/return"); fr = None if (fr is None or isinstance(fr, str)) else fr
    tk[(lab(t), c["num_envs"], c["ppo"]["lr"], c["seed"], t["status"] == "ok", r6(fr) if t["status"] == "ok" else None)] += 1
print("multiset equal on (label,num_envs,lr,seed,ok,final_return≈eval/return):", ek == tk, "| only cal:", list((ek - tk).items())[:5], "| only wandb:", list((tk - ek).items())[:5])
# steps_per_s cannot be matched 1:1 for identical jobs; compare sorted lists per (label,num_envs,lr)
print("labels in tuning runs (arm_label col):", collections.Counter(t["arm_label"] for t in T).most_common(12))
print("tuning eval_every==budget:", all(json.loads(t["config_json"])["eval_every_steps"] == json.loads(t["config_json"])["step_budget"] for t in T))
print("tuning auc present:", sum(t["auc"] is not None for t in T), "auc_verified:", collections.Counter(t["auc_verified"] for t in T), "curve points per tuning run:", collections.Counter(r[0] for r in C.execute("select count(*) from curve_points c join runs r using(wandb_id) where r.kind='tuning' group by wandb_id")))
