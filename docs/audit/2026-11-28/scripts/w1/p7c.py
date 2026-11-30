import sys, hashlib
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.results.store import read_history
C = conn()
runs = [dict(r) for r in C.execute("select wandb_id, task, task_kw, method, method_kw, score, score_kw, seed, round, auc from runs where kind='sweep' and status='ok'")]
for r in runs:
    H = read_history(C, r["wandb_id"])
    r["sig"] = hashlib.md5(json.dumps([H.get("ppo/value_loss"), H.get("ppo/policy_loss"), H.get("train/curriculum_return"), H.get("eval/return")]).encode()).hexdigest()
cell = collections.defaultdict(dict)
for r in runs: cell[(r["task"], r["task_kw"], r["round"], r["method"], r["method_kw"], r["seed"])][(r["score"], r["score_kw"])] = r
def pair(a, b, name):
    n = same = pos = 0; bym = collections.Counter(); tot = collections.Counter()
    for k, d in cell.items():
        if a in d and b in d:
            n += 1; tot[k[3]] += 1
            if d[a]["sig"] == d[b]["sig"]: same += 1; bym[k[3]] += 1; pos += d[a]["auc"] > 0
    print(f"{name}: identical {same}/{n} pairs (AUC>0 in {pos});", {m: f"{bym[m]}/{tot[m]}" for m in sorted(tot)})
pair(("success_band", '{"form":"pq"}'), ("success_band", '{"form":"sgs"}'), "success_band pq vs sgs")
pair(("slope", '{"form":"signed"}'), ("slope", '{"form":"fast_minus_slow"}'), "slope signed vs fast_minus_slow")
pair(("slope", '{"form":"signed"}'), ("slope", '{"form":"abs"}'), "slope signed vs abs")
pair(("critic_loss", '{"form":"max_mc"}'), ("critic_loss", '{"form":"abs_gae"}'), "critic_loss max_mc vs abs_gae")
pair(("random", '{}'), ("rnd", '{}'), "random vs rnd")
pair(("random", '{}'), ("success_classifier", '{}'), "random vs success_classifier")
# base vs inverted(base)
n = same = 0; bym = collections.Counter(); tot = collections.Counter()
for k, d in cell.items():
    for (sc, kw), r in d.items():
        if sc == "inverted":
            j = json.loads(kw); base = (j["inner"], json.dumps(j.get("inner_kw", {}), sort_keys=True, separators=(",", ":")))
            if base in d:
                n += 1; tot[(k[3], j["inner"])] += 1
                if d[base]["sig"] == r["sig"]: same += 1; bym[(k[3], j["inner"])] += 1
print(f"score vs inverted(score), same seed: identical {same}/{n};", {str(m): f"{bym[m]}/{tot[m]}" for m in sorted(tot) if bym[m]})
print("score_kw sample:", list({r["score_kw"] for r in runs})[:6])
