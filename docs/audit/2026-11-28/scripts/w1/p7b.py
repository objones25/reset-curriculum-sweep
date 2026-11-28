import sys, hashlib
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.results.store import read_history
C = conn()
runs = {r["wandb_id"]: r for r in C.execute("select wandb_id, task, task_kw, method, method_kw, score, score_kw, arm_id, arm_label, seed, round, auc from runs where kind='sweep' and status='ok'")}
# full-training identity: hash of the ppo/value_loss + ppo/policy_loss + train/curriculum_return series
h = collections.defaultdict(list)
for w, r in runs.items():
    H = read_history(C, w)
    sig = hashlib.md5(json.dumps([H.get("ppo/value_loss"), H.get("ppo/policy_loss"), H.get("train/curriculum_return"), H.get("eval/return")]).encode()).hexdigest()
    h[(r["task"], r["task_kw"], r["round"], sig)].append(w)
dup = {k: v for k, v in h.items() if len(v) > 1}
n = sum(map(len, dup.values()))
print("clusters of ok runs whose WHOLE training series (value loss, policy loss, curriculum return, eval return) are bit-identical:", len(dup), "runs:", n, "of", len(runs), "| redundant runs:", n - len(dup))
c = collections.Counter(); posauc = 0; vary = collections.Counter()
for k, v in dup.items():
    rs = [runs[w] for w in v]
    if rs[0]["auc"] > 0: posauc += len(v)
    c[(tuple(sorted({r["method"] for r in rs})), k[2])] += len(v)
    d = []
    if len({r["seed"] for r in rs}) > 1: d.append("seed")
    if len({r["method"] for r in rs}) > 1: d.append("method")
    if len({r["method_kw"] for r in rs}) > 1: d.append("method_kw")
    if len({(r["score"], r["score_kw"]) for r in rs}) > 1: d.append("score")
    vary[tuple(d)] += len(v)
print("with AUC > 0:", posauc); print("what differs inside a cluster:", dict(vary))
for k, v in sorted(c.items(), key=lambda kv: -kv[1]): print("  ", v, k)
# per method: share of its ok runs that are a bit-identical copy of another arm's run
tot = collections.Counter((r["method"]) for r in runs.values()); inn = collections.Counter(runs[w]["method"] for v in dup.values() for w in v)
print("share of ok runs in an identical cluster, by method:", {m: f"{inn[m]}/{tot[m]}" for m in sorted(tot)})
big = max(dup.values(), key=len); print("largest cluster:", len(big), [(runs[w]["arm_label"], runs[w]["seed"]) for w in big][:8])
# final-round leaderboards: arms in identical clusters
fin = collections.Counter((k[0] + (k[1] if k[1] != "{}" else "")) for k, v in dup.items() if k[2] == 2 for w in v); print("round-2 runs in identical clusters by group:", dict(fin))
print("\nAUC>0 clusters:")
for k, v in dup.items():
    rs = [runs[w] for w in v]
    if rs[0]["auc"] > 0: print("  ", k[2], [(r["arm_label"], r["seed"], round(r["auc"], 5)) for r in rs])
print("cross-method clusters (first 8):"); i = 0
for k, v in dup.items():
    rs = [runs[w] for w in v]
    if len({r["method"] for r in rs}) > 1 and i < 8: i += 1; print("  ", k[2], [(r["arm_label"], r["seed"]) for r in rs])
print("cross-method clusters by task:", collections.Counter(k[0] for k, v in dup.items() if len({runs[w]["method"] for w in v}) > 1))
print("round-2 ramp_deceptive / pendulum_sparse clusters:")
for k, v in dup.items():
    if k[2] == 2 and k[0] in ("ramp_deceptive", "pendulum_sparse"): print("  ", [(runs[w]["arm_label"], runs[w]["seed"], round(runs[w]["auc"], 4)) for w in v])
