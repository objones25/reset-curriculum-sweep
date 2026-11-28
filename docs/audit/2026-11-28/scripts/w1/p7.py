import sys, hashlib
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
C = conn(); REP = report(); S = sched()
# 1. the 6 cross-check rows = exactly the groups with a ranked own_success / visited_count arm
def two_kw(a): return a["method"] in ("own_success", "visited_count")
g6 = sorted({g["task"] for g in REP["groups"] if any(a["method"] in ("own_success", "visited_count") for a in g["arms"])})
cc = sorted(r[0].split(":")[0].replace("group ", "") for r in C.execute("select problem from res_cross_check"))
print("groups with ranked own_success/visited_count arms:", g6); print("cross_check rows:", cc, "equal:", g6 == cc)
print("ranked arms skipped by the pipeline's value comparison (label never matched):", sum(1 for g in REP["groups"] for a in g["arms"] if a["method"] in ("own_success", "visited_count")), "of", sum(len(g["arms"]) for g in REP["groups"]))
# 2. identical curves between different runs
runs = {r["wandb_id"]: r for r in C.execute("select wandb_id, name, task, task_kw, method, score, arm_id, arm_label, seed, round, auc, status from runs where kind='sweep' and status='ok'")}
cur = collections.defaultdict(list)
for p in C.execute("select wandb_id, env_steps, success, ret from curve_points order by wandb_id, env_steps"):
    if p["wandb_id"] in runs: cur[p["wandb_id"]].append((p["env_steps"], p["success"], p["ret"]))
h = collections.defaultdict(list)
for w, pts in cur.items():
    r = runs[w]
    h[(r["task"], r["task_kw"], r["round"], hashlib.md5(json.dumps([(s, x) for _, s, x in pts]).encode()).hexdigest())].append(w)
dup = {k: v for k, v in h.items() if len(v) > 1}
print("\ngroups of ok runs (same task, round) with IDENTICAL eval success+return curves:", len(dup), "covering runs:", sum(map(len, dup.values())))
kinds = collections.Counter()
ex = []
for k, v in dup.items():
    rs = [runs[w] for w in v]
    same_arm = len({r["arm_id"] for r in rs}) == 1; same_seed = len({r["seed"] for r in rs}) == 1
    meths = tuple(sorted({r["method"] for r in rs}))
    kinds[(k[0], k[2], "same arm, different seeds" if same_arm else ("different arms, same seed" if same_seed else "different arms and seeds"), meths if len(meths) < 3 else f"{len(meths)} methods", "auc>0" if rs[0]["auc"] > 0 else "auc=0")] += len(v)
    if len(ex) < 6 and not same_arm: ex.append([(r["arm_label"], r["seed"], round(r["auc"], 4)) for r in rs][:4])
for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])[:40]: print("  ", v, k)
print("examples:"); [print("   ", e) for e in ex]
# 3. ok runs with auc exactly 0, by round
print("\nok runs with AUC exactly 0:", [tuple(r) for r in C.execute("select round, sum(auc=0), count(*) from runs where kind='sweep' and status='ok' group by 1")])
