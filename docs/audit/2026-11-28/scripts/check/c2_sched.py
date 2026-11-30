"""Fact-check: scheduler claims from state files only (no Scheduler class)."""
import json, sys, collections, math, statistics as st
A = sys.argv[1]
S = json.load(open(f"{A}/state/scheduler.json"))
res = collections.defaultdict(list)
allres = [json.loads(l) for l in open(f"{A}/state/results.jsonl")]
for r in allres: res[r["arm_id"]].append(r)
arms = S["arms"]; PROT = {"uniform", "point"}
idat = {}
for i, rung, aid in S["arm_ids"]: idat[(i, rung)] = aid
def grp(a): return a["arm"]["task"] + (json.dumps(a["arm"]["task_kw"]) if a["arm"]["task_kw"] else "")
def lab(i):
    a = arms[i]["arm"]; return f'{a["method"]}{a["method_kw"]}/{a["score"]}{a["score_kw"]}'
def ok(i, rung): return [r for r in res.get(idat.get((i, rung)), []) if r["status"] == "ok"]
def okauc(i, rung): return [r["auc"] for r in ok(i, rung)]
print("arms", len(arms), collections.Counter(a["status"] for a in arms))
# ---- Round 1
tot_pi = tot_xi = tot_xa = tot_pa = 0; ngi = 0; ball_pruned_idx = 0
r0groups = collections.defaultdict(list)
for i, a in enumerate(arms):
    if (i, 0) in idat: r0groups[grp(a)].append(i)
print("R1 groups", len(r0groups), "arms", sum(map(len, r0groups.values())))
for g, idx in r0groups.items():
    cont = [i for i in idx if arms[i]["arm"]["method"] not in PROT]
    failed0 = [i for i in cont if arms[i]["status"] == "failed" and arms[i]["rung"] == 0]
    cand = [i for i in cont if i not in failed0]
    key = {}
    for i in cand:
        o = ok(i, 0); assert len(o) == 1, (g, i, len(o)); r = o[0]
        key[i] = (r["auc"], 1.0 if r["reached_reward"] else 0.0, -(r["steps_to_first_reward"] if r["steps_to_first_reward"] is not None else math.inf))
    prom = [i for i in cand if (i, 1) in idat]; cut = [i for i in cand if (i, 1) not in idat]
    kp = {key[i] for i in prom}; kc = {key[i] for i in cut}; tie = kp & kc
    pi = sum(1 for i in prom if key[i] in tie); xi = sum(1 for i in cut if key[i] in tie)
    # is cut consistent w/ index among tie?
    if tie:
        ngi += 1
        assert max(i for i in prom if key[i] in tie) < min(i for i in cut if key[i] in tie), g
        ball_pruned_idx += sum(1 for i in cut if key[i] in tie and arms[i]["arm"]["method"] == "ball")
    # did keys 2,3 decide? any promoted/cut pair with same auc but different key
    samea = {k[0] for k in kp} & {k[0] for k in kc}
    k23 = bool(samea) and not tie
    tot_pi += pi; tot_xi += xi; tot_xa += len(cut) - xi; tot_pa += len(prom) - pi
    bm = collections.Counter(arms[i]["arm"]["method"] for i in prom)
    print(f"{g:42s} cont {len(cont)} failed {len(failed0)} quota {len(prom)} distinct keys {len(set(key.values()))} prom_idx {pi} cut_idx {xi} cut_auc {len(cut)-xi} keys2/3 decided {k23} | {dict(bm)}")
print("R1 TOTAL groups by index", ngi, "promoted by index", tot_pi, "pruned by index", tot_xi, "pruned on AUC", tot_xa, "promoted on evidence", tot_pa, "ball pruned by index", ball_pruned_idx)
# ---- one-seed prunes at rung>=1
one = collections.Counter(); allp = collections.Counter(); byg = collections.Counter()
for i, a in enumerate(arms):
    if a["status"] == "pruned" and a["rung"] >= 1:
        n = len(okauc(i, a["rung"])); allp[(a["rung"], n)] += 1
        if n == 1: one[a["rung"]] += 1; byg[(grp(a), a["rung"])] += 1
print("pruned at rung>=1 by (rung, n ok seeds):", sorted(allp.items()))
print("one-seed prunes:", dict(one), sum(one.values())); print(" by group:", dict(byg))
D = json.load(open(f"{A}/w2/decisions.json"))
p1 = [p for p in D["prunes"] if len(p["aucs"]) == 1]
print("W2 replay: prunes", len(D["prunes"]), "1-seed", len(p1), "leader 1 seed", sum(1 for p in p1 if len(p["leader_aucs"]) == 1), "by rung", collections.Counter((p["rung"], len(p["leader_aucs"]) == 1) for p in p1))
print("  min n_with_results at a 1-seed prune:", min(p["n_with_results"] for p in p1), sorted(collections.Counter(p["n_with_results"] for p in p1).items())[:6])
# maze R2
for g in ("maze", "arm_dense"):
    rr = 1 if g == "maze" else 2
    mem = [i for i, a in enumerate(arms) if grp(a) == g and (i, rr) in idat]
    nonc = [i for i in mem if arms[i]["arm"]["method"] not in PROT]
    p1s = [i for i in nonc if arms[i]["status"] == "pruned" and arms[i]["rung"] == rr and len(okauc(i, rr)) == 1]
    print(g, "round idx", rr, "members", len(mem), "non-control", len(nonc), "pruned at 1 seed", len(p1s), "status", collections.Counter((arms[i]["status"], arms[i]["rung"]) for i in mem))
    if g == "maze":
        for i in nonc:
            if (i, 2) in idat or len(okauc(i, 1)) > 1: print("   survivor/multi-seed:", lab(i), okauc(i, 1), arms[i]["status"], arms[i]["rung"])
        z = [okauc(i, 1)[0] for i in p1s]; print("   pruned one-seed AUC ==0:", sum(1 for x in z if x == 0), "of", len(z))
# ---- ramp_deceptive R2 promotion
mem = [i for i, a in enumerate(arms) if grp(a) == "ramp_deceptive" and (i, 1) in idat and a["arm"]["method"] not in PROT]
prom = [i for i in mem if (i, 2) in idat]; cut = [i for i in mem if (i, 2) not in idat]
print("ramp R2 non-control", len(mem), "promoted", len(prom), "cut", len(cut), "seeds/arm", collections.Counter(len(okauc(i, 1)) for i in mem), "cut status", collections.Counter((arms[i]["status"], arms[i]["rung"]) for i in cut))
coll = lambda i: any(x < 0.5 for x in okauc(i, 1)); mean = lambda i: st.mean(okauc(i, 1))
print("  arms with collapsed seed (<0.5):", sum(map(coll, mem)), "promoted among them", sum(map(coll, prom)), "cut among them", sum(map(coll, cut)))
print("  runs collapsed", sum(1 for i in mem for x in okauc(i, 1) if x < 0.5), "of", sum(len(okauc(i, 1)) for i in mem))
lo = min(mean(i) for i in prom); print("  lowest promoted mean", round(lo, 3), "cut with higher mean than lowest winner", sum(1 for i in cut if mean(i) > lo), "| cut with mean > median promoted mean", sum(1 for i in cut if mean(i) > st.median(mean(i) for i in prom)), "| cut with mean > max promoted", sum(1 for i in cut if mean(i) > max(mean(j) for j in prom)))
print("  mean of means promoted", round(st.mean(map(mean, prom)), 3), "cut", round(st.mean(map(mean, cut)), 3))
ball = [i for i in mem if arms[i]["arm"]["method"] == "ball"]
print("  ball arms in R2", len(ball), "promoted", sum(1 for i in ball if i in prom), "runs", sum(len(okauc(i, 1)) for i in ball), "min ball AUC", min(x for i in ball for x in okauc(i, 1)))
json.dump({"ramp_ball_r2_ids": [idat[(i, 1)] for i in ball]}, open(f"{A}/check/ramp_ball.json", "w"))
print("  by-mean top21 overlap with promoted:", len(set(sorted(mem, key=lambda i: -mean(i))[:21]) & set(prom)))
# ---- final arms & uniform seeds
fin = [i for i, a in enumerate(arms) if a["status"] == "final"]
h = collections.Counter(len(okauc(i, arms[i]["rung"])) for i in fin); print("final arms", len(fin), "rungs", collections.Counter(arms[i]["rung"] for i in fin), "ok seeds hist", sorted(h.items()), "under 5:", sum(v for k, v in h.items() if k < 5))
u = {grp(arms[i]): len(okauc(i, 2)) for i in fin if arms[i]["arm"]["method"] == "uniform"}; print("uniform final ok seeds per group:", u, "| groups", len(u), "with 1:", sum(1 for v in u.values() if v == 1))
pt = {grp(arms[i]): len(okauc(i, 2)) for i in fin if arms[i]["arm"]["method"] == "point"}; print("point:", collections.Counter(pt.values()))
# ---- failures / retries
fa = [i for i, a in enumerate(arms) if a["status"] == "failed"]; print("failed arms", len(fa), collections.Counter(arms[i]["arm"]["task"] for i in fa))
rt = [r for r in allres if r["seed"] >= 1000]; print("retry results", len(rt), collections.Counter(r["status"] for r in rt), "first retries (1000-1999):", collections.Counter(r["status"] for r in rt if r["seed"] < 2000))
aid2task = {aid: arms[i]["arm"]["task"] for i, rung, aid in S["arm_ids"]}
print("  retries by task/status", collections.Counter((aid2task[r["arm_id"]], r["status"]) for r in rt))
print("results", len(allres), collections.Counter(r["status"] for r in allres))
# ---- R2 index cuts: all-equal UCB groups
tot = 0; ballcut = 0; origcut = 0; ng = 0
for g in sorted({grp(a) for a in arms}):
    mem = [i for i, a in enumerate(arms) if grp(a) == g and (i, 1) in idat and a["arm"]["method"] not in PROT and not (a["status"] == "failed" and a["rung"] == 1)]
    live = [i for i in mem if not (arms[i]["status"] == "pruned" and arms[i]["rung"] == 1 and len(okauc(i, 1)) < 3)]
    full = [i for i in live if len(okauc(i, 1)) == 3]
    prom = [i for i in full if (i, 2) in idat]; cut = [i for i in full if (i, 2) not in idat]
    if full and cut and all(x == 0 for i in full for x in okauc(i, 1)):
        ng += 1; tot += len(cut); bc = sum(1 for i in cut if arms[i]["arm"]["method"] == "ball"); ballcut += bc
        oc = sum(1 for i in cut if (i, 0) in idat); origcut += oc
        print(f"  R2 all-zero index cut {g}: live {len(full)} promoted {len(prom)} cut {len(cut)} (ball cut {bc}, original R1 arms cut {oc}, original promoted {sum(1 for i in prom if (i,0) in idat)}, expansions promoted {sum(1 for i in prom if (i,0) not in idat)})")
print("R2 all-zero groups", ng, "cut", tot, "ball cut by index", ballcut, "original arms cut", origcut)
