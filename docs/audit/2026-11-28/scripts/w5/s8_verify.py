"""Verify pipeline p-values/verdicts on sampled groups; dense check on claw; paired views; front-runner by seed 0 vs all seeds."""
import math, json, sqlite3, itertools
from collections import defaultdict, Counter
import numpy as np
from common import *
from s3_final import perm_p, bh

c = conn(); c.row_factory = sqlite3.Row
lb = [dict(r) for r in c.execute("select * from res_leaderboard_r2")]
print("#### pipeline final-round leaderboard: p_perm / p_bh / verdict recomputed with own code on its own k-seed inputs")
for g in ("claw", "ramp_deceptive", "pendulum_sparse"):
    rows = [r for r in lb if r["group"] == g and r["p_perm"] is not None and r["p_bh"] is not None]
    ps = []; bad = 0
    for r in rows:
        a, b = json.loads(r["aucs_k"]), json.loads(r["uniform_aucs_k"])
        p = perm_p(a, b); ps.append(p); bad += abs(p - r["p_perm"]) > 1e-9
    q = bh(ps); badq = sum(abs(x - r["p_bh"]) > 1e-9 for x, r in zip(q, rows))
    vb = sum((("better" if np.mean(json.loads(r["aucs_k"])) > np.mean(json.loads(r["uniform_aucs_k"])) else "worse") if x <= 0.10 + 1e-9 else "no clear difference") != r["verdict"] for x, r in zip(q, rows))
    print(f"  {g}: tested rows {len(rows)}; p_perm mismatches {bad}; p_bh mismatches {badq}; verdict mismatches {vb}; min p {min(ps):.4f}; min BH p {min(q):.3f}; k={rows[0]['k']}")

print("\n#### front-runner per group: pipeline (first k seeds) vs all ok seeds (arms with the group's max seed count)")
for g in sorted({r["group"] for r in lb}):
    rows = [r for r in lb if r["group"] == g]
    top = min(rows, key=lambda r: r["rank"])
    F = json.load(open(Path(__file__).parent / f"final_{g.replace('[','_').replace(']','').replace('=','')}.json"))
    mxn = max(len(x["seeds"]) for x in F if x["method"] not in PROTECTED)
    full = sorted([x for x in F if len(x["seeds"]) == mxn and x["method"] not in PROTECTED], key=lambda x: -x["iqm"])
    me = next(x for x in F if x["lab"] == top["arm"])
    rank_all = 1 + sum(x["iqm"] > me["iqm"] for x in F if x["method"] not in PROTECTED and len(x["seeds"]) >= len(me["seeds"]))
    print(f"  {g:26s} k={top['k']} pipeline #1: {top['arm'].split('/',1)[1][:52]:52s} IQM_k {top['iqm_k']:.3f} | its all-seed IQM {me['iqm']:.3f} (n={len(me['seeds'])}), rank among arms with >= as many seeds: {rank_all} | best at max seeds (n={mxn}): {full[0]['lab'].split('/',1)[1][:45]} {full[0]['iqm']:.3f}")

print("\n#### claw (uniform has 5 seeds): paired by seed, arm - uniform")
F = json.load(open(Path(__file__).parent / "final_claw.json"))
u = next(x for x in F if x["method"] == "uniform"); pt = next(x for x in F if x["method"] == "point")
ua = np.array(u["aucs"])
print("  uniform", [round(v, 3) for v in u["aucs"]], "mean", round(float(ua.mean()), 4), " point mean", round(float(np.mean(pt["aucs"])), 4))
def signflip_p(d):
    d = np.array(d); obs = abs(d.mean()); n = len(d); cnt = 0
    for signs in itertools.product((1, -1), repeat=n): cnt += abs((d * signs).mean()) >= obs - 1e-12
    return cnt / 2 ** n
res = []
for x in F:
    if x["method"] in PROTECTED: continue
    d = np.array(x["aucs"]) - ua
    res.append((x["lab"], x["method"], float(d.mean()), int((d > 0).sum()), signflip_p(d)))
dm = np.array([r[2] for r in res])
print(f"  87 arms: mean of (arm - uniform) {dm.mean():+.4f}; range {dm.min():+.4f}..{dm.max():+.4f}; arms above uniform on all 5 seeds: {sum(r[3]==5 for r in res)}; on 0 seeds: {sum(r[3]==0 for r in res)}")
print(f"  exact paired sign-flip min p (5 seeds) = {2/32:.4f}; arms at that minimum: {sum(abs(r[4]-2/32)<1e-9 for r in res)}; BH over 87 at q=0.10 would need p<= {0.10*sum(abs(r[4]-2/32)<1e-9 for r in res)/87:.4f}")
bm = defaultdict(list)
for r in res: bm[r[1]].append(r[2])
print("  by method mean diff vs uniform:", {m: (round(float(np.mean(v)), 4), len(v)) for m, v in sorted(bm.items())})
print("  per-seed: mean over 87 arms minus uniform:", [round(float(np.mean([x['aucs'][i] for x in F if x['method'] not in PROTECTED]) - ua[i]), 4) for i in range(5)])
# dense check re-derivation: bootstrap CI of mean diff, margin -0.05
def dci(a, b, seed=0, n=2000):
    rng = np.random.default_rng(seed); a = np.array(a); b = np.array(b); out = np.empty(n)
    for i in range(n): out[i] = a[rng.integers(a.size, size=a.size)].mean() - b[rng.integers(b.size, size=b.size)].mean()
    return np.quantile(out, [.025, .975])
dc = {r["arm"]: dict(r) for r in c.execute("select * from res_dense_check where \"group\"='claw'")}
mis = 0; mine = Counter()
for x in F:
    if x["method"] == "uniform": continue
    lo, hi = dci(x["aucs"], u["aucs"]); row = dc.get(x["lab"])
    v = "doesn't hurt" if lo > -0.05 else ("hurts" if hi < -0.05 else "inconclusive"); mine[v] += 1
    if row and (abs(lo - row["ci_low"]) > 1e-9 or v != row["verdict"]): mis += 1
print(f"  dense check (CI of mean diff vs margin -0.05) re-derived: {dict(mine)}; mismatches with res_dense_check: {mis} of {len(dc)}")
print("  the one 'hurts':", [k.split('/',1)[1] for k, r in dc.items() if r["verdict"] == "hurts"], "; inconclusive methods:", dict(Counter(r["method"] for r in dc.values() if r["verdict"] == "inconclusive")))

print("\n#### ramp_deceptive: paired by seed vs uniform and vs point")
F = json.load(open(Path(__file__).parent / "final_ramp_deceptive.json"))
u = next(x for x in F if x["method"] == "uniform"); pt = next(x for x in F if x["method"] == "point")
fails = lambda x: [i for i, v in enumerate(x["aucs"]) if v < 0.5]
print("  uniform failed seeds", fails(u), " point failed seeds", fails(pt))
fc = Counter()
for x in F:
    if x["method"] in PROTECTED or len(x["aucs"]) != 5: continue
    for i in fails(x): fc[i] += 1
print("  non-control arms (n=5) with AUC<0.5, by seed index:", dict(sorted(fc.items())), "of", sum(1 for x in F if x['method'] not in PROTECTED and len(x['aucs'])==5))
bm = defaultdict(lambda: [0, 0, 0])
for x in F:
    if len(x["aucs"]) != 5: continue
    bm[x["method"]][0] += 1; bm[x["method"]][1] += (len(fails(x)) == 0); bm[x["method"]][2] += sum(v >= 0.5 for v in (x["aucs"][1], x["aucs"][3]))
print("  by method: arms, arms solving all 5 seeds, solved runs on the two seeds uniform fails (1 and 3):", {m: tuple(v) for m, v in bm.items()})
g5 = [x for x in F if x["method"] == "genetic" and len(x["aucs"]) == 5 and not fails(x)]
d = [np.mean(np.array(x["aucs"]) - np.array(pt["aucs"])) for x in g5]
print(f"  genetic arms solving all 5: {len(g5)}; their mean AUC minus point (fixed start): mean {np.mean(d):+.4f}, range {min(d):+.4f}..{max(d):+.4f}")
print("  score split of genetic arms solving all 5:", dict(Counter(x["score"] for x in g5)), " vs genetic arms failing a seed:", dict(Counter(x["score"] for x in F if x["method"]=="genetic" and len(x["aucs"])==5 and fails(x))))

print("\n#### pendulum_sparse: uniform 3 seeds")
F = json.load(open(Path(__file__).parent / "final_pendulum_sparse.json"))
u = next(x for x in F if x["method"] == "uniform")
A = [x for x in F if x["method"] not in PROTECTED and len(x["aucs"]) >= 3]
d = [x["mean"] - u["mean"] for x in A]
print(f"  arms n>=3: {len(A)}; mean diff vs uniform: mean {np.mean(d):+.3f}, range {min(d):+.3f}..{max(d):+.3f}; above {sum(v>0 for v in d)}; uniform seeds {[round(v,3) for v in u['aucs']]}; pooled non-control run mean {np.mean([v for x in A for v in x['aucs']]):.3f}")
