"""Q1: does choosing start states help on sparse tasks. Run-level 'learned' rates by method/round,
uniform evidence across rounds, finalists' fresh seeds, Fisher tests."""
import math, json, sqlite3
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import fisher_exact
from common import *

R = [r for r in runs() if r["status"] == "ok"]
c = conn()
mx = dict(c.execute("select wandb_id, max(success) from curve_points group by 1"))
# success by 24.2M steps (the Round-2 budget) for horizon-matched comparisons
mx24 = dict(c.execute("select wandb_id, max(success) from curve_points where env_steps<=24400000 group by 1"))
LEARN = 0.5
for r in R:
    r["learn"] = mx.get(r["wandb_id"], 0) >= LEARN
    r["learn24"] = mx24.get(r["wandb_id"], 0) >= LEARN
groups = sorted({r["group_label"] for r in R})
out = {}
for g in groups:
    G = [r for r in R if r["group_label"] == g]
    U = [r for r in G if r["method"] == "uniform"]; P = [r for r in G if r["method"] == "point"]
    print(f"\n=== {g}")
    for name, X in (("uniform", U), ("point", P)):
        print(f"  {name}: " + "; ".join(f"R{rd+1}: AUC {[round(r['auc'],3) for r in sorted(X,key=lambda r:r['seed']) if r['round']==rd]} learned {sum(r['learn'] for r in X if r['round']==rd)}/{sum(r['round']==rd for r in X)}" for rd in (0,1,2)))
    for rd in (0, 1, 2):
        T = [r for r in G if r["round"] == rd and r["method"] not in PROTECTED]
        if not T: continue
        bym = defaultdict(list)
        for r in T: bym[r["method"]].append(r)
        s_ = ", ".join(f"{m} {sum(r['learn'] for r in v)}/{len(v)}" for m, v in sorted(bym.items()))
        print(f"  round {rd+1} learned(max eval success>=0.5)/runs: all non-control {sum(r['learn'] for r in T)}/{len(T)} | {s_}")
    # horizon-matched (first 24.4M steps): every run at rounds 2 and 3
    T = [r for r in G if r["round"] >= 1 and r["method"] not in PROTECTED]
    C = [r for r in G if r["round"] >= 1 and r["method"] in PROTECTED]
    Uc = [r for r in U if r["round"] >= 1]
    # unselected population: round-2 (rung 1) runs only
    T1 = [r for r in T if r["round"] == 1]; U1 = [r for r in U if r["round"] == 1]; C1 = [r for r in C if r["round"] == 1]
    a, b = sum(r["learn24"] for r in T1), len(T1); cu, du = sum(r["learn24"] for r in U1), len(U1); cc, dc = sum(r["learn24"] for r in C1), len(C1)
    if b and du:
        p_u = fisher_exact([[a, b - a], [cu, du - cu]])[1]; p_c = fisher_exact([[a, b - a], [cc, dc - cc]])[1]
        print(f"  Round-2 population, learned within 24M: non-control {a}/{b} vs uniform {cu}/{du} (Fisher p={p_u:.3f}); vs uniform+point {cc}/{dc} (p={p_c:.3f})")
    # final round: fresh seeds (3,4) only
    F = [r for r in G if r["round"] == 2 and r["method"] not in PROTECTED]
    fresh = [r for r in F if r["seed"] % 1000 >= 3]
    U2 = [r for r in U if r["round"] == 2]
    if F:
        print(f"  final round: non-control learned {sum(r['learn'] for r in F)}/{len(F)} runs ({len({r['arm_label'] for r in F})} arms); fresh seeds 3-4: {sum(r['learn'] for r in fresh)}/{len(fresh)}; uniform {sum(r['learn'] for r in U2)}/{len(U2)}; point {sum(r['learn'] for r in P if r['round']==2)}/{sum(r['round']==2 for r in P)}")
        a, b = sum(r["learn"] for r in F), len(F); cu, du = sum(r["learn"] for r in U2), len(U2)
        C2 = [r for r in C if r["round"] == 2]; cc, dc = sum(r["learn"] for r in C2), len(C2)
        print(f"    Fisher final non-control vs uniform p={fisher_exact([[a,b-a],[cu,du-cu]])[1]:.3f}; vs uniform+point p={fisher_exact([[a,b-a],[cc,dc-cc]])[1]:.4f}")
        # horizon-matched: final runs' first 24M + round-2 controls pooled (distinct seeds only for controls)
        a24 = sum(r["learn24"] for r in F)
        useeds = {}
        for r in Uc: useeds.setdefault(r["seed"], []).append(r["learn24"])
        cu = sum(any(v) for v in useeds.values()); du = len(useeds)
        print(f"    horizon-matched (learned within 24M): final non-control {a24}/{len(F)}; uniform distinct seeds over rounds 2-3: {cu}/{du}; Fisher p={fisher_exact([[a24,len(F)-a24],[cu,du-cu]])[1]:.4f}")
