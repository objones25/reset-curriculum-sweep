"""Cost-adjusted view: equal-wall AUC from perf/wall_s at each evaluation (exact times in the histories).
Horizon = median total wall of the group's final-round uniform runs. Own trapezoid code."""
import math, json, sqlite3, sys
from collections import defaultdict
import numpy as np
from common import *
from resetsweep.results.store import read_history

c = conn()
R = [r for r in runs() if r["status"] == "ok" and r["round"] == 2]
def eq_auc(t, y, H):
    area = 0.0
    for (t0, y0), (t1, y1) in zip(zip(t, y), zip(t[1:], y[1:])):
        if t0 >= H: break
        e = min(t1, H); ye = y0 + (y1 - y0) * (e - t0) / (t1 - t0) if t1 > t0 else y1
        area += (e - t0) * (y0 + ye) / 2
    area += y[-1] * max(0.0, H - t[-1])
    return area / H
GROUPS = sys.argv[1:] or ["arm_sparse", "cartpole_swingup_sparse", "maze_coinflip", "maze_infeasible", "maze_narrow", "pendulum_sparse", "ramp_deceptive", "claw", "pendulum_dense"]
for g in GROUPS:
    G = [r for r in R if r["group_label"] == g]
    series = {}
    for r in G:
        h = read_history(c, r["wandb_id"])
        pts = [(w, s) for w, s in zip(h.get("perf/wall_s", []), h.get("eval/success", [])) if isinstance(w, (int, float)) and isinstance(s, (int, float)) and math.isfinite(w) and math.isfinite(s)]
        if len(pts) < 2: continue
        series[r["wandb_id"]] = ([p[0] for p in pts], [p[1] for p in pts])
        r["wall_last"] = pts[-1][0]
    G = [r for r in G if r["wandb_id"] in series]
    U = [r for r in G if r["method"] == "uniform"]
    H = float(np.median([r["wall_last"] for r in U]))
    arms_ = defaultdict(list)
    for r in G:
        r["eq"] = eq_auc(*series[r["wandb_id"]], H); arms_[r["arm_label"]].append(r)
    bym = defaultdict(list)
    for r in G: bym[r["method"]].append(r["wall_last"] / H)
    print(f"\n=== {g}: horizon = uniform's wall {H:.0f}s (n={len(U)}); runs {len(G)}; first eval at wall {np.median([series[r['wandb_id']][0][0] for r in G]):.1f}s")
    print("  wall time relative to uniform (median by method):", {m: round(float(np.median(v)), 2) for m, v in sorted(bym.items())})
    rows = []
    for lab, v in arms_.items():
        rows.append(dict(lab=lab.split("/", 1)[1], n=len(v), step=my_iqm([r["auc"] for r in v]), eq=my_iqm([r["eq"] for r in v]), wall=float(np.median([r["wall_last"] for r in v])) / H, method=v[0]["method"]))
    full = [x for x in rows if x["n"] >= max(2, min(5, max(x["n"] for x in rows)) - 0) or x["method"] in PROTECTED]
    rs = sorted(full, key=lambda x: -x["step"]); re_ = sorted(full, key=lambda x: -x["eq"])
    rank_eq = {x["lab"]: i + 1 for i, x in enumerate(re_)}
    from scipy.stats import spearmanr
    print(f"  arms compared (max seed count or controls): {len(full)}; Spearman(per-step IQM, equal-wall IQM) = {spearmanr([x['step'] for x in full],[x['eq'] for x in full])[0]:.3f}")
    print("  top 6 per step ->  per-step IQM | equal-wall IQM | wall x uniform | equal-wall rank")
    for x in rs[:6]: print(f"    {x['lab'][:64]:64s} n={x['n']} {x['step']:.3f} | {x['eq']:.3f} | {x['wall']:.2f} | {rank_eq[x['lab']]}")
    print("  top 3 per second:")
    for x in re_[:3]: print(f"    {x['lab'][:64]:64s} n={x['n']} {x['step']:.3f} | {x['eq']:.3f} | {x['wall']:.2f}")
    for x in full:
        if x["method"] in PROTECTED: print(f"    control {x['lab']:10s} n={x['n']} per-step {x['step']:.3f} | equal-wall {x['eq']:.3f} | per-step rank {rs.index(x)+1} equal-wall rank {rank_eq[x['lab']]}")
    fam = defaultdict(list)
    for x in full: fam[x["method"]].append(x)
    print("  family medians (per-step IQM -> equal-wall IQM):", {m: (round(float(np.median([x['step'] for x in v])), 3), round(float(np.median([x['eq'] for x in v])), 3)) for m, v in sorted(fam.items())})
