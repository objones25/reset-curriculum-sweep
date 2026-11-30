"""Q2 (families), Q3 (score vs random / inverted), Q4 bits. Run-level, from `runs` only."""
import math, json, sqlite3
from collections import defaultdict, Counter
import numpy as np
from scipy import stats as ss
from common import *

R = [r for r in runs() if r["status"] == "ok"]
c = conn()
mx = dict(c.execute("select wandb_id, max(success) from curve_points group by 1"))
for r in R: r["learn"] = mx.get(r["wandb_id"], 0) >= 0.5
groups = sorted({r["group_label"] for r in R})
RN = {0: "Round 1", 1: "Round 2", 2: "Final"}

print("######## Q2: method families, per round, run-level")
for g in ["cartpole_swingup_sparse", "pendulum_sparse", "ramp_deceptive", "maze_narrow", "maze_coinflip"]:
    print(f"\n=== {g}")
    for rd in (0, 1, 2):
        G = [r for r in R if r["group_label"] == g and r["round"] == rd]
        bym = defaultdict(list)
        for r in G: bym[r["method"]].append(r)
        print(f"  {RN[rd]}:")
        for m, v in sorted(bym.items(), key=lambda kv: -np.mean([r['auc'] for r in kv[1]])):
            a = [r["auc"] for r in v]; arms_ = defaultdict(list)
            for r in v: arms_[r["arm_label"]].append(r["auc"])
            am = [np.mean(x) for x in arms_.values()]
            print(f"    {m:14s} arms {len(arms_):3d} runs {len(v):3d} mean AUC {np.mean(a):.3f} median {np.median(a):.3f} sd(runs) {np.std(a, ddof=1) if len(a)>1 else float('nan'):.3f} learned {sum(r['learn'] for r in v)}/{len(v)}  arm-mean range {min(am):.3f}..{max(am):.3f}")
        samples = [[r["auc"] for r in v] for m, v in bym.items() if m not in PROTECTED and len(v) >= 3]
        if len(samples) >= 2 and any(np.ptp(np.concatenate(samples)) > 0 for _ in [0]):
            try:
                h, p = ss.kruskal(*samples); print(f"    Kruskal-Wallis across non-control methods with >=3 runs: H={h:.2f} p={p:.4f} (runs treated as independent; arms differ in score/p_task)")
            except ValueError as e: print("    KW undefined:", e)

print("\n######## Q2b: Round 1 (unselected, 1 seed/arm, 8.07M steps): learned counts by method, all 11 groups")
for g in groups:
    G = [r for r in R if r["group_label"] == g and r["round"] == 0]
    if not G: continue
    bym = defaultdict(list)
    for r in G: bym[r["method"]].append(r)
    print(f"  {g:26s} " + " ".join(f"{m}:{sum(r['auc']>0.01 for r in v)}/{len(v)}" for m, v in sorted(bym.items())) + "   (AUC>0.01)")

print("\n######## Q3: score vs random (same group, method, method_kw, round)")
def pairs(kind):
    out = []
    idx = defaultdict(dict)
    for r in R:
        idx[(r["group_label"], r["round"], r["method"], r["method_kw"], r["score"], r["score_kw"])][r["seed"]] = r["auc"]
    for (g, rd, m, mk, sc, sk), d in idx.items():
        if sc in (None, "random", "inverted", "visit_count", "steps_to_reward"): continue
        if kind == "random":
            other = idx.get((g, rd, m, mk, "random", "{}"))
        else:
            ik = json.dumps({"inner": sc, "inner_kw": json.loads(sk)}, sort_keys=True, separators=(",", ":"))
            other = idx.get((g, rd, m, mk, "inverted", ik))
            if other is None:
                cands = [k for k in idx if k[:4] == (g, rd, m, mk) and k[4] == "inverted" and json.loads(k[5]).get("inner") == sc and json.loads(k[5]).get("inner_kw") == json.loads(sk)]
                other = idx[cands[0]] if cands else None
        if not other: continue
        common = sorted(set(d) & set(other))
        out.append(dict(g=g, rd=rd, m=m, mk=mk, sc=sc, sk=sk, a=[d[s] for s in sorted(d)], b=[other[s] for s in sorted(other)],
                        pa=[d[s] for s in common], pb=[other[s] for s in common]))
    return out
for kind in ("random", "inverted"):
    P = pairs(kind)
    print(f"\n-- scored arm vs its {kind} counterpart: {len(P)} pairs")
    for rd in (0, 1, 2):
        Q = [p for p in P if p["rd"] == rd]
        if not Q: continue
        d_all = np.array([np.mean(p["a"]) - np.mean(p["b"]) for p in Q])
        nz = [p for p in Q if any(v > 0 for v in p["a"] + p["b"])]
        d = np.array([np.mean(p["a"]) - np.mean(p["b"]) for p in nz])
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        sp = ss.binomtest(pos, pos + neg, 0.5).pvalue if pos + neg else float("nan")
        # cluster by group: mean diff per group
        bg = defaultdict(list)
        for p, x in zip(nz, d): bg[p["g"]].append(x)
        print(f"  {RN[rd]}: pairs {len(Q)}, with any non-zero AUC {len(nz)}; mean diff (score - {kind}) {d.mean() if len(d) else float('nan'):+.4f}, median {np.median(d) if len(d) else float('nan'):+.4f}; score better/worse {pos}/{neg} (sign test p={sp:.3f}; pairs are NOT independent: share the {kind} arm and the seeds)")
        for g, x in sorted(bg.items()):
            print(f"      {g:26s} n={len(x):3d} mean diff {np.mean(x):+.4f} better/worse {sum(v>0 for v in x)}/{sum(v<0 for v in x)}")
        # seed counts
        print(f"      seed counts of scored side {dict(Counter(len(p['a']) for p in nz))}; paired common seeds {dict(Counter(len(p['pa']) for p in nz))}")
    # final-round paired by seed
    Q = [p for p in P if p["rd"] == 2 and len(p["pa"]) >= 3 and any(v > 0 for v in p["pa"] + p["pb"])]
    dd = [np.mean(np.array(p["pa"]) - np.array(p["pb"])) for p in Q]
    if dd:
        print(f"  Final, pairs with >=3 common seeds: {len(Q)}; mean paired diff {np.mean(dd):+.4f}; per-pair range {min(dd):+.3f}..{max(dd):+.3f}; |diff|>0.1: {sum(abs(x)>0.1 for x in dd)}")
        # by score name
        bs = defaultdict(list)
        for p, x in zip(Q, dd): bs[(p["m"], p["sc"])].append(x)
        for k, x in sorted(bs.items()): print(f"      {k[0]:14s} {k[1]:18s} n={len(x):2d} mean {np.mean(x):+.4f} range {min(x):+.3f}..{max(x):+.3f}")

print("\n######## Q3b: Round 1 rank of `random` among the 12 scores of its method (unselected)")
for g in groups:
    for m in ("ball", "buffer_scored", "genetic", "walk"):
        G = [r for r in R if r["group_label"] == g and r["round"] == 0 and r["method"] == m]
        if not G or max(r["auc"] for r in G) <= 0.01: continue
        rnd = [r for r in G if r["score"] == "random"]
        if not rnd: continue
        a = rnd[0]["auc"]; others = [r["auc"] for r in G if r["score"] != "random"]
        print(f"  {g:26s} {m:14s} random AUC {a:.3f}; scored arms n={len(others)} mean {np.mean(others):.3f} max {max(others):.3f}; scored arms above random: {sum(o > a for o in others)}/{len(others)}")

print("\n######## identical-looking arms: final-round arms in one group whose AUC vectors agree within 0.002 on every seed (n>=3)")
for g in groups:
    arms_ = defaultdict(dict)
    for r in R:
        if r["group_label"] == g and r["round"] == 2: arms_[r["arm_label"]][r["seed"]] = r["auc"]
    L = [(k, v) for k, v in arms_.items() if len(v) >= 3 and max(v.values()) > 0]
    n = 0; ex = []
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            (ka, va), (kb, vb) = L[i], L[j]
            if set(va) == set(vb) and all(abs(va[s] - vb[s]) < 0.002 for s in va) and np.ptp(list(va.values())) > 0.05:
                n += 1; ex.append((ka.split("/", 1)[1], kb.split("/", 1)[1]))
    if n: print(f"  {g}: {n} near-identical pairs, e.g. {ex[:4]}")
