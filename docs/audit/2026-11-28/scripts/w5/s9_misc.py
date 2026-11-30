"""Rank agreement between rounds (own Spearman), single-seed pruning census at Round 2, final-round seed census for uniform."""
import numpy as np
from collections import defaultdict, Counter
from scipy.stats import spearmanr
from common import *
R = [r for r in runs() if r["status"] == "ok"]
T = defaultdict(lambda: defaultdict(dict))
for r in R: T[(r["group_label"], r["round"])][(r["method"], r["method_kw"], r["score"], r["score_kw"])][r["seed"]] = r["auc"]
print("#### Spearman of arm IQM between rounds (non-control arms present at both; all ok seeds)")
for g in sorted({k[0] for k in T}):
    out = []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        A, B = T.get((g, a), {}), T.get((g, b), {})
        common = [k for k in A if k in B and k[0] not in PROTECTED]
        x = [my_iqm(A[k].values()) for k in common]; y = [my_iqm(B[k].values()) for k in common]
        if len(common) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0: out.append(f"R{a+1}->R{b+1}: rho={spearmanr(x, y)[0]:+.2f} (n={len(common)})")
        else: out.append(f"R{a+1}->R{b+1}: undefined (n={len(common)})")
    print(f"  {g:26s} " + "; ".join(out))
print("\n#### Round 2: non-control arms by number of ok seeds, and how many one-seed arms had AUC>0 (stopped after one run)")
for g in sorted({k[0] for k in T}):
    A = T.get((g, 1))
    if not A: continue
    nc = {k: v for k, v in A.items() if k[0] not in PROTECTED}
    one = [v for v in nc.values() if len(v) == 1]
    print(f"  {g:26s} arms {len(nc):3d}; seeds/arm {dict(sorted(Counter(len(v) for v in nc.values()).items()))}; one-seed arms with AUC>0: {sum(list(v.values())[0] > 0 for v in one)}/{len(one)}; with AUC>0.1: {sum(list(v.values())[0] > 0.1 for v in one)}")
print("\n#### uniform / point ok seeds per group and round")
for g in sorted({k[0] for k in T}):
    print(f"  {g:26s} uniform " + "/".join(str(len(T.get((g, rd), {}).get(('uniform', '{}', None, '{}'), {}))) for rd in (0, 1, 2)) + "  point " + "/".join(str(len(T.get((g, rd), {}).get(('point', '{}', None, '{}'), {}))) for rd in (0, 1, 2)))
