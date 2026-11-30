"""Rung 1 -> rung 2 promotion: re-derive, count ties at the cut. Also seed-count census."""
import math, json
from collections import defaultdict, Counter
import numpy as np
from common import *

s, arms, ids = sched()
res = results()
by_id = defaultdict(list)
for r in res:
    by_id[r["arm_id"]].append(r)
print("promoted_out:", sorted((kw_fmt(t, kw), r) for t, kw, r in s["promoted_out"]))
print("running:", [(arms[j["arm"]]["label"], j["seed"], j["rung"]) for j in s["running"]])
print("status x rung:", sorted(Counter((a["status"], a["rung"]) for a in arms).items()))
BETA, FLOOR = 2.0, 0.05
groups = list(dict.fromkeys(a["group"] for a in arms))
for g in groups:
    mem = [a for a in arms if a["group"] == g and (a["i"], 1) in ids]
    if not mem:
        print(f"\n=== {g}: no rung-1 arms (dense group, enters at final rung)"); continue
    info = []
    for a in mem:
        ok = [r["auc"] for r in by_id.get(ids[(a["i"], 1)], []) if r["status"] == "ok"]
        info.append(dict(a=a, ok=ok, promoted=(a["i"], 2) in ids))
    means = [my_iqm(x["ok"]) for x in info if x["ok"] and not (x["a"]["status"] == "failed" and x["a"]["rung"] == 1)]
    spread = float(np.std(means, ddof=1)) if len(means) >= 2 else 1.0
    for x in info:
        if x["ok"]:
            sd = float(np.std(x["ok"], ddof=1)) if len(x["ok"]) >= 2 else spread
            sd = max(sd, FLOOR)
            m = my_iqm(x["ok"]); h = BETA * sd / math.sqrt(len(x["ok"]))
            x["m"], x["lcb"], x["ucb"] = m, m - h, m + h
    cont = [x for x in info if x["a"]["method"] not in PROTECTED and not (x["a"]["status"] == "failed" and x["a"]["rung"] == 1)]
    quota = math.ceil(len(cont) / 3)
    win = [x for x in cont if x["promoted"]]
    nseed = Counter(len(x["ok"]) for x in cont)
    print(f"\n=== {g}: rung-1 arms {len(mem)}, contenders {len(cont)}, quota {quota}, promoted {len(win)}, spread sd {spread:.4f}")
    print(f"  ok-seed counts among contenders: {dict(nseed)}; contenders with IQM>0: {sum(x.get('m',0)>0 for x in cont)}; winners with IQM>0: {sum(x.get('m',0)>0 for x in win)}")
    if not win:
        print("  (group never promoted out of rung 1)"); continue
    full = [x for x in cont if "ucb" in x]
    order = sorted(full, key=lambda x: (-x["ucb"], x["a"]["i"]))
    # candidates = those live at promotion: winners + losers who had all 3 seeds
    pred = {x["a"]["i"] for x in order[:quota]}
    act = {x["a"]["i"] for x in win}
    print(f"  top-quota by (-UCB, index) over all contenders == actual winners: {pred == act} (sym diff {len(pred ^ act)})")
    cut = min(x["ucb"] for x in win)
    tied = [x for x in full if abs(x["ucb"] - cut) < 1e-12]
    tied_w = [x for x in tied if x["promoted"]]
    print(f"  cut UCB {cut:.4f}; arms tied at cut: {len(tied)} of which promoted {len(tied_w)}; winners strictly above cut: {sum(x['ucb']>cut+1e-12 for x in win)}")
    zero_w = [x for x in win if x["m"] == 0]
    print(f"  winners whose rung-1 IQM is exactly 0: {len(zero_w)}; winners by method {dict(Counter(x['a']['method'] for x in win))}")
    print(f"  contenders by method {dict(Counter(x['a']['method'] for x in cont))}")
    lose_better = [x for x in full if not x["promoted"] and x["m"] > min(y["m"] for y in win)]
    print(f"  non-promoted arms with higher rung-1 IQM than the worst winner: {len(lose_better)}")
