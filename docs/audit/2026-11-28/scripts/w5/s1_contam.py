"""Contamination map: re-derive rung-0 promotion per group from results.jsonl + scheduler.json."""
import math, json, sys
from collections import defaultdict, Counter
import numpy as np
from common import *

s, arms, ids = sched()
res = results()
by_id = defaultdict(list)
for r in res:
    by_id[r["arm_id"]].append(r)
rdf = runs()

def key_of(rs):
    ok = [r for r in rs if r["status"] == "ok"]
    if not ok:
        return None
    auc = my_iqm([r["auc"] for r in ok])
    reached = sum(bool(r["reached_reward"]) for r in ok) / len(ok)
    steps = [math.inf if r["steps_to_first_reward"] is None else float(r["steps_to_first_reward"]) for r in ok]
    ever = [r["ever_succeeded_share"] for r in ok if r["ever_succeeded_share"] is not None and not math.isnan(r["ever_succeeded_share"])]
    return (auc, reached, -float(np.median(steps)), (sum(ever) / len(ever)) if ever else -math.inf), not ever

out = {}
r0_groups = [g[0] for g in s["rung0_groups"]]
for g in r0_groups:
    mem = [a for a in arms if a["group"] == g and (a["i"], 0) in ids]
    rows = []
    for a in mem:
        rs = by_id.get(ids[(a["i"], 0)], [])
        k = key_of(rs)
        promoted = (a["i"], 1) in ids
        rows.append(dict(i=a["i"], label=a["label"], method=a["method"], key=k, promoted=promoted,
                         nres=len(rs), statuses=[r["status"] for r in rs], status=a["status"], rung=a["rung"]))
    cont = [r for r in rows if r["method"] not in PROTECTED and r["key"] is not None]
    failed = [r for r in rows if r["method"] not in PROTECTED and r["key"] is None]
    drop4 = any(r["key"][1] for r in cont)
    for r in cont:
        r["k"] = r["key"][0][:3] if drop4 else r["key"][0]
    quota = math.ceil(len(cont) / 3)
    order = sorted(cont, key=lambda r: tuple(-v for v in r["k"]) + (r["i"],))
    pred = {r["i"] for r in order[:quota]}
    actual = {r["i"] for r in cont if r["promoted"]}
    cut = order[quota - 1]["k"]
    above = [r for r in cont if r["k"] > cut]
    tied = [r for r in cont if r["k"] == cut]
    slots = quota - len(above)
    nz = [r for r in cont if r["key"][0][0] > 0]
    # how are winners separated: by AUC, or only by tie-breakers
    win = [r for r in cont if r["i"] in actual]
    win_auc_pos = sum(r["key"][0][0] > 0 for r in win)
    cut_auc = cut[0]
    # strictly-above-by-AUC winners
    above_by_auc = sum(r["k"][0] > cut_auc for r in cont)
    tied_on_auc = sum(r["k"][0] == cut_auc for r in cont)
    out[g] = dict(n_r0=len(rows), n_cont=len(cont), n_failed=len(failed), quota=quota,
                  pred_matches_actual=(pred == actual), n_actual=len(actual),
                  n_auc_pos=len(nz), winners_auc_pos=win_auc_pos,
                  cut_key=cut, n_above_cut=len(above), tie_block=len(tied), slots_from_tie=slots,
                  n_above_cut_by_auc=above_by_auc, n_tied_on_auc_at_cut=tied_on_auc,
                  winners_by_method=dict(Counter(r["method"] for r in win)),
                  cont_by_method=dict(Counter(r["method"] for r in cont)),
                  n_distinct_keys=len({r["k"] for r in cont}),
                  max_auc=max(r["key"][0][0] for r in cont),
                  key_len=len(cut))
    print(f"\n=== {g}: r0 arms {len(rows)}, contenders {len(cont)}, failed {len(failed)}, quota {quota}, promoted {len(actual)}, my re-derivation matches scheduler: {pred==actual}")
    print(f"  AUC>0 contenders: {len(nz)} (max {out[g]['max_auc']:.4f}); winners with AUC>0: {win_auc_pos}")
    print(f"  cut key {cut}; strictly above cut: {len(above)}; tie block at cut: {len(tied)} arms competing for {slots} slots; distinct keys {out[g]['n_distinct_keys']}")
    print(f"  strictly above cut on AUC alone: {above_by_auc}; tied with cut on AUC: {tied_on_auc}")
    print(f"  winners by method {out[g]['winners_by_method']}")
    print(f"  contenders by method {out[g]['cont_by_method']}")
    # key component distributions
    print("  reached share dist", dict(Counter(r['k'][1] for r in cont)), " steps dist", dict(Counter(r['k'][2] for r in cont)))
    # compare with runs table
    sub = [x for x in rdf if x["group_label"] == g and x["round"] == 0 and x["status"] == "ok"]
    m = {r["label"]: r for r in cont}
    ndiff = 0
    aid2i = {ids[(a["i"], 0)]: a["i"] for a in mem}
    ci = {r["i"]: r for r in cont}
    for x in sub:
        i = aid2i.get(x["arm_id"])
        if i in ci and abs(ci[i]["key"][0][0] - x["auc"]) > 1e-9:
            ndiff += 1
    print(f"  runs-table ok r0 rows {len(sub)}, AUC mismatches vs results.jsonl: {ndiff}")
json.dump(out, open(Path(__file__).parent / "s1_contam.json", "w"), indent=1, default=str)
