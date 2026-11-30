"""Final round per group from `runs`, own IQM/bootstrap/permutation; compare with res_leaderboard_r2
and with resetsweep.sweep.stats."""
import math, json, itertools, sqlite3
from collections import defaultdict, Counter
import numpy as np
from common import *

def perm_p(a, b):
    pooled = list(a) + list(b); n = len(pooled); na = len(a)
    obs = abs(sum(a) / na - sum(b) / len(b)); cnt = tot = 0
    for idx in itertools.combinations(range(n), na):
        s = set(idx)
        ma = sum(pooled[i] for i in idx) / na
        mb = sum(pooled[i] for i in range(n) if i not in s) / (n - na)
        tot += 1; cnt += abs(ma - mb) >= obs - 1e-12
    return cnt / tot

def bh(ps):
    m = len(ps); order = sorted(range(m), key=lambda i: ps[i]); out = [0] * m; prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]; prev = min(prev, ps[i] * m / rank); out[i] = prev
    return out

def arm_table(rows, rnd):
    """group -> arm_label -> {seed: run} for ok runs (latest ok per seed)."""
    t = defaultdict(lambda: defaultdict(dict)); dup = 0
    for r in sorted(rows, key=lambda r: r["wandb_id"]):
        if r["round"] != rnd or r["status"] != "ok": continue
        d = t[r["group_label"]][r["arm_label"]]
        if r["seed"] in d: dup += 1
        d[r["seed"]] = r
    return t, dup

if __name__ == "__main__":
    from resetsweep.sweep import stats as S
    R = runs()
    s, arms, ids = sched()
    st_by_label = {}
    # scheduler labels use declared kw order; runs.arm_label uses sorted. Map by arm_id instead.
    id2state = {aid: arms[i] for (i, r), aid in ids.items()}
    T, dup = arm_table(R, 2)
    print("duplicate ok (arm,seed) at final round:", dup)
    c = conn(); c.row_factory = sqlite3.Row
    lb = {(r["group"], r["arm"]): dict(r) for r in c.execute("select * from res_leaderboard_r2")}
    md = []; summ = {}
    iqm_mis = ci_mis = 0; n_cmp = 0
    for g in sorted(T):
        A = T[g]
        info = []
        for lab, d in A.items():
            seeds = sorted(d); aucs = [d[x]["auc"] for x in seeds]
            r0 = d[seeds[0]]
            stt = id2state[r0["arm_id"]]["status"]
            # cross-check own IQM/CI against sweep.stats
            mi = my_iqm(aucs); assert abs(mi - S.iqm(np.array(aucs))) < 1e-12
            ci = my_boot_ci(aucs) if len(aucs) >= 2 else (None, None)
            if len(aucs) >= 2:
                ci2 = S.bootstrap_ci(np.array(aucs), seed=0); assert abs(ci[0] - ci2[0]) < 1e-12 and abs(ci[1] - ci2[1]) < 1e-12
            info.append(dict(lab=lab, method=r0["method"], score=r0["score"], seeds=seeds, aucs=aucs, iqm=mi,
                             mean=float(np.mean(aucs)), ci=ci, status=stt,
                             fin=[d[x]["final_success"] for x in seeds]))
        uni = [x for x in info if x["method"] == "uniform"]; pt = [x for x in info if x["method"] == "point"]
        u = uni[0] if uni else None
        live = [x for x in info if x["status"] == "final"]
        k_common = min(len(x["seeds"]) for x in live)
        tested = []
        for x in info:
            if x is u or u is None: continue
            common = [sd for sd in x["seeds"] if sd in u["seeds"]]
            x["nc"] = len(common)
            a = x["aucs"]; b = u["aucs"]
            x["d_mean"] = x["mean"] - u["mean"]; x["d_iqm"] = x["iqm"] - u["iqm"]
            x["pi"] = (sum(ai > bi for ai in a for bi in b) + .5 * sum(ai == bi for ai in a for bi in b)) / (len(a) * len(b))
            x["all_above"] = min(a) > max(b); x["n_above_umax"] = sum(ai > max(b) for ai in a)
            if len(a) >= 3 and len(b) >= 3 and any(v != 0 for v in a + b):
                x["p"] = perm_p(a, b); tested.append(x)
        if tested:
            for x, q in zip(tested, bh([x["p"] for x in tested])): x["p_bh"] = q
        # pipeline comparison
        for x in info:
            row = lb.get((g, x["lab"]))
            if row is None: x["lb"] = None; continue
            k = row["n_iqm"]; mine = my_iqm(x["aucs"][:k]); n_cmp += 1
            if abs(mine - row["iqm_k"]) > 1e-9: iqm_mis += 1
            if k >= 2:
                lo, hi = my_boot_ci(x["aucs"][:k])
                if abs(lo - row["ci_low"]) > 1e-9 or abs(hi - row["ci_high"]) > 1e-9: ci_mis += 1
            x["lb"] = row
        info.sort(key=lambda x: (-x["iqm"], x["lab"]))
        nseed = Counter(len(x["seeds"]) for x in info)
        beat = [x for x in info if x is not u and u and x["d_mean"] > 0]
        sig = [x for x in info if x.get("p_bh", 1) <= 0.10 and x["d_mean"] > 0]
        sig_w = [x for x in info if x.get("p_bh", 1) <= 0.10 and x["d_mean"] < 0]
        lbv = Counter((x["lb"] or {}).get("verdict") for x in info if x["lb"])
        summ[g] = dict(n_arms=len(info), n_live=len(live), seeds=dict(nseed), k_common=k_common,
                       uniform=(u["aucs"] if u else None), point=(pt[0]["aucs"] if pt else None),
                       n_beat_mean=len(beat), n_sig_better=len(sig), n_sig_worse=len(sig_w), n_tested=len(tested),
                       best=info[0]["lab"], best_iqm=info[0]["iqm"], best_n=len(info[0]["seeds"]),
                       n_all_above=sum(bool(x.get("all_above")) and len(x["seeds"]) >= 3 for x in info),
                       pipeline_verdicts=dict(lbv), n_not_in_lb=sum(x["lb"] is None for x in info))
        md.append(f"\n### {g}\n")
        md.append(f"arms with an ok final-round seed: {len(info)} (live {len(live)}); seed-count histogram {dict(sorted(nseed.items()))}; pipeline common k = {k_common}\n")
        md.append("| arm | status | n | AUCs (seed order) | IQM | mean | 95% CI | mean diff vs uniform | P(impr) | perm p | BH p | pipeline k / IQM_k / verdict |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for x in info:
            f = lambda v, n=3: "" if v is None else f"{v:.{n}f}"
            row = x["lb"]
            pv = f"{row['k']} / {row['iqm_k']:.3f} / {row['verdict']}" if row else "not listed"
            md.append(f"| {x['lab'].split('/',1)[1]} | {x['status']} | {len(x['seeds'])} | {' '.join(f'{v:.3f}' for v in x['aucs'])} | {x['iqm']:.3f} | {x['mean']:.3f} | "
                      f"{f(x['ci'][0])}..{f(x['ci'][1])} | {f(x.get('d_mean'))} | {f(x.get('pi'),2)} | {f(x.get('p'))} | {f(x.get('p_bh'))} | {pv} |")
        json.dump(info, open(Path(__file__).parent / f"final_{g.replace('[','_').replace(']','').replace('=','')}.json", "w"), default=str)
    open(Path(__file__).parent / "s3_final_tables.md", "w").write("\n".join(md))
    json.dump(summ, open(Path(__file__).parent / "s3_summary.json", "w"), indent=1)
    print(f"pipeline rows compared {n_cmp}; IQM_k mismatches {iqm_mis}; CI mismatches {ci_mis}")
    for g, v in summ.items():
        print(f"\n{g}: arms {v['n_arms']} live {v['n_live']} seeds {v['seeds']} k_common {v['k_common']} not-in-leaderboard {v['n_not_in_lb']}")
        print("  uniform", None if v['uniform'] is None else [round(x,3) for x in v['uniform']], " point", None if v['point'] is None else [round(x,3) for x in v['point']])
        print(f"  beat uniform on mean: {v['n_beat_mean']}; tested(n>=3 both) {v['n_tested']}; BH<=0.10 better {v['n_sig_better']} worse {v['n_sig_worse']}; arms n>=3 with all seeds above uniform max {v['n_all_above']}")
        print(f"  best: {v['best']} IQM {v['best_iqm']:.3f} (n={v['best_n']});  pipeline verdicts {v['pipeline_verdicts']}")
