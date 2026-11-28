"""Statistics: UCB promotion vs mean, seed SD, ICC (one-way, and with seed effect), same-seed cross-round
correlation, power and false-positive simulations for the pipeline's exact permutation test + BH."""
import math, json, itertools, sqlite3
from collections import defaultdict, Counter
import numpy as np
from scipy import stats as ss
from common import *
from s3_final import perm_p, bh

R = [r for r in runs() if r["status"] == "ok"]
groups = sorted({r["group_label"] for r in R})
def table(g, rd):
    t = defaultdict(dict)
    for r in R:
        if r["group_label"] == g and r["round"] == rd: t[r["arm_label"]][r["seed"]] = r["auc"]
    return t
s, arms, ids = sched()
promoted_ids = {aid for (i, r), aid in ids.items() if r == 1 and (i, 2) in ids}
arm_id_of = {}
for r in R: arm_id_of[(r["arm_label"], r["round"])] = r["arm_id"]

print("#### A. Round-2 promotion: UCB = IQM + 2*max(sd,0.05)/sqrt(n) rewards variance")
for g in ("ramp_deceptive", "pendulum_sparse", "maze_narrow", "cartpole_swingup_sparse"):
    T = table(g, 1); rows = []
    for lab, d in T.items():
        m = lab.split("/")[1].split("[")[0]
        if m in PROTECTED or len(d) < 3: continue
        v = [d[k] for k in sorted(d)]
        rows.append((lab, m, my_iqm(v), float(np.std(v, ddof=1)), min(v), arm_id_of[(lab, 1)] in promoted_ids))
    W = [x for x in rows if x[5]]; L = [x for x in rows if not x[5]]
    print(f"\n  {g}: 3-seed contenders {len(rows)}; promoted {len(W)}")
    print(f"    promoted: mean IQM {np.mean([x[2] for x in W]):.3f}, mean sd {np.mean([x[3] for x in W]):.3f}, with a seed at AUC<0.05: {sum(x[4]<0.05 for x in W)}")
    print(f"    not promoted: mean IQM {np.mean([x[2] for x in L]):.3f}, mean sd {np.mean([x[3] for x in L]):.3f}, with a seed at AUC<0.05: {sum(x[4]<0.05 for x in L)}")
    top_by_mean = sorted(rows, key=lambda x: -x[2])[:len(W)]
    print(f"    overlap of promoted set with top-{len(W)} by IQM: {len({x[0] for x in top_by_mean} & {x[0] for x in W})}/{len(W)}")
    print(f"    Spearman(promoted, sd) = {ss.spearmanr([x[5] for x in rows],[x[3] for x in rows])[0]:+.2f}; Spearman(promoted, IQM) = {ss.spearmanr([x[5] for x in rows],[x[2] for x in rows])[0]:+.2f}")
    bm = defaultdict(lambda: [0, 0])
    for x in rows: bm[x[1]][0] += x[5]; bm[x[1]][1] += 1
    print("    promoted/3-seed contenders by method:", {k: f"{a}/{b}" for k, (a, b) in bm.items()})
    if g == "ramp_deceptive":
        for x in sorted(rows, key=lambda x: -x[2])[:6]: print("      top by IQM:", x[0].split('/',1)[1][:60], [round(v,3) for v in (T[x[0]][k] for k in sorted(T[x[0]]))], "promoted" if x[5] else "NOT promoted")
        for x in sorted(W, key=lambda x: x[2])[:6]: print("      worst promoted:", x[0].split('/',1)[1][:60], [round(v,3) for v in (T[x[0]][k] for k in sorted(T[x[0]]))])

def icc1(T, min_n=2):
    """One-way random-effects ICC(1) with unbalanced n (ANOVA estimator), non-control arms."""
    A = [[d[k] for k in d] for lab, d in T.items() if len(d) >= min_n and lab.split("/")[1].split("[")[0] not in PROTECTED]
    if len(A) < 3: return None
    N = sum(len(a) for a in A); k = len(A); gm = sum(sum(a) for a in A) / N
    ssb = sum(len(a) * (np.mean(a) - gm) ** 2 for a in A); ssw = sum(sum((x - np.mean(a)) ** 2 for x in a) for a in A)
    msb = ssb / (k - 1); msw = ssw / (N - k)
    n0 = (N - sum(len(a) ** 2 for a in A) / N) / (k - 1)
    if msb + (n0 - 1) * msw == 0: return dict(k=k, N=N, icc=float("nan"), sd_within=0.0, sd_arm_means=0.0, F=float("nan"), p=float("nan"))
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    F = msb / msw if msw > 0 else float("inf"); p = ss.f.sf(F, k - 1, N - k) if msw > 0 else 0.0
    return dict(k=k, N=N, icc=icc, sd_within=math.sqrt(msw), sd_arm_means=float(np.std([np.mean(a) for a in A], ddof=1)), F=F, p=p)

def twoway(T, seeds):
    """Balanced arm x seed additive decomposition on arms having all `seeds`."""
    A = [[d[s_] for s_ in seeds] for lab, d in T.items() if all(s_ in d for s_ in seeds) and lab.split("/")[1].split("[")[0] not in PROTECTED]
    if len(A) < 3: return None
    X = np.array(A); a, b = X.shape; gm = X.mean()
    ssa = b * ((X.mean(1) - gm) ** 2).sum(); ssb = a * ((X.mean(0) - gm) ** 2).sum(); sse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum()
    msa, msb_, mse = ssa / (a - 1), ssb / (b - 1), sse / ((a - 1) * (b - 1))
    va = max(0, (msa - mse) / b); vs = max(0, (msb_ - mse) / a)
    tot = va + vs + mse
    return dict(arms=a, seeds=b, share_arm=va / tot if tot else float("nan"), share_seed=vs / tot if tot else float("nan"), share_resid=mse / tot if tot else float("nan"),
                seed_means=[round(float(v), 3) for v in X.mean(0)], p_seed=float(ss.f.sf(msb_ / mse, b - 1, (a - 1) * (b - 1))) if mse > 0 else float("nan"))

print("\n#### B. ICC of AUC across non-control arms (one-way, all arms with >=2 ok seeds), and within-arm seed SD")
SD = {}
for rd, name in ((1, "Round 2"), (2, "Final")):
    print(f"  -- {name}")
    pooled_w = []; 
    for g in groups:
        T = table(g, rd)
        x = icc1(T)
        if not x: continue
        SD[(g, rd)] = x["sd_within"]
        tw = twoway(T, [0, 1, 2] if rd == 1 else [0, 1, 2, 3, 4])
        tws = f" | two-way on complete arms: arms {tw['arms']}, variance shares arm {tw['share_arm']:.2f} seed {tw['share_seed']:.2f} resid {tw['share_resid']:.2f}; seed means {tw['seed_means']} (seed effect p={tw['p_seed']:.3g})" if tw else ""
        print(f"    {g:26s} arms {x['k']:3d} runs {x['N']:3d} ICC {x['icc']:+.3f} (F p={x['p']:.3g}) within-arm SD {x['sd_within']:.3f} SD of arm means {x['sd_arm_means']:.3f}{tws}")
    # pooled ICC across groups: centre by group
    num = den = 0
    A = []
    for g in groups:
        T = table(g, rd)
        for lab, d in T.items():
            if len(d) >= 2 and lab.split("/")[1].split("[")[0] not in PROTECTED: A.append((g, list(d.values())))
    gm = defaultdict(list)
    for g, a in A: gm[g] += a
    gmean = {g: np.mean(v) for g, v in gm.items()}
    N = sum(len(a) for _, a in A); k = len(A); G = len(gm)
    ssb = sum(len(a) * (np.mean(a) - gmean[g]) ** 2 for g, a in A); ssw = sum(sum((x - np.mean(a)) ** 2 for x in a) for _, a in A)
    msb = ssb / (k - G); msw = ssw / (N - k); n0 = N / k
    print(f"    pooled over groups (group-centred): arms {k} runs {N} ICC {(msb - msw) / (msb + (n0 - 1) * msw):+.3f}; within-arm SD {math.sqrt(msw):.3f}")
    # restricted to groups where anything learned
    for label, keep in (("groups with some non-zero AUC", lambda g: max(gm[g]) > 0),):
        B = [(g, a) for g, a in A if keep(g)]
        N = sum(len(a) for _, a in B); k = len(B); G = len({g for g, _ in B})
        ssb = sum(len(a) * (np.mean(a) - gmean[g]) ** 2 for g, a in B); ssw = sum(sum((x - np.mean(a)) ** 2 for x in a) for _, a in B)
        msb = ssb / (k - G); msw = ssw / (N - k); n0 = N / k
        print(f"    pooled, {label}: groups {G} arms {k} runs {N} ICC {(msb - msw) / (msb + (n0 - 1) * msw):+.3f}; within-arm SD {math.sqrt(msw):.3f}")

print("\n#### C. Same seed across rounds: is (arm, seed) at Round 2 correlated with (arm, seed) at Final beyond the arm effect?")
for g in groups:
    T1, T2 = table(g, 1), table(g, 2); same = []; diff = []
    for lab in set(T1) & set(T2):
        a, b = T1[lab], T2[lab]
        cs = sorted(set(a) & set(b))
        if len(cs) < 2: continue
        ra = {s_: a[s_] - np.mean([a[x] for x in cs]) for s_ in cs}; rb = {s_: b[s_] - np.mean([b[x] for x in cs]) for s_ in cs}
        for s1 in cs:
            for s2 in cs:
                (same if s1 == s2 else diff).append((ra[s1], rb[s2]))
    if len(same) >= 10 and np.std([x for x, _ in same]) > 0 and np.std([y for _, y in same]) > 0:
        print(f"    {g:26s} arm-centred residual correlation, same seed: r={np.corrcoef(*zip(*same))[0,1]:+.2f} (n={len(same)}); different seed: r={np.corrcoef(*zip(*diff))[0,1]:+.2f} (n={len(diff)})")

print("\n#### D. Power. two-sample, per-arm n vs uniform n; t-test MDE (80% power, two-sided alpha 0.05) in SD units, then in AUC")
from scipy.stats import nct, t as tdist
def mde_t(n1, n2, alpha=0.05, power=0.8):
    df = n1 + n2 - 2; tc = tdist.ppf(1 - alpha / 2, df); lo, hi = 0.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2; ncp = mid / math.sqrt(1 / n1 + 1 / n2)
        pw = nct.sf(tc, df, ncp) + nct.cdf(-tc, df, ncp)
        lo, hi = (mid, hi) if pw < power else (lo, mid)
    return hi
for n in (3, 5): print(f"    n={n} vs n={n}: detectable difference = {mde_t(n, n):.2f} within-arm SDs")
print(f"    n=5 vs n=1 (uniform has 1 seed): untestable; n=5 vs n=3: {mde_t(5,3):.2f} SDs")
print("    in AUC units, at each group's observed within-arm SD (final round where available, else Round 2):")
for g in groups:
    sd = SD.get((g, 2)) or SD.get((g, 1))
    src = "final" if SD.get((g, 2)) else "round 2"
    if sd is None: continue
    print(f"      {g:26s} within-arm SD {sd:.3f} ({src}) -> MDE n=3: {min(mde_t(3,3)*sd, 9):.2f}  n=5: {mde_t(5,5)*sd:.2f}")

print("\n#### E. Exact permutation test: smallest attainable two-sided p, and what BH at q=0.10 then needs")
for na, nb in ((3, 3), (5, 3), (5, 5), (2, 2), (5, 1), (5, 2)):
    nsp = math.comb(na + nb, na); pmin = (2 if na == nb else 1) / nsp
    print(f"    {na} vs {nb}: {nsp} splits, min p = {pmin:.4f}; rejects alone at alpha 0.05: {pmin <= 0.05}; in a BH family of m tests at q=0.10 needs at least ceil(m*pmin/0.10) arms at the minimum p -> m=28: {math.ceil(28*pmin/0.10)}, m=37: {math.ceil(37*pmin/0.10)}, m=88: {math.ceil(88*pmin/0.10)}")

print("\n#### F. Simulated false-positive rate and power of exact permutation test (difference of means), 20,000 sims each")
rng = np.random.default_rng(0)
def sim(gen_a, gen_b, na, nb, nsim=20000, alpha=0.05):
    # vectorised exact test
    n = na + nb; idx = np.array(list(itertools.combinations(range(n), na))); mask = np.zeros((len(idx), n), bool)
    np.put_along_axis(mask, idx, True, axis=1)
    X = np.concatenate([gen_a((nsim, na)), gen_b((nsim, nb))], axis=1)
    ma = (X[:, None, :] * mask[None]).sum(2) / na; mb = (X[:, None, :] * ~mask[None]).sum(2) / nb
    d = np.abs(ma - mb); obs = np.abs(X[:, :na].mean(1) - X[:, na:].mean(1))
    p = (d >= obs[:, None] - 1e-12).mean(1)
    return float((p <= alpha).mean()), float((p <= 0.10 + 1e-12).mean())
norm = lambda mu, sd: (lambda size: rng.normal(mu, sd, size))
bern = lambda q, hi=0.85: (lambda size: (rng.random(size) < q) * hi)   # bimodal: fail (0) or solve (~0.85)
print("    null, normal equal variance:          ", {f"{n}v{n}": sim(norm(0,1), norm(0,1), n, n) for n in (3, 5)}, " (rate p<=0.05, rate p<=0.10)")
print("    null means, unequal SD (1 vs 4):      ", {f"{n}v{n}": sim(norm(0,1), norm(0,4), n, n) for n in (3, 5)})
print("    null, bimodal P(solve)=0.6 both:      ", {f"{n}v{n}": sim(bern(.6), bern(.6), n, n) for n in (3, 5)})
print("    null, unequal n 5v3 normal:           ", sim(norm(0,1), norm(0,1), 5, 3), " unequal SD 1 (n=5) vs 4 (n=3):", sim(norm(0,1), norm(0,4), 5, 3), " SD 4 (n=5) vs 1 (n=3):", sim(norm(0,4), norm(0,1), 5, 3))
for d in (1, 2, 3):
    print(f"    power, normal shift {d} SD:             ", {f"{n}v{n}": sim(norm(d,1), norm(0,1), n, n) for n in (3, 5)})
print("    power, bimodal P(solve) 1.0 vs 0.0 (the Q1 case): ", {f"{n}v{n}": sim(bern(1.0), bern(0.0), n, n) for n in (3, 5)})
print("    power, bimodal P(solve) 1.0 vs 0.6 (ramp_deceptive-like): ", {f"{n}v{n}": sim(bern(1.0), bern(0.6), n, n) for n in (3, 5)})
