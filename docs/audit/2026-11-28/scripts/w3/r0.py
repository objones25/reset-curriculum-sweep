from common import *
import math
PROT = {"uniform", "point"}
r0 = sw[sw["round"] == 0]
d = pd.read_pickle(f"{A}/w3/eval1.pkl").set_index("w")
out = []
for tg, g in r0.groupby("tg"):
    # one arm = arm_id; use ok runs
    arms = []
    for aid, a in g.groupby("arm_id"):
        o = a[a.status == "ok"]
        if o.empty: arms.append((aid, a.method.iloc[0], None)); continue
        auc = o.auc.mean(); reached = o.reached_reward.mean()
        st = np.median([math.inf if pd.isna(x) else x for x in o.steps_to_first_reward])
        ever = o.ever_succeeded_share.dropna()
        arms.append((aid, a.method.iloc[0], (auc, reached, -st), (ever.mean() if len(ever) else np.nan), len(o), sorted(o.seed)))
    okarms = [x for x in arms if x[2] is not None]
    cont = [x for x in okarms if x[1] not in PROT]
    keys = [x[2] for x in cont]
    n_nan_ever = sum(1 for x in okarms if np.isnan(x[3]))
    from collections import Counter
    c = Counter(keys)
    out.append(dict(tg=tg, arms=len(arms), failed=len(arms) - len(okarms), contenders=len(cont),
        auc_pos=sum(k[0] > 0 for k in keys), distinct_auc=len({k[0] for k in keys}),
        reached=sum(k[1] > 0 for k in keys), stfr0=sum(k[2] == 0 for k in keys),
        distinct_keys=len(c), biggest_tie=max(c.values()), arms_ever_nan=n_nan_ever,
        seeds=sorted({s for x in okarms for s in x[5]})))
print(pd.DataFrame(out).to_string())
