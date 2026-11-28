"""W2: classify every rung-0 promotion decision from w2/decisions.json."""
import json, collections
from pathlib import Path
D = json.loads((Path(__file__).parent / "decisions.json").read_text())
arms = D["arms"]; C = collections.Counter
def f(x): return float(x)
COMP = ["AUC", "reached", "steps", "ever"]
def first_diff(a, b):
    for c, (x, y) in enumerate(zip(a, b)):
        if f(x) != f(y): return COMP[c]
    return "index"
tot_l, tot_w = C(), C()
per_method = collections.defaultdict(C)
surv = {}
rows = []
for p in D["promos"]:
    if p["rung"] != 0: continue
    cands = {int(i): v for i, v in p["cands"].items()}
    order = sorted(cands, key=lambda i: (-cands[i]["score"], i))
    q = p["quota"]; win, lose = order[:q], order[q:]
    assert set(win) == set(p["winners"])
    W, L = win[-1], lose[0]
    lc = C(first_diff(cands[x]["key"], cands[W]["key"]) for x in lose)
    wc = C(first_diff(cands[x]["key"], cands[L]["key"]) for x in win)
    for x in lose:
        per_method[arms[x]["method"]]["lost_" + first_diff(cands[x]["key"], cands[W]["key"])] += 1
    for x in win:
        per_method[arms[x]["method"]]["won_" + first_diff(cands[x]["key"], cands[L]["key"])] += 1
    tot_l += lc; tot_w += wc
    keys = [tuple(map(f, cands[i]["key"])) for i in order]
    aucs = [k[0] for k in keys]
    nz = sum(a > 0 for a in aucs)
    blk = [i for i in order if cands[i]["key"] == cands[W]["key"]]
    steps = C(arms[i]["res"]["0"][-1][4] for i in order)  # last attempt's value (ok one)
    ok_steps = C()
    for i in order:
        okr = [r for r in arms[i]["res"]["0"] if r[1] == "ok"][0]
        ok_steps[okr[4]] += 1
    surv[p["group"]] = (C(arms[i]["method"] for i in win), C(arms[i]["method"] for i in order))
    rows.append((p["group"], len(order), len(p["failed"]), q, p["key_len"], len(set(keys)), nz, max(aucs),
                 f(cands[W]["key"][0]), len(blk), sum(i in win for i in blk), dict(lc), dict(wc), dict(ok_steps.most_common(4))))
    print(f"\n== {p['group']} rung0: candidates={len(order)} failed={len(p['failed'])} protected={len(p['protected'])} quota={q} key_len={p['key_len']}")
    print(f"   distinct keys={len(set(keys))}  arms with AUC>0: {nz}  max AUC={max(aucs):.4f}  cut key (last winner)={cands[W]['key']} best loser key={cands[L]['key']}")
    print(f"   tie block at the cut: {len(blk)} arms share the cut key; {sum(i in win for i in blk)} of them promoted (by index), {sum(i in lose for i in blk)} pruned")
    print(f"   losers decided by: {dict(lc)}   winners decided by: {dict(wc)}")
    print(f"   steps_to_first_reward of ok runs (top): {dict(ok_steps.most_common(5))}")
    print(f"   key value counts: {C(keys).most_common(6)}")
    print("   survivors by method:", {m: f"{surv[p['group']][0][m]}/{n}" for m, n in sorted(surv[p['group']][1].items())})
    print("   failed at rung 0 by method:", dict(C(arms[i]["method"] for i in p["failed"])))
print("\nTOTAL losers decided by:", dict(tot_l), " winners decided by:", dict(tot_w))
print("\nper method (all groups):")
for m, c in sorted(per_method.items()): print("  ", m, dict(sorted(c.items())))
print("\nSurvivor table (rung 0 -> 1), winners/candidates:")
methods = sorted({m for _, (w, a) in surv.items() for m in a})
print("group".ljust(26), *[m[:9].ljust(10) for m in methods])
for g, (w, a) in surv.items(): print(g.ljust(26), *[f"{w[m]}/{a[m]}".ljust(10) for m in methods])
# index layout
print("\nindex order of rung-0 arms in first group:")
g0 = [a for a in arms if a["group"] == arms[0]["group"] and "0" in a["res"]]
seq = []
for a in g0:
    if not seq or seq[-1][0] != a["method"]: seq.append([a["method"], a["i"], a["i"]])
    seq[-1][2] = a["i"]
print(seq)
print([ (a["i"], a["method"], a["score"], a["label"].split("/")[-1]) for a in g0 if a["method"] in ("ball","buffer_scored")])
