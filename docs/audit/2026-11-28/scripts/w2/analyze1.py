"""W2: rung-1 promotions, UCB prunes, expansions, final-rung seed counts, failures."""
import json, collections, math, statistics as st
from pathlib import Path
D = json.loads((Path(__file__).parent / "decisions.json").read_text())
arms = D["arms"]; C = collections.Counter
f = float
BETA, FLOOR = 2.0, 0.05
rung0_arm = lambda a: "0" in a["res"]
print("##### RUNG-1 -> 2 PROMOTIONS (score = UCB = IQM + 2*max(sd,0.05)/sqrt(n))")
tot = C(); permeth = collections.defaultdict(C)
for p in D["promos"]:
    if p["rung"] != 1: continue
    cands = {int(i): v for i, v in p["cands"].items()}
    if not cands and not p["protected"]:
        print(f"\n== {p['group']} rung1: EMPTY close (contenders={p['n_contenders']}, quota={p['quota']}), added at final: {len(p['added'])}"); continue
    order = sorted(cands, key=lambda i: (-f(cands[i]["score"]), i))
    q = p["quota"]; win, lose = order[:q], order[q:]
    assert set(win) == set(p["winners"])
    ns = C(v["n"] for v in cands.values())
    print(f"\n== {p['group']} rung1: contenders={p['n_contenders']} (UCB-pruned earlier={len(p['already_pruned'])}, failed={len(p['failed'])}) live candidates={len(cands)} quota={q} protected={len(p['protected'])} n_ok per cand={dict(ns)}")
    exp = [i for i in cands if not rung0_arm(arms[i])]
    print(f"   candidates that are rung-1 expansions: {len(exp)}; rung-0 survivors: {len(cands)-len(exp)}")
    if not lose:
        print(f"   quota >= live candidates: ALL {len(win)} live candidates promoted, no ranking used")
        for i in win: permeth[arms[i]["method"]]["won_noranking"] += 1
        tot["won_noranking"] += len(win)
    else:
        W, L = win[-1], lose[0]
        cutu = f(cands[W]["score"])
        blk = [i for i in order if f(cands[i]["score"]) == cutu]
        allzero = sum(1 for i in order if all(a == 0 for a in cands[i]["aucs"]))
        floor = sum(1 for i in order if (cands[i]["sd_raw"] or 0) <= FLOOR)
        print(f"   cut UCB={cutu:.5f} best loser UCB={f(cands[L]['score']):.5f}; tie block at cut: {len(blk)} ({sum(i in win for i in blk)} promoted by index, {sum(i in lose for i in blk)} pruned by index)")
        print(f"   arms with all-zero AUCs: {allzero}; arms whose sd is at the 0.05 floor: {floor}/{len(order)}")
        # inversion: losers with higher mean than the lowest-mean winner
        wmin = min(cands[i]["mean"] for i in win); 
        inv = [i for i in lose if cands[i]["mean"] > wmin]
        bymean = sorted(cands, key=lambda i: (-cands[i]["mean"], i))[:q]
        print(f"   promoted set by UCB vs by mean: {len(set(win)-set(bymean))} of {q} winners differ; losers with mean > lowest winner mean: {len(inv)}")
        for i in lose:
            k = "lost_index" if f(cands[i]["score"]) == cutu else "lost_UCB"; tot[k] += 1; permeth[arms[i]["method"]][k] += 1
        for i in win:
            k = "won_index" if (f(cands[i]["score"]) == cutu and len(blk) > sum(j in win for j in blk)) else "won_UCB"; tot[k] += 1; permeth[arms[i]["method"]][k] += 1
        print("   winners by method:", dict(C(arms[i]["method"] for i in win)), " losers by method:", dict(C(arms[i]["method"] for i in lose)))
        print("   UCB values (top 6 counts):", C(round(f(v["score"]), 5) for v in cands.values()).most_common(6))
    print("   protected AUCs:", {arms[int(i)]["method"]: [round(a, 4) for a in v] for i, v in p["prot_info"].items()})
print("\nTOTAL rung-1 promotion:", dict(tot))
for m, c in sorted(permeth.items()): print("  ", m, dict(sorted(c.items())))

print("\n##### UCB/LCB PRUNES")
pr = D["prunes"]
print("by rung:", dict(C(p["rung"] for p in pr)))
for rung in (1, 2):
    P = [p for p in pr if p["rung"] == rung]
    print(f"\n rung {rung}: {len(P)} prunes")
    print("   n ok seeds of pruned arm:", dict(sorted(C(len(p["aucs"]) for p in P).items())))
    print("   n ok seeds of leader:", dict(sorted(C(len(p["leader_aucs"]) for p in P).items())))
    print("   leader method:", dict(C(p["leader_method"] for p in P)))
    def sdsrc(a, spread):
        if len(a) >= 2:
            s = st.stdev(a); return "own" if s > FLOOR else "own->floor"
        return "spread" if spread > FLOOR else "spread->floor"
    print("   sd source of pruned arm:", dict(C(sdsrc(p["aucs"], p["spread"]) for p in P)))
    print("   sd source of leader:", dict(C(sdsrc(p["leader_aucs"], p["spread"]) for p in P)))
    print("   pruned arm all-zero AUC:", sum(all(a == 0 for a in p["aucs"]) for p in P), " pruned with n=1 and leader n=1:", sum(len(p["aucs"]) == 1 and len(p["leader_aucs"]) == 1 for p in P))
    print("   by group:", dict(C(p["group"] for p in P)))
    print("   by method of pruned:", dict(C(arms[p["arm"]]["method"] for p in P)))
    gaps = sorted(f(p["leader_lcb"]) - f(p["ucb"]) for p in P)
    print("   margin leaderLCB-UCB quantiles:", [round(gaps[int(q * (len(gaps) - 1))], 4) for q in (0, .1, .5, .9, 1)])
    # would the prune still hold with the final data? compare pruned arm mean to leader final mean
# how fragile: prune with n=1 examples
ex = sorted([p for p in pr if len(p["aucs"]) == 1], key=lambda p: f(p["leader_lcb"]) - f(p["ucb"]))[:8]
for p in ex: print("   n=1 prune:", p["group"], "r", p["rung"], arms[p["arm"]]["label"].split("/", 1)[1], "auc", [round(a,4) for a in p["aucs"]], "ucb", round(f(p["ucb"]),4), "leader", p["leader_method"], [round(a,4) for a in p["leader_aucs"]], "lcb", round(f(p["leader_lcb"]),4), "spread", round(p["spread"],4))

print("\n##### FINAL RUNG (2): ok seeds per arm at stop")
fin = [a for a in arms if a["rung"] == 2]
def nok(a, r="2"): return sum(1 for x in a["res"].get(r, []) if x[1] == "ok")
bygroup = collections.defaultdict(lambda: collections.defaultdict(C))
for a in fin: bygroup[a["group"]][a["status"]][nok(a)] += 1
for g, d in sorted(bygroup.items()):
    print(f"  {g:28s}", {s: dict(sorted(c.items())) for s, c in d.items()})
print(" final arms by ok seeds:", dict(sorted(C(nok(a) for a in fin if a["status"] == "final").items())))
print(" final-status arms with <5 ok seeds:", sum(nok(a) < 5 for a in fin if a["status"] == "final"), "of", sum(a["status"] == "final" for a in fin))
print(" protected final arms ok seeds:", dict(sorted(C((a["method"], nok(a)) for a in fin if a["method"] in ("uniform", "point")).items())))
print(" final arms with <5 by method:", dict(C(a["method"] for a in fin if a["status"] == "final" and nok(a) < 5)), "total final by method:", dict(C(a["method"] for a in fin if a["status"]=="final")))
print(" pruned at rung 2 by n ok:", dict(sorted(C(nok(a) for a in fin if a["status"] == "pruned").items())))

print("\n##### FAILED ARMS")
fa = [a for a in arms if a["status"] == "failed"]
print(" by rung:", dict(C(a["rung"] for a in fa)), " by method:", dict(C(a["method"] for a in fa)), "\n by group:", dict(C(a["group"] for a in fa)))
print(" error types:", dict(C(x[6][:45] for a in fa for x in a["res"][str(a["rung"])] if x[1] == "failed")))
print(" failed protected arms:", [(a["label"], a["rung"]) for a in fa if a["method"] in ("uniform", "point")])
print(" failed results on non-failed arms (retry succeeded):", sum(1 for a in arms if a["status"] != "failed" for r in a["res"].values() for x in r if x[1] == "failed"))
print(" failed arms: n ok seeds at the failing rung:", dict(C(nok(a, str(a["rung"])) for a in fa)))
print(" retry seeds used (>=1000):", dict(C((x[0] // 1000, x[1]) for a in arms for r in a["res"].values() for x in r if x[0] >= 1000)))
print(" failed arms prior AUC at failing rung (ok seeds):", [(a["label"], [round(x[2], 3) for x in a["res"][str(a["rung"])] if x[1] == "ok"]) for a in fa if a["rung"] >= 1 and nok(a, str(a["rung"]))][:40])

print("\n##### RUNG-1 EXPANSIONS and FINAL EXPANSIONS")
for p in D["promos"]:
    ad = [arms[i] for i in p["added"]]
    if not ad: continue
    kinds = C()
    for a in ad:
        k = "control" if a["method"] in ("uniform", "point") else ("inverted" if a["score"] == "inverted" else ("variant/dense copy" if a["group"] != p["group"] else f"p_task={a['p_task']}"))
        kinds[(a["group"], k)] += 1
    print(f"  {p['group']} rung {p['rung']} promotion added {len(ad)}:", dict(kinds))
exp1 = [a for a in arms if not rung0_arm(a) and "1" in a["res"] or (not rung0_arm(a) and a["rung"] == 1)]
print(" rung-1 expansion arms:", len(exp1), "status:", dict(C((a["rung"], a["status"]) for a in exp1)))
print("   by group:", dict(C(a["group"] for a in exp1)))
print("   rung-1 ok seeds of expansion arms:", dict(sorted(C(nok(a, "1") for a in exp1).items())))
surv1 = [a for a in arms if rung0_arm(a) and "1" in a["res"] and a["method"] not in ("uniform", "point")]
print(" rung-0 survivors at rung 1:", len(surv1), "reached rung 2:", sum(a["rung"] == 2 for a in surv1), " expansions (non-control) reached rung 2:", sum(a["rung"] == 2 for a in exp1 if a["method"] not in ("uniform","point")), "of", sum(a["method"] not in ("uniform","point") for a in exp1))
finexp = [a for a in arms if set(a["res"]) <= {"2"} and a["rung"] == 2 and "1" not in a["res"] and "0" not in a["res"]]
print(" final_expand arms:", len(finexp), dict(C((a["group"], "inverted" if a["score"] == "inverted" else a["method"] if a["method"] in ("uniform","point") else "copy") for a in finexp)))
