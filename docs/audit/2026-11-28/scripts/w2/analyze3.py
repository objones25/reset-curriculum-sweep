"""W2: terminal fate of every arm, by method and by group; n=1 prunes contradicted by the leader's own later seeds."""
import json, collections
from pathlib import Path
D = json.loads((Path(__file__).parent / "decisions.json").read_text())
arms = D["arms"]; C = collections.Counter; f = float
ok = lambda a, r: [x[2] for x in a["res"].get(str(r), []) if x[1] == "ok"]
fate = {}
for p in D["promos"]:
    cands = {int(i): v for i, v in p["cands"].items()}
    if not cands: continue
    order = sorted(cands, key=lambda i: (-f(cands[i]["score"]), i)); q = p["quota"]
    win, lose = order[:q], order[q:]
    if not lose: continue
    cut = cands[win[-1]]["key"] if p["rung"] == 0 else f(cands[win[-1]]["score"])
    for i in lose:
        same = (cands[i]["key"] == cut) if p["rung"] == 0 else (f(cands[i]["score"]) == cut)
        fate[i] = f"r{p['rung']} cut: index" if same else f"r{p['rung']} cut: {'AUC (1 seed)' if p['rung']==0 else 'UCB (3 seeds)'}"
contra = C()
for p in D["prunes"]:
    n = len(p["aucs"]); ln = len(p["leader_aucs"])
    fate[p["arm"]] = f"r{p['rung']} UCB-prune at n={'1' if n == 1 else '2+'}"
    if n == 1:
        later = ok(arms[p["leader"]], p["rung"])[ln:]
        k = "leader had no later seed" if not later else ("leader later seed <= pruned arm's AUC" if min(later) <= p["aucs"][0] else "leader later seeds all above")
        contra[(p["rung"], f"leader n={'1' if ln==1 else '2+'}", k)] += 1
for a in arms:
    i = a["i"]
    if a["status"] == "failed": fate[i] = f"r{a['rung']} failed"
    elif a["status"] == "final": fate[i] = "final, 5 ok seeds" if len(ok(a, 2)) == 5 else "final, <5 ok seeds"
    assert i in fate, a
print("n=1 prunes vs the leader's own later seeds at that rung:")
for k, v in sorted(contra.items()): print("   ", k, v)
cols = sorted(set(fate.values()))
def table(keyf, title, filt=lambda a: True):
    print("\n" + title)
    rows = collections.defaultdict(C)
    for a in arms:
        if filt(a): rows[keyf(a)][fate[a["i"]]] += 1
    print("  " + "key".ljust(28) + " | " + " | ".join(cols) + " | total")
    for k in sorted(rows): print("  " + str(k).ljust(28) + " | " + " | ".join(str(rows[k][c]).rjust(len(c)) for c in cols) + f" | {sum(rows[k].values())}")
    tot = C(); [tot.update(r) for r in rows.values()]
    print("  " + "ALL".ljust(28) + " | " + " | ".join(str(tot[c]).rjust(len(c)) for c in cols) + f" | {sum(tot.values())}")
table(lambda a: a["method"], "Terminal fate by method (all 1625 arms)")
table(lambda a: a["group"], "Terminal fate by group (all 1625 arms)")
table(lambda a: a["method"], "Terminal fate by method: rung-0 arms only (the 704 original)", lambda a: "0" in a["res"])
table(lambda a: f"p_task={a['p_task']}", "Terminal fate: rung-1 expansions (non-control) by p_task", lambda a: "0" not in a["res"] and "1" in a["res"] and a["method"] not in ("uniform", "point"))
table(lambda a: a["score"] if a["score"] != "inverted" else "inverted", "Terminal fate by score: rung-0 arms of population methods (ball, buffer_scored, genetic, walk)", lambda a: "0" in a["res"] and a["method"] in ("ball", "buffer_scored", "genetic", "walk"))
# method x group: did any arm of the method get past Round 1 (rung 0)?
print("\nMethods with zero arms past Round 1, per group (rung-0 arms of the method -> how lost):")
for g in sorted({a["group"] for a in arms if "0" in a["res"]}):
    out = []
    for m in sorted({a["method"] for a in arms}):
        if m in ("uniform", "point"): continue
        A = [a for a in arms if a["group"] == g and a["method"] == m and "0" in a["res"]]
        if A and not any("1" in a["res"] for a in A): out.append(f"{m}({dict(C(fate[a['i']].replace('r0 ','') for a in A))})")
    print(f"  {g}: " + "; ".join(out))
print("\nScores with zero arms past Round 1 per group (population methods):")
for g in sorted({a["group"] for a in arms if "0" in a["res"]}):
    sc = collections.defaultdict(list)
    for a in arms:
        if a["group"] == g and "0" in a["res"] and a["score"]: sc[a["label"].split("/")[-1]].append("1" in a["res"])
    print(f"  {g}: " + ", ".join(s for s, v in sc.items() if not any(v)))
noev = C()
for a in arms:
    ft = fate[a["i"]]
    if "index" in ft or "n=1" in ft: noev[(a["group"], ft)] += 1
print("\nuniform anchor ok seeds at rung 2:", {a["group"]: len(ok(a, 2)) for a in arms if a["method"] == "uniform" and a["rung"] == 2})
print("in-flight at stop:", [(arms[i]["label"], s, len(ok(arms[i], 2))) for i, s in ((1303, 4), (1375, 3))])
