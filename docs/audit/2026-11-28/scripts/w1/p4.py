import sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
import numpy as np
C = conn(); S = sched(); REP = report(); R = results()
TOL = 1e-9
def fv(v):
    if isinstance(v, list): return "{" + ",".join(f"{k}={fv(x)}" for k, x in v) + "}"
    return str(v)
def fmt(name, kw, srt):
    def s(kw): return sorted(((k, s(v) if isinstance(v, list) else v) for k, v in kw), key=lambda p: p[0]) if srt else kw
    kw = s(kw)
    return str(name) if not kw else f"{name}[" + ",".join(f"{k}={fv(v)}" for k, v in kw) + "]"
def label(a, srt):
    return "/".join([fmt(a["task"], a["task_kw"], srt), fmt(a["method"], a["method_kw"], srt), fmt(a["score"], a["score_kw"], srt) if a["score"] else "-"])
arms = [x["arm"] for x in S["arms"]]
decl = [label(a, False) for a in arms]; srtd = [label(a, True) for a in arms]
assert len(set(decl)) == len(decl) == len(set(srtd))
print("report.arms labels == declared labels in state order:", [x["arm"] for x in REP["arms"]] == decl)
d2s = dict(zip(decl, srtd)); cfg_d2s = {d.split("/", 1)[1]: s.split("/", 1)[1] for d, s in d2s.items()}
print("labels whose text differs declared vs sorted:", sum(d != s for d, s in d2s.items()), "of", len(d2s), "by method:", collections.Counter(a["method"] for a, d, s in zip(arms, decl, srtd) if d != s))
db_labels = {r[0] for r in C.execute("select distinct arm_label from runs where kind='sweep'")}
print("DB arm labels == sorted labels:", db_labels == set(srtd), len(db_labels))
sa = {r["arm_label"] for r in C.execute("select * from state_arms")}; print("state_arms.arm_label uses declared order:", sa == set(decl), "| sorted:", sa == set(srtd))
def J(v): return json.loads(v) if isinstance(v, str) else v
def rows(t): return [dict(r) for r in C.execute(f'select * from "{t}"')]
def diff(a, b):
    if a is None or b is None: return not (a is None and b is None)
    return not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > TOL
probs = collections.defaultdict(list)
# ---------- groups / leaderboard_r2
lb = collections.defaultdict(list)
for r in sorted(rows("res_leaderboard_r2"), key=lambda r: (r["group"], r["rank"])): lb[r["group"]].append(r)
AR = {(r["arm"], r["round"]): r for r in rows("res_arm_rounds")}
def glabel(g): return g["task"] + ("[" + ",".join(f"{k}={v}" for k, v in sorted(g["task_kw"].items())) + "]" if g["task_kw"] else "")
print("report rank_rung", REP["rank_rung"], "provisional", REP["provisional"], "step_budget", REP["step_budget"], "groups", len(REP["groups"]), "lb groups", len(lb), "lb rows", sum(map(len, lb.values())), "report ranked arms", sum(len(g["arms"]) for g in REP["groups"]))
seen = set(); ncmp = 0
for g in REP["groups"]:
    gl = glabel(g); seen.add(gl); ours = lb.get(gl)
    if ours is None: probs["group_missing_in_lb"].append(gl); continue
    theirs = [d2s[a["label"]] for a in g["arms"]]
    if set(theirs) != {o["arm"] for o in ours}: probs["arm_set"].append((gl, sorted(set(theirs) ^ {o["arm"] for o in ours})))
    elif theirs != [o["arm"] for o in ours]:
        # is the difference only among exact ties?
        oi = {o["arm"]: o for o in ours}
        tied = all(oi[a]["iqm_k"] == oi[b]["iqm_k"] for a, b in zip(theirs, [o["arm"] for o in ours]))
        probs["order"].append((gl, "only within exact IQM ties" if tied else "NOT only ties", sum(a != b for a, b in zip(theirs, [o["arm"] for o in ours]))))
    flags = J(ours[0]["group_flags"])
    # k: report common_seeds vs analysis
    ks = {o["k"] for o in ours}
    if ks != {g["common_seeds"]}: probs["common_seeds"].append((gl, ks, g["common_seeds"]))
    if ("insufficient_seeds" in flags) != g["insufficient_seeds"]: probs["flag_insufficient"].append((gl, flags, g["common_seeds"]))
    if ("anchorless" in flags) != (not g["anchored"]): probs["flag_anchorless"].append(gl)
    if ("unscaled" in flags) != (g["anchored"] and not g["scaled"]): probs["flag_unscaled"].append((gl, flags, g["anchored"], g["scaled"]))
    oi = {o["arm"]: o for o in ours}
    for a in g["arms"]:
        o = oi.get(d2s[a["label"]])
        if o is None: continue
        ncmp += 1
        ar = AR[(o["arm"], 2)]
        for name, x, y in (("iqm_auc", o["iqm_k"], a["iqm_auc"]), ("normalised", o["normalised"], a["normalised"]), ("ci_low", o["ci_low"], a["ci"][0] if o["n_iqm"] >= 2 else None), ("ci_high", o["ci_high"], a["ci"][1] if o["n_iqm"] >= 2 else None)):
            if diff(x, y): probs["value:" + name].append((a["label"], x, y))
        for name, x, y in (("seeds_ok", o["seeds_ok"], a["seeds_ok"]), ("seeds_used", o["k"], a["seeds_used"]), ("seeds_total", o["seeds_total"], a["seeds_total"]), ("rung", o["round"], a["rung"]), ("method", o["method"], a["method"]), ("config", o["config"], cfg_d2s[a["config"]]), ("status_live", o["status"] in ("active", "promoted", "final"), True),
                           ("zero_seeds", sum(1 for f in J(ar["finals_ok"])[: o["k"]] if f == 0.0), a["zero_seeds"])):
            if x != y: probs["value:" + name].append((a["label"], x, y))
for gl in set(lb) - seen: probs["group_missing_in_report"].append(gl)
print("ranked arms compared:", ncmp)
# ---------- overall
ov = {r["config"]: r for r in rows("res_overall")}
n_ov = 0
for o in REP["overall"]:
    r = ov.get(cfg_d2s[o["config"]])
    if r is None: probs["overall_missing"].append(o["config"]); continue
    n_ov += 1
    if diff(r["iqm_normalised"], o["iqm_normalised"]): probs["overall_iqm"].append((o["config"], r["iqm_normalised"], o["iqm_normalised"]))
    if r["n_groups_scaled"] != o["n_tasks"]: probs["overall_n"].append((o["config"], r["n_groups_scaled"], o["n_tasks"]))
extra = [c for c, r in ov.items() if r["iqm_normalised"] is not None and c not in {cfg_d2s[o["config"]] for o in REP["overall"]}]
if extra: probs["overall_extra_in_analysis"] = extra
# order of overall
rep_order = [cfg_d2s[o["config"]] for o in REP["overall"]]
print("overall compared:", n_ov, "of report", len(REP["overall"]), "analysis rows", len(ov), "with iqm_normalised", sum(r["iqm_normalised"] is not None for r in ov.values()))
# ---------- unranked
n_un = 0
for u in REP["unranked"]:
    lab = d2s[u["label"]]; r = AR.get((lab, u["rung"]))
    if r is None: probs["unranked_missing"].append(u["label"]); continue
    n_un += 1
    if r["status"] != u["status"] or r["state_rung"] != u["rung"] or r["seeds_ok"] != u["seeds_ok"]: probs["unranked_fields"].append((u["label"], r["status"], u["status"], r["state_rung"], u["rung"], r["seeds_ok"], u["seeds_ok"]))
    if diff(r["iqm_auc"], u["iqm_auc"]): probs["unranked_iqm"].append((u["label"], r["iqm_auc"], u["iqm_auc"]))
print("unranked compared:", n_un, "| ranked + unranked + not_started =", ncmp + len(REP["unranked"]) + REP["not_started"], "of arms", len(arms))
# ---------- arm table
n_arm = 0; maxround = collections.defaultdict(int)
for (lab, rd) in AR: maxround[lab] = max(maxround[lab], rd)
for st, a in zip(S["arms"], REP["arms"]):
    lab = d2s[a["arm"]]; n_arm += 1
    if a["status"] != st["status"] or a["rung"] != st["rung"]: probs["armtable_vs_scheduler"].append(a["arm"])
    r = AR.get((lab, a["rung"]))
    if r is None:
        if a["seeds_ok"] != 0 or a["mean_auc"] is not None: probs["armtable_missing_row"].append((a["arm"], a["rung"], a["seeds_ok"]))
        else: probs["INFO armtable: arm has no run at its current rung (0 seeds there)"].append(a["arm"])
        continue
    if r["status"] != a["status"] or r["state_rung"] != a["rung"]: probs["armtable_status"].append((a["arm"], r["status"], a["status"], r["state_rung"], a["rung"]))
    if r["seeds_ok"] != a["seeds_ok"]: probs["armtable_seeds_ok"].append((a["arm"], r["seeds_ok"], a["seeds_ok"]))
    if diff(r["iqm_auc"], a["mean_auc"]): probs["armtable_mean"].append((a["arm"], r["iqm_auc"], a["mean_auc"]))
    if r["seeds_ok"] >= 2 and (diff(r["ci_low"], a["ci_low"]) or diff(r["ci_high"], a["ci_high"])): probs["armtable_ci"].append((a["arm"], r["ci_low"], a["ci_low"], r["ci_high"], a["ci_high"]))
    if maxround[lab] != a["rung"]: probs["armtable_maxround_ne_rung"].append((a["arm"], maxround[lab], a["rung"]))
    if a["group"] != r["group"]: probs["armtable_group"].append((a["arm"], a["group"], r["group"]))
print("arm table compared:", n_arm)
# ---------- all arm_rounds statuses vs scheduler
ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}
s2i = {s: i for i, s in enumerate(srtd)}
for (lab, rd), r in AR.items():
    st = S["arms"][s2i[lab]]
    if r["status"] != st["status"] or r["state_rung"] != st["rung"]: probs["arm_rounds_status"].append(lab)
print("arm_rounds rows", len(AR), "= arm_ids", len(ids))
# ---------- extra / meta
print("report extra:", REP["extra"]); print("cost rows spend:", {r["sweep_spend_usd"] for r in rows("res_cost_by_method")}, "ledger last:", open(f"{A}/state/ledger.jsonl").readlines()[-1].strip())
print("status counts report.arms:", collections.Counter(a["status"] for a in REP["arms"]), "| arm_rounds at max round:", collections.Counter(r["status"] for (lab, rd), r in AR.items() if rd == maxround[lab]))
print("\nPROBLEMS (tolerance 1e-9):")
for k, v in probs.items(): print(" ", k, len(v), str(v[:3])[:600])
if not probs: print("  none")
# ---------- third leg: recompute the report's group numbers straight from results.jsonl
def iqm(v):
    a = np.sort(np.asarray(v, float)); n = a.size; return float(a[math.floor(.25 * n): math.ceil(.75 * n)].mean())
byid = collections.defaultdict(list)
for r in R: byid[r["arm_id"]].append(r)
idat = {(i, rung): aid for aid, (i, rung) in ids.items()}
d2i = {d: i for i, d in enumerate(decl)}
bad = 0; n = 0
for g in REP["groups"]:
    members = {}
    for i, st in enumerate(S["arms"]):
        a = st["arm"]
        if a["task"] == g["task"] and kwd(a["task_kw"]) == g["task_kw"] and st["status"] in ("active", "promoted", "final") and st["rung"] >= 2:
            ok = sorted((r for r in byid.get(idat.get((i, 2)), []) if r["status"] == "ok"), key=lambda r: r["seed"])
            if ok: members[decl[i]] = ok
    k = min(len(v) for v in members.values())
    if k != g["common_seeds"] or set(members) != {a["label"] for a in g["arms"]}: bad += 1; print("  RAW MISMATCH group", glabel(g), k, g["common_seeds"])
    vals = {l: iqm([r["auc"] for r in v[:k]]) for l, v in members.items()}
    uni = [l for l in members if arms[d2i[l]]["method"] == "uniform"]
    lo = vals[uni[0]] if uni else None; hi = max(vals.values())
    for a in g["arms"]:
        n += 1
        if abs(vals[a["label"]] - a["iqm_auc"]) > TOL or a["seeds_ok"] != len(members[a["label"]]): bad += 1; print("  RAW MISMATCH", a["label"])
        nm = None if (lo is None or hi <= lo) else (vals[a["label"]] - lo) / (hi - lo)
        if diff(nm, a["normalised"]): bad += 1; print("  RAW NORM MISMATCH", a["label"], nm, a["normalised"])
    exp = sorted(g["arms"], key=lambda a: (-a["iqm_auc"], a["label"]))
    if [a["label"] for a in exp] != [a["label"] for a in g["arms"]]: bad += 1; print("  RAW ORDER", glabel(g))
print("report groups recomputed from results.jsonl:", n, "arm rows, mismatches:", bad)
