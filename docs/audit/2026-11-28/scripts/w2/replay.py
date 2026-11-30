"""W2: replay every scheduler decision with the deployed Scheduler class (827bf3e == HEAD for sweep/).

Feeds results.jsonl in file order into a fresh Scheduler (state writes disabled, temp dir),
instrumenting _promote and _prune. Writes w2/decisions.json. Read-only on audit2/state.
"""
import json, math, sys, tempfile, collections
from pathlib import Path
import numpy as np

A2 = Path(__file__).resolve().parent.parent
STATE = A2 / "state"
from resetsweep.sweep import scheduler as S
from resetsweep.sweep.arms import arm_space
from resetsweep.sweep.main import _saved_arm_ids
from resetsweep.sweep.stats import rung0_group_keys, rung0_key, iqm

saved = json.loads((STATE / "scheduler.json").read_text())
cfg = saved["config"]
results = [S._result_from_json(json.loads(l)) for l in (STATE / "results.jsonl").read_text().splitlines()]

S.Scheduler.save = lambda self: None
def _noappend(self, result): self._n_results += 1
S.Scheduler._append_result = _noappend

tmp = Path(tempfile.mkdtemp(dir=A2 / "w2"))
sch = S.Scheduler(arms=arm_space("rung0"), rung_budgets=tuple(cfg["rung_budgets"]),
                  seeds_per_rung=tuple(cfg["seeds_per_rung"]), eta=cfg["eta"], beta=cfg["beta"],
                  sd_floor=cfg["sd_floor"], state_dir=tmp / "st", arm_id_of=_saved_arm_ids(STATE))

promos, prunes = [], []
n_seen = [0]
orig_promote, orig_prune = S.Scheduler._promote, S.Scheduler._prune

def glabel(g): return g[0] + ("[" + ",".join(f"{k}={v}" for k, v in g[1]) + "]" if g[1] else "")

def promote(self, group, rung):
    members = [i for i in range(len(self._states)) if self._in(i, group, rung)]
    prot = [i for i in members if self._is_live(i) and self._states[i].arm.method in S.PROTECTED_METHODS]
    contenders = [i for i in members if self._states[i].arm.method not in S.PROTECTED_METHODS and self._states[i].status != "failed"]
    failed = [i for i in members if self._states[i].status == "failed"]
    cands = [i for i in contenders if self._is_live(i)]
    already_pruned = [i for i in contenders if not self._is_live(i)]
    quota = math.ceil(len(contenders) / self._eta)
    rec = {"group": glabel(group), "rung": rung, "after_result": n_seen[0], "quota": quota,
           "n_contenders": len(contenders), "n_candidates": len(cands), "protected": prot,
           "failed": failed, "already_pruned": already_pruned, "cands": {}}
    if rung == 0:
        score = self._rung0_ranks(cands) if cands else {}
        keys = rung0_group_keys({i: self._rung_results(i, 0) for i in cands}) if cands else {}
        full = {i: rung0_key(self._rung_results(i, 0)) for i in cands}
        for i in cands:
            rec["cands"][i] = {"score": score[i], "key": list(keys[i]), "full_key": list(full[i])}
        rec["key_len"] = len(next(iter(keys.values()))) if keys else None
    else:
        b = self._bounds(cands)
        sp = self._spread(group, rung)
        for i in cands:
            a = self._ok_aucs(i)
            rec["cands"][i] = {"score": b[i][1], "lcb": b[i][0], "n": len(a), "aucs": a,
                               "mean": iqm(np.asarray(a)) if a else None,
                               "sd_raw": float(np.std(a, ddof=1)) if len(a) >= 2 else None}
        rec["spread"] = sp
        rec["prot_info"] = {i: self._ok_aucs(i) for i in prot}
    n_before = len(self._states)
    orig_promote(self, group, rung)
    winners = [i for i in cands if self._states[i].rung == rung + 1]
    rec["winners"] = winners
    rec["added"] = list(range(n_before, len(self._states)))
    promos.append(rec)

def prune(self, group, rung):
    live = [i for i in self._live() if self._in(i, group, rung)]
    b = self._bounds(live)
    orig_prune(self, group, rung)
    gone = [i for i in live if not self._is_live(i)]
    if not gone: return
    sp = self._spread(group, rung)
    lead = max(live, key=lambda i: b[i][0])
    for i in gone:
        a = self._ok_aucs(i); la = self._ok_aucs(lead)
        prunes.append({"group": glabel(group), "rung": rung, "after_result": n_seen[0], "arm": i,
                       "aucs": a, "lcb": b[i][0], "ucb": b[i][1], "leader": lead, "leader_aucs": la,
                       "leader_lcb": b[lead][0], "leader_ucb": b[lead][1], "spread": sp,
                       "leader_method": self._states[lead].arm.method,
                       "n_live": len(live), "n_with_results": sum(1 for j in live if self._ok_aucs(j))})

S.Scheduler._promote, S.Scheduler._prune = promote, prune

status_at_fail = []
for n, r in enumerate(results, start=1):
    sch.promotions()
    i, rung = sch._ids[r.arm_id]
    st = sch._states[i]
    assert st.rung == rung, (n, st.arm.label(), st.rung, rung)
    job = S.Job(arm=st.arm, seed=r.seed, rung=rung, step_budget=cfg["rung_budgets"][rung])
    assert r.seed in sch._pending_seeds(i) or not sch._is_live(i), (n, st.arm.label(), r.seed, sch._pending_seeds(i), st.status)
    if not sch._is_live(i): status_at_fail.append((n, st.arm.label(), st.status, r.status))
    sch._running[(r.arm_id, r.seed)] = job
    n_seen[0] = n
    sch.report(r)
sch.promotions()

# compare with the saved state
from resetsweep.sweep.scheduler import _arm_from_json
saved_arms = [_arm_from_json(a["arm"]) for a in saved["arms"]]
same_order = [st.arm for st in sch._states] == saved_arms
mism = []
for j, a in enumerate(saved["arms"]):
    arm = saved_arms[j]
    if arm not in sch._index: mism.append(("missing", arm.label())); continue
    st = sch._states[sch._index[arm]]
    if (st.rung, st.status) != (a["rung"], a["status"]): mism.append((arm.label(), (st.rung, st.status), (a["rung"], a["status"])))
print("arms replay/saved:", len(sch._states), len(saved_arms), "same index order:", same_order, "status mismatches:", len(mism))
for m in mism[:20]: print("  ", m)
print("results for non-live arms:", status_at_fail[:10], len(status_at_fail))
print("promoted_out equal:", sorted([S._group_to_json(g) + [r] for g, r in sch._promoted_out], key=repr) == sorted(saved["promoted_out"], key=repr))
arms_out = [{"i": i, "label": st.arm.label(), "task": st.arm.task, "group": glabel(S.group_of(st.arm)), "method": st.arm.method,
             "score": st.arm.score, "inner": dict(st.arm.score_kw).get("inner"), "p_task": dict(st.arm.method_kw).get("p_task"),
             "rung": st.rung, "status": st.status,
             "res": {str(rg): [[r.seed, r.status, r.auc, r.reached_reward, r.steps_to_first_reward,
                                None if math.isnan(r.ever_succeeded_share) else r.ever_succeeded_share, (r.error or "")[:80]]
                               for r in sch._rung_results(i, rg)] for rg in range(3) if (i, rg) in sch._id_at}}
            for i, st in enumerate(sch._states)]
def clean(o):
    if isinstance(o, float) and not math.isfinite(o): return str(o)
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    return o
(A2 / "w2" / "decisions.json").write_text(json.dumps(clean({"promos": promos, "prunes": prunes, "arms": arms_out, "same_order": same_order})))
print("promotions:", len(promos), "UCB prunes:", len(prunes))
