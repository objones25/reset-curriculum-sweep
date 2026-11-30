import sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.sweep import scheduler as sch
from resetsweep.sweep.scheduler import Scheduler, Job, _arm_from_json, _result_from_json, LIVE_STATUSES
S = sched(); RAW = results()
arms = [_arm_from_json(x["arm"]) for x in S["arms"]]
budgets = tuple(S["config"]["rung_budgets"])
saved = {(arms[i], budgets[rung]): aid for i, rung, aid in S["arm_ids"]}
rung0 = [arms[i] for i, rung, aid in S["arm_ids"] if rung == 0]
print("rung-0 arms", len(rung0), "first indices contiguous:", sorted(i for i, r, a in S["arm_ids"] if r == 0) == list(range(len(rung0))))
tmp = Path(A) / "w1" / "replay_state"
shutil.rmtree(tmp, ignore_errors=True)
Scheduler.save = lambda self: None  # replay only: no state writes needed
s = Scheduler(arms=rung0, rung_budgets=budgets, seeds_per_rung=tuple(S["config"]["seeds_per_rung"]), eta=S["config"]["eta"], beta=S["config"]["beta"], sd_floor=S["config"]["sd_floor"], state_dir=tmp, arm_id_of=lambda arm, b: saved[(arm, b)])
anomalies = []; status_at = {}  # arm index -> list of (n, status, rung)
def snap(n):
    for i, st in enumerate(s._states):
        cur = (st.status, st.rung)
        if status_at.get(i, [(None, None)])[-1][1:] != cur: status_at.setdefault(i, []).append((n, *cur))
s.promotions(); snap(0)
for n, row in enumerate(RAW, start=1):
    res = _result_from_json(row); key = (res.arm_id, res.seed)
    if res.arm_id not in s._ids: anomalies.append((n, "arm_id unknown at this point", key)); raise SystemExit(str(anomalies))
    i, rung = s._ids[res.arm_id]; st = s._states[i]
    live = st.status in LIVE_STATUSES and st.rung == rung
    pend = res.seed in s._pending_seeds(i) if live else False
    if not live: anomalies.append((n, "RESULT FOR NON-LIVE ARM/RUNG", st.arm.label(), res.seed, st.status, st.rung, rung, res.status))
    elif not pend: anomalies.append((n, "seed not pending (would not be issued)", st.arm.label(), res.seed, rung, s._pending_seeds(i)))
    s._running[key] = Job(arm=st.arm, seed=res.seed, rung=rung, step_budget=budgets[rung])
    s.report(res); s.promotions(); snap(n)
print("anomalies:", len(anomalies)); [print("  ", a) for a in anomalies[:20]]
# compare with scheduler.json
mine = [(a.arm, a.status, a.rung) for a in s._states]; theirs = [(arms[i], x["status"], x["rung"]) for i, x in enumerate(S["arms"])]
print("replayed arms", len(mine), "state arms", len(theirs), "arm order equal:", [m[0] for m in mine] == [t[0] for t in theirs], "status+rung equal:", mine == theirs)
if mine != theirs:
    d = [(m[0].label(), m[1:], t[1:]) for m, t in zip(mine, theirs) if m != t]; print("  diffs", len(d), d[:10])
print("arm_ids equal:", {(i, r): a for (i, r), a in s._id_at.items()} == {(i, r): a for i, r, a in S["arm_ids"]})
print("promoted_out equal:", {(g[0], tuple(map(tuple, g[1])), r) for g, r in s._promoted_out} == {(t, tuple(tuple(k) for k in kw), r) for t, kw, r in S["promoted_out"]})
# what would be issued next vs the 2 in flight
nxt = s.next_jobs(10**6); print("pending jobs at stop (incl. the 2 in flight):", len(nxt), collections.Counter(j.rung for j in nxt))
infl = {(saved[(arms[j["arm"]], budgets[j["rung"]])], j["seed"]) for j in S["running"]}
print("in-flight jobs are pending in replay:", infl <= {(saved[(j.arm, j.step_budget)], j.seed) for j in nxt})
print("pending by group:", sorted(collections.Counter(j.arm.task + str(dict(j.arm.task_kw) or "") for j in nxt).items()))
import pickle; pickle.dump({i: v for i, v in status_at.items()}, open(f"{A}/w1/status_at.pkl", "wb"))
# when was each arm pruned, and how: after own-group result (UCB prune) or at a promotion
kinds = collections.Counter()
for i, hist in status_at.items():
    for (n0, s0, r0), (n1, s1, r1) in zip(hist, hist[1:]):
        if s1 == "pruned": kinds[("pruned at rung", r1)] += 1
print(kinds)
