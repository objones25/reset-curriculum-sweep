"""W5 shared loaders. Independent of resetsweep (own IQM / bootstrap)."""
import json, math, sqlite3
from pathlib import Path
import numpy as np

A = Path(__file__).resolve().parent.parent
DB = A / "db.sqlite"
STATE = A / "state"
PROTECTED = {"uniform", "point"}


def conn():
    return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)


def runs():
    """List of dict rows for sweep runs."""
    c = conn()
    c.row_factory = sqlite3.Row
    rows = [dict(r) for r in c.execute(
        "select wandb_id,name,kind,task,task_kw,method,method_kw,score,score_kw,group_label,"
        "config_label,arm_label,arm_id,seed,base_seed,attempt,step_budget,round,status,auc,"
        "final_success,reached_reward,steps_to_first_reward,ever_succeeded_share,wall_s,"
        "env_steps_total,env_steps_train from runs where kind='sweep'")]
    c.close()
    return rows


def my_iqm(x):
    """25% trimmed mean, written independently: drop floor(n/4) from each end."""
    x = sorted(float(v) for v in x)
    n = len(x)
    if n == 0:
        raise ValueError("empty")
    k = n // 4
    kept = x[k:n - k]
    return sum(kept) / len(kept)


def my_boot_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = my_iqm(x[rng.integers(x.size, size=x.size)])
    lo, hi = np.quantile(out, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def kw_fmt(name, kw):
    if not kw:
        return str(name)
    def fv(v):
        if isinstance(v, list):
            return "{" + ",".join(f"{k}={fv(x)}" for k, x in v) + "}"
        return str(v)
    return f"{name}[" + ",".join(f"{k}={fv(v)}" for k, v in kw) + "]"


def sched():
    s = json.loads((STATE / "scheduler.json").read_text())
    arms = s["arms"]
    for i, a in enumerate(arms):
        d = a["arm"]
        a["i"] = i
        a["task"] = d["task"]; a["method"] = d["method"]; a["score"] = d["score"]
        a["group"] = kw_fmt(d["task"], d["task_kw"])
        a["label"] = "/".join([a["group"], kw_fmt(d["method"], d["method_kw"]),
                               kw_fmt(d["score"], d["score_kw"]) if d["score"] else "-"])
    ids = {(i, r): aid for i, r, aid in s["arm_ids"]}
    return s, arms, ids


def results():
    rows = [json.loads(l) for l in (STATE / "results.jsonl").read_text().splitlines() if l.strip()]
    return rows
