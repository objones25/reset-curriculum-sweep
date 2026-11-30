"""Fact-check pass 1: one pass over run_history, per-run features -> check/feat.pkl (read-only on db)."""
import sqlite3, json, hashlib, pickle, math, sys
import numpy as np
from resetsweep.results.store import read_history
A = sys.argv[1]
c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True); c.row_factory = sqlite3.Row
def col(h, k):
    v = h.get(k)
    if v is None: return None
    return np.array([np.nan if (x is None or isinstance(x, str)) else float(x) for x in v])
feats = []
rows = c.execute("select wandb_id,kind,task,task_kw,method,method_kw,score,score_kw,arm_id,arm_label,seed,base_seed,attempt,round,status,auc,error,step_budget,config_json from runs").fetchall()
for r in rows:
    f = dict(r); cfg = json.loads(f.pop("config_json")); f["num_envs"] = cfg.get("num_envs"); f["rollout_len"] = cfg.get("rollout_len")
    try: h = read_history(c, r["wandb_id"])
    except LookupError: f["nohist"] = True; feats.append(f); continue
    f["n_rows"] = len(next(iter(h.values()))) if h else 0
    f["sig"] = hashlib.md5(json.dumps([h.get("ppo/value_loss"), h.get("ppo/policy_loss"), h.get("train/curriculum_return"), h.get("eval/return")]).encode()).hexdigest()
    f["sig_empty"] = all(h.get(k) is None for k in ("ppo/value_loss", "ppo/policy_loss", "train/curriculum_return", "eval/return"))
    ev = col(h, "eval/success")
    if ev is not None and (~np.isnan(ev)).any():
        m = ~np.isnan(ev); f["eval_max"] = float(ev[m].max()); f["n_eval"] = int(m.sum())
        er = col(h, "eval/reached_reward")
        if er is not None: f["reach0"] = float(er[m][0]); 
        st = col(h, "env_steps/total"); f["eval_step0"] = float(st[m][0]) if st is not None else None
    cr = col(h, "train/curriculum_return")
    if cr is not None and (~np.isnan(cr)).any():
        x = cr[~np.isnan(cr)]; f["cret_max"] = float(x.max()); f["cret_last"] = float(x[-1]); f["cret_rise5"] = float(x[-1] - x[-6]) if len(x) >= 6 else float("nan")
    kl = col(h, "ppo/kl_stopped"); nm = col(h, "ppo/n_minibatches")
    if kl is not None and (~np.isnan(kl)).any():
        k = kl[~np.isnan(kl)]; f["kl_n"] = len(k); f["kl_sum"] = float(k.sum()); f["kl_last"] = float(k[-1])
    if nm is not None and (~np.isnan(nm)).any(): f["opt_steps"] = float(np.nansum(nm))
    for k, n in (("method/replaced_total", "repl"), ("method/stale_outcome_share", "stale"), ("method/trajectories", "traj"), ("method/phase", "phase"), ("method/switch_step","switch")):
        a = col(h, k)
        if a is not None and (~np.isnan(a)).any(): f[n + "_last"] = float(a[~np.isnan(a)][-1]); f[n + "_max"] = float(np.nanmax(a))
    ent = col(h, "ic/sampling_entropy"); buf = col(h, "method/buffer_size")
    if ent is not None and buf is not None:
        m = ~np.isnan(ent) & ~np.isnan(buf) & (buf > 0)
        if m.any(): f["ent_act"] = ent[m].astype(np.float32); f["buf_max"] = float(buf[m].max())
    ics = col(h, "ic/success")
    if ics is not None and (~np.isnan(ics)).any(): f["ics_max"] = float(np.nanmax(ics))
    feats.append(f)
pickle.dump(feats, open(f"{A}/check/feat.pkl", "wb")); print(len(feats), sum(1 for f in feats if f.get("nohist")))
