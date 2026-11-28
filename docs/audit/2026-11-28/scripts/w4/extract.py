"""One pass over run_history: per-run method/score behaviour features -> w4/feat.pkl"""
import sqlite3, json, sys, math, pickle
import numpy as np
from resetsweep.results.store import read_history
A = sys.argv[1]
c = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
c.row_factory = sqlite3.Row

def arr(h, k):
    v = h.get(k)
    if v is None:
        return None
    out = np.empty(len(v))
    for i, x in enumerate(v):
        if x is None: out[i] = np.nan
        elif isinstance(x, str):
            try: out[i] = float(x)
            except ValueError: out[i] = np.nan
        else: out[i] = float(x)
    return out

def last(a):
    if a is None: return None
    m = ~np.isnan(a)
    return float(a[m][-1]) if m.any() else float("nan")

rows = c.execute("select * from runs where kind='sweep'").fetchall()
feats = []
for r in rows:
    f = {k: r[k] for k in ("wandb_id","name","task","task_kw","method","method_kw","score","score_kw","seed","round","status","auc","final_success","wall_s","step_budget","reached_reward","steps_to_first_reward","ever_succeeded_share","env_steps_walk","env_steps_train","env_steps_total","steps_per_s","arm_label")}
    try:
        h = read_history(c, r["wandb_id"])
    except LookupError:
        f["nohist"] = True; feats.append(f); continue
    ent = arr(h, "ic/sampling_entropy")
    it_mask = ~np.isnan(ent) if ent is not None else None
    steps = arr(h, "env_steps/total")
    f["n_rows"] = 0 if steps is None else len(steps)
    if ent is None or steps is None or not it_mask.any():
        f["nohist"] = True; feats.append(f); continue
    f["n_it"] = int(it_mask.sum())
    S = steps[it_mask]
    def it(k):
        a = arr(h, k)
        return None if a is None else a[it_mask]
    e = ent[it_mask]
    f["ent_min"], f["ent_max"], f["ent_last"] = float(e.min()), float(e.max()), float(e[-1])
    f["ent_nuniq"] = int(len(np.unique(np.round(e, 6))))
    f["ent_first_nonzero_it"] = int(np.argmax(e > 0)) if (e > 0).any() else -1
    nv = it("ic/never_succeeded_share")
    f["never_last"] = last(nv); f["never_min"] = float(np.nanmin(nv)) if (~np.isnan(nv)).any() else float("nan")
    f["never_nan_share"] = float(np.isnan(nv).mean())
    ics = it("ic/success")
    ok = ~np.isnan(ics)
    f["icsucc_n"] = int(ok.sum()); f["icsucc_mean"] = float(ics[ok].mean()) if ok.any() else float("nan")
    f["icsucc_max"] = float(ics[ok].max()) if ok.any() else float("nan")
    f["icsucc_last"] = last(ics)
    # co-occurrence: iterations with ic/success>=0.5 while never>=0.99
    both = ok & ~np.isnan(nv)
    f["contra_its"] = int(((ics >= 0.5) & (nv >= 0.99) & both).sum())
    f["icsucc_first_it"] = int(np.argmax(ok)) if ok.any() else -1
    ev = arr(h, "eval/success"); evm = ~np.isnan(ev)
    f["eval_max"] = float(ev[evm].max()); f["eval_last"] = float(ev[evm][-1]); f["eval_first"] = float(ev[evm][0])
    er = arr(h, "eval/reached_reward"); 
    f["evalreach_first"] = float(er[~np.isnan(er)][0]); f["evalreach_max"] = float(np.nanmax(er))
    for k, n in (("method/replaced_total","repl"),("method/fallback_total","fallback"),("method/stale_outcome_share","stale"),
                 ("method/buffer_size","buf"),("method/ring_size","ring"),("method/trajectories","traj"),("method/phase","phase"),
                 ("method/switch_step","switch_step"),("method/first_reward_step","m_first_reward"),("first_reward_step","train_first_reward"),
                 ("method/rehearsal_candidates","rehearse"),("method/frontier_steps_to_reward","frontier_steps"),
                 ("method/across_wall_neighbour_share","across_wall"),("env_steps/walk","walk"),("env_steps/screen","screen"),("env_steps/train","train")):
        a = it(k)
        f[n + "_last"] = last(a)
        if a is None: continue
        if n in ("repl","fallback","buf","traj","phase","rehearse","ring"):
            nz = np.nan_to_num(a) > 0
            f[n + "_first_it"] = int(np.argmax(nz)) if nz.any() else -1
            f[n + "_first_step"] = float(S[np.argmax(nz)]) if nz.any() else float("nan")
            f[n + "_max"] = float(np.nanmax(a)) if (~np.isnan(a)).any() else float("nan")
        if n == "repl":
            d = np.diff(np.concatenate([[0.0], np.nan_to_num(a)]))
            f["repl_events"] = int((d > 0).sum()); f["repl_sizes"] = [int(x) for x in d[d > 0][:60]]
            f["repl_event_its"] = [int(i) for i in np.nonzero(d > 0)[0][:60]]
        if n == "fallback":
            d = np.diff(np.concatenate([[0.0], np.nan_to_num(a)]))
            f["fallback_sizes"] = [int(x) for x in d[d > 0][:60]]
        if n == "ring":
            full = a >= 65536
            f["ring_full_it"] = int(np.argmax(full)) if full.any() else -1
            f["ring_first"] = float(a[0])
        if n == "stale":
            f["stale_series"] = [float(x) for x in a[:: max(1, len(a)//12)]]
        if n == "traj":
            f["traj_series"] = [float(x) for x in a[:: max(1, len(a)//12)]]
        if n == "frontier_steps":
            f["frontier_first"] = float(a[~np.isnan(a)][0]) if (~np.isnan(a)).any() else float("nan")
            f["frontier_min"] = float(np.nanmin(a)) if (~np.isnan(a)).any() else float("nan")
    sps = it("perf/steps_per_s"); f["sps_med"] = float(np.nanmedian(sps))
    f["sps_first10"] = float(np.nanmedian(sps[:10])); f["sps_last10"] = float(np.nanmedian(sps[-10:]))
    side = it("side/wall_ms_per_update"); f["side_ms_med"] = float(np.nanmedian(side)) if side is not None else None
    kl = it("ppo/kl_stopped"); f["kl_stopped_mean"] = float(np.nanmean(kl)) if kl is not None else None
    cr = it("train/curriculum_return"); f["curr_ret_mean"] = float(np.nanmean(cr))
    cfg = json.loads(r["config_json"]); f["num_envs"] = cfg.get("num_envs"); f["rollout_len"] = cfg.get("rollout_len")
    f["steps_last"] = float(S[-1])
    feats.append(f)
pickle.dump(feats, open(f"{A}/w4/feat.pkl", "wb"))
print(len(feats), sum(1 for f in feats if f.get("nohist")))
