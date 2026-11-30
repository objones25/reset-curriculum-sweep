import sys, hashlib, itertools, pickle
sys.path.insert(0, "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1")
from common import *
from resetsweep.results.store import read_history_rows
C = conn(); R = {(r["arm_id"], r["seed"]): r for r in results()}; S = sched()
ids = {aid: (i, rung) for i, rung, aid in S["arm_ids"]}
ladder = S["config"]["rung_budgets"]
PPO_FLOAT = {"adam_eps","clip","ent_coef","gamma","kl_stop_factor","lam","lr","max_grad_norm","target_kl","vf_coef"}
def my_arm_id(cfg, i):
    """independent: take kw from the SCHEDULER's arm (types preserved), everything else from W&B config"""
    a = S["arms"][i]["arm"]
    f = {k: v for k, v in cfg.items() if k not in ("seed", "device", "arm_id")}
    f["task_kw"] = kwd(a["task_kw"]); f["method_kw"] = dict(cfg.get("method_kw") or {}); f["score_kw"] = kwd(a["score_kw"])
    f["ppo"] = {k: float(v) if k in PPO_FLOAT else v for k, v in f["ppo"].items()}
    return hashlib.sha256(json.dumps(f, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
def eqnum(a, b):  # W&B int/float equality
    if isinstance(a, dict) and isinstance(b, dict): return a.keys() == b.keys() and all(eqnum(a[k], b[k]) for k in a)
    return a == b
def trap(xs, ys, B):
    xs = [min(x, B) for x in xs]
    return sum((x1 - x0) * (y0 + y1) / 2 for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:])) / B
def fnum(v):
    if v is None: return None
    v = float(v); return None if math.isnan(v) else v
def close(a, b, tol=1e-9):
    if a is None or b is None: return a is None and b is None
    return abs(a - b) <= tol
issues = collections.defaultdict(list); stats = collections.Counter(); per = []
runs = C.execute("select * from runs where kind='sweep'").fetchall()
curves = collections.defaultdict(list)
for p in C.execute("select * from curve_points order by wandb_id, env_steps"): curves[p["wandb_id"]].append(p)
for n, r in enumerate(runs):
    wid = r["wandb_id"]; cfg = json.loads(r["config_json"]); sm = json.loads(r["summary_json"]); key = (r["arm_id"], r["seed"])
    i, rung = ids[r["arm_id"]]; a = S["arms"][i]["arm"]; B = cfg["step_budget"]
    def bad(kind, *info): issues[kind].append((r["name"], r["status"], *info))
    # --- identity
    if my_arm_id(cfg, i) != r["arm_id"]: bad("arm_id_recompute_mismatch")
    if not r["arm_id_verified"]: bad("pipeline_arm_id_unverified")
    if cfg["arm_id"] != r["arm_id"] or cfg["seed"] != r["seed"]: bad("config_vs_columns")
    if cfg["task"] != a["task"] or cfg["method"] != a["method"] or cfg.get("score") != a["score"]: bad("arm_fields_vs_scheduler")
    skw = kwd(a["score_kw"]); wkw = dict(cfg.get("score_kw") or {})
    if "inner" in wkw and "inner_kw" not in wkw: wkw["inner_kw"] = {}
    if not (eqnum(cfg.get("task_kw") or {}, kwd(a["task_kw"])) and eqnum(cfg.get("method_kw") or {}, kwd(a["method_kw"])) and eqnum(wkw, skw)): bad("kw_vs_scheduler", cfg.get("method_kw"), a)
    if B != ladder[rung] or r["round"] != rung or r["step_budget"] != B: bad("budget_vs_rung", B, rung)
    if cfg["eval_every_steps"] != B // 20 or cfg["eval_n"] != 512 or cfg["eval_seed"] != 12345: bad("eval_cfg")
    if not r["name"].endswith(f"{r['arm_id']}-s{r['seed']}") or not r["name"].startswith(f"{cfg['task']}/{cfg['method']}/"): bad("name")
    per.append(dict(wid=wid, task=cfg["task"], method=cfg["method"], round=rung, num_envs=cfg["num_envs"], rollout_len=cfg["rollout_len"], ppo=json.dumps(cfg["ppo"], sort_keys=True), status=r["status"]))
    # --- history
    h = read_history_rows(C, wid); stats["hist_rows"] += len(h)
    ev = [x for x in h if x.get("eval/success") is not None]
    cp = curves.get(wid, [])
    if len(ev) != len(cp) or any(int(e["step"]) != c["env_steps"] or float(e["eval/success"]) != c["success"] or not close(fnum(e.get("eval/return")), c["ret"], 0) or not close(fnum(e.get("eval/reached_reward")), c["reached"], 0) for e, c in zip(ev, cp)): bad("curve_points_vs_history", len(ev), len(cp))
    if [x.get("_step") for x in h] != list(range(len(h))): bad("_step_not_consecutive")
    steps = [x.get("step") for x in h]
    if any(s is None for s in steps): bad("row_without_step", sum(s is None for s in steps))
    elif any(b <= a_ for a_, b in zip(steps, steps[1:])): bad("step_not_strictly_increasing")
    if any(x.get("env_steps/total") is not None and x["env_steps/total"] != x.get("step") for x in h): bad("step_ne_env_steps_total")
    batch = cfg["num_envs"] * cfg["rollout_len"]
    upd = [x for x in h if x.get("env_steps/train") is not None]
    tr = [x["env_steps/train"] for x in upd]
    if tr and (tr[0] != batch or any(b - a_ != batch + 1 for a_, b in zip(tr, tr[1:]))): bad("train_step_increment_not_batch", batch, tr[:3])
    if h and (h[0].get("step") != 0 or h[0].get("eval/success") is None): bad("no_step0_eval")
    if len(h) != len(upd) + (1 if h else 0): bad("rows_ne_updates_plus_1", len(h), len(upd))
    ts = [x.get("_timestamp") for x in h]
    if any(b < a_ for a_, b in zip(ts, ts[1:])): bad("timestamp_decreasing")
    # eval schedule
    E = cfg["eval_every_steps"]
    if r["status"] == "ok":
        stats["ok"] += 1
        rr = R[key]
        if len(ev) != 20: bad("ok_run_evals_ne_21", len(ev))
        # each eval is the first row with total >= k*E
        exp = []; nxt = None
        nxt = E; exp_idx = [0]
        for j, x in enumerate(h[1:], start=1):
            t = x["step"]
            if t >= nxt or t >= B:
                exp_idx.append(j)
                while nxt <= t: nxt += E
        if exp_idx != [j for j, x in enumerate(h) if x.get("eval/success") is not None]: bad("eval_rows_not_on_schedule", len(exp_idx), len(ev))
        if ev[-1] is not h[-1]: bad("last_row_not_eval")
        last = h[-1]["step"]
        if last < B: bad("last_total_below_budget", last, B)
        prev = h[-2]["step"] if len(h) > 1 else 0
        if prev >= B: bad("ran_past_budget", prev, B)
        stats_over = (last - B) / B; per[-1]["over"] = stats_over; per[-1]["over_batches"] = (last - B) / batch
        per[-1]["n_upd"] = len(upd); per[-1]["extra_share"] = 1 - tr[-1] / last
        xs = [int(e["step"]) for e in ev]; ys = [float(e["eval/success"]) for e in ev]
        mine = trap(xs, ys, B + 1000)
        s_auc = fnum(sm.get("auc"))
        per[-1]["d_auc_summary"] = abs(mine - s_auc); per[-1]["d_auc_results"] = abs(mine - rr["auc"]); per[-1]["d_auc_col"] = abs(mine - r["auc"])
        if abs(mine - s_auc) > 1e-9: bad("auc_recomputed_vs_summary", mine, s_auc)
        if abs(mine - rr["auc"]) > 1e-9: bad("auc_recomputed_vs_results", mine, rr["auc"])
        if s_auc != rr["auc"]: stats["auc_summary_ne_results_bitwise"] += 1
        if abs(s_auc - rr["auc"]) > 1e-12: bad("auc_summary_vs_results", s_auc, rr["auc"])
        if r["auc"] != s_auc: bad("auc_column_vs_summary")
        if not r["auc_verified"]: bad("pipeline_auc_unverified")
        if not (0 <= mine <= 1) or any(not (0 <= y <= 1) for y in ys): bad("auc_or_success_out_of_range", mine)
        fs = fnum(sm.get("final_success"))
        if fs != ys[-1] or rr["final_success"] != ys[-1] or r["final_success"] != ys[-1]: bad("final_success", fs, rr["final_success"], ys[-1])
        if fnum(sm.get("eval/success")) != ys[-1]: bad("summary_eval_success_ne_last")
        # first reward
        fr = next((int(e["step"]) for e in ev if (e.get("eval/reached_reward") or 0) > 0), None)
        if (fr is not None) != bool(rr["reached_reward"]) or fr != rr["steps_to_first_reward"]: bad("first_reward_vs_results", fr, rr["reached_reward"], rr["steps_to_first_reward"])
        if fnum(sm.get("steps_to_first_reward")) != (None if fr is None else float(fr)) or fnum(sm.get("reached_reward")) != float(fr is not None): bad("first_reward_vs_summary", fr, sm.get("steps_to_first_reward"))
        if r["reached_reward"] != float(fr is not None) or r["steps_to_first_reward"] != (None if fr is None else fr): bad("first_reward_vs_columns")
        # ever succeeded
        nv = fnum(h[-1].get("ic/never_succeeded_share")); es = rr["ever_succeeded_share"]; ses = fnum(sm.get("ever_succeeded_share"))
        expd = None if nv is None else 1.0 - nv
        if not close(expd, es, 1e-12) or not close(ses, es, 1e-12) or not close(r["ever_succeeded_share"], es, 1e-12): bad("ever_succeeded", expd, es, ses)
        # env steps
        lt = h[-1]
        if rr["env_steps_train"] != lt["env_steps/train"] or fnum(sm.get("env_steps_train")) != lt["env_steps/train"] or r["env_steps_train"] != lt["env_steps/train"]: bad("env_steps_train", rr["env_steps_train"], lt["env_steps/train"])
        ex = sum(rr["env_steps_extra"].values())
        if rr["env_steps_train"] + ex != last: bad("train_plus_extra_ne_total", rr["env_steps_train"], ex, last)
        for k in ("walk", "screen", "scout"):
            if rr["env_steps_extra"].get(k) != lt.get(f"env_steps/{k}") or r[f"env_steps_{k}"] != lt.get(f"env_steps/{k}"): bad("env_steps_extra", k, rr["env_steps_extra"], lt.get(f"env_steps/{k}"))
        if r["env_steps_total"] != last: bad("env_steps_total_col")
        if abs(fnum(sm.get("wall_s")) - rr["wall_s"]) > 1e-6: stats["wall_s_summary_ne_results"] += 1; per[-1]["d_wall"] = rr["wall_s"] - fnum(sm.get("wall_s"))
        if sm.get("status") != "ok" or sm.get("arm_id") != r["arm_id"] or sm.get("seed") != r["seed"]: bad("summary_identity", sm.get("status"))
        for k, v in h[-1].items():
            if isinstance(v, float) and math.isinf(v): bad("inf_in_last_row", k)
        if rr["error"] is not None: bad("ok_with_error")
    else:
        stats["not_ok"] += 1
        rr = R.get(key)
        per[-1].update(n_rows=len(h), n_ev=len(ev), last_step=(h[-1].get("step") if h else None), frac=(h[-1].get("step") / B if h else None), err=(rr or {}).get("error"), s_status=sm.get("status"), s_auc=sm.get("auc"), in_results=rr is not None, seed=r["seed"], arm_i=i, name=r["name"], wall=(rr or {}).get("wall_s"))
        if sm.get("auc") is not None: bad("not_ok_with_summary_auc")
        if rr is not None and (rr["auc"] is not None or rr["status"] != "failed" or not rr["error"]): bad("failed_result_shape", rr)
        if rr is not None and r["error"] != rr["error"]: bad("error_col")
print(dict(stats))
for k, v in sorted(issues.items()): print("ISSUE", k, len(v), v[:4])
pickle.dump(per, open("/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2/w1/per_mut.pkl", "wb"))
ok = [p for p in per if p["status"] == "ok"]
import numpy as np
for f in ("over", "over_batches", "d_auc_summary", "d_auc_results", "extra_share"):
    v = np.array([p[f] for p in ok]); print(f, "min", v.min(), "median", np.median(v), "p99", np.quantile(v, .99), "max", v.max())
dw = np.array([p.get("d_wall", 0) for p in ok]); print("wall diff results-summary: min", dw.min(), "median", np.median(dw), "max", dw.max())
worst = sorted(ok, key=lambda p: -p["over"])[:5]; print("worst overshoot", [(p["task"], p["method"], p["round"], round(p["over"], 4), round(p["over_batches"], 2)) for p in worst])
print("overshoot max by method", {m: round(max(p["over"] for p in ok if p["method"] == m), 5) for m in sorted({p["method"] for p in ok})})
print("extra_share max by method", {m: round(max(p["extra_share"] for p in ok if p["method"] == m), 4) for m in sorted({p["method"] for p in ok})})
cfgs = collections.defaultdict(set)
for p in per: cfgs[p["task"]].add((p["num_envs"], p["rollout_len"], p["ppo"]))
print("tasks with >1 (num_envs, rollout, ppo):", {t: len(v) for t, v in cfgs.items() if len(v) > 1})
for t, v in sorted(cfgs.items()): print("  ", t, [(a, b, json.loads(c)["lr"], json.loads(c)["minibatch_size"], json.loads(c)["epochs"]) for a, b, c in v])
print("distinct ppo ignoring lr/minibatch:", len({json.dumps({k: v for k, v in json.loads(p["ppo"]).items() if k not in ("lr", "minibatch_size")}, sort_keys=True) for p in per}))
