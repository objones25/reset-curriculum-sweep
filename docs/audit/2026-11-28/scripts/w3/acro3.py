from common import *
a = sw[(sw.task == "acrobot_swingup_sparse")]
rows = []
for r in a.itertuples():
    h = H.get(r.wandb_id)
    if h is None: continue
    m = ~np.isnan(h["ppo/n_minibatches"]); ret = h["train/curriculum_return"][m]; ret = ret[np.isfinite(ret)]
    ev = h["eval/reached_reward"]; ev = ev[~np.isnan(ev)]
    if len(ret) < 6: continue
    rows.append(dict(status=r.status, method=r.method, last=ret[-1], mx=ret.max(), rise=ret[-1] - ret[-6], eval_reach_max=ev.max() if len(ev) else np.nan, n_eval=len(ev)))
t = pd.DataFrame(rows)
print(t.groupby("status").agg(n=("last", "size"), last_med=("last", "median"), last_q10=("last", lambda s: s.quantile(.1)), last_q90=("last", lambda s: s.quantile(.9)), max_max=("mx", "max"),
      rising=("rise", lambda s: (s > 0.3).mean()), last_pos=("last", lambda s: (s > 0).mean()), eval_reach_max=("eval_reach_max", "max")).round(3).to_string())
print("ok runs by method: max train return ever"); print(t[t.status == "ok"].groupby("method").mx.agg(["count", "median", "max"]).round(3).to_string())
print("failed runs by method: last train return"); print(t[t.status != "ok"].groupby("method")["last"].agg(["count", "median", "min", "max"]).round(3).to_string())
