"""Extract per-run history columns needed by W3 into a pickle (read-only on the db)."""
import sqlite3, pickle, sys, time
import numpy as np
from resetsweep.results.store import read_history
A = "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2"
conn = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
KEYS = ["env_steps/total","env_steps/train","env_steps/walk","env_steps/screen","env_steps/scout",
        "eval/success","eval/return","eval/reached_reward","perf/wall_s","perf/steps_per_s","_runtime","_step",
        "ppo/kl_stopped","ppo/n_minibatches","ppo/entropy","ppo/explained_var","ppo/value_loss","ppo/approx_kl",
        "ppo/clip_frac","ic/success","ic/never_succeeded_share","train/curriculum_return","first_reward_step"]
out = {}
t = time.time()
ids = [r[0] for r in conn.execute("select wandb_id from run_history")]
for i, w in enumerate(ids):
    h = read_history(conn, w)
    out[w] = {k: np.array([np.nan if (v is None or isinstance(v, str)) else v for v in h[k]], dtype=float)
              for k in KEYS if k in h}
    if i == 0: print(sorted(h.keys()))
print(len(out), time.time() - t)
pickle.dump(out, open(f"{A}/w3/hist.pkl", "wb"))
