import sqlite3, pickle, json
import numpy as np, pandas as pd
A = "/private/tmp/claude-501/-Users-theelusivegerbilfish-Python-Projects-bucketing-sweep/c0ef6f35-04b6-4670-8fed-0782b5711a0d/scratchpad/audit2"
conn = sqlite3.connect(f"file:{A}/db.sqlite?mode=ro", uri=True)
runs = pd.read_sql("select * from runs", conn)
runs["num_envs"] = runs.config_json.map(lambda s: json.loads(s).get("num_envs"))
runs["lr"] = runs.config_json.map(lambda s: (json.loads(s).get("ppo") or {}).get("lr"))
runs["rollout_len"] = runs.config_json.map(lambda s: json.loads(s).get("rollout_len"))
runs["eval_every"] = runs.config_json.map(lambda s: json.loads(s).get("eval_every_steps"))
runs["tg"] = runs.task + runs.task_kw.map(lambda s: "" if s == "{}" else s)
runs["ms"] = runs.method.fillna("") + "/" + runs.score.fillna("-")
H = pickle.load(open(f"{A}/w3/hist.pkl", "rb"))
sw = runs[runs.kind == "sweep"].copy()
ok = sw[sw.status == "ok"].copy()
def evalrows(w):
    h = H[w]; m = ~np.isnan(h["eval/success"])
    return {k: v[m] for k, v in h.items()}
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
