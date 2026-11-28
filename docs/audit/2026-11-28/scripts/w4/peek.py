import sqlite3, json, sys
from resetsweep.results.store import read_history
A=sys.argv[1]
c=sqlite3.connect(f"file:{A}/db.sqlite?mode=ro",uri=True)
for m in ["ball","buffer_scored","phased","walk","visited"]:
    r=c.execute("select wandb_id,name,task,method_kw,score,score_kw,config_json,round,step_budget from runs where kind='sweep' and status='ok' and method=? limit 1",(m,)).fetchone()
    h=read_history(c,r[0])
    print(m,r[1:6],r[7:]); print(sorted(h.keys())); print(len(h['_step']) if '_step' in h else None)
    if m=="ball":
        print(r[6][:1500])
        for k in ["method/replaced_total","method/fallback_total","ic/sampling_entropy","ic/never_succeeded_share","ic/success","env_steps/total","eval/success"]:
            print(k,h[k][:8],h[k][-3:])
print(c.execute("select round,count(*),min(step_budget),max(step_budget) from runs where kind='sweep' group by 1").fetchall())
print(c.execute("select task,count(*) from runs where kind='sweep' group by 1").fetchall())
