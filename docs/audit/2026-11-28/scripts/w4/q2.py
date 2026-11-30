import pickle, sys, json
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[df.status=="ok"]
print(ok.groupby("task").agg(num_envs=("num_envs","first"),ne_n=("num_envs","nunique"),T=("rollout_len","first"),it_r0=("n_it",lambda s: s[ok.loc[s.index,"round"]==0].median()),it_r1=("n_it",lambda s: s[ok.loc[s.index,"round"]==1].median()),it_r2=("n_it",lambda s: s[ok.loc[s.index,"round"]==2].median())))
pop=ok[ok.method.isin(["ball","genetic","walk"])]
print("\nround0 replacement events by method/score")
r0=pop[pop["round"]==0]
print(r0.groupby(["method","score"]).agg(n=("repl_events","size"),ev_med=("repl_events","median"),ev_max=("repl_events","max"),never=("repl_last",lambda s:(s==0).mean()),first_it=("repl_first_it","median")).round(2))
print("\nexamples repl_event_its/sizes")
for m,s in [("ball","random"),("ball","success_band"),("walk","success_band"),("genetic","random"),("walk","critic_loss"),("ball","critic_value"),("genetic","success_band")]:
    x=pop[(pop.method==m)&(pop.score==s)&(pop.repl_last>0)].sort_values("round").tail(1).iloc[0]
    print(m,s,x.task,"round",x["round"],"K",x.num_envs//4,"its",x.repl_event_its[:12],"sizes",x.repl_sizes[:12],"fallback",x.fallback_last,"stale",round(x.stale_last,3))
# the 3 exceptions
b=pop[(pop.method=="ball")&(pop.score=="success_band")&(pop.repl_last==0)&(pop.icsucc_max>0)]
print(b[["name","round","icsucc_max","icsucc_n","icsucc_first_it","n_it","never_min","eval_max"]])
# stale by task for ball
print(pop.groupby(["task","method"]).stale_last.median().unstack().round(3))
# walk accounting
w=pop[pop.method=="walk"].copy()
w["walk_share"]=w.walk_last/w.steps_last
w["walk_per_repl"]=w.walk_last/w.repl_last
w["train_plus_walk_eq_total"]=(w.train_last+w.walk_last+w.screen_last.fillna(0)-w.steps_last).abs()
print("\nwalk accounting"); print(w[["walk_share","walk_per_repl","train_plus_walk_eq_total"]].describe().round(4))
print(w.groupby("round").agg(walk_share=("walk_share","median"),over=("steps_last",lambda s:(s/w.loc[s.index,"step_budget"]).max())))
print("non-walk methods with walk/screen steps>0:", int(((ok.method!="walk")&((ok.walk_last>0)|(ok.screen_last>0))).sum()))
print("db env_steps_walk vs hist:", (w.env_steps_walk-w.walk_last).abs().max())
