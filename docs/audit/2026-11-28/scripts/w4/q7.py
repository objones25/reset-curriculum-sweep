import pickle, sys, json, math
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[df.status=="ok"].copy()
pop=ok[ok.method.isin(["ball","genetic","walk"])].copy()
pop["plans"]=np.ceil(pop.n_it/20)
pop["ev_frac"]=pop.repl_events/pop.plans
pop["K"]=pop.num_envs//4
pop["repl_per_event_frac"]=pop.repl_last/pop.repl_events.where(pop.repl_events>0)/pop.K
print(pop.groupby(["method","score"]).agg(n=("ev_frac","size"),ev_frac_med=("ev_frac","median"),ev_frac_p10=("ev_frac",lambda s:s.quantile(.1)),per_event=("repl_per_event_frac","median"),never=("never_last","median"),stale=("stale_last","median")).round(3))
# share of the run (in plans) with the population frozen, pooled
print("\nshare of plan opportunities with no replacement, by method x score family")
print((1-pop.groupby(["method","score"]).apply(lambda g: g.repl_events.sum()/g.plans.sum())).round(3).unstack(0))
x=pop[(pop.method=="ball")&(pop.score=="success_classifier")&(pop.repl_last>0)]
for _,r in x.head(6).iterrows(): print(r.task,r["round"],"plans",r.plans,"its",r.repl_event_its,"sizes",r.repl_sizes)
x=pop[(pop.method=="ball")&(pop.score=="success_band")&(pop.repl_last>0)]
for _,r in x.head(6).iterrows(): print(r.task,r["round"],r.score_kw,"plans",r.plans,"its",r.repl_event_its[:20],"sizes",r.repl_sizes[:20])
# round0 status for zero-AUC groups: ball arms behaviour
z=pop[(pop["round"]==0)&pop.task.isin(["arm_sparse","maze","maze_infeasible","maze_trap","maze_trap_twin","acrobot_swingup_sparse","maze_coinflip"])]
print("\nround 0, zero-AUC task groups: never-replace share"); print(z.assign(nr=z.repl_last==0).groupby(["method","score"]).nr.mean().unstack(0).round(2))
print(z.groupby("method").ever_succeeded_share.describe().round(3))
r0=ok[(ok["round"]==0)&ok.task.isin(["arm_sparse","maze","maze_trap","maze_trap_twin"])]
print(r0.groupby("method").agg(n=("auc","size"),ever=("ever_succeeded_share","mean"),ever_nan=("ever_succeeded_share",lambda s:s.isna().mean()),auc=("auc","max")).round(4))
