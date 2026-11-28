import pickle, sys, json, math
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400)
ok=df[df.status=="ok"].copy()
r0=ok[(ok["round"]==0)&ok.method.isin(["ball","genetic","walk","buffer_scored"])]
print(r0.groupby(["task","method"]).ever_succeeded_share.mean().unstack().round(4))
b=r0[(r0.method=="ball")&(r0.task.isin(["arm_sparse","maze","maze_trap","maze_trap_twin","maze_infeasible"]))]
print(b[["task","sk","ever_succeeded_share","repl_last","icsucc_max","eval_max"]].sort_values(["task","sk"]).to_string())
# buffer_scored: regime counts by median effective pool
s=pickle.load(open(f"{A}/w4/slot.pkl","rb")); bs=s[s.method=="buffer_scored"]
reg=pd.cut(bs.eff_med,[0,30,400,1025],labels=["collapsed(<30)","mid(30-400)","flat(>400)"])
print(reg.value_counts()); print(pd.crosstab(bs.task,reg))
print("runs with eff_min<30:",(bs.eff_min<30).mean().round(3), " stale>=0.8:",(bs.stale_last>=0.8).mean().round(3)," median stale",bs.stale_last.median().round(3)," never>=0.99:",(bs.never_last>=0.99).mean().round(3))
print("ball never>=0.99:",(ok[ok.method=="ball"].never_last>=0.99).mean().round(3))
# side model cost
print(ok[ok.score.isin(["rnd","success_classifier"])].groupby("score").side_ms_med.describe().round(2))
print("kl_stopped mean by method:"); print(ok.groupby("method").kl_stopped_mean.mean().round(3))
