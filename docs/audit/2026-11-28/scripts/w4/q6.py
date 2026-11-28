import pickle, sys, json
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[df.status=="ok"].copy()
print("entropy: unique values per run, by method"); print(ok.groupby("method").agg(n=("ent_nuniq","size"),nuniq_med=("ent_nuniq","median"),nuniq_max=("ent_nuniq","max"),ent_min=("ent_min","min"),ent_max=("ent_max","max")).round(4))
print(ok[ok.method.isin(["ball","genetic","walk"])].groupby(["num_envs","method_kw"]).ent_last.agg(["nunique","min","max","size"]).round(5))
print("\nic metrics population")
print(ok.groupby("method").agg(never_nan=("never_nan_share","mean"),icsucc_nan=("icsucc_n",lambda s:(s==0).mean()),never_ge99=("never_last",lambda s:(s>=0.99).mean()),contra_runs=("contra_its",lambda s:(s>0).mean()),contra_its=("contra_its","sum")).round(3))
c=ok[(ok.icsucc_mean>=0.5)&(ok.eval_max==0)]
print("\nruns ic/success mean>=0.5 & eval max 0:",len(c)); print(pd.crosstab(c.task,c.method))
c2=ok[(ok.icsucc_last>=0.5)&(ok.final_success==0)]
print("runs ic/success last>=0.5 & final eval 0:",len(c2)); print(c2.task.value_counts().to_dict())
mi=ok[ok.task=="maze_infeasible"]
print("\nmaze_infeasible by method"); print(mi.groupby("method").agg(n=("auc","size"),eval_max=("eval_max","mean"),eval_pos=("eval_max",lambda s:(s>0).mean()),auc=("auc","mean"),ic=("icsucc_mean","median"),curr_ret=("curr_ret_mean","median"),never=("never_last","median")).round(3))
print(mi[mi.eval_max>0].groupby(["method","sk"]).agg(n=("auc","size"),eval_max=("eval_max","mean"),auc=("auc","mean")).round(3))
print("\ncurriculum return by task for uniform (plain PPO) and eval"); print(ok[ok.method=="uniform"].groupby("task").agg(n=("auc","size"),curr=("curr_ret_mean","median"),evalmax=("eval_max","mean"),auc=("auc","mean")).round(3))
# never>=0.99 with ic/success >=0.5 by method & stale
x=ok[(ok.never_last>=0.99)&(ok.icsucc_mean>=0.5)]
print("\nnever_last>=0.99 & ic/success mean>=0.5:",len(x)); print(pd.crosstab(x.method,x.task))
print(x.groupby("method").stale_last.median())
