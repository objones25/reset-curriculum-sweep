import pickle, sys, json, collections
import numpy as np, pandas as pd
A=sys.argv[1]
F=[f for f in pickle.load(open(f"{A}/w4/feat.pkl","rb")) if not f.get("nohist")]
df=pd.DataFrame(F)
df["sk"]=df.score.fillna("-")+df.score_kw.apply(lambda s: "" if s in ("{}",None) else s)
df["inner"]=df.score_kw.apply(lambda s: json.loads(s).get("inner") if s else None)
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[df.status=="ok"]
print("runs with history", len(df), "ok", len(ok))
print(ok.groupby("method").size())
pop=ok[ok.method.isin(["ball","genetic","walk"])].copy()
pop["never_repl"]=pop.repl_last==0
print("\n== population: share never replacing, by method")
print(pop.groupby("method").agg(n=("never_repl","size"),never=("never_repl","mean"),repl_events_med=("repl_events","median"),repl_med=("repl_last","median"),fallback_med=("fallback_last","median"),stale_med=("stale_last","median")))
print("\n== by method x score")
g=pop.groupby(["method","sk"]).agg(n=("never_repl","size"),never=("never_repl","mean"),ev_med=("repl_events","median"),repl_med=("repl_last","median"),fb_med=("fallback_last","median"),stale_med=("stale_last","median"),eval_max=("eval_max","mean"))
print(g.round(3))
print("\n== ball never-replace by round")
print(pop.groupby(["method","round"]).agg(n=("never_repl","size"),never=("never_repl","mean"),n_it=("n_it","median")).round(3))
print("\n== ball never-replace by task")
print(pop[pop.method=="ball"].groupby("task").agg(n=("never_repl","size"),never=("never_repl","mean"),evalmax=("eval_max","mean"),icmax=("icsucc_max","mean")).round(3))
# relation: never replace vs any IC success
b=pop[pop.method=="ball"]
b=b.assign(any_ic_succ=b.icsucc_max>0)
print("\n== ball: never_repl x any ic success (ic/success max >0), for success_band & classifier")
for s in ["success_band","success_classifier"]:
    bb=b[(b.score==s)]
    print(s); print(pd.crosstab(bb.never_repl,bb.any_ic_succ))
bb=b[b.score=="inverted"]
print(bb.groupby("inner").agg(n=("never_repl","size"),never=("never_repl","mean")))
print("\n fallback share of replaced (ball/genetic/walk)")
pop["fb_share"]=pop.fallback_last/pop.repl_last.where(pop.repl_last>0)
print(pop.groupby(["method"]).fb_share.describe().round(3))
print(pop.groupby(["method","task"]).fb_share.median().unstack(0).round(3))
pickle.dump(df,open(f"{A}/w4/df.pkl","wb"))
