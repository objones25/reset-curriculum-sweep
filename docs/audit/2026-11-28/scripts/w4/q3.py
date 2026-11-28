import pickle, sys, json
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[(df.status=="ok")].copy()
# wall: steps/s relative to uniform same task & round
base=ok[ok.method=="uniform"].groupby(["task","round"]).sps_med.median().rename("u")
ok=ok.join(base,on=["task","round"]); ok["slow"]=ok.u/ok.sps_med
r2=ok[ok["round"]==2]
print("slowdown vs uniform (median steps/s ratio), round 2"); print(r2.groupby(["task","method"]).slow.median().unstack().round(2))
print("all rounds"); print(ok.groupby(["task","method"]).slow.median().unstack().round(2))
vc=ok[ok.method=="visited_count"].copy(); vc["count"]=vc.method_kw.apply(lambda s: json.loads(s).get("count"))
print(vc.groupby(["task","count"]).slow.median().unstack().round(2))
print("first10 vs last10 steps/s ratio (within-run slowdown)")
ok["decay"]=ok.sps_first10/ok.sps_last10
print(ok.groupby(["task","method"]).decay.median().unstack().round(2))
