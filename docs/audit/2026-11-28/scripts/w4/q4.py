import pickle, sys, json, math, sqlite3
import numpy as np, pandas as pd
from resetsweep.results.store import read_history
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
c=sqlite3.connect(f"file:{A}/db.sqlite?mode=ro",uri=True)
def col(h,k):
    v=h.get(k)
    if v is None: return None
    return np.array([np.nan if (x is None or isinstance(x,str)) else float(x) for x in v])
def hb(p): return 0.0 if p in (0,1) else -(p*math.log(p)+(1-p)*math.log(1-p))
rows=[]
sub=df[(df.status=="ok")&df.method.isin(["buffer_scored","visited_count","visited","own_success","phased"])]
for _,r in sub.iterrows():
    h=read_history(c,r.wandb_id)
    e=col(h,"ic/sampling_entropy"); m=~np.isnan(e); e=e[m]
    buf=col(h,"method/buffer_size")[m]
    pt=json.loads(r.method_kw).get("p_task",0.5)
    d=dict(wandb_id=r.wandb_id)
    if pt<1:
        hs=(e-hb(pt))/(1-pt)
        eff=np.exp(hs); share=np.where(buf>0,eff/np.maximum(buf,1),np.nan)
        act=buf>0
        if act.any():
            d.update(eff_med=float(np.nanmedian(eff[act])),eff_min=float(np.nanmin(eff[act])),share_med=float(np.nanmedian(share[act])),share_min=float(np.nanmin(share[act])),share_last=float(share[act][-1]), share_p10=float(np.nanpercentile(share[act],10)))
    st=col(h,"method/stale_outcome_share")
    if st is not None:
        st=st[m]; d["stale_at10"]=float(st[min(10,len(st)-1)]); d["stale_last2"]=float(st[-1])
    nv=col(h,"ic/never_succeeded_share")[m]; d["never_med"]=float(np.nanmedian(nv)) if (~np.isnan(nv)).any() else np.nan
    rows.append(d)
x=pd.DataFrame(rows).merge(df,on="wandb_id")
pickle.dump(x,open(f"{A}/w4/slot.pkl","wb"))
bs=x[x.method=="buffer_scored"]
print("buffer_scored n",len(bs))
print(bs[["stale_last","share_med","share_min","share_p10","eff_med","never_last","never_med","buf_first_it","ring_first","ring_full_it","rehearse_max"]].describe().round(3))
print(bs.groupby("sk").agg(n=("stale_last","size"),stale=("stale_last","median"),share_med=("share_med","median"),share_p10=("share_p10","median"),eff_med=("eff_med","median"),eff_min=("eff_min","median"),never=("never_last","median"),reh=("rehearse_max","median"),auc=("auc","mean"),evalmax=("eval_max","mean")).round(3))
print(bs.groupby("task").agg(n=("stale_last","size"),stale=("stale_last","median"),share_med=("share_med","median"),eff_med=("eff_med","median"),never=("never_last","median"),icmean=("icsucc_mean","median"),evalmax=("eval_max","mean")).round(3))
vc=x[x.method=="visited_count"]
print("visited_count"); print(vc.groupby("sk").agg(n=("stale_last","size"),stale=("stale_last","median"),share_med=("share_med","median"),eff_med=("eff_med","median"),never=("never_last","median"),buf_first=("buf_first_it","max")).round(3))
v=x[x.method=="visited"]
print("visited"); print(v.groupby("method_kw").agg(n=("buf_first_it","size"),buf_first=("buf_first_it","max"),buf_last=("buf_last","median"),ent_nuniq=("ent_nuniq","median"),ent_first_nz=("ent_first_nonzero_it","max"),auc=("auc","mean")).round(3))
print(v.groupby("task").agg(buf_first=("buf_first_it","max"),buf_last=("buf_last","min"),buf_max=("buf_max","max")))
