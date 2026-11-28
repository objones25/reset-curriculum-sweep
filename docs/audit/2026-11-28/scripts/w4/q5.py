import pickle, sys, json
import numpy as np, pandas as pd
A=sys.argv[1]
df=pickle.load(open(f"{A}/w4/df.pkl","rb"))
pd.set_option("display.width",250); pd.set_option("display.max_rows",400); pd.set_option("display.max_columns",40)
ok=df[df.status=="ok"].copy()
os_=ok[ok.method=="own_success"].copy()
os_["inert"]=os_.traj_last.fillna(0)==0
print("own_success n",len(os_),"inert",int(os_.inert.sum()))
print(os_.groupby(["task","sk"]).agg(n=("inert","size"),inert=("inert","sum"),traj=("traj_last","median"),traj_first_it=("traj_first_it","median"),buf=("buf_last","median"),evalreach0=("evalreach_first","mean"),evalmax=("eval_max","mean"),never=("never_last","median"),icmean=("icsucc_mean","median"),ent=("ent_last","median")).round(3))
print("order used:",os_.method_kw.value_counts().to_dict())
print("inert own_success runs: eval_max",os_[os_.inert].eval_max.describe().round(3).to_dict())
print("traj count distribution (non-inert):",os_[~os_.inert].traj_last.value_counts().to_dict())
print("traj_first_it distribution:",os_[~os_.inert].traj_first_it.describe().round(1).to_dict())
# were all 16 captured in the same iteration?
os_["it_full"]=os_.traj_series.apply(lambda s: next((i for i,v in enumerate(s) if v>=16),-1) if isinstance(s,list) else -1)
ph=ok[ok.method=="phased"].copy()
ph["switched"]=ph.phase_last==1
ph["inert_after"]=ph.switched&(ph.buf_last==0)
print("\nphased n",len(ph)); 
ph["switch_frac"]=ph.switch_step_last/ph.step_budget
print(ph.groupby("task").agg(n=("switched","size"),switched=("switched","sum"),switch_frac_med=("switch_frac","median"),switch_frac_max=("switch_frac","max"),buf_last=("buf_last","median"),evalmax=("eval_max","mean"),never=("never_last","median"),front_first=("frontier_first","median"),front_min=("frontier_min","median"),front_last=("frontier_steps_last","median"),evalreach0=("evalreach_first","mean")).round(4))
print("phased switched but exploit table empty at end:",int(ph.inert_after.sum()))
print(ph[["switch_step_last","m_first_reward_last","train_first_reward_last"]].describe().round(0))
vc=ok[ok.method=="visited_count"].copy(); vc["count"]=vc.method_kw.apply(lambda s: json.loads(s).get("count"))
print("\nvisited_count"); print(vc.groupby(["count","score_kw"]).agg(n=("auc","size"),stale=("stale_last","median"),never=("never_last","median"),across=("across_wall_last","median"),side=("side_ms_med","median"),auc=("auc","mean"),first_r=("m_first_reward_last",lambda s: s.notna().mean())).round(3))
vc["fr_frac"]=vc.m_first_reward_last/vc.step_budget
print(vc.groupby("task").agg(n=("auc","size"),rewarded=("m_first_reward_last",lambda s:s.notna().mean()),fr_frac=("fr_frac","median")).round(4))
