"""Drive the DEPLOYED (827bf3e) method + score classes with a fake task and a fixed-length
episode clock (no task terminates early in this sweep; see tasks/*.py terminated()).
Measures: share of resets at the task start, stale-outcome share, trusted-slot counts,
effective pool size. No MuJoCo stepping. Usage: sim_methods.py <src_dir>"""
import sys, math, dataclasses
sys.path.insert(0, sys.argv[1])
import torch
from resetsweep.methods import METHODS
from resetsweep.methods.base import MethodContext
from resetsweep.scores import SCORES
from resetsweep.types import Box, Outcomes, RolloutStats, StartStates, StepCounter

class FakeTask:
    name="fake"; extra_dim=0; obs_dim=4; act_dim=2
    def __init__(self, L): self.max_steps=L; self.start_box=Box(torch.tensor([-1.,-1.,-1.,-1.]),torch.tensor([1.,1.,1.,1.]))
    def sample_start(self,n,gen): return StartStates(torch.rand(n,2,generator=gen)*0.1-0.9, torch.zeros(n,2), torch.zeros(n,0))
    def canonical_start(self): return StartStates(torch.full((1,2),-0.85), torch.zeros(1,2), torch.zeros(1,0))
    def is_valid(self,s): return ((s.qpos.abs()<=1).all(1))&((s.qvel.abs()<=1).all(1))
    def state_features(self,qpos,qvel,extra): return torch.cat([qpos,qvel],1)

def run(method, score, score_kw, L, N=2048, T=24, iters=60, p_succ=0.0, method_kw=None, seed=0):
    torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed)
    task=FakeTask(L); counter=StepCounter(budget=10**12)
    if method in ("ball","genetic","walk"): cap=N//4
    else: cap=1024
    sc=None
    if score:
        kw=dict(score_kw)
        if score=="random": kw["seed"]=17
        sc=SCORES.construct(score,capacity=cap,device="cpu",**kw)
    ctx=MethodContext(task=task,num_envs=N,device="cpu",gen=gen,score=sc,rollouts=None,counter=counter,p_task=0.5)
    m=METHODS.construct(method,ctx,**(method_kw or {}))
    env=torch.arange(N)
    states,ids=m.reset(env,None)
    ep=torch.randint(0,L,(N,),generator=gen); full=torch.zeros(N,dtype=torch.bool)
    pos=states.qpos.clone()
    n_reset=n_task=0; t=0; trusted_hist=[]; eff_hist=[]
    has_ver=hasattr(m,"episode_versions")
    for it in range(iters):
        ids_buf=torch.zeros(T,N,dtype=torch.long); ver_buf=torch.zeros(T,N,dtype=torch.long)
        for s in range(T):
            ids_buf[s]=ids
            if has_ver: ver_buf[s]=m.episode_versions()
            t+=1; ep+=1
            pos=(pos+0.01*torch.randn(N,2,generator=gen)).clamp(-1,1)
            if t%8==0: m.offer_visited(env,pos.clone(),torch.zeros(N,2),torch.zeros(N,0),ep.clone())
            done=(ep>=L).nonzero(as_tuple=True)[0]
            if done.numel():
                succ=torch.rand(done.numel(),generator=gen)<p_succ
                o=Outcomes(env_ids=done,ic_ids=ids[done],ret=succ.float(),success=succ,ep_len=ep[done],reached_reward=succ,first_reward_step=torch.where(succ,ep[done]-1,-1),full=full[done],start_step=torch.zeros_like(done))
                st,new=m.reset(done,o)
                ids=ids.clone(); ids[done]=new; pos[done]=st.qpos; ep[done]=0; full[done]=True
                if it>=10: n_reset+=done.numel(); n_task+=int((new<0).sum())
        table=m.ic_states()
        capn=table.n if table is not None else 0
        stats=RolloutStats(ic_ids=ids_buf,adv=torch.randn(T,N,generator=gen),returns=torch.randn(T,N,generator=gen),values=torch.randn(T,N,generator=gen),
            start_obs=torch.zeros(capn,4),critic=lambda x: torch.zeros(x.shape[0]),start_features=(task.state_features(table.qpos,table.qvel,table.extra) if table is not None else torch.zeros(0,0)),ic_versions=ver_buf if has_ver else None)
        m.update(it,stats)
        if hasattr(m,"trusted"):
            trusted_hist.append(int(m.trusted().sum()))
            p=m.slot_probs(); eff_hist.append(float(torch.exp(-torch.special.xlogy(p,p).sum())))
    d=m.diagnostics()
    out=dict(method=method,score=score,L=L,p_succ=p_succ,task_share=round(n_task/max(n_reset,1),3),stale=round(d.get("stale_outcome_share",float("nan")),3),never=round(d["never_succeeded_share"],3),replaced=d.get("replaced_total"))
    if trusted_hist: out.update(trusted_med=sorted(trusted_hist)[len(trusted_hist)//2],trusted_max=max(trusted_hist),eff_med=round(sorted(eff_hist)[len(eff_hist)//2],1),eff_min=round(min(eff_hist),1))
    out.update(method_kw=method_kw)
    return out

if __name__=="__main__":
    for L in (100,200,528):
        for p in (0.0,0.3):
            for sc,kw in (("success_band",{"form":"pq"}),("success_band",{"form":"sgs"}),("random",{}),("slope",{"form":"signed"})):
                print(run("buffer_scored",sc,kw,L,p_succ=p))
    print("-- buffer_scored with slower promotion (update_every=25)")
    for L in (100,528):
        print(run("buffer_scored","success_band",{"form":"pq"},L,p_succ=0.3,method_kw={"update_every":25},iters=120))
    print("-- task-start share of resets (p_task=0.5)")
    for meth,sc,kw in (("uniform",None,{}),("visited",None,{}),("ball","random",{}),("ball","success_band",{"form":"pq"}),("genetic","random",{}),("visited_count","visit_count",{})):
        for L in (100,528):
            print(run(meth,sc,kw,L,method_kw=({"count":"lineage_depth"} if meth=="visited_count" else None)))
