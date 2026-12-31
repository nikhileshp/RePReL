import sys,time,json,re,copy,os
from pathlib import Path
import multiprocessing as mp
from reprel.rddl import same_no_feedback as nf, prompt_ablation as pa, same_prompt as sp
sv,gr,gt,sr=nf.sv,nf.gr,nf.gt,nf.sr
D="taxifuel"; O=nf.home("feedback",D)
def fix(code):
    def r(m):
        a=[x.strip() for x in m[1].split(", ")]
        if a[-1] in("s['station']","st","station") : return m[0]
        return "enough("+", ".join(a+["s['station']"])+")"
    return re.sub(r"enough\(((?:[^()]|\([^()]*\))*)\)",r,code)
def edit(h):
    h=copy.deepcopy(h)
    for k in("phi","psi"):
        for f in h["cand"][k]: f["code"]=fix(f["code"])
    return h
def job(t):
    n,h=t; c=h["cand"]; e=edit(h)
    a=sp.score(D,"drop",e["cand"])
    changed=e["cand"]!=c
    v=nf._validate((D,n,"drop",{**e}))[1]
    return dict(run=n,cid=sv.cid(h),changed=changed,unsafe=a.get("unsafe"),unc=a.get("uncovered_share"),states=a.get("abstract_states"),err=a.get("error"),val=v,
      old=(h["result"].get("unsafe"),h["result"].get("uncovered_share")))
if __name__=="__main__":
    t0=time.time(); sr.use("through"); op="drop"
    sv.TRAIN[op]=gr.training(D,op); env=gr.test_env(D,op,sv.VALIDATION[D])
    nf.CASES[op]=env,gr.test_starts(env,sv.HOME/"validation"/f"starts_{D}_{op}.json"),gt.HORIZON
    sp.train_of(D,op); print("setup",time.time()-t0,flush=True)
    h0=pa.history(O,D,op,"through",0)[0]; print({k:(v if k!='candidate' else sorted(v)) for k,v in h0.items() if k!='result'}, list(h0['result']))
    todo=[(n,h) for n in range(5) for h in pa.history(O,D,op,"through",n) if nf.works(h)]
    todo=todo[:int(sys.argv[1])]
    with mp.get_context("fork").Pool(4) as p, open("results/studies/taxi_fuel/ours/drop_repaired.jsonl","w") as f:
        for r in p.imap_unordered(job,todo): f.write(json.dumps(r)+"\n"); f.flush(); print(time.time()-t0,r,flush=True)
