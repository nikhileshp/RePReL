import sys,time; sys.path.insert(0,"results/studies/taxi_fuel")
from pathlib import Path
import multiprocessing as mp
from reprel.rddl import same_no_feedback as nf, prompt_ablation as pa
sv,gr,gt,sr=nf.sv,nf.gr,nf.gt,nf.sr
D="taxifuel"; 
import os
SET=os.environ.get("SET","ours")  # "fixed_prompt": the runs with the corrected sentence
SCORES=Path("results/studies/taxi_fuel")/(SET if SET=="ours" else SET+"_scores")
F=SCORES/"validation.json"; O=nf.home("feedback",D) if SET=="ours" else Path("results/studies/taxi_fuel")/SET
def hist(op,n): return [h for h in pa.history(O,D,op,"through",n) if nf.works(h)]
if __name__=="__main__":
    sr.use("through"); t0=time.time(); res=sv.read(F)
    for op in("pickup","drop"):
        sv.TRAIN[op]=gr.training(D,op); env=gr.test_env(D,op,sv.VALIDATION[D])
        nf.CASES[op]=env,gr.test_starts(env,sv.HOME/"validation"/f"starts_{D}_{op}.json"),gt.HORIZON
        print(op,len(nf.CASES[op][1]),time.time()-t0,flush=True)
    todo=[(D,n,op,h) for op in("pickup","drop") for n in range(5) for h in hist(op,n) if f"{n}|{op}|{sv.cid(h)}" not in res]
    with mp.get_context("fork").Pool(4,maxtasksperchild=4) as p:
        for k,r in p.imap_unordered(nf._validate,todo): res[k]=r; sv.write(F,res)
    print(len(res),time.time()-t0)
