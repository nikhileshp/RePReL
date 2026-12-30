"""Learning on the VALIDATION maps with the validation picks: carried over vs from scratch, several rates."""
import sys,json,time,random,multiprocessing as mp
sys.path.insert(0,"results/studies/learning_rate")
import new_maps as nm, run as base
from reprel.rddl import grid_task as gt, grid_run as gr
class R(base.Rate):
    def __init__(s,v,c,start):
        super().__init__(v,c,start); s.low=0.
        if start=="low":  # same order, every value at or below 0
            s.low=float(v.q0.max()); s.q={k:x-s.low for k,x in s.q.items()}
    def value(s,p): return s.q.get(p,0. if s.scratch else s.v.default-s.low)
    def learn(s,env,m,r,target):
        p=s.v.pairs(env,m)[r]; s.n[p]=s.n.get(p,0)+1; k=s.setting
        if k=="shrink": a=.1/(1+s.n[p]/50)
        elif k.startswith("prior"): a=.1/(1+(s.n[p]+float(k[5:]))/50)
        else: a=float(k)
        s.q[p]=s.value(p)+a*(target-s.value(p))
def job(j):
    dom,name,c,start,seed=j; t=time.time()
    ag={op:R(v,c,start) for op,v in nm.PICKS[name].items()}
    task,starts=base.WORLD[nm.VALIDATION[dom]]; gt.score=nm.score
    task=base._task(dom,nm.VALIDATION[dom]); starts=[(task.enter(k,s),n) for k,s,n in starts]
    r=gt.learn(task,ag,starts,seed)
    return j,[x[0] if isinstance(x,list) else x for x in r],time.time()-t
if __name__=="__main__":
    dom=sys.argv[1]; f=f"results/studies/learning_rate/lowered/{dom}{sys.argv[5] if len(sys.argv)>5 else str()}.json"
    nm.load(dom,True); held=json.load(open(f"results/studies/learning_rate/picks/{dom}.json"))
    keep={f"llm{n}:"+",".join(held[f"held_{n}"].values()) for n in range(5) if f"held_{n}" in held}
    base.world(dom,nm.VALIDATION[dom])
    try: res=json.load(open(f))
    except Exception: res={}
    rates=sys.argv[2].split(",")
    todo=[(dom,p,c,s,k) for k in range(int(sys.argv[3])) for p in sorted(keep) for c in rates for s in (sys.argv[5].split(",") if len(sys.argv)>5 else ("warm","scratch")) if not(s!="warm" and c.startswith("prior")) and "|".join((p,c,s,str(k))) not in res]
    print(dom,nm.VALIDATION[dom],len(todo),flush=True)
    with mp.get_context("fork").Pool(int(sys.argv[4]),maxtasksperchild=1) as P:
        for j,r,t in P.imap_unordered(job,todo):
            res["|".join(map(str,j[1:]))]=r; json.dump(res,open(f,"w")); print(j[1][:14],j[2:],round(sum(r[1:])/10,2),r[0],r[1],r[-1],round(t),flush=True)
