import sys,json,time
from functools import partial
from reprel.rddl import grid_methods as gm, abstraction as ab, action_predicates as ap
dom,op=sys.argv[1:3]; t0=time.time(); q=lambda *_:None
t=gm.lifted_table(ap.gm_train(dom,op)); A=list(gm.ACTION_PREDICATE)
out={"initial":t.phi0,"cands":[c.name for c in t.cols if c.kind=="state"]}
def save(): out["s"]=round(time.time()-t0); json.dump(out,open(f"results/studies/refine_sets/sets/{dom}_{op}.json","w"),indent=1)
def size(rows,phi,psi):
    return len(set(ab.keys(rows,phi)))
R=partial(ab.refine,max_steps=12,log=q,by_instance=True)
phi,psi,st=R(t.rows,t.cols,t.phi0,A,fixed=A)
out["before"]={"phi":phi,"psi":psi,"states":size(t.rows,phi,psi),"conf":ab.n_conflicting(t.rows,phi,psi,by_instance=True),"conf_across":ab.n_conflicting(t.rows,phi,psi),"steps":[f"{s.action} {s.column}" for s in st]}
pr=ab.never_optimal(t.rows,t.qs,psi,t.key); out["removed_actions"]=[str(b) for b in pr]; save()
rows=t.rows
if pr:
    bs=ab.keys(rows,psi); rows=ab.restrict(rows,[k for k in range(len(rows)) if bs[k] not in pr])
    p2,s2,_=R(rows,t.cols,t.phi0,psi,fixed=psi)
else: p2,s2=phi,psi
out["after"]={"phi":p2,"psi":s2,"states":size(rows,p2,s2),"conf":ab.n_conflicting(rows,p2,s2,by_instance=True),"conf_across":ab.n_conflicting(rows,p2,s2),"steps":[]}
save()
for k,r,p,s in (("after_last",rows,p2,s2),("before_last",t.rows,phi,psi)):
    f,_=ab.pi_refine(r,t.qs,t.cols,p,s,t.key,log=q); out[k]={"phi":f,"states":size(r,f,s),"conf_across":ab.n_conflicting(r,f,s)}; save()
f,s,_=ab.refine(t.rows,t.cols,t.phi0,A,max_steps=12,log=q,by_instance=False,fixed=A)
out["before_across"]={"phi":f,"psi":s,"states":size(t.rows,f,s),"conf_across":ab.n_conflicting(t.rows,f,s)}; out["done"]=1; save()
