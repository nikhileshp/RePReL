"""Hand-written rules on one distance, through or around obstacles, on the larger maps (no LLM).

GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. python results/studies/distances/compare.py DOMAIN zero
"""

import sys,json,time,multiprocessing as mp,numpy as np
from functools import lru_cache
from reprel.rddl import grid_run as gr, grid_task as gt, grid_domains as gd, grid_propose as gp, prompt_ablation_test as pt
dom,mode=sys.argv[1],sys.argv[2]; INF=10**6
kind=lambda n:n.split('_')[0]
def facts(s):
    at=gd.where(s); held=[a.args[0] for a in s.atoms if a.pred=='holding']
    inside={}
    for o,c in at.items():
        if o!=gd.AGENT and o not in held: inside.setdefault(c,set()).add(kind(o))
    for a in s.atoms:
        if a.pred in('soft_rock','hard_rock'): inside.setdefault(gd.cell(a.args[0]),set()).add(a.pred)
        if a.pred=='chopped':
            c=at.get(a.args[0]);  inside.get(c,set()).discard('tree')
    return at,held,inside
def cells(env,s): return {gd.cell(o) for o in s.objects_of_type('location')}
@lru_cache(4000000)
def dist(goal,free,allc):
    d={goal:0};q=[goal]
    for c in q:
        for v in((0,1),(1,0),(0,-1),(-1,0)):
            n=(c[0]+v[0],c[1]+v[1])
            if n in allc and n not in d:
                d[n]=d[c]+1
                if n not in free: continue   # blocked cell: gets no way through
                q.append(n)
    return d
def make(around,rich):
    def code(env,m):
        i,s=env.members[m]; x=env.instances[i].op.args[0]
        allc=ALL.setdefault((id(env),i),frozenset(cells(env,s)))
        at,held,ins=facts(s); hk={kind(h) for h in held}
        block={'soft_rock','hard_rock'} if dom=='goldminer' else ({'rock'} if 'hammer' not in hk else set())|({'tree'} if 'axe' not in hk else set())
        free=allc if not around else frozenset(c for c in allc if not (ins.get(c,set())&block))
        g=at.get(x); me=at[gd.AGENT]
        D=dist(g,free|{g},allc) if g else {}
        # a blocked start cell never happens; blocked neighbours count as no way through
        val=lambda c: D[c] if c in D and (c in free or c==g) else INF
        d0=val(me)
        def ch(c):
            d=val(c); return 'closer' if d<d0 else 'farther' if d>d0 else 'same'
        def what(c): return tuple(sorted(ins.get(c,())))
        nb=[(me[0]+v[0],me[1]+v[1]) for v in((0,1),(1,0),(0,-1),(-1,0))]
        X=('zero' if d0==0 else 'inf' if d0>=INF else 'pos',)
        if rich: X+=(x in held,tuple(sorted(hk)),frozenset((ch(c),what(c)) for c in nb if c in allc))
        out=[]
        for a,_,_ in env.rows(m):
            if a.name in('move','fire','detonate'):
                c=gd.cell(a.args[0]); b=(a.name,ch(c))+((what(c),) if rich else ())
            else: b=(a.name,a.args[0]==x)+((kind(a.args[0]),) if rich else ())
            out.append(b)
        return X,out
    return code
ALL={}
V={(f'{"around" if a else "plain"}{"+cells" if r else ""}'):make(a,r) for r in(0,1) for a in(0,1)}
if __name__=='__main__':
    t0=time.time()
    trains={op:gr.training(dom,op) for op in gt.OPS[dom]}
    gt.VALUES={(n,op):gr.Values(t,c) for n,c in V.items() for op,t in trains.items()}
    orig=gp.candidate_code; gp.candidate_code=lambda c:c['fn']
    if mode=='zero':
        for n,c in V.items():
            for op,t in trains.items():
                r=gp.score(t,{'fn':c,'phi':[],'psi':[]}) if 1 else 0
                print(n,op,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k!='examples'},flush=True)
    pt.forgiving()
    gt.STARTS={t:gt.saved_starts(dom,t) for t in gd.grid(dom).tests}
    seeds=range(5); jobs=[(n,t,s) for t in gt.STARTS for s in seeds for n in V]
    def job(j):
        n,t,s=j; r=gt._job((n,dom,t,'zero' if mode=='zero' else 'warm',s))[1]
        return j,(r if mode=='zero' else {'done':r[-1],'curve':r})
    globals()['job']=job; res={}
    with mp.get_context('fork').Pool(4,maxtasksperchild=1) as p:
        for (n,t,s),r in p.imap_unordered(job,jobs): res.setdefault(f'{n}|{t}',[]).append(r)
    json.dump(res,open(f'results/studies/distances/{dom}_{mode}.json','w'))
    for k,v in sorted(res.items()): print(k,{q:round(float(np.mean([x[q] for x in v])),3) for q in v[0] if q!='curve'},[round(x['done'],2) for x in v])
    print(round(time.time()-t0),'s')
