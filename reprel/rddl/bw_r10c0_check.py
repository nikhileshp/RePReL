"""pick_key r10c0: unsafe states by direction vs by abstract action, and success with one fixed\ndirection per abstract state (most votes in training; fails if blocked).\n\n    uv run python -m reprel.rddl.bw_r10c0_check\n"""
import json
from collections import defaultdict, Counter
from reprel.rddl import bw_eval as be, bw_propose as bp
from reprel.rddl.bw_eval_ours import candidates, ours
D=((-1,0),(1,0),(0,-1),(0,1)); N='UDLR'
h=next(h for h in candidates('pick_key') if (h['round'],h['index'])==(10,0)); m=ours('pick_key',h)
def load(n):
    d=be.load(n); st=defaultdict(dict); X={}
    for key,x,i,a,j in be.rows_of(d,'pick_key'):
        r,c=d.view(i)['agent']; t=be.cell_of(a[a.index('(')+1:-1]); k=D.index((t[0]-r,t[1]-c))
        X[(key,i)]=m.phi(d,i,x); st[(key,i)][k]=(j,m.psi(d,i,x,a,j),be._loss(d,key,i,a)<=1e-6,bool(d.beta[key][j]))
    return d,st,X
d,st,X=load('train'); mem=defaultdict(list)
for s,x in X.items(): mem[x].append(s)
print('states',len(st),'abstract',len(mem)); ud=ua=0; ex=[]
for x,ss in mem.items():
    dirs=set.intersection(*({k for k,v in st[s].items() if v[2]} for s in ss))
    acts=set.intersection(*({v[1] for v in st[s].values() if v[2]} for s in ss))
    ud+=not dirs; ua+=not acts
    if dirs and not acts: ex.append((x,ss,dirs))
print('unsafe by direction',ud,'by (direction, dest_kind)',ua)
for x,ss,dirs in ex:
    c=Counter(tuple(sorted(''.join(map(str,v[1][1:])) for k,v in st[s].items() if v[2])) for s in ss)
    print(x,'members',len(ss),'common dirs',[N[k] for k in dirs],Counter(str(sorted(v[1][1:] for k,v in st[s].items() if v[2] and k in dirs)) for s in ss))
votes={x:[sum(st[s].get(k,(0,0,False))[2] for s in ss) for k in range(4)] for x,ss in mem.items()}
out={}
for rule in('first','random'):
  for n in('train','new6','eight','three'):
    dd,t,Y=(d,st,X) if n=='train' else load(n)
    import numpy as np
    def moves(s):
        v=votes.get(Y[s]); 
        if not v: return []
        ks=[k for k in range(4) if v[k]==max(v)]; ks=ks[:1] if rule=='first' else ks
        return ks
    from reprel.rddl.zeroshot_ties import tie_success
    dead=('blocked',0); ch={}
    for s in t: ch[s]=[((s[0],t[s][k][0]),t[s][k][3] or (s[0],t[s][k][0]) not in t,t[s][k][3]) if k in t[s] and t[s][k][0]!=s[1] else (dead,True,False) for k in moves(s)]
    r=tie_success(ch,list(t),be.MAX_STEPS); out[f'{rule}/{n}']=r; print(rule,n,round(r['success_random'],4))
json.dump(out,open('results/boxworld/runs/zero_shot/r10c0_fixed_direction.json','w'),indent=1)
