import sys,json,random
sys.path.insert(0,"results/studies/learning_rate"); from lowered_start import *
dom,n,maps,setting,start=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]
nm.load(dom,True); h=json.load(open(f"results/studies/learning_rate/picks/{dom}.json"))
name=f"llm{n}:"+",".join(h[f"held_{n}"].values()); vs=nm.PICKS[name]
base.world(dom,maps); task=base._task(dom,maps); starts=[(task.enter(k,s),c) for k,s,c in base.WORLD[maps][1]]
zero={op:gt.Table(v,"zero") for op,v in vs.items()}
# states of the zero-shot policy's successful paths, with the steps left in the operator
vis={op:{} for op in vs}
for i,(node,_) in enumerate(starts):
    rng=random.Random(i); seg=[]
    for t in range(300):
        op,m=node; b=zero[op].best(task.envs[op],m)
        if not b: break
        seg.append((op,m)); j,node=task.step(node,rng.choice(b))
        if j==gt.gd.SUCCESS:
            for k,(o,x) in enumerate(reversed(seg)): vis[o][x]=k+1
            seg=[]
        if node in(gt.DONE,gt.FAILED): break
ag={op:R(v,setting,start) for op,v in vs.items()}
G=gt.GAMMA
def V(k): return sum(-.1*G**i for i in range(k))+G**(k-1)*gt.TERMINAL_REWARD
def show(step):
    for op,a in ag.items():
        env=task.envs[op]; ok=0;q=[];o=[];tr=[]
        for m,k in vis[op].items():
            z=set(zero[op].best(env,m)); vals=a.values(env,m)
            bz=max(vals[r] for r in z); ot=[x for r,x in enumerate(vals) if r not in z]
            ok+= (not ot) or bz>max(ot)+1e-9; q.append(bz); o.append(max(ot) if ot else bz); tr.append(V(k))
        N=len(q); print(f"{step:6d} {op:12s} keeps {ok/N:.2f}  value of good action {sum(q)/N:7.2f}  best other {sum(o)/N:7.2f}  true {sum(tr)/N:7.2f}")
rng=random.Random(0)
def first():
    while 1:
        k=rng.randrange(len(task.layouts)); nd=task.enter(k,rng.choice(task.layouts[k]))
        if nd not in(gt.DONE,gt.FAILED) and task.envs[nd[0]].rows(nd[1]): return nd
node,left=first(),300; eps=done=0; show(0)
for step in range(1,int(sys.argv[6])+1):
    op,m=node; env,a=task.envs[op],ag[op]; r=a.act(env,m,rng); j,node=task.step(node,r)
    a.learn(env,m,r,-.1+(gt.TERMINAL_REWARD if j==gt.gd.SUCCESS else -gt.TERMINAL_REWARD if j==gt.gd.FAILURE else G*max(a.values(env,j)))); left-=1
    if node in(gt.DONE,gt.FAILED) or not left: eps+=1; done+=node==gt.DONE; node,left=first(),300
    if step in(100,300,1000,2000,5000,10000,20000,50000): print("episodes",eps,"finished",done); show(step)
print("gamma",G,"terminal",gt.TERMINAL_REWARD)
