"""Why whole-task runs fail in CraftWorld: loops, unseen states, step limit. Before and during learning."""
import sys,json,random,collections
sys.path.insert(0,"results/studies/learning_rate"); from lowered_start import *
dom,n,maps,steps=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4])
nm.load(dom,True); h=json.load(open(f"results/studies/learning_rate/picks/{dom}.json"))
vs=nm.PICKS[f"llm{n}:"+",".join(h[f"held_{n}"].values())]
base.world(dom,maps); task=base._task(dom,maps); starts=[(task.enter(k,s),c) for k,s,c in base.WORLD[maps][1]]
END=(gt.DONE,gt.FAILED)
def why(agents):
    memo={}; nx={}
    def best(nd):
        if nd not in memo: memo[nd]=agents[nd[0]].best(task.envs[nd[0]],nd[1])
        return memo[nd]
    def succ(nd):
        if nd not in nx: nx[nd]=[task.step(nd,r)[1] for r in best(nd)]
        return nx[nd]
    c=collections.Counter(); ops=collections.Counter(); L=[]
    for seed in range(5):
        for k,(node,_) in enumerate(starts):
            rng=random.Random(1000*seed+k); seen={node}; rep=False
            for t in range(300):
                if node in END: break
                if not best(node): break
                node=rng.choice(succ(node)); rep|=node in seen; seen.add(node)
            if node==gt.DONE: c["success"]+=1; continue
            if node==gt.FAILED: c["failure"]+=1; continue
            if not best(node): c["unseen"]+=1; continue
            st,q=[node],{node}
            while st:
                for y in (succ(st.pop())):
                    if y not in q:
                        q.add(y)
                        if y not in END and best(y): st.append(y)
            if gt.DONE in q: c["limit, could still finish"]+=1
            else: c["loop: pick up and put down" if any(task.envs[y[0]].rows(y[1])[r][0].name!="move" for y in q if y not in END for r in best(y)) else "loop: only moves"]+=1; ops[node[0]]+=1; L.append(sum(y not in END for y in q))
    tot=sum(c.values()); return {k:round(v/tot,3) for k,v in c.items()},dict(ops),(sorted(L)[len(L)//2] if L else None)
print(dom,n,maps,"zero-shot",*why({op:gt.Table(v,"zero") for op,v in vs.items()}),flush=True)
ag={op:R(v,"0.01","low") for op,v in vs.items()}; seed=int(sys.argv[5]) if len(sys.argv)>5 else 0; rng=random.Random(seed)
def first():
    while 1:
        k=rng.randrange(len(task.layouts)); nd=task.enter(k,rng.choice(task.layouts[k]))
        if nd not in END and task.envs[nd[0]].rows(nd[1]): return nd
node,left=first(),300; G=gt.GAMMA
for step in range(1,steps+1):
    op,m=node; env,a=task.envs[op],ag[op]; r=a.act(env,m,rng); j,node=task.step(node,r)
    a.learn(env,m,r,-.1+(gt.TERMINAL_REWARD if j==gt.gd.SUCCESS else -gt.TERMINAL_REWARD if j==gt.gd.FAILURE else G*max(a.values(env,j)))); left-=1
    if node in END or not left: node,left=first(),300
    if step%5000==0: print(dom,n,maps,step,*why(ag),flush=True)
