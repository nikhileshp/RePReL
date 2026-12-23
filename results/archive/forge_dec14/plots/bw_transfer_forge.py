import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="/home/user/nikhileshp/reprel/results/largo/dqn4"
def pts(p,key):
    c=json.load(open(p))[0][key]; return np.array([x["step"] for x in c],float),np.array([x["success"] for x in c])
def mean(paths,key,grid,k):
    ys=[]
    for p in paths:
        s,y=pts(p,key); s=s-s[0]
        if k>1: y=np.convolve(y,np.ones(k),"same")/np.convolve(np.ones_like(y),np.ones(k),"same")
        ys.append(np.interp(grid,s,y))
    return np.mean(ys,0)
fig,axs=plt.subplots(1,2,figsize=(12,6.6))
TAB=[("FORGE (Haiku)","#C2185B","forge"),("offset + sensors","#E07B00","offset"),("TRIM fixed-size","#2E7D4F","fixed"),("TRIM without derived nodes","#7B4FA0","plain"),("full TRIM","#333333","full")]
g=np.linspace(0,3e6,301); print("tabular (0.2-0.4M / 2.5-3M)")
for lab,col,n in TAB:
    for kind,key,ls in [("warm","target_points","-"),("scratch","points","--")]:
        y=mean([f"/tmp/fg/tab_{kind}_0/curves.json" if n=="forge" else f"/tmp/tl/{kind}_{n}/curves.json"],key,g,10)
        axs[0].plot(g/1e6,y,ls,color=col,lw=(4.5 if n=="forge" else 1.6) if ls=="-" else (3 if n=="forge" else 1.3),alpha=0.45 if n=="forge" else 1,label=f"{lab}, {'after 2 boxes' if kind=='warm' else 'from scratch'}"+(" (same curve as offset + sensors)" if n=="forge" else ""))
        print(f"  {lab:28s} {kind:8s}",[round(float(y[(g>=a)&(g<=b)].mean()),2) for a,b in [(0,2e4),(2e5,4e5),(2.5e6,3e6)]])
DQN=[("FORGE (Haiku)","#C2185B",glob.glob("/tmp/fg/dqn_warm_*/curves.json"),glob.glob("/tmp/fg/dqn_scratch_*/curves.json")),("offset + sensors","#E07B00",["/tmp/dqnoff/warm_0/curves.json"],["/tmp/dqnoff/scratch_0/curves.json"]),
     ("TRIM fixed-size","#2E7D4F",glob.glob(R+"/B_warm_trim_*/curves.json"),glob.glob(R+"/B_scratch_trim_*/curves.json")),
     ("TRIM without derived nodes","#7B4FA0",glob.glob(R+"/B_warm_plain_*/curves.json"),glob.glob(R+"/B_scratch_plain_*/curves.json")),
     ("D-FOCI","#1565C0",glob.glob(R+"/B_warm_dfoci_*/curves.json"),glob.glob(R+"/B_scratch_dfoci_*/curves.json")),
     ("no abstraction","#9E9E9E",glob.glob(R+"/B_warm_none_*/curves.json"),glob.glob(R+"/B_scratch_none_*/curves.json"))]
g=np.linspace(0,3e5,61); print("DQN (start / 40-80k / 250-300k)")
for lab,col,w,s in DQN:
    for kind,paths,key,ls in [("warm",w,"target_points","-"),("scratch",s,"points","--")]:
        y=mean(sorted(paths),key,g,1)
        axs[1].plot(g/1e6,y,ls,color=col,lw=2 if ls=="-" else 1.3,label=f"{lab}, {'after 2 boxes' if kind=='warm' else 'from scratch'} ({len(paths)})")
        print(f"  {lab:28s} {kind:8s} n={len(paths)}",[round(float(y[(g>=a)&(g<=b)].mean()),2) for a,b in [(0,1),(4e4,8e4),(2.5e5,3e5)]])
axs[0].set_title("Tabular Q-learning, seed 0"); axs[1].set_title("DQN (seeds in brackets)")
for ax in axs: ax.set_xlabel("environment steps on 3 boxes (millions)"); ax.set_ylim(0,1.02); ax.grid(alpha=.3)
axs[0].set_ylabel("success rate"); axs[0].legend(fontsize=7,loc="upper center",bbox_to_anchor=(0.5,-0.15),ncol=2); axs[1].legend(fontsize=7,loc="upper center",bbox_to_anchor=(0.5,-0.15),ncol=2)
fig.suptitle("Box World, 3 boxes: continue after training on 2 boxes (solid) vs from scratch (dashed)",fontsize=11); fig.tight_layout()
fig.savefig("/mnt/project-files/paper/figures/rethink/bw_transfer_forge.png",dpi=150); fig.savefig("/mnt/project-files/paper/figures/rethink/bw_transfer_forge.pdf")
