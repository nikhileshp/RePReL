import json, glob, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R="/home/user/nikhileshp/reprel/results/largo/dqn4"
def load(paths):
    out=[]
    for p in paths:
        c=json.load(open(p))[0]["points"]; out.append((np.array([x["step"] for x in c]),np.array([x["success"] for x in c])))
    return out
def curve(runs,grid,k):
    ys=[]
    for s,y in runs:
        if k>1: y=np.convolve(y,np.ones(k),"same")/np.convolve(np.ones_like(y),np.ones(k),"same")
        ys.append(np.interp(grid,s,y))
    return np.mean(ys,0)
TAB=[("FORGE (Haiku, 3 rounds)","#C2185B",glob.glob("/tmp/hl/tab_s*/curves.json")),
     ("offset + sensors (by hand)","#E07B00",glob.glob("/tmp/off/learn_s*/curves.json")),
     ("TRIM fixed-size","#2E7D4F",glob.glob("/tmp/cmp3m/fixed_s*/curves.json")),
     ("TRIM without derived nodes","#7B4FA0",glob.glob("/tmp/cmp3m/plain_s*/curves.json")),
     ("full TRIM (model-irrelevant)","#333333",glob.glob("/tmp/full/s*/curves.json"))]
DQN=[("FORGE (Haiku, 3 rounds)","#C2185B",glob.glob("/tmp/hl/dqn_s*/curves.json")),
     ("offset + sensors (by hand)","#E07B00",glob.glob("/tmp/dqnoff/A_*/curves.json")),
     ("TRIM fixed-size","#2E7D4F",glob.glob(R+"/A_boxworld_trim_*/curves.json")),
     ("TRIM without derived nodes","#7B4FA0",glob.glob(R+"/A_boxworld_plain_*/curves.json")),
     ("D-FOCI","#1565C0",glob.glob(R+"/A_boxworld_dfoci_*/curves.json")),
     ("grounded","#8D6E63",glob.glob(R+"/A_boxworld_ground_*/curves.json")),
     ("no abstraction","#9E9E9E",glob.glob(R+"/A_boxworld_none_*/curves.json"))]
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
for ax,S,T,grid,k,W in [(axs[0],TAB,"Tabular Q-learning",np.linspace(0,3e6,301),10,[(8e5,1e6),(2.5e6,3e6)]),
                    (axs[1],DQN,"DQN",np.linspace(0,5e5,101),1,[(8e4,1.2e5),(4e5,5e5)])]:
    print(T)
    for lab,col,paths in S:
        runs=load(sorted(paths)); m=grid<=min(r[0][-1] for r in runs)+1; y=curve(runs,grid[m],k)
        ax.plot(grid[m]/1e6,y,color=col,lw=2.2 if "FORGE" in lab else 1.5,label=f"{lab} ({len(runs)})")
        print(f"  {lab:32s} n={len(runs)}",[round(float(y[(grid[m]>=a)&(grid[m]<=b)].mean()),2) for a,b in W])
    ax.set_title(T); ax.set_xlabel("environment steps (millions)"); ax.set_ylim(0,1.02); ax.grid(alpha=.3)
axs[0].set_ylabel("success rate"); axs[0].legend(fontsize=7.5,loc="lower right"); axs[1].legend(fontsize=7.5,loc="center right")
fig.suptitle("Box World, 2 boxes (mean over seeds; number of seeds in brackets)",fontsize=11); fig.tight_layout()
fig.savefig("/mnt/project-files/paper/figures/rethink/bw_forge.png",dpi=150); fig.savefig("/mnt/project-files/paper/figures/rethink/bw_forge.pdf")
