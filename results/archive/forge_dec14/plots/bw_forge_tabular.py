import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
def sm(p,k=10):
    s=np.array([x["step"] for x in p],float); y=np.array([x["success"] for x in p])
    y=np.convolve(y,np.ones(k),"same")/np.convolve(np.ones_like(y),np.ones(k),"same"); return s-s[0],y
w=json.load(open("/tmp/fg/tab_warm_0/curves.json"))[0]; c=json.load(open("/tmp/fg/tab_scratch_0/curves.json"))[0]
fig,ax=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
s,y=sm(w["points"]); ax[0].plot(s/1e6,y,color="#C2185B",lw=2); ax[0].set_title("Train on 2 boxes")
print("2 boxes", [round(float(y[(s>=a)&(s<=b)].mean()),2) for a,b in [(8e5,1e6),(2.5e6,3e6)]])
s,y=sm(w["target_points"]); ax[1].plot(s/1e6,y,color="#C2185B",lw=2,label="after 3M steps on 2 boxes")
s2,y2=sm(c["points"]); ax[1].plot(s2/1e6,y2,"--",color="#C2185B",lw=1.6,label="from scratch")
ax[1].set_title("Then 3 boxes"); ax[1].legend(loc="lower right")
for a in ax: a.set_xlabel("environment steps (millions)"); a.set_ylim(0,1.02); a.grid(alpha=.3)
ax[0].set_ylabel("success rate"); fig.suptitle("FORGE, Box World, tabular Q-learning, seed 0"); fig.tight_layout()
fig.savefig("/mnt/project-files/paper/figures/rethink/bw_forge_tabular.png",dpi=150)
