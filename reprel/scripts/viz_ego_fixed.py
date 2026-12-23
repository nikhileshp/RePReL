import sys, numpy as np
sys.argv=['x']
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import reprel.scripts.ego_fixed_run as E
p=E.make_instance('craftworld',3); s=p.domain.reset(np.random.default_rng(3))
spec={o.name:o for o in p.planner.operator_specs}['go_to']; op=spec.instantiate(['sticks_1'])
L=E.LAYOUT; W=E.W; C=len(L.channels)
conds=[("No abstraction","reprel_none"),("Expert-written","reprel_dfoci")]
fig,axes=plt.subplots(2,C+1,figsize=(1.9*(C+1),4.6))
names={"#edge":"off the board","?P":"target P","baked":"baked wheat","built":"built sticks","chopped":"chopped tree","free":"known empty (sensor)"}
for i,(n,c) in enumerate(conds):
    x=L.encode(E.abstraction_for(c,p,None).abstract(s,op)); g=x[:W*W*C].reshape(C,W,W)
    for j in range(C):
        a=axes[i,j]; a.imshow(g[j],cmap="Greys",vmin=0,vmax=1); a.set_xticks([]); a.set_yticks([])
        a.add_patch(plt.Rectangle((E.R-.5,E.R-.5),1,1,fill=False,ec="red",lw=1.2))
        a.text(.02,.02,str(int(g[j].sum())),transform=a.transAxes,fontsize=7,color="blue")
        if i==0: a.set_title(f"ch {j}: {names.get(L.channels[j],L.channels[j])}",fontsize=7)
        if j==0: a.set_ylabel(n,fontsize=9)
    a=axes[i,-1]; a.imshow(x[W*W*C:W*W*C+len(L.held)].reshape(1,-1),cmap="Greys",vmin=0,vmax=1,aspect=3)
    a.set_yticks([]); a.set_xticks(range(len(L.held))); a.set_xticklabels(L.held,rotation=90,fontsize=6)
    if i==0: a.set_title("held object",fontsize=7)
fig.suptitle("New fixed-size input for go_to(sticks_1), same state as before (red = agent; blue = cells on; 3006 inputs, no hashing)",fontsize=9)
fig.tight_layout(); fig.savefig("/mnt/project-files/craftworld/ego_channels/egofix_channels_go_to.png",dpi=150)
