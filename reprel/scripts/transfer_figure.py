import json,glob,numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reprel.scripts.paper_figures import GREEN,RED,YELLOW,PURPLE,BLUE,panel,legend_above,save
from pathlib import Path
T='results/archive/largo/transfer'
def get(mode,name,key):
    out=[]
    for f in sorted(glob.glob(f'{T}/{mode}_{name}_*/curves.json')):
        for r in json.load(open(f)):
            if r.get(key): out.append(r[key])
    return out
names=[('trim','TRIM (ours)',GREEN),('dfoci','D-FOCI (expert)',RED),('plain','TRIM without derived nodes',BLUE),('ground','Grounded TRIM',YELLOW),('none','No abstraction',PURPLE)]
rows=["| abstraction | trained on 2 | jumpstart on 3 (step 0) | warm: final on 3 | warm: mean over 300k | scratch: final on 3 | scratch: mean over 300k |","|---|---|---|---|---|---|---|"]
f=lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f}" if len(v) else "--"
lw,ls=[],[]
for n,lab,c in names:
    w=get('warm',n,'target_points'); s=get('scratch',n,'points'); src=get('warm',n,'points')
    rows.append(f"| {lab} | {f([r[-1]['success'] for r in src])} | {f([r[0]['success'] for r in w])} | {f([r[-1]['success'] for r in w])} | {f([np.mean([p['success'] for p in r]) for r in w])} | {f([r[-1]['success'] for r in s])} | {f([np.mean([p['success'] for p in r]) for r in s])} |")
    lw.append((lab,w,c,'-'))
    if s: ls.append((lab,s,c,'-'))
print("\n".join(rows))
Path('results/archive/largo/paper').mkdir(exist_ok=True)
Path('results/archive/largo/paper/transfer_boxworld_table.md').write_text("Box World transfer, tabular Q, 5 seeds: train 500k on 2 boxes then 300k on 3 (warm) vs 300k on 3 from scratch.\n\n"+"\n".join(rows)+"\n")
fig,axes=plt.subplots(1,2,figsize=(8,3.2),dpi=200,sharey=True)
panel(axes[0],lw,300000,"3 boxes, warm start from 2 boxes")
panel(axes[1],ls,300000,"3 boxes, from scratch")
axes[0].set_ylabel("Success rate"); legend_above(fig,axes); fig.tight_layout(rect=(0,0,1,0.86))
save(fig,Path('/mnt/project-files/paper/figures/q4_transfer_boxworld'))
