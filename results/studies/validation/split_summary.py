import json,os,numpy as np
b='/tmp/w/r/results/studies/validation/split/'
for d in ['craftworld_10x10','goldminer_8x8']:
    R={h:json.load(open(b+f'{d}_{h}.json')) for h in ['none','split','split0','ground'] if os.path.exists(b+f'{d}_{h}.json')}
    if not R: continue
    k=sorted(set.intersection(*[set(x) for x in R.values()]))
    for h,x in R.items():
        c=np.array([x[q]['done'] for q in k])
        print(d,h,len(x),'shared',len(k),c.mean(0).round(2),'60-100k',c[:,6:].mean().round(3),'runs last',c[:,6:].mean(1).round(2))
        if h=='split':
            for op in x[k[0]]['split']:
                print('  ',op,'share of visited states inside split',np.mean([x[q]['split'][op][-1][2]/x[q]['split'][op][-1][3] for q in k if x[q]['split'][op]]).round(2))
