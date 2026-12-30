import json,sys,numpy as np
d=sys.argv[1]; b='/tmp/w/r/results/studies/validation/longer/'
r=json.load(open(b+d+'_'+(sys.argv[2] if len(sys.argv)>2 else '300k')+'.json')); p=json.load(open(b+d+'_picks.json'))
print(len(r),'runs')
for rule in ['now','now-fewest','held3']:
    ms=[m for q,m in p.items() if q.rsplit('_',1)[0]==rule]
    for t in sorted({k.split('|')[1] for k in r},key=lambda x:int(x.split('x')[0]))+['all']:
        v=[r[f'{m}|{u}|0'] for m in ms for u in {k.split('|')[1] for k in r} if t in('all',u) and f'{m}|{u}|0' in r]
        if not v: continue
        c=np.array([x['done'] for x in v]); u=np.array([(x['unseen']+[[0,0,0]]*30)[:30] for x in v],float)
        i=[x for x in [0,1,3,5,10,15,20,25,30] if x<c.shape[1]]
        print(f'{rule:11}{t:10} n={len(v):2} done@{[10*k for k in i]}k',c.mean(0)[i].round(2),'last100k',c[:,21:].mean().round(2),'sd',c[:,21:].std(1).mean().round(2))
        print(' '*24,'% steps in unseen state/pair, first 10k',(u[:,0,:2].mean(0)/100).round(1),'10-50k',(u[:,1:5,:2].mean((0,1))/100).round(1),'200-300k',(u[:,20:,:2].mean((0,1))/100).round(1),'new pairs first50k/all',u[:,:5,2].sum(1).mean().round(1),u[:,:,2].sum(1).mean().round(1),'trained',np.mean([x['trained_pairs'] for x in v]).round(0))
