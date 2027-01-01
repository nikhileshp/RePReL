"""Do the picks from the SAVED answers change when Q-values, loops and validation use the samples?
No LLM call. SAME_SAMPLED=1 SAME_VERSION=around (Taxi: through) python FILE DOMAIN; writes to /tmp."""
import sys,json
from pathlib import Path
from reprel.rddl import same_main as mn, same_no_feedback as nf, same_validate as sv
dom=sys.argv[1]; v=nf.VERSION
old=Path('results/studies/main')
new=Path('/tmp/smain')
import shutil
orig=nf.home
nf.home=lambda s,d: orig(s,d) if s!='feedback' else Path('results/studies/same_facts/proposals_v2')
mn.HOME=new
mn.prepare(dom,2)
for side in mn.SIDES:
    for rule in mn.RULES:
        mn.HOME=new; a=mn.picks(side,dom,rule)
        mn.HOME=old; b=mn.picks(side,dom,rule)
        f=lambda p:{n:None if x is None else {o:sv.cid(h) for o,h in x.items()} for n,x in p.items()}
        a,b=f(a),f(b); print(dom,side,rule,'complete',sum(x is not None for x in a.values()),'changed runs',[(n,b[n],a[n]) for n in a if a[n]!=b[n]],flush=True)
for w in('loops','validation'):
    a=json.load(open(new/v/w/f'{dom}.json')); b=json.load(open(old/v/w/f'{dom}.json'))
    print(w,len(a),'keys; max differences',{k:max(abs(a[x][k]-b[x][k]) for x in a) for k in next(iter(a.values()))})
