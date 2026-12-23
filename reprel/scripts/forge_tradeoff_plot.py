import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
pk=[('513',513,1.187,.1374,.663),('805',805,.807,.0626,.742),('1444*',1444,.807,.0553,.769),('1464',1464,.815,.0678,.710),('1615',1615,.783,.0124,.799),('1867 (sel.)',1867,.404,.0054,.742)]
ul=[('314*',314,1.406,.1339,.624),('440',440,1.199,.0664,.674),('635 (sel.)',635,.799,.0101,.742),('1084',1084,.799,.0091,.708)]
fig,ax=plt.subplots(2,2,figsize=(11,9),dpi=150,constrained_layout=True)
for col,(name,data) in enumerate([('pick_key(K)',pk),('unlock(L)',ul)]):
    for row,(idx,lab) in enumerate([(2,'max Q* gap ε'),(3,'mean Q* deviation')]):
        a=ax[row][col]
        xs=[d[1] for d in data]; ys=[d[idx] for d in data]; cs=[d[4] for d in data]
        sc=a.scatter(xs,ys,c=cs,cmap='viridis',vmin=.6,vmax=.82,s=90,edgecolor='k',linewidth=.5)
        for d in data: a.annotate(f"{d[0]}: {d[4]:.2f}",(d[1],d[idx]),textcoords='offset points',xytext=(-10,-14) if d[0]=='1444*' else (6,5),fontsize=8,ha='right' if d[0]=='1444*' else 'left')
        a.set_xlabel('abstract states (2 boxes)'); a.set_ylabel(lab); a.set_title(f'{name}: {lab} vs size',fontsize=10)
        a.grid(alpha=.3); a.margins(x=.15,y=.15)
fig.colorbar(sc,ax=ax,label='mean success over first 1M steps (mean of 2 seeds)',shrink=.8)
fig.suptitle('Box World, tabular Q-learning, 1M steps, 2 seeds per candidate (* = fails the counterexample test)',fontsize=10)
fig.savefig('results/archive/forge_dec14/paper/figures/bw_size_eps_tradeoff.png',bbox_inches='tight')
