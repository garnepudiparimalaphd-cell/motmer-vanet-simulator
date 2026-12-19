import json,numpy as np,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=json.load(open('summary.json')); H=json.load(open('hist.json'))
P=['aodv','dsr','gpsr','saodv','prop']; LAB={'aodv':'AODV','dsr':'DSR','gpsr':'GPSR','saodv':'SAODV','prop':'MOTMER-VANET'}
COL={'aodv':'#7f7f7f','dsr':'#bcbd22','gpsr':'#17becf','saodv':'#ff7f0e','prop':'#d62728'}
MK={'aodv':'o','dsr':'s','gpsr':'^','saodv':'D','prop':'*'}
plt.rcParams.update({'font.family':'serif','font.size':10,'axes.grid':True,'grid.alpha':.3})
Ns=[50,75,100,150,200]; out='/home/claude/ms/figs/'
# Fig 3
fig,ax=plt.subplots(2,2,figsize=(10.5,6.0))
for a,(m,yl) in zip(ax.ravel(),(('PDR','PDR (%)'),('delay_ms','End-to-end delay (ms)'),('throughput_kbps','Throughput (kbps)'),('energy_J','Energy per node (J)'))):
    for p in P:
        y=[S[f'scal|{n}|{p}'][m][0] for n in Ns]; e=[S[f'scal|{n}|{p}'][m][1] for n in Ns]
        a.errorbar(Ns,y,yerr=e,marker=MK[p],color=COL[p],label=LAB[p],capsize=2,lw=1.6 if p=='prop' else 1.1,ms=8 if p=='prop' else 5)
    a.set_xlabel('Number of vehicles'); a.set_ylabel(yl)
ax[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out+'fig3.png',dpi=170); plt.close(fig)
# Fig 4 sub-figures (attack-free, 100 vehicles)
specs=[('PDR','PDR (%)',1.21),('energy_J','Energy (J)',1.22),('throughput_kbps','Throughput (kbps)',1.17),('cluster_life_s','Cluster lifetime (s)',1.2),('delay_ms','Delay (ms)',1.72)]
for k,(m,yl,asp) in enumerate(specs):
    fig,a=plt.subplots(figsize=(3.6*asp/1.0 if asp>1.5 else 3.6,3.6/ (1 if asp>1.5 else 1)*(1 if False else 1)))
    fig.set_size_inches(3.6*asp**0.5*1.0,3.6/asp**0.5)
    y=[S[f'main|none|{p}'][m][0] for p in P]; e=[S[f'main|none|{p}'][m][1] for p in P]
    a.bar(range(5),y,yerr=e,color=[COL[p] for p in P],capsize=3)
    a.set_xticks(range(5)); a.set_xticklabels(['AODV','DSR','GPSR','SAODV','Prop.'],fontsize=8); a.set_ylabel(yl); a.grid(axis='x',alpha=0)
    fig.tight_layout(); fig.savefig(out+'fig4_%d.png'%(k+1),dpi=170); plt.close(fig)
# Fig 5
fig,a=plt.subplots(figsize=(6,3.6)); 
for kind,c in (('bilstm','#d62728'),('lstm','#1f77b4')):
    h=np.array(H[kind]); a.plot(h[:,0],c,ls='--',label=f'{kind.upper() if kind=="lstm" else "BiLSTM"} train'); a.plot(h[:,1],c,label=f'{kind.upper() if kind=="lstm" else "BiLSTM"} validation')
a.set_xlabel('Epoch'); a.set_ylabel('MSE loss (normalised)'); a.legend(fontsize=8); fig.tight_layout(); fig.savefig(out+'fig5.png',dpi=170); plt.close(fig)
# Fig 6
taus=[0.4,0.5,0.55,0.6,0.65,0.7,0.8]
fig,ax=plt.subplots(1,2,figsize=(8.5,3.6))
for a,att,tt in ((ax[0],'bh','Blackhole'),(ax[1],'fl','Flooding')):
    fp=[S[f'sweep|{t}|{att}']['FPR'][0] for t in taus]; fn=[S[f'sweep|{t}|{att}']['FNR'][0] for t in taus]
    a.plot(taus,fp,'o-',color='#d62728',label='FPR'); a.plot(taus,fn,'s-',color='#1f77b4',label='FNR'); a.axvline(0.5,color='k',ls=':',lw=1)
    a.set_title(tt+' attack'); a.set_xlabel('Trust threshold τ'); a.set_ylabel('Rate (%)'); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(out+'fig6.png',dpi=170); plt.close(fig)
print('ok')
