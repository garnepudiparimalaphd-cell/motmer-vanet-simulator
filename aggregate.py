import json,collections,numpy as np
from scipy import stats
def load(f): return [json.loads(l) for l in open(f)]
M=load('res_main.jsonl'); S=load('res_scal.jsonl'); A=load('res_abl.jsonl'); W=load('res_sweep.jsonl')
PROTOS=['aodv','dsr','gpsr','saodv','prop']; MET=['PDR','delay_ms','throughput_kbps','energy_J','cluster_life_s']
def ms(v):
    v=np.array([x for x in v if x is not None],float); return (v.mean(),v.std(ddof=1),1.96*v.std(ddof=1)/np.sqrt(len(v)),len(v))
def group(rs,keys): 
    g=collections.defaultdict(list)
    for r in rs: g[tuple(r[k] for k in keys)].append(r)
    return g
out={}
g=group(M,('att','proto'))
print('=== MAIN N=100, 30 seeds: mean±SD')
for att in ('bh','fl','none'):
    for p in PROTOS:
        v=g[(att,p)]; row={m:ms([r[m] for r in v]) for m in MET}; out[f'main|{att}|{p}']=row
        print(att,p,' '.join('%s %.2f±%.2f'%(m[:6],row[m][0],row[m][1]) for m in MET),'n',row['PDR'][3])
print('--- detection (prop)')
for att in ('bh','fl','none'):
    v=g[(att,'prop')]; 
    print(att,{k:'%.2f±%.2f'%ms([r[k] for r in v])[:2] for k in ('FPR','FNR','det_acc') if any(r[k] is not None for r in v)})
    out[f'det|{att}']={k:ms([r[k] for r in v]) for k in ('FPR','FNR','det_acc') if any(r[k] is not None for r in v)}
print('=== significance: prop vs best baseline (by mean PDR), paired over seeds')
sig={}
for att in ('bh','fl','none'):
    base=max([p for p in PROTOS[:-1]],key=lambda p: out[f'main|{att}|{p}']['PDR'][0])
    for m in MET:
        a={r['seed']:r[m] for r in g[(att,'prop')]}; b={r['seed']:r[m] for r in g[(att,base)]}
        ks=sorted(set(a)&set(b)); x=np.array([a[k] for k in ks],float); y=np.array([b[k] for k in ks],float)
        ok=~(np.isnan(x)|np.isnan(y)); x,y=x[ok],y[ok]; d=x-y
        t,pt=stats.ttest_rel(x,y); 
        try: w,pw=stats.wilcoxon(x,y)
        except Exception: pw=float('nan')
        ci=1.96*d.std(ddof=1)/np.sqrt(len(d))
        sig[f'{att}|{m}']={'best_baseline':base,'diff':float(d.mean()),'ci':float(ci),'p_t':float(pt),'p_w':float(pw),'n':len(d)}
        print(att,m,'vs',base,'diff %.2f ±%.2f  p_t=%.2g p_w=%.2g n=%d'%(d.mean(),ci,pt,pw,len(d)))
json.dump(sig,open('sig.json','w'),indent=1)
print('=== SCALABILITY (20 seeds, clean); N=100 uses seeds 1-20 of main')
gs=group(S,('n','proto')); mm=[r for r in M if r['att']=='none' and r['seed']<=20]; gm=group(mm,('n','proto'))
for n in (50,75,100,150,200):
    for p in PROTOS:
        v=(gm if n==100 else gs)[(n,p)]; row={m:ms([r[m] for r in v]) for m in MET}; out[f'scal|{n}|{p}']=row
        print(n,p,' '.join('%s %.2f±%.2f'%(m[:6],row[m][0],row[m][1]) for m in MET))
print('=== ABLATION (mixed 10%BH+10%FL, 20 seeds)')
ga=group(A,('var',))
for var in ('full','nopred','notrust','nohsmoa','nopdeh'):
    v=ga[(var,)]; row={m:ms([r[m] for r in v]) for m in MET+['em_PDR','em_delay_ms','FPR','FNR','det_acc']}; out[f'abl|{var}']=row
    print(var,' '.join('%s %.2f±%.2f'%(m[:7],row[m][0],row[m][1]) for m in MET+['em_PDR','em_delay_ms','det_acc']))
print('=== SWEEP (validation seeds, 10 seeds)')
gw=group(W,('tau','att'))
for tau in (0.4,0.5,0.55,0.6,0.65,0.7,0.8):
    row=[]
    for att in ('bh','fl','none'):
        v=gw[(tau,att)]; out[f'sweep|{tau}|{att}']={k:ms([r[k] for r in v]) for k in ('FPR','FNR','det_acc','PDR','delay_ms') if any(r[k] is not None for r in v)}
        row.append(out[f'sweep|{tau}|{att}'])
    print(tau,'BH FPR %.2f FNR %.2f PDR %.1f | FL FPR %.2f FNR %.2f PDR %.1f | clean FPR %.2f PDR %.1f'%(row[0]['FPR'][0],row[0]['FNR'][0],row[0]['PDR'][0],row[1]['FPR'][0],row[1]['FNR'][0],row[1]['PDR'][0],row[2]['FPR'][0],row[2]['PDR'][0]))
json.dump(out,open('summary.json','w'),indent=1)
