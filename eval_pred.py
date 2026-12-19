import sys,pickle,json,numpy as np
sys.path.insert(0,'.')
from mobility import *
from nn import Net
from train_pred import dataset
def load(kind,seed):
    net,opt,st=pickle.load(open('ckpt_%s_%d.pkl'%(kind,seed),'rb'))
    for k,v in st['bestp'].items(): net.params()[k][...]=v
    return net,st
def metrics(err):  # err[m,HOR,2] metres
    out={}
    for H in (1,3,5):
        e=np.linalg.norm(err[:,:H],axis=2)
        out[H]={'RMSE':float(np.sqrt((np.linalg.norm(err[:,H-1],axis=1)**2).mean())),
                'MAE':float(np.abs(err[:,H-1]).mean()),'ADE':float(e.mean()),'FDE':float(e[:,H-1].mean())}
    return out
if __name__=='__main__':
    # held-out vehicles of the training trace (the 15 % test split) + 5 fresh traces
    P0,Z0,tr,va,te=dataset()
    traces=[(rwp_trace(60,300,2000+k),k) for k in range(1,6)]
    nets={'bilstm':[load('bilstm',s)[0] for s in range(1,6)],'lstm':[load('lstm',s)[0] for s in range(1,6)]}
    res={m:[] for m in ('Kalman filter','LSTM','BiLSTM')}
    for P,k in traces:
        Z=measure(P,2000+k); X,Y,tt,ii=windows(P,Z,stride=2)
        Yt=Y.reshape(-1,HOR,2)*SCALE
        ts=np.unique(tt); Zw=np.stack([Z[t-WIN+1:t+1].transpose(1,0,2) for t in ts[::1]])  # [T',n,WIN,2]
        # window order in windows(): time-major then vehicle, stride=2 => same ts
        ts2=np.arange(WIN,P.shape[0]-HOR,2); Zw=np.stack([Z[t-WIN+1:t+1].transpose(1,0,2) for t in ts2]).reshape(-1,WIN,2)
        kf=kalman_cv(Zw,q=1.0).reshape(-1,HOR,2)
        res['Kalman filter'].append(metrics(kf-Yt))
        for name,key in (('LSTM','lstm'),('BiLSTM','bilstm')):
            per=[metrics(n.predict(X).reshape(-1,HOR,2)*SCALE-Yt) for n in nets[key]]
            avg={H:{m:float(np.mean([p[H][m] for p in per])) for m in per[0][H]} for H in per[0]}
            res[name].append(avg)
    summ={}
    for m,lst in res.items():
        summ[m]={H:{k:(float(np.mean([r[H][k] for r in lst])),float(np.std([r[H][k] for r in lst],ddof=1))) for k in lst[0][H]} for H in lst[0]}
    json.dump({str(m):{str(h):v for h,v in d.items()} for m,d in summ.items()},open('table6.json','w'),indent=1)
    for m,d in summ.items():
        for H in (1,3,5): print(m,H,{k:'%.2f±%.2f'%v for k,v in d[H].items()})
    # histories for Figure 5
    hb=load('bilstm',1)[1]['hist']; hl=load('lstm',1)[1]['hist']
    json.dump({'bilstm':hb,'lstm':hl},open('hist.json','w'))
    # final simulation model = seed with lowest validation loss
    best=min(range(1,6),key=lambda s: load('bilstm',s)[1]['best'])
    n=load('bilstm',best)[0]; np.savez('bilstm_final.npz',**n.params()); print('final BiLSTM seed',best)
