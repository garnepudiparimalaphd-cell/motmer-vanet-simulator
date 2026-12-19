"""Train BiLSTM / LSTM mobility predictors on RWP traces (vehicle-level 70/15/15 split) and save weights + history."""
import sys,time,json,pickle,numpy as np
sys.path.insert(0,'.')
from mobility import *
from nn import Net,Adam
NV,TT,DATA_SEED=300,300,1000
def dataset():
    P=rwp_trace(NV,TT,DATA_SEED); Z=measure(P,DATA_SEED)
    rng=np.random.default_rng(DATA_SEED); perm=rng.permutation(NV)
    tr,va,te=perm[:210],perm[210:255],perm[255:]
    return P,Z,tr,va,te
def train(kind,seed,epochs,hidden=32,bs=128,lr=1e-3,patience=10,budget=250,state=None):
    P,Z,tr,va,te=dataset()
    Xt,Yt,_,_=windows(P,Z,stride=3,vehicles=tr); Xv,Yv,_,_=windows(P,Z,stride=5,vehicles=va)
    if state is None:
        net=Net(5,hidden,HOR*2,kind=='bilstm',seed); opt=Adam(net.params(),lr=lr)
        st={'ep':0,'hist':[],'best':1e9,'bad':0,'bestp':None,'rng':np.random.default_rng(seed)}
    else: net,opt,st=state
    t0=time.time()
    while st['ep']<epochs and st['bad']<patience and time.time()-t0<budget:
        idx=st['rng'].permutation(len(Xt)); tl=[]
        for i in range(0,len(idx),bs):
            b=idx[i:i+bs]; loss,g=net.loss_grads(Xt[b],Yt[b]); opt.step(g); tl.append(loss)
        vl=float(((net.predict(Xv)-Yv)**2).mean()); st['ep']+=1; st['hist'].append((float(np.mean(tl)),vl))
        if vl<st['best']-1e-7: st['best']=vl; st['bad']=0; st['bestp']={k:v.copy() for k,v in net.params().items()}
        else: st['bad']+=1
    done=st['ep']>=epochs or st['bad']>=patience
    return (net,opt,st),done
if __name__=='__main__':
    kind=sys.argv[1]; seed=int(sys.argv[2]); epochs=int(sys.argv[3]); fn='ckpt_%s_%d.pkl'%(kind,seed)
    try: state=pickle.load(open(fn,'rb'))
    except Exception: state=None
    state,done=train(kind,seed,epochs,state=state)
    pickle.dump(state,open(fn,'wb'))
    st=state[2]; print(kind,seed,'epoch',st['ep'],'train/val',st['hist'][-1],'best',st['best'],'done',done)
