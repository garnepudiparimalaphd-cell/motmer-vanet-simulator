"""Minimal NumPy LSTM / BiLSTM regressors with BPTT and Adam (no deep-learning framework required)."""
import numpy as np

def sigmoid(x): return 1.0/(1.0+np.exp(-x))

class LSTM:
    def __init__(self, nin, nh, rng):
        k=1.0/np.sqrt(nh)
        self.Wx=rng.uniform(-k,k,(nin,4*nh)).astype(np.float32)
        self.Wh=rng.uniform(-k,k,(nh,4*nh)).astype(np.float32)
        self.b=np.zeros(4*nh,np.float32); self.b[nh:2*nh]=1.0   # forget-gate bias
        self.nh=nh
    def params(self): return {'Wx':self.Wx,'Wh':self.Wh,'b':self.b}
    def forward(self,x):
        B,T,_=x.shape; H=self.nh
        h=np.zeros((B,H),np.float32); c=np.zeros((B,H),np.float32)
        cache=[]
        for t in range(T):
            z=x[:,t]@self.Wx+h@self.Wh+self.b
            i=sigmoid(z[:,:H]); f=sigmoid(z[:,H:2*H]); g=np.tanh(z[:,2*H:3*H]); o=sigmoid(z[:,3*H:])
            c_new=f*c+i*g; tc=np.tanh(c_new); h_new=o*tc
            cache.append((x[:,t],h,c,i,f,g,o,tc))
            h,c=h_new,c_new
        self.cache=cache
        return h
    def backward(self,dh):
        H=self.nh; grads={k:np.zeros_like(v) for k,v in self.params().items()}
        dc=np.zeros_like(dh); dx=[]
        for (xt,hp,cp,i,f,g,o,tc) in reversed(self.cache):
            do=dh*tc; dcc=dc+dh*o*(1-tc**2)
            di=dcc*g; dg=dcc*i; df=dcc*cp; dc=dcc*f
            dz=np.concatenate([di*i*(1-i),df*f*(1-f),dg*(1-g**2),do*o*(1-o)],axis=1)
            grads['Wx']+=xt.T@dz; grads['Wh']+=hp.T@dz; grads['b']+=dz.sum(0)
            dh=dz@self.Wh.T; dx.append(dz@self.Wx.T)
        return grads,dx[::-1]

class Net:
    """bidirectional=True -> BiLSTM, False -> uni-directional LSTM; dense head on final hidden state(s)."""
    def __init__(self,nin,nh,nout,bidirectional,seed):
        rng=np.random.default_rng(seed)
        self.bi=bidirectional
        self.fw=LSTM(nin,nh,rng); self.bw=LSTM(nin,nh,rng) if bidirectional else None
        d=nh*(2 if bidirectional else 1)
        self.Wo=rng.normal(0,1/np.sqrt(d),(d,nout)).astype(np.float32); self.bo=np.zeros(nout,np.float32)
    def params(self):
        p={'fw_'+k:v for k,v in self.fw.params().items()}
        if self.bi: p.update({'bw_'+k:v for k,v in self.bw.params().items()})
        p['Wo']=self.Wo; p['bo']=self.bo; return p
    def forward(self,x):
        hf=self.fw.forward(x)
        self.feat=np.concatenate([hf,self.bw.forward(x[:,::-1])],1) if self.bi else hf
        return self.feat@self.Wo+self.bo
    def loss_grads(self,x,y):
        out=self.forward(x); err=out-y; loss=float((err**2).mean())
        dout=2*err/err.size
        g={'Wo':self.feat.T@dout,'bo':dout.sum(0)}
        dfeat=dout@self.Wo.T; H=self.fw.nh
        gf,_=self.fw.backward(dfeat[:,:H]); g.update({'fw_'+k:v for k,v in gf.items()})
        if self.bi:
            gb,_=self.bw.backward(dfeat[:,H:]); g.update({'bw_'+k:v for k,v in gb.items()})
        return loss,g
    def predict(self,x,bs=4096):
        return np.concatenate([self.forward(x[i:i+bs]) for i in range(0,len(x),bs)])

class Adam:
    def __init__(self,params,lr=1e-3,b1=0.9,b2=0.999,eps=1e-8):
        self.p=params; self.lr=lr; self.b1=b1; self.b2=b2; self.eps=eps; self.t=0
        self.m={k:np.zeros_like(v) for k,v in params.items()}; self.v={k:np.zeros_like(v) for k,v in params.items()}
    def step(self,grads,clip=5.0):
        self.t+=1
        gn=np.sqrt(sum(float((g**2).sum()) for g in grads.values()))
        sc=min(1.0,clip/(gn+1e-12))
        for k,g in grads.items():
            g=g*sc
            self.m[k]=self.b1*self.m[k]+(1-self.b1)*g; self.v[k]=self.b2*self.v[k]+(1-self.b2)*g*g
            mh=self.m[k]/(1-self.b1**self.t); vh=self.v[k]/(1-self.b2**self.t)
            self.p[k]-=(self.lr*mh/(np.sqrt(vh)+self.eps)).astype(np.float32)

if __name__=='__main__':   # numerical gradient check
    rng=np.random.default_rng(0)
    net=Net(3,4,2,True,1)
    for k in net.params(): net.params()[k][...]=net.params()[k].astype(np.float64)
    x=rng.normal(size=(5,6,3)).astype(np.float32); y=rng.normal(size=(5,2)).astype(np.float32)
    # use float64 for the check
    import copy
    def f64(n):
        for l in [n.fw]+([n.bw] if n.bi else []):
            l.Wx=l.Wx.astype(np.float64); l.Wh=l.Wh.astype(np.float64); l.b=l.b.astype(np.float64)
        n.Wo=n.Wo.astype(np.float64); n.bo=n.bo.astype(np.float64)
    f64(net); x=x.astype(np.float64); y=y.astype(np.float64)
    loss,g=net.loss_grads(x,y); P=net.params()
    worst=0
    for k in ['fw_Wx','fw_Wh','bw_Wh','Wo','bw_b']:
        idx=tuple(rng.integers(0,s) for s in P[k].shape)
        e=1e-6; old=P[k][idx]
        P[k][idx]=old+e; l1,_=net.loss_grads(x,y); P[k][idx]=old-e; l2,_=net.loss_grads(x,y); P[k][idx]=old
        num=(l1-l2)/(2*e); ana=g[k][idx]; worst=max(worst,abs(num-ana)/(abs(num)+abs(ana)+1e-12))
    print('max relative gradient error',worst)
