"""Random Waypoint mobility, noisy position measurements and BiLSTM feature windows."""
import numpy as np
AREA=2000.0; VMIN=10.0; VMAX=30.0; PAUSE_MAX=5.0; DT=1.0
GPS_SIGMA=1.5        # position-measurement noise (m)
WIN=10; HOR=5        # input window (steps), output horizon (steps)
SCALE=150.0          # target normalisation (m)

def rwp_trace(n,T,seed,area=AREA):
    """positions P[T+1,n,2] (true), sampled every DT seconds"""
    rng=np.random.default_rng(seed)
    pos=rng.uniform(0,area,(n,2)); wp=rng.uniform(0,area,(n,2)); sp=rng.uniform(VMIN,VMAX,n); pause=np.zeros(n)
    P=np.zeros((T+1,n,2)); P[0]=pos
    for t in range(1,T+1):
        paused=pause>0; pause[paused]-=DT
        vec=wp-pos; dist=np.linalg.norm(vec,axis=1); step=sp*DT
        arrive=(dist<=step)&~paused
        mv=(~arrive)&~paused
        pos[mv]+=vec[mv]/np.maximum(dist[mv],1e-9)[:,None]*step[mv][:,None]
        pos[arrive]=wp[arrive]
        k=int(arrive.sum())
        if k:
            wp[arrive]=rng.uniform(0,area,(k,2)); sp[arrive]=rng.uniform(VMIN,VMAX,k); pause[arrive]=rng.uniform(0,PAUSE_MAX,k)
        P[t]=pos
    return P

def measure(P,seed):
    rng=np.random.default_rng(seed+10_000)
    return P+rng.normal(0,GPS_SIGMA,P.shape)

def features(Z):
    """Z[T+1,n,2] noisy positions -> F[T+1,n,5]: x,y,speed,accel,heading (normalised); first rows are padded"""
    T1,n,_=Z.shape
    d=np.zeros_like(Z); d[1:]=(Z[1:]-Z[:-1])/DT
    sp=np.linalg.norm(d,axis=2); ac=np.zeros_like(sp); ac[1:]=(sp[1:]-sp[:-1])/DT
    th=np.arctan2(d[...,1],d[...,0])
    return np.stack([Z[...,0]/AREA,Z[...,1]/AREA,sp/VMAX,ac/10.0,th/np.pi],axis=2).astype(np.float32)

def windows(P,Z,stride=1,vehicles=None):
    """returns X[m,WIN,5], Y[m,HOR*2] (true future displacement from noisy last position, /SCALE), meta (t,i)"""
    F=features(Z); T1,n,_=P.shape
    vs=np.arange(n) if vehicles is None else np.asarray(vehicles)
    ts=np.arange(WIN,T1-HOR,stride)
    X=np.stack([F[t-WIN+1:t+1][:,vs].transpose(1,0,2) for t in ts]).reshape(-1,WIN,5)
    Y=np.stack([(P[t+1:t+HOR+1][:,vs]-Z[t][vs][None]).transpose(1,0,2).reshape(len(vs),-1)/SCALE for t in ts]).reshape(-1,HOR*2)
    tt=np.repeat(ts,len(vs)); ii=np.tile(vs,len(ts))
    return X.astype(np.float32),Y.astype(np.float32),tt,ii

def kalman_cv(Zwin,q=0.5,r=GPS_SIGMA**2):
    """constant-velocity Kalman filter over a window Zwin[m,WIN,2]; returns predicted displacement for h=1..HOR from last measurement, shape [m,HOR*2]"""
    m=Zwin.shape[0]
    Fm=np.array([[1,0,DT,0],[0,1,0,DT],[0,0,1,0],[0,0,0,1]],float)
    G=np.array([[.5*DT**2,0],[0,.5*DT**2],[DT,0],[0,DT]],float); Q=q*(G@G.T)
    H=np.array([[1,0,0,0],[0,1,0,0]],float); R=np.eye(2)*r
    x=np.zeros((m,4)); x[:,:2]=Zwin[:,0]; x[:,2:]=(Zwin[:,1]-Zwin[:,0])/DT
    Pm=np.tile(np.diag([r,r,4*r,4*r]),(m,1,1))
    for t in range(1,Zwin.shape[1]):
        x=x@Fm.T; Pm=Fm@Pm@Fm.T+Q
        S=H@Pm@H.T+R; K=Pm@H.T@np.linalg.inv(S)
        innov=Zwin[:,t]-x[:,:2]; x=x+np.einsum('mij,mj->mi',K,innov); Pm=(np.eye(4)-K@H)@Pm
    out=[]
    for h in range(1,HOR+1):
        out.append(x[:,:2]+x[:,2:]*h*DT-Zwin[:,-1])
    return np.concatenate(out,axis=1)   # metres (h1x,h1y,h2x,...) -> interleave order matches Y layout (h major)
