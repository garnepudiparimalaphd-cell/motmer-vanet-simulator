import sys,json,os,time; sys.path.insert(0,'.')
import numpy as np
from sim import *
from mobility import rwp_trace,measure
PROTOS=['aodv','dsr','gpsr','saodv','prop']
def jobs(exp):
    J=[]
    if exp=='sweep':
        for seed in range(901,911):
            for att in ('bh','fl','none'):
                for tau in (0.4,0.5,0.55,0.6,0.65,0.7,0.8): J.append(dict(exp=exp,n=100,seed=seed,att=att,proto='prop',tau=tau,var='full'))
    if exp=='main':
        for seed in range(1,31):
            for att in ('none','bh','fl'):
                for p in PROTOS: J.append(dict(exp=exp,n=100,seed=seed,att=att,proto=p,tau=TAU,var='full'))
    if exp=='scal':
        for seed in range(1,21):
            for n in (50,75,150,200):
                for p in PROTOS: J.append(dict(exp=exp,n=n,seed=seed,att='none',proto=p,tau=TAU,var='full'))
    if exp=='abl':
        for seed in range(1,21):
            for var in ('full','nopred','notrust','nohsmoa','nopdeh'):
                J.append(dict(exp=exp,n=100,seed=seed,att='mixed',proto='prop',tau=TAU,var=var))
    return J
def key(j): return '|'.join(str(j[k]) for k in ('exp','n','seed','att','proto','tau','var'))
if __name__=='__main__':
    exp=sys.argv[1]; budget=float(sys.argv[2]) if len(sys.argv)>2 else 240
    TAU=float(os.environ.get('TAU','0.6'))
    out='res_%s.jsonl'%exp; done=set()
    if os.path.exists(out): done={json.loads(l)['key'] for l in open(out)}
    t0=time.time(); net=load_net(); cache={}; cnt=0
    J=[j for j in jobs(exp) if key(j) not in done]
    print(exp,'remaining',len(J))
    for j in J:
        if time.time()-t0>budget: break
        ck=(j['n'],j['seed'])
        if ck not in cache:
            cache.clear(); P=rwp_trace(j['n'],T_SIM,j['seed']); Z=measure(P,j['seed']); cache[ck]=(P,Z,predict_all(net,P,Z))
        P,Z,pred=cache[ck]
        kw=dict(attack=j['att'],tau=j['tau'])
        v=j['var']
        if v=='nopred': kw['use_pred']=False
        if v=='notrust': kw['use_trust']=False
        if v=='nohsmoa': kw['use_hsmoa']=False
        if v=='nopdeh': kw['use_pdeh']=False
        r=Sim(j['proto'],j['n'],j['seed'],P,Z,pred,**kw).run()
        r={k:(None if (isinstance(x,float) and np.isnan(x)) else (float(x) if isinstance(x,(np.floating,np.integer)) else x)) for k,x in r.items()}
        r.update(j); r['key']=key(j)
        open(out,'a').write(json.dumps(r)+'\n'); cnt+=1
    print('done this call',cnt,'elapsed',round(time.time()-t0))
