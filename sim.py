"""Packet-level (1 s resolution) VANET simulator: AODV, DSR, GPSR, SAODV and the proposed MOTMER-VANET."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from hsmoa import hsmoa
from mobility import WIN,HOR,SCALE,features,measure,AREA
import nn as nnmod

# ---------------- global parameters (reported in Table 1 of the manuscript) ----------------
R=300.0; T_SIM=500; K_FLOWS=20; PKT_RATE=4; PKT_BYTES=512; RATE=6e6
HELLO_BYTES=64; CTRL_BYTES=64; SIG_BYTES=128
E_INIT=30.0; E_ELEC=50e-9; EPS_AMP=1e-12
T_AIR_DATA=PKT_BYTES*8/RATE+100e-6; T_AIR_CTRL=CTRL_BYTES*8/RATE+100e-6
MAC_TRIES=4; P_WIN=0.8; FLOOD_RATE=20.0; FLOOD_TTL=2; SIG_VERIFY=2e-3
RC=R/2          # cluster radius
DELTA_PRED=3    # prediction horizon (steps) used for stability / link look-ahead
L_MAX=60.0; EPS_V=0.1; E_TH=0.2
T0=0.5; BOOT=10
TRUST={'alpha':0.5,'delta':0.5,'eta':0.05,'kappa':0.50,'rho1':0.5,'rho2':0.5,'lam1':0.7,'lam2':0.3}
DT_UPDATE=20    # HSMOA weight-update period (s)
W_OBJ=np.array([1/3,1/3,1/3]); LAM_COV=1.0; LAM_CH=0.3
C_LINK=3.0; C_NODE=2.0; REFRESH=5
PROBE_P=0.2; FLOOD_OBS=5.0; DECAY=0.98
EM_EVERY=10

def p_phy(d): return 1.0/(1.0+np.exp((d-0.90*R)/(0.05*R)))

def elect(pr,allowed,Cm):
    """greedy weighted election: highest priority uncovered node becomes CH, covers nodes within RC"""
    n=len(pr); covered=np.zeros(n,bool); chs=[]
    for c in np.argsort(-pr):
        if covered.all(): break
        if covered[c] or not allowed[c]: continue
        chs.append(c); covered|=Cm[c]
    return chs,covered

class Sim:
    def __init__(self,proto,n,seed,P,Z,pred=None,attack='none',frac_bh=0.15,frac_fl=0.10,tau=0.6,
                 use_pred=True,use_trust=True,use_hsmoa=True,use_pdeh=True,trust=None,collect=False):
        self.proto=proto; self.n=n; self.seed=seed; self.P=P; self.Z=Z; self.pred=pred
        self.tau=tau; self.use_pred=use_pred and pred is not None; self.use_trust=use_trust; self.use_hsmoa=use_hsmoa; self.use_pdeh=use_pdeh
        self.tp=dict(TRUST); self.tp.update(trust or {})
        self.rng=np.random.default_rng(seed*7919+13)
        rng0=np.random.default_rng(seed*104729+7)           # scenario RNG: identical for every protocol
        perm=rng0.permutation(n)
        nb=int(round(frac_bh*n)) if attack in('bh','mixed') else 0
        nf=int(round(frac_fl*n)) if attack in('fl','mixed') else 0
        self.bh=np.zeros(n,bool); self.fl=np.zeros(n,bool)
        self.bh[perm[:nb]]=True; self.fl[perm[nb:nb+nf]]=True
        self.mal=self.bh|self.fl
        honest=perm[nb+nf:]
        fl=[]
        while len(fl)<K_FLOWS:
            s,d=rng0.choice(honest,2,replace=False); fl.append((int(s),int(d)))
        self.flows=fl
        self.state=[{'route':None,'cache':[],'pk':0,'last_ref':-99} for _ in fl]
        self.E=np.full(n,E_INIT)
        self.alpha=np.array([1/3,1/3,1/3])
        self.reset_stats()

    def reset_stats(self):
        n=self.n
        self.sent=0; self.deliv=0; self.delays=[]; self.em_sent=0; self.em_deliv=0; self.em_delays=[]
        self.is_ch=np.zeros(n,bool); self.ch_start=np.zeros(n); self.tenures=[]
        self.conf=np.zeros(4)   # TP,FP,TN,FN
        self.breaks=0; self.ctrl_tx=0.0
        self.Ps=np.zeros((n,n),np.float32); self.Pd=np.zeros((n,n),np.float32)
        self.T=np.full((n,n),T0,np.float32); self.DTm=np.full((n,n),T0,np.float32)
        self.flag=np.zeros(n,bool); self.alpha_hist=[]; self.prevA=None; self.prevD=None

    # ---------------- helpers ----------------
    def stab(self,t,A,Dm):
        """predicted stability S_i (Eq. 20-21) in [0,1]"""
        n=self.n; Z=self.Z
        if self.use_pred:
            pp=self.pred[t,:,DELTA_PRED-1]; pv=(pp-Z[t])/DELTA_PRED
        else:
            pp=Z[t]; pv=(Z[t]-Z[max(t-1,0)])
        Dp=np.linalg.norm(pp[:,None]-pp[None],axis=2)
        Vr=np.linalg.norm(pv[:,None]-pv[None],axis=2)
        LL=np.minimum(np.maximum(R-Dp,0)/np.maximum(Vr,EPS_V),L_MAX)/L_MAX
        deg=A.sum(1)
        S=np.where(deg>0,(LL*A).sum(1)/np.maximum(deg,1),0.0)
        self.LLn=LL
        return S,Dp

    def node_trust(self,A):
        if not self.use_trust: return np.ones(self.n)
        cnt=A.sum(0); Ti=((A*self.T).sum(0))/np.maximum(cnt,1)
        return np.where(cnt>0,Ti,T0)

    def fitness_factory(self,S,Ti,Ei,Dp,t):
        Cm=(self.D<=RC); Cp=(Dp<=RC); allowed=~self.flag; n=self.n
        def f(a):
            al=a/a.sum(); pr=al[0]*S+al[1]*Ti+al[2]*Ei
            chs,_=elect(pr,allowed,Cm)
            if not chs: return 10.0
            Fn=W_OBJ[0]*(1-S[chs])+W_OBJ[1]*(1-Ei[chs])+W_OBJ[2]*(1-Ti[chs])
            cov=Cp[chs].any(0).mean()
            return Fn.mean()+LAM_COV*(1-cov)+LAM_CH*len(chs)/n
        return f

    def hop_stats(self,Dmid,busy,emerg=False):
        """per-hop success prob (after MAC retries) and expected attempts / hop delay"""
        pp=p_phy(Dmid); pc=0.0 if emerg else 1-np.exp(-2.0*busy)
        s=np.clip(pp*(1-pc),1e-4,1.0); ph=1-(1-s)**MAC_TRIES
        att=(1-(1-s)**MAC_TRIES)/s
        if emerg: dly=att*T_AIR_DATA+1e-3
        else: dly=att*(T_AIR_DATA/(1-np.minimum(busy,0.95))+1.5e-4)+5e-4
        return ph,att,dly

    # ---------------- main loop ----------------
    def run(self):
        n=self.n; P=self.P; rng=self.rng; proto=self.proto
        txbits_e=lambda bits,d: bits*(E_ELEC+EPS_AMP*d**2)
        for t in range(T_SIM):
            pos=P[t]; pos1=P[t+1]
            D=np.linalg.norm(pos[:,None]-pos[None],axis=2); D1=np.linalg.norm(pos1[:,None]-pos1[None],axis=2)
            self.D=D; A=(D<=R)&~np.eye(n,dtype=bool); A1=(D1<=R)
            Dmid=0.5*(D+D1); deg=A.sum(1)
            E_res=np.maximum(self.E,0); Ei=E_res/E_INIT
            prop=(proto=='prop')
            if prop:
                S,Dp=self.stab(t,A,D); Ti=self.node_trust(A)
                self.flag=(Ti<self.tau)&(t>=BOOT) if self.use_trust else np.zeros(n,bool)
                if t>=30:
                    f=self.flag; m=self.mal
                    self.conf+=[(f&m).sum(),(f&~m).sum(),(~f&~m).sum(),(~f&m).sum()]
                if t%DT_UPDATE==0:
                    if self.use_hsmoa:
                        fn=self.fitness_factory(S,Ti,Ei,Dp,t); self.alpha,_=hsmoa(fn,rng,x0=self.alpha)
                    else: self.alpha=np.array([1/3,1/3,1/3])
                    self.alpha_hist.append(self.alpha.copy())
                Psi=self.alpha[0]*S+self.alpha[1]*Ti+self.alpha[2]*Ei
            # ---------- routes ----------
            routes=[None]*K_FLOWS; info=[None]*K_FLOWS
            need=[]
            for fi,(s,d) in enumerate(self.flows):
                st=self.state[fi]
                if proto=='gpsr': need.append(fi); continue
                r=st['route']
                if prop and r is not None:
                    # proactive refresh: bad node, predicted break or periodic
                    bad=any(self.flag[x] for x in r[1:-1]) if self.use_trust else False
                    if self.use_pred:
                        pend=self.pred[t,:,0]
                        predbad=any(np.linalg.norm(pend[r[k]]-pend[r[k+1]])>0.97*R for k in range(len(r)-1))
                    else: predbad=False
                    if bad or predbad or (t-st['last_ref']>=REFRESH): need.append(fi)
                    continue
                if r is None: need.append(fi); continue
                if any((not A[r[k],r[k+1]]) for k in range(len(r)-1)): need.append(fi)
            lazy={}
            for fi in need:
                s,d=self.flows[fi]; st=self.state[fi]; old=st['route']
                ev={'lost_first':False,'delay_extra':0.0,'fail':False}
                if proto=='gpsr':
                    path,okp=self.gpsr_path(s,d,A,D)
                    st['route']=path; info[fi]={'lost_first':False,'delay_extra':0.0,'fail':not okp}; routes[fi]=path; continue
                broken=old is not None
                if prop:
                    r2=self.prop_route(s,d,A,D,t,Psi,lazy)
                    st['last_ref']=t
                    if r2 is None:
                        st['route']=None; info[fi]={'lost_first':False,'delay_extra':0.0,'fail':True}; continue
                    changed=(old is None) or (r2!=old)
                    if changed and old is not None and any((not A[old[k],old[k+1]]) for k in range(len(old)-1)): self.breaks+=1
                    if changed:
                        ev['delay_extra']=(2*(len(r2)-1)*(T_AIR_CTRL+1e-3)+0.005) if old is None else 0.0; self._ctrl(len(r2)+int(deg[s]),t,A)
                    st['route']=r2; info[fi]=ev; continue
                # reactive protocols
                if proto=='dsr' and old is not None:
                    alt=[c for c in st['cache'] if all(A[c[k],c[k+1]] for k in range(len(c)-1))]
                    if alt:
                        st['route']=alt[0]; self.breaks+=1; info[fi]={'lost_first':False,'delay_extra':0.0,'fail':False}; continue
                if broken: self.breaks+=1
                res=self.discover(s,d,A,lazy,t,proto)
                if res is None:
                    st['route']=None; info[fi]={'lost_first':False,'delay_extra':0.0,'fail':True}; continue
                path,ddisc=res
                st['route']=path; ev['lost_first']=False; ev['delay_extra']=(ddisc if old is None else 0.0)
                if proto=='dsr': st['cache']=(st['cache']+[path])[-3:]
                info[fi]=ev
            for fi in range(K_FLOWS):
                if routes[fi] is None and info[fi] is None: info[fi]={'lost_first':False,'delay_extra':0.0,'fail':False}
                if proto!='gpsr': routes[fi]=self.state[fi]['route']
            # ---------- offered load -> channel busy ----------
            tx_data=np.zeros(n); tx_ctrl=np.full(n,1.0 if proto!='dsr' else 0.0)
            if prop: tx_ctrl+=1.0/EM_EVERY*0+0.5      # trust-report / cluster-maintenance messages
            tx_flood=np.zeros(n)
            if self.fl.any():
                fa=np.where(self.fl)[0]
                if proto in('aodv','dsr','saodv') or (prop and not self.use_trust):
                    A2=(A.astype(np.int8)@A.astype(np.int8)>0)|A|np.eye(n,dtype=bool)
                    reach=A2[:,fa].sum(1); tx_flood=FLOOD_RATE*reach.astype(float)
                elif prop:
                    A2=(A.astype(np.int8)@A.astype(np.int8)>0)|A|np.eye(n,dtype=bool)
                    live=fa[~self.flag[fa]]
                    reach=A2[:,live].sum(1) if len(live) else np.zeros(n); tx_flood=FLOOD_RATE*reach.astype(float)
                    tx_flood[fa]=np.maximum(tx_flood[fa],FLOOD_RATE)
                else: tx_flood[fa]=FLOOD_RATE
            for fi in range(K_FLOWS):
                r=routes[fi]
                if r is None: continue
                for k in range(len(r)-1): tx_data[r[k]]+=PKT_RATE
            eq=(A|np.eye(n,dtype=bool)).astype(float)
            busy=np.minimum(eq@(tx_data*T_AIR_DATA+(tx_ctrl+tx_flood)*T_AIR_CTRL),0.95)
            # ---------- send packets ----------
            e_tx=np.zeros(n); e_rx=np.zeros(n)
            for fi,(s,d) in enumerate(self.flows):
                st=self.state[fi]; r=routes[fi]; inf=info[fi]
                npk=PKT_RATE; t_send=np.arange(npk)/npk
                emerg=np.array([(st['pk']+j)%EM_EVERY==0 for j in range(npk)]); st['pk']+=npk
                self.sent+=npk; self.em_sent+=int(emerg.sum())
                if r is None or inf.get('fail',False):
                    continue
                L=len(r)-1; r=np.array(r)
                if proto=='dsr': pbits=(PKT_BYTES+4*L)*8
                else: pbits=PKT_BYTES*8
                dm=Dmid[r[:-1],r[1:]]; bz=busy[r[:-1]]
                ph,att,dly=self.hop_stats(dm,bz)
                if self.use_pdeh and proto=='prop': phe,atte,dlye=self.hop_stats(dm,bz,emerg=True)
                else: phe,atte,dlye=ph,att,dly
                # mid-step link breaks (true geometry)
                d0=D[r[:-1],r[1:]]; d1=D1[r[:-1],r[1:]]
                tb=np.full(L,np.inf)
                brk=(d1>R)&(d0<=R)
                tb[brk]=(R-d0[brk])/np.maximum(d1[brk]-d0[brk],1e-9)
                tbreak=tb.min() if (L and proto!='gpsr') else np.inf
                att_on=self.bh[r[1:]]        # attacker at receiving end (intermediate or diverted sink)
                U=rng.random((npk,L)); W_REP=0.1
                for j in range(npk):
                    p_use=phe if emerg[j] else ph
                    ok=U[j]<p_use
                    if np.isfinite(tbreak) and t_send[j]>=tbreak+W_REP: ok[brk]=True        # repaired route
                    if att_on.any(): ok[int(np.argmax(att_on)):]=False
                    delivered=bool(ok.all())
                    if np.isfinite(tbreak) and tbreak<=t_send[j]<tbreak+W_REP: delivered=False
                    if delivered:
                        dd=(dlye if emerg[j] else dly)
                        delay=float((dd*rng.gamma(4,0.25,L)).sum())+inf.get('delay_extra',0.0)
                        self.deliv+=1; self.delays.append(delay)
                        if emerg[j]: self.em_deliv+=1; self.em_delays.append(delay)
                # expected energy per step
                reach=np.concatenate([[1.0],np.cumprod(ph)])[:L]
                cut=np.where(att_on)[0]
                if len(cut): reach[cut[0]+1:]=0
                att_n=npk*reach*att
                np.add.at(e_tx,r[:-1],att_n*txbits_e(pbits,dm))
                np.add.at(e_rx,r[1:],npk*reach*ph*pbits*E_ELEC)
                if prop and self.use_trust: self._observe(r,reach*npk,ph,A)
            # ---------- control energy ----------
            hello_bits=HELLO_BYTES*8
            ctrl_rate=tx_ctrl+tx_flood
            e_tx+=ctrl_rate*hello_bits*(E_ELEC+EPS_AMP*R**2)
            e_rx+=(A.astype(float)@ctrl_rate)*hello_bits*E_ELEC
            if prop and self.use_trust: self._trust_step(t,A,D,E_res,Dp)
            self.E-=e_tx+e_rx+getattr(self,'_pend',np.zeros(n)); self._pend=np.zeros(n)
            # ---------- clustering overlay ----------
            self._cluster(t,A,D,(Psi if prop else None),Ei)
        # close open tenures
        for c in np.where(self.is_ch)[0]: self.tenures.append(T_SIM-self.ch_start[c])
        return self.results()

    # ---------------- sub-routines ----------------
    def _ctrl(self,ntx,t,A):
        """extra control energy for a route computation (charged on random neighbourhood approximated uniformly)"""
        n=self.n; hb=CTRL_BYTES*8
        if not hasattr(self,'_pend'): self._pend=np.zeros(n)
        who=self.rng.choice(n,min(ntx,n),replace=False)
        self._pend[who]+=hb*(E_ELEC+EPS_AMP*R**2)
        self._pend+=(A[:,who].sum(1))*hb*E_ELEC
        self.ctrl_tx+=ntx

    def discover(self,s,d,A,lazy,t,proto):
        n=self.n
        if 'csr' not in lazy:
            W=np.where(A,1.0+1e-3*self.rng.random((n,n)),0.0); lazy['csr']=csr_matrix(W)
        dist,pred=dijkstra(lazy['csr'],indices=s,return_predecessors=True)
        hd=np.round(dist).astype(float); hd[~np.isfinite(dist)]=np.inf
        hs=np.floor(np.where(np.isfinite(dist),dist,np.inf)+0.5)
        hops_d=hs[d]
        sig=(CTRL_BYTES+SIG_BYTES)/CTRL_BYTES if proto=='saodv' else 1.0
        # RREQ flood cost
        h=hops_d if np.isfinite(hops_d) else hs[np.isfinite(hs)].max()
        nflood=int((hs<=h).sum()); self._ctrl(int(nflood*sig),t,A)
        if not np.isfinite(hops_d): return None
        target=d
        if proto in('aodv','dsr') and self.bh.any():
            ba=np.where(self.bh&np.isfinite(hs)&(hs<=hops_d))[0]
            if len(ba) and self.rng.random()<P_WIN: target=int(ba[np.argmin(hs[ba])])
        path=[target]
        while path[-1]!=s:
            path.append(int(pred[path[-1]]))
        path=path[::-1]
        hh=len(path)-1
        ddisc=2*hh*(T_AIR_CTRL+1e-3+self.rng.uniform(0,0.01))+(2*hh*SIG_VERIFY if proto=='saodv' else 0.0)
        return path,ddisc

    def gpsr_path(self,s,d,A,D):
        n=self.n; Ap=self.prevA if self.prevA is not None else A; Dp=self.prevD if self.prevD is not None else D
        cur=s; path=[s]; seen={s}
        for _ in range(30):
            if cur==d: return path,True
            nb=np.where(Ap[cur])[0]
            if len(nb)==0: return path,False
            if Ap[cur,d]: nxt=d
            else:
                att=nb[self.bh[nb]]
                if len(att): nxt=int(att[0])                      # attacker advertises the destination position
                else:
                    cand=nb[Dp[nb,d]<Dp[cur,d]]
                    if len(cand)==0:
                        if self.rng.random()<0.5: return path,False      # perimeter mode fails
                        cand=nb[~np.isin(nb,list(seen))]
                        if len(cand)==0: return path,False
                        nxt=int(cand[np.argmin(Dp[cand,d])])
                    else: nxt=int(cand[np.argmin(Dp[cand,d])])
            if nxt in seen: return path,False
            path.append(nxt); seen.add(nxt); cur=nxt
            if self.bh[cur]: return path,True               # packets die at the attacker (handled by caller)
        return path,False

    def prop_route(self,s,d,A,D,t,Psi,lazy):
        n=self.n
        key='pw'
        allowed=A.copy()
        if self.use_pred:
            pend=self.pred[t,:,0]; Dpe=np.linalg.norm(pend[:,None]-pend[None],axis=2); allowed&=(Dpe<=0.97*R)
        if self.use_trust:
            bad=self.flag.copy(); bad[s]=False; bad[d]=False; allowed&=~bad[None,:]
        allowed&=(self.E>0)[None,:]
        W=np.where(allowed,1.0+C_LINK*(1-self.LLn)+C_NODE*(1-Psi)[None,:],0.0)
        dist,pred=dijkstra(csr_matrix(W),indices=s,return_predecessors=True)
        if not np.isfinite(dist[d]): return None
        path=[d]
        while path[-1]!=s: path.append(int(pred[path[-1]]))
        return path[::-1]

    def _observe(self,r,reach,ph,A):
        """watchdog observations on a relayed route: sender and common neighbours observe the relay"""
        for k in range(len(r)-2):
            x,y=r[k],r[k+1]
            obs=np.where(A[x]&A[y])[0].tolist()+[x]
            n_rec=reach[k]*ph[k]               # packets that reached y
            if self.bh[y]: self.Pd[obs,y]+=n_rec
            else: self.Ps[obs,y]+=n_rec

    def _trust_step(self,t,A,D,E_res,Dp):
        n=self.n; tp=self.tp
        # active probing of one neighbour per probing node
        who=np.where(self.rng.random(n)<PROBE_P)[0]
        for x in who:
            nb=np.where(A[x])[0]
            if len(nb)==0: continue
            y=int(self.rng.choice(nb)); z=np.where(A[y])[0]; z=z[z!=x]
            if len(z)==0: continue
            obs=[x,int(self.rng.choice(z))]
            if self.bh[y]: self.Pd[obs,y]+=1.0
            else: self.Ps[obs,y]+=1.0
            self._pend[[x,y]]+=CTRL_BYTES*8*(E_ELEC*2+EPS_AMP*D[x,y]**2) if hasattr(self,'_pend') else 0
        # control-rate anomaly observed by all neighbours of a flooding attacker
        for a in np.where(self.fl)[0]:
            nb=np.where(A[a])[0]; self.Pd[nb,a]+=FLOOD_OBS
        self.Ps*=DECAY; self.Pd*=DECAY
        Pt=self.Ps+self.Pd
        DT=np.where(Pt>1.0,tp['alpha']*self.Ps/np.maximum(Pt,1e-6)+(1-tp['alpha'])*(1-self.Pd/np.maximum(Pt,1e-6)),self.T)
        self.DTm=DT.astype(np.float32)
        Af=A.astype(np.float32); W=Af*self.T
        num=W@(Af*self.DTm); den=W@Af
        IDT=np.where(den>1e-6,num/np.maximum(den,1e-6),DT)
        d_now=D; ref=Dp if self.use_pred else (self.prevD if self.prevD is not None else D); pls=np.exp(-np.abs(ref-d_now)/R).astype(np.float32)
        Rw=tp['rho1']*np.exp(-((E_INIT-E_res)/E_INIT)[None,:])+tp['rho2']*pls
        Dw=tp['lam1']*self.Pd/np.maximum(Pt,1e-6)*(Pt>1.0)+tp['lam2']*(1-pls)
        Tn=np.clip(tp['delta']*DT+(1-tp['delta'])*IDT+tp['eta']*Rw-tp['kappa']*Dw,0,1)
        self.T=np.where(A,Tn,self.T).astype(np.float32)
        self.prevA=A; self.prevD=D

    def _cluster(self,t,A,D,Psi,Ei):
        n=self.n; Cm=(D<=RC)
        valid=np.ones(n,bool)
        if Psi is not None:
            valid=~self.flag
            prio=Psi+0.05*self.is_ch
        else: prio=-np.arange(n,dtype=float)        # lowest-ID clustering (baselines' overlay)
        if not hasattr(self,'M0'): self.M0=np.zeros((n,n),bool)
        chs=np.where(self.is_ch)[0]
        keep=[]
        for c in chs[np.argsort(-prio[chs])]:
            if not valid[c] or Ei[c]<E_TH: continue
            m0=self.M0[c]
            if (Cm[c]&m0).sum()<0.5*max(m0.sum(),1): continue     # cluster expired: <50 % of original members left
            if any(Cm[c,k] for k in keep): continue                # contention with a better CH
            keep.append(c)
        newch=np.zeros(n,bool); keep=np.array(keep,int); newch[keep]=True
        for c in chs:
            if not newch[c]: self.tenures.append(t-self.ch_start[c])
        covered=Cm[keep].any(0) if len(keep) else np.zeros(n,bool)
        covered|=newch
        order=np.argsort(-prio)
        if len(chs):   # nodes whose cluster just expired may not immediately re-found a cluster in the same step
            order=[c for c in order if c not in set(chs[~newch[chs]].tolist())]+[c for c in order if c in set(chs[~newch[chs]].tolist())]
        for c in order:
            if covered.all(): break
            if covered[c] or not valid[c]: continue
            newch[c]=True; self.ch_start[c]=t; self.M0[c]=Cm[c]; covered|=Cm[c]
        self.is_ch=newch
        if self.proto!='prop': self.prevA=A; self.prevD=D

    def results(self):
        n=self.n; used=E_INIT-np.maximum(self.E,0)
        tp,fp,tn,fn=self.conf
        r={'PDR':100*self.deliv/max(self.sent,1),'delay_ms':1e3*float(np.mean(self.delays)) if self.delays else np.nan,
           'throughput_kbps':self.deliv*PKT_BYTES*8/T_SIM/1e3,'energy_J':float(used.mean()),
           'cluster_life_s':float(np.mean(self.tenures)) if self.tenures else np.nan,
           'em_PDR':100*self.em_deliv/max(self.em_sent,1),'em_delay_ms':1e3*float(np.mean(self.em_delays)) if self.em_delays else np.nan,
           'breaks':self.breaks}
        if self.proto=='prop':
            r.update({'TP':tp,'FP':fp,'TN':tn,'FN':fn,
                      'FPR':100*fp/max(fp+tn,1),'FNR':100*fn/max(fn+tp,1) if (fn+tp)>0 else np.nan,
                      'det_acc':100*(tp+tn)/max(tp+tn+fp+fn,1)})
        return r

def predict_all(net,P,Z):
    """BiLSTM predictions of absolute positions t+1..t+HOR for every node and time step: [T+1,n,HOR,2]"""
    T1,n,_=Z.shape; F=features(Z)
    pred=np.repeat(Z[:,:,None,:],HOR,axis=2).copy()
    ts=np.arange(WIN,T1)
    X=np.stack([F[t-WIN+1:t+1].transpose(1,0,2) for t in ts]).reshape(-1,WIN,5)
    out=net.predict(X.astype(np.float32)).reshape(len(ts),n,HOR,2)*SCALE
    pred[ts]=Z[ts][:,:,None,:]+out
    return pred

def load_net():
    net=nnmod.Net(5,32,HOR*2,True,0); d=np.load('bilstm_final.npz')
    for k,v in net.params().items(): v[...]=d[k]
    return net
