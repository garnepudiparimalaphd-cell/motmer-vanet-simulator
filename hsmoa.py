"""Hybrid Stellar-Mayfly Optimisation Algorithm (HSMOA) used to tune the CH-selection weights (a1,a2,a3)."""
import numpy as np
P_POP=8; T_MAX=10; A1,A2,A3=1.0,1.5,1.5; NU=1.0; CHI=0.1; GAMMA0=1.0; LB=0.05; UB=1.0
def hsmoa(f,rng,x0=None,P=P_POP,T=T_MAX,dim=3):
    H=rng.uniform(LB,UB,(P,dim))
    if x0 is not None: H[0]=x0
    fit=np.array([f(h) for h in H]); V=np.zeros_like(H)
    pb=H.copy(); pbf=fit.copy(); g=int(np.argmin(fit)); gb=H[g].copy(); gbf=fit[g]
    half=P//2
    for t in range(T):
        frac=t/T; w=1.0+(1.0-frac); S=1.0-frac; gam=GAMMA0*(1.0-frac)
        # stellar oscillation exploration (Eq. 26)
        Hs=np.empty_like(H)
        for i in range(P):
            R1,R2,R3=rng.random(3)
            Hs[i]=gb-R1*R2*(w*S*R1-S)*(H[i]-abs(R1*np.sin(R2))*R3*gb)
        Hs=np.clip(Hs,LB,UB); fs=np.array([f(h) for h in Hs])
        better=fs<fit; H[better]=Hs[better]; fit[better]=fs[better]
        elite=Hs[int(np.argmin(fs))]
        # mayfly exploitation: males (Eq. 27-28), females (Eq. 29)
        order=np.argsort(fit); males=order[:half]; females=order[half:2*half]
        for m in males:
            Ep=np.linalg.norm(H[m]-pb[m]); Eg=np.linalg.norm(H[m]-gb)
            V[m]=A1*np.exp(-NU*Ep**2)*(pb[m]-H[m])+A2*np.exp(-NU*Eg**2)*(gb-H[m])+gam*(elite-H[m])
            H[m]=np.clip(H[m]+V[m],LB,UB)
        for k,fm in enumerate(females):
            mm=males[k]; Emf=np.linalg.norm(H[mm]-H[fm])
            if f(H[fm])>f(H[mm]): V[fm]=V[fm]+A3*np.exp(-NU*Emf**2)*(H[mm]-H[fm])
            else: V[fm]=V[fm]+CHI*rng.uniform(-1,1,dim)
            H[fm]=np.clip(H[fm]+V[fm],LB,UB)
        fit=np.array([f(h) for h in H])
        # mating (Eq. 30-31): best male x best female, offspring replace the two worst
        phi=rng.random(); bm=males[0]; bf=females[0]
        off=np.clip(np.array([phi*H[bm]+(1-phi)*H[bf],phi*H[bf]+(1-phi)*H[bm]]),LB,UB); fo=np.array([f(h) for h in off])
        worst=np.argsort(fit)[-2:]; H[worst]=off; fit[worst]=fo
        imp=fit<pbf; pb[imp]=H[imp]; pbf[imp]=fit[imp]
        g=int(np.argmin(pbf))
        if pbf[g]<gbf: gb=pb[g].copy(); gbf=pbf[g]
    return gb/gb.sum(),gbf
