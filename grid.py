import sys,json,itertools,time,os; sys.path.insert(0,'.')
import numpy as np
from sim import *
from mobility import rwp_trace,measure
net=load_net(); out='grid.jsonl'
done=set()
if os.path.exists(out): done={json.loads(l)['key'] for l in open(out)}
combos=list(itertools.product([0.5,0.7],[0.05,0.10],[0.3,0.5]))
scen=[('bh',900),('bh',901),('fl',900),('none',900)]
t0=time.time(); cache={}
for (de,et,ka) in combos:
    for att,seed in scen:
        key='%s|%s|%s|%s|%d'%(de,et,ka,att,seed)
        if key in done: continue
        if time.time()-t0>235: sys.exit(0)
        if seed not in cache:
            P=rwp_trace(100,T_SIM,seed); Z=measure(P,seed); cache[seed]=(P,Z,predict_all(net,P,Z))
        P,Z,pred=cache[seed]
        r=Sim('prop',100,seed,P,Z,pred,attack=att,trust={'delta':de,'eta':et,'kappa':ka}).run()
        rec={'key':key,'de':de,'et':et,'ka':ka,'att':att,'seed':seed,'acc':r['det_acc'],'FPR':r['FPR'],'FNR':r['FNR'],'PDR':r['PDR']}
        open(out,'a').write(json.dumps(rec)+'\n')
print('finished')
