from pathlib import Path
import argparse,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits

def infer(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x);rng=np.random.default_rng(20261212);bs=x[rng.integers(0,n,(20000,n))].mean(1);obs=abs(x.sum());ct=0
    for start in range(0,2**n,32768):
        bits=(np.arange(start,min(start+32768,2**n),dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1;ct+=np.sum(np.abs((bits.astype(float)*2-1)@x)>=obs-1e-12)
    return n,x.mean(),*np.quantile(bs,[.025,.975]),ct/2**n

def summarize(root):
    r=[]
    for fname in ['duration_calibrated_aux800_participants.csv','duration_calibrated_car_aux800_participants.csv','duration_calibrated_csd_aux1100_participants.csv']:
        d=pd.read_csv(root/fname)
        for (mode,aux,rtmin),g in d.groupby(['mode','aux','rtmin']):
            for metric in ['gain','correlation']:
                p=g.pivot(index='subject',columns='window',values=metric);tests={k:p[k] for k in p.columns};tests.update({k+'-base':p[k]-p['base'] for k in ['early','middle','late']});tests['late-early']=p['late']-p['early']
                for win,x in tests.items():
                    n,m,lo,hi,pv=infer(x);r.append(dict(mode=mode,rtmin=rtmin,window=win,metric=metric,n=n,trials=g[g.window=='base'].n.sum(),mean=m,lo=lo,hi=hi,p=pv))
    pd.DataFrame(r).to_csv(root/'duration_calibrated_summary.csv',index=False)
    d=pd.read_csv(root/'duration_template_participants.csv');r=[]
    for mode,g in d.groupby('mode'):
        for metric in ['gain','correlation']:
            p=g.pivot(index='subject',columns='window',values=metric);tests={k:p[k] for k in p.columns};tests['actual-residual']=p.actual-p.residual
            for win,x in tests.items():
                n,m,lo,hi,pv=infer(x);r.append(dict(mode=mode,window=win,metric=metric,n=n,trials=g[g.window=='actual'].n.sum(),mean=m,lo=lo,hi=hi,p=pv))
    pd.DataFrame(r).to_csv(root/'duration_template_summary.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    with threadpool_limits(limits=1):summarize(a.root)
