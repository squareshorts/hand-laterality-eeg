"""Synthetic illustration, not physiological evidence or a calibrated EEG generator."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

def simulate(seed=20261212):
    rng=np.random.default_rng(seed);subjects=20;trials=120;ch=24;S=np.repeat(np.arange(subjects),trials);G=np.tile(np.repeat(np.arange(4),trials//4),subjects);n=len(S)
    rt=rng.uniform(.8,1.275,n);Y=np.log(rt);q=np.array([-.35,-.25,-.15]);u=rng.normal(size=ch);u/=np.linalg.norm(u);v=rng.normal(size=ch);v-=u*np.dot(u,v);v/=np.linalg.norm(v)
    def waveform(t):return 3*np.exp(-((t-.55)/.24)**2)-2*np.exp(-((t-.95)/.26)**2)
    donor_t=np.arange(.375,1.201,.05);template=np.empty((subjects,len(donor_t),ch));gain=np.empty(subjects)
    for s in range(subjects):
        gain[s]=rng.uniform(.8,1.2);template[s]=gain[s]*waveform(donor_t)[:,None]*u+ rng.normal(0,.55,(60,len(donor_t),ch)).mean(0)
    onset=gain[S,None,None]*waveform(rt[:,None]+q[None,:])[:,:,None]*u
    stim=np.array([np.stack([np.interp(rt[i]+q,donor_t,template[S[i],:,j]) for j in range(ch)],axis=1) for i in range(n)])
    noise=rng.normal(0,.55,(n,3,ch));response=np.broadcast_to(((Y-Y.mean())*10)[:,None,None]*v,(n,3,ch));rows=[]
    # Fold-centered X and Y for retrospective evaluation, just as in empirical models.
    def center(x):
        x=x.copy()
        for s in range(subjects):
            for g in range(4):
                sel=(S==s)&(G==g);x[sel]-=x[sel].mean(axis=0)
        return x
    y=center(Y)
    for kind,X in [('noise_only',noise),('onset_only',onset+noise),('onset_and_duration',onset+response+noise)]:
        for mode,X0 in [('observed',X),('residual',X if kind=='noise_only' else X-stim)]:
            x=center(X0.reshape(n,-1));pred=np.zeros(n)
            for s in range(subjects):
                for g in range(4):
                    tr=(S!=s)&(G!=g);te=(S==s)&(G==g);a=x[tr];b=a.T@a;b.flat[::len(b)+1]+=.1*len(a);pred[te]=x[te]@solve(b,a.T@y[tr],assume_a='pos')
            scores=[]
            for s in range(subjects):
                i=S==s;scores.append(100*(1-np.mean((y[i]-pred[i])**2)/np.mean(y[i]**2)))
            rows.append(dict(scenario=kind,representation=mode,n=subjects,trials=n,mean_gain=np.mean(scores),sd=np.std(scores,ddof=1)))
    return pd.DataFrame(rows)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        d=simulate();d.to_csv(a.out/'simulation_summary.csv',index=False);print(d.to_string(index=False))
