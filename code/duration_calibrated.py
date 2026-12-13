"""Duration associations: nested crossed subject/geometry prediction, retrospective fold-centered outcomes.
All supervised transforms fit on training observations. Not an online reaction-time forecast.
"""
from secondary import ROOT,OUT,T,load,axis,V,P,infer
from duration_prediction import geom,demean
import numpy as np,pandas as pd
from scipy import stats
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
W=[('base','stim',-600,-300),('early','stim',100,400),('middle','stim',400,700),('late','resp',-400,-100)]
ix=[np.array([axis.index((typ,k)) for k in range(a,b,50)]) for _,typ,a,b in W]
def read(rtmin):
    tt=[]; zz={k:[] for k in ['csd','car']};uu=[];gg=[]
    for s in sorted(T.subject.unique()):
        t,A=load(s);v=A['valid'][:,np.concatenate(ix)].all(1)&(t.rt_eeg_ms.to_numpy()>=rtmin)&(t.correct.to_numpy()==1)
        for q in ix:
            ii=np.where(v)[0];v[ii]&=(A['vmax'][ii][:,q].max(1)-A['vmin'][ii][:,q].min(1)).max(1)<=150
        t=t.loc[v].reset_index(drop=True);n=len(t)
        if n<40:continue
        for mode in zz:
            Z=np.stack([A[mode][v][:,j].reshape(n,3,2,-1).mean(2) for j in ix],axis=1).astype(float);scale=np.sqrt(np.mean(np.var(Z[:,0],axis=(0,1),ddof=1)));Z/=max(scale,1e-8);zz[mode].append(Z.reshape(n,4,-1))
        U=np.stack([A['aux'][v][:,j].reshape(n,3,2,-1).mean(2)[:,:,[0,1,4,5]] for j in ix],axis=1).astype(float).reshape(n,4,-1)
        U=(U-U[:,0].mean(0))/np.maximum(U[:,0].std(0),1e-5);uu.append(U)
        gg.append(np.array([(V.index(a)+P.index(b))%4 for a,b in zip(t['view'],t.posture)]));tt.append(t)
    t=pd.concat(tt,ignore_index=True);return t,{k:np.concatenate(z) for k,z in zz.items()},np.concatenate(uu),np.concatenate(gg)
def rr(x,y,lam):
    gram=x.T@x;gram.flat[::len(gram)+1]+=lam*len(x);return solve(gram,x.T@y,assume_a='pos',check_finite=False)
def model(X,Z,U,Y,tr,te,aux):
    b=X if not aux else np.c_[X,U];bs=b[tr].std(0);active=bs>1e-5;b=b[:,active]/bs[active];sd=Z[tr].std(0);active=sd>1e-5;z=Z[:,active]/sd[active]
    B=rr(b[tr],Y[tr],.05);pt=b[te]@B;res=Y[tr]-b[tr]@B
    R=rr(b[tr],z[tr],.05);ztr=z[tr]-b[tr]@R;zte=z[te]-b[te]@R
    C=np.column_stack([rr(ztr,res,l) for l in [.1,.5,2.]])
    return pt,zte@C

def run(data,mode,aux,rtmin):
    t,Z,U,G=data;S=t.subject.to_numpy();z=Z[mode];keep=np.isfinite(z).all(axis=(1,2));
    if aux:keep&=np.isfinite(U).all(axis=(1,2))
    t=t.loc[keep].reset_index(drop=True);S=S[keep];G=G[keep];z=z[keep];u=U[keep];sub=np.unique(S);N=len(S);grp=np.array([s+'_'+str(g) for s,g in zip(S,G)])
    X=demean(geom(t),grp);Y=demean(np.log(t.rt_eeg_ms.to_numpy()),grp);z=demean(z,grp);u=demean(u,grp)
    pred=np.full((N,len(W),3),np.nan);calrows=[]
    for s in sub:
      other=np.array([x for x in sub if x!=s]);rng=np.random.default_rng(7401+int(s[-4:]));other=rng.permutation(other);ssplit=np.array_split(other,3)
      for g in range(4):
        tr=(S!=s)&(G!=g);te=(S==s)&(G==g)
        if not te.any():continue
        gs=[k for k in range(4) if k!=g]
        for j,(w,*_) in enumerate(W):
            ys=[];ps=[]
            for si,gi in zip(ssplit,gs):
                it=tr&~np.isin(S,si)&(G!=gi);iv=tr&np.isin(S,si)&(G==gi)
                if not iv.any() or it.sum()<100:continue
                p0,p1=model(X,z[:,j],u[:,j],Y,it,iv,aux);ys.append(Y[iv]-p0);ps.append(p1)
            ys=np.concatenate(ys);ps=np.concatenate(ps);sc=np.clip((ps*ys[:,None]).sum(0)/np.maximum((ps**2).sum(0),1e-9),0,2)
            err=((ys[:,None]-ps*sc)**2).mean(0);k=int(err.argmin());p0,p1=model(X,z[:,j],u[:,j],Y,tr,te,aux)
            pred[te,j,0]=p0;pred[te,j,1]=p0+sc[k]*p1[:,k];pred[te,j,2]=sc[k]*p1[:,k]
            calrows.append(dict(mode=mode,aux=aux,rtmin=rtmin,subject=s,fold=g,window=w,scale=sc[k],ridge=[.1,.5,2.][k]))
    assert np.isfinite(pred).all();rows=[]
    for s in sub:
        ii=S==s;y=Y[ii];p=pred[ii]
        for j,(w,*_) in enumerate(W):
            l0=np.mean((y-p[:,j,0])**2);l=np.mean((y-p[:,j,1])**2);r=stats.spearmanr(y-p[:,j,0],p[:,j,2]).statistic if p[:,j,2].std()>1e-10 else 0.
            rows.append(dict(mode=mode,aux=aux,rtmin=rtmin,subject=s,n=int(ii.sum()),window=w,mse_base=l0,mse_full=l,gain=100*(1-l/l0),correlation=r))
    return rows,calrows
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for rtmin,mode,stem in [(800,'csd','duration_calibrated_aux800'),(800,'car','duration_calibrated_car_aux800'),(1100,'csd','duration_calibrated_csd_aux1100')]:
            data=read(rtmin)
            r,c=run(data,mode,True,rtmin)
            pd.DataFrame(r).to_csv(OUT/(stem+'_participants.csv'),index=False)
            pd.DataFrame(c).to_csv(OUT/(stem+'_inner.csv'),index=False)
            print(rtmin,mode,'complete',flush=True)
