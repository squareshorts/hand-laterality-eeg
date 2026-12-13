"""Exploratory RT association. Crossed held-participant / held-geometry folds.
Response-locked estimates are retrospective associations, never online RT forecasts.
"""
from secondary import ROOT,OUT,T,load,axis,chs,V,P,post,infer,balance
import pandas as pd,numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import hashlib,json
from pathlib import Path
W=[('base','stim',-600,-300),('early','stim',100,400),('late','resp',-400,-100)]
ix=[np.array([axis.index((typ,k)) for k in range(a,b,50)]) for _,typ,a,b in W]
def features(t,A,mode,rtmin=800):
    v=A['valid'][:,np.concatenate(ix)].all(1)&(t.rt_eeg_ms.to_numpy()>=rtmin)&(t.correct.to_numpy()==1)
    for q in ix:
        ii=np.where(v)[0];v[ii]&=(A['vmax'][ii][:,q].max(1)-A['vmin'][ii][:,q].min(1)).max(1)<=150
    t=t.loc[v].reset_index(drop=True);z=A[mode][v].astype(float);u=A['aux'][v].astype(float)
    if len(t)<40:return None
    Z=np.stack([z[:,j].reshape(len(t),3,2,-1).mean(2) for j in ix],axis=1)
    # only baseline scaling for EEG; same normalization across task windows.
    scale=np.sqrt(np.mean(np.var(Z[:,0],axis=(0,1),ddof=1)));Z/=max(scale,1e-8)
    # EOG/EMG common channels required; auxiliary availability is matched by participant.
    U=np.stack([u[:,j].reshape(len(t),3,2,-1).mean(2) for j in ix],axis=1)
    g=np.array([(V.index(a)+P.index(b))%4 for a,b in zip(t['view'],t.posture)])
    return t,Z.reshape(len(t),3,-1),U.reshape(len(t),3,3,6),g

def geom(t):
    # categorical angle, hand, view, posture and additive interactions with hand / angle.
    a=pd.get_dummies(pd.Categorical(t.angle,categories=list(range(0,360,60))),dtype=float).to_numpy()[:,1:];h=(t.hand=='Direita').to_numpy()[:,None].astype(float)
    v=pd.get_dummies(pd.Categorical(t['view'],categories=V),dtype=float).to_numpy()[:,1:];p=pd.get_dummies(pd.Categorical(t.posture,categories=P),dtype=float).to_numpy()[:,1:];b=pd.get_dummies(pd.Categorical(t.block,categories=[1,2,3]),dtype=float).to_numpy()[:,1:];o=((t.trial.to_numpy()-1)%96)/96
    return np.c_[h,a,v,p,b,o,(a[:,:,None]*v[:,None,:]).reshape(len(t),-1),(a[:,:,None]*p[:,None,:]).reshape(len(t),-1),a*h,v*h,p*h]

def demean(x,sub):
    out=x.copy()
    for s in np.unique(sub):out[sub==s]-=out[sub==s].mean(axis=0)
    return out

def run(mode,aux,rtmin):
    tt=[];zz=[];uu=[];gg=[]
    # Common auxiliary channels: first 2 EOG and both forearm EMG log RMS; all finite throughout the windows.
    aux_ix=[0,1,4,5]
    for s in sorted(T.subject.unique()):
        t,A=load(s);res=features(t,A,mode,rtmin)
        if res is None:continue
        t,z,u,g=res;u=u[:,:,:,aux_ix].reshape(len(t),3,-1)
        if aux and not np.isfinite(u).all():continue
        if aux:
            m=u[:,0].mean(0);sd=u[:,0].std(0);u=(u-m)/np.maximum(sd,1e-5)
        tt.append(t);zz.append(z);uu.append(u);gg.append(g)
    t=pd.concat(tt,ignore_index=True);Z=np.concatenate(zz);U=np.concatenate(uu);G=np.concatenate(gg);S=t.subject.to_numpy();X=geom(t);Y=np.log(t.rt_eeg_ms.to_numpy());n=len(Y)
    pred=np.full((n,3,3),np.nan)
    for s in np.unique(S):
      for g in range(4):
        tr=(S!=s)&(G!=g);te=(S==s)&(G==g)
        if not te.any():continue
        # Center within training participants only. Test outcome centering is for evaluation, not fitting.
        yt=demean(Y[tr],S[tr]);xt=demean(X[tr],S[tr]);
        # Use original feature origin in test; evaluation removes constant per held subject, not per fold.
        # training demeaned features; all test features centered within subject across retained trials, without outcomes.
        xte=demean(X[te],S[te]); # centering by fold for comparable offsets (all models evaluated within geometry fold)
        for j in range(3):
            a=demean(Z[tr,j],S[tr]);ate=demean(Z[te,j],S[te]);
            base=xt;bt=xte
            if aux:
                u=demean(U[tr,j],S[tr]);ut=demean(U[te,j],S[te]);base=np.c_[xt,u];bt=np.c_[xte,ut]
            bs=StandardScaler().fit(base);base=bs.transform(base);bt=bs.transform(bt);xs=StandardScaler().fit(a);a=xs.transform(a);ate=xs.transform(ate)
            # Separate ridge penalty blocks: geometry/aux baseline and EEG residual fitted against residual target.
            b=Ridge(alpha=.05*len(yt),fit_intercept=False).fit(base,yt);pb=b.predict(bt);rr=yt-b.predict(base)
            # Remove predictable nuisance component from EEG in training, apply to test.
            rz=Ridge(alpha=.05*len(yt),fit_intercept=False).fit(base,a);a=a-rz.predict(base);ate=ate-rz.predict(bt)
            em=Ridge(alpha=.5*len(yt),fit_intercept=False).fit(a,rr)
            pred[te,j,0]=pb;pred[te,j,1]=pb+em.predict(ate);pred[te,j,2]=em.predict(ate)
    assert np.isfinite(pred).all()
    rows=[]
    # Center measured RT and predictions within each held subject x held geometry fold; tests variation within folds.
    for s in np.unique(S):
        ii=S==s; y=demean(Y[ii],G[ii]); ps=demean(pred[ii],G[ii]);
        for j,(w,*_) in enumerate(W):
            l0=np.mean((y-ps[:,j,0])**2);l=np.mean((y-ps[:,j,1])**2);rows.append(dict(mode=mode,aux=aux,rtmin=rtmin,subject=s,n=int(ii.sum()),window=w,mse_base=l0,mse_full=l,gain=100*(1-l/l0),correlation=stats.spearmanr(y-ps[:,j,0],ps[:,j,2]).statistic))
    return rows
if __name__=='__main__':
 with threadpool_limits(limits=1):
    rows=[]
    for mode in ['csd','car']:
      for aux in [False,True]:
        rows.extend(run(mode,aux,800));print(mode,aux,flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/'duration_prediction_participants.csv',index=False);r=[]
    for (mode,aux,rtmin,win),g in d.groupby(['mode','aux','rtmin','window']):
      for metric in ['gain','correlation']:
        n,m,lo,hi,p=infer(g[metric],0);r.append(dict(mode=mode,aux=aux,rtmin=rtmin,window=win,metric=metric,n=n,trials=g.n.sum(),mean=m,lo=lo,hi=hi,p=p))
    r=pd.DataFrame(r);r.to_csv(OUT/'duration_prediction_summary.csv',index=False);print(r.to_string(index=False))
