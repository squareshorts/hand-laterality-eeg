"""Response-locking sampling control, restricted to RT 800--1275 ms.
Construct a subject-specific stimulus-locked ERP from independent long correct trials
(RT >=1300 ms) and other posture/view folds. Sample template at each actual RT.
This is a diagnostic conditional on observed RT, not prediction without RT.
"""
from secondary import ROOT,OUT,T,load,axis,V,P,infer
from duration_prediction import geom,demean
from duration_calibrated import model
from threadpoolctl import threadpool_limits
from scipy import stats
import numpy as np,pandas as pd

def collect(mode):
    tt=[];zz=[];uu=[];gg=[]
    sti=np.array([axis.index(('stim',a)) for a in range(350,1200,50)]);resp=np.array([axis.index(('resp',a)) for a in range(-400,-100,50)]);base=np.array([axis.index(('stim',a)) for a in range(-600,-300,50)]);allj=np.r_[resp,base]
    for s in sorted(T.subject.unique()):
        t,A=load(s);n=len(t);rt=t.rt_eeg_ms.to_numpy();g=np.array([(V.index(a)+P.index(b))%4 for a,b in zip(t['view'],t.posture)]);c=t.correct.to_numpy()==1
        don=c&(rt>=1300)&A['valid'][:,sti].all(1);v=c&(rt>=800)&(rt<=1275)&A['valid'][:,allj].all(1)
        for j in [base,resp]:
            ii=np.where(v)[0];v[ii]&=(A['vmax'][ii][:,j].max(1)-A['vmin'][ii][:,j].min(1)).max(1)<=150
        U=A['aux'][v][:,resp].reshape(v.sum(),3,2,6).mean(2)[:,:,[0,1,4,5]].reshape(v.sum(),-1)
        if not np.isfinite(U).all() or v.sum()<30:continue
        Z=A[mode].astype(float);S=Z[v][:,resp].reshape(v.sum(),3,2,-1).mean(2);pred=np.zeros_like(S);take=np.ones(v.sum(),bool)
        for k in range(4):
            dd=don&(g!=k);ii=np.where(g[v]==k)[0]
            if dd.sum()<10:take[ii]=False;continue
            template=Z[dd][:,sti].mean(0);times=np.arange(375,1200,50);positions=rt[v][ii,None]+np.arange(-375,-100,50)[None,:];f=np.column_stack([np.interp(positions.ravel(),times,template[:,j]) for j in range(template.shape[1])]);pred[ii]=f.reshape(len(ii),3,2,-1).mean(2)
        if take.sum()<30:continue
        S=S[take];pred=pred[take];scale=np.sqrt(np.mean(np.var(Z[v][:,base],axis=(0,1),ddof=1)));S/=scale;pred/=scale
        tt.append(t.loc[v].iloc[take].copy());zz.append(np.stack([S,pred,S-pred],axis=1).reshape(len(S),3,-1));uu.append(U[take]);gg.append(g[v][take]);
    t=pd.concat(tt,ignore_index=True);return t,np.concatenate(zz),np.concatenate(uu),np.concatenate(gg)

def run(mode):
    t,Z,U,G=collect(mode);S=t.subject.to_numpy();sub=np.unique(S);N=len(S);grp=np.array([s+'_'+str(g) for s,g in zip(S,G)])
    X=demean(geom(t),grp);Y=demean(np.log(t.rt_eeg_ms.to_numpy()),grp);Z=demean(Z,grp);U=demean(U,grp)
    pred=np.full((N,3,3),np.nan)
    for s in sub:
      other=np.array([x for x in sub if x!=s]);rng=np.random.default_rng(7401+int(s[-4:]));ssplit=np.array_split(rng.permutation(other),3)
      for g in range(4):
        tr=(S!=s)&(G!=g);te=(S==s)&(G==g)
        if not te.any():continue
        gs=[k for k in range(4) if k!=g]
        for j in range(3):
            ys=[];ps=[]
            for si,gi in zip(ssplit,gs):
                it=tr&~np.isin(S,si)&(G!=gi);iv=tr&np.isin(S,si)&(G==gi)
                if not iv.any() or it.sum()<60:continue
                p0,p1=model(X,Z[:,j],U,Y,it,iv,True);ys.append(Y[iv]-p0);ps.append(p1)
            ys=np.concatenate(ys);ps=np.concatenate(ps);sc=np.clip((ps*ys[:,None]).sum(0)/np.maximum((ps**2).sum(0),1e-9),0,2)
            k=int(((ys[:,None]-ps*sc)**2).mean(0).argmin());p0,p1=model(X,Z[:,j],U,Y,tr,te,True)
            pred[te,j,0]=p0;pred[te,j,1]=p0+sc[k]*p1[:,k];pred[te,j,2]=sc[k]*p1[:,k]
    assert np.isfinite(pred).all();rows=[]
    for s in sub:
        ii=S==s;y=Y[ii];p=pred[ii]
        for j,w in enumerate(['actual','template','residual']):
            l0=np.mean((y-p[:,j,0])**2);l=np.mean((y-p[:,j,1])**2);r=stats.spearmanr(y-p[:,j,0],p[:,j,2]).statistic if p[:,j,2].std()>1e-10 else 0.
            rows.append(dict(mode=mode,subject=s,n=int(ii.sum()),window=w,mse_base=l0,mse_full=l,gain=100*(1-l/l0),correlation=r))
    return rows
if __name__=='__main__':
 with threadpool_limits(limits=1):
    rows=[]
    for mode in ['csd','car']:
      rows+=run(mode);d=pd.DataFrame(rows);d.to_csv(OUT/'duration_template_participants.csv',index=False)
      p=d[d['mode']==mode];print(mode,len(p.subject.unique()),p[p.window=='actual'].n.sum(),flush=True)
      for m in ['gain','correlation']:
        x=p.pivot(index='subject',columns='window',values=m);print(m,{k:infer(v,0) for k,v in {**{k:x[k] for k in x},'actual-residual':x.actual-x.residual}.items()},flush=True)
