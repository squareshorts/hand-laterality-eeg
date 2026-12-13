"""Sensitivity of central alpha error contrast to nonlinear latency-by-laterality adjustment."""
import sys, argparse
from pathlib import Path
import numpy as np,pandas as pd
from csd_statistics import read,select,fit,statsrow,HIST,POSTS,VIEWS,ANG

def run(root,out):
    d=select(read(root),False,200,.95);d=d[d.subject.str[-4:].astype(int).isin(HIST)].copy()
    a='csd_eog_central_alpha';d['y']=d[a+'__response_pre']-d[a+'__baseline'];rows=[]
    for s,g in d.groupby('subject'):
        old=fit(g,['y'],True,3)
        if old is None:continue
        h=g.hand.eq('Direita').to_numpy(float)-.5;r=g.response.eq('Direita').to_numpy(float)-.5;err=g.correct.eq(0).to_numpy();z=np.log2(g.rt_eeg_ms.to_numpy()/1000);z=z-z[err].mean();z2=z*z-(z[err]**2).mean()
        x=np.column_stack([h,r]+[((g.posture==p)&(g.view==v)).to_numpy(float) for p in POSTS for v in VIEWS]+[(g.angle==a).to_numpy(float) for a in ANG[1:]]+[(g.block==b).to_numpy(float) for b in [2,3]]+[((g.trial-1)%96/96-.5).to_numpy(float),z,err.astype(float),z2,h*z,r*z,h*z2,r*z2,err*z,err*z2])
        for w in ['baseline','response_pre']:
            for c in ['eog_max','eog_diff_alpha','eog_diff_beta','emg_max','emg_log_ratio','ptp']:
                v=g[c+'__'+w].to_numpy(float)
                if np.isfinite(v).all() and np.std(v)>1e-8:
                    if c!='emg_log_ratio':v=np.log1p(np.maximum(v,0))
                    if np.std(v)>1e-8:x=np.c_[x,(v-v.mean())/v.std()]
        y=g.y.to_numpy();ok=np.isfinite(y)&np.isfinite(x).all(1);xx=x[ok];yy=y[ok]
        if np.linalg.matrix_rank(xx)<xx.shape[1]:continue
        outcomes={}
        # The first 27 columns are the base design, then six added latency terms; locate by construction.
        j=2+16+5+2+3
        assert j==28
        for label,keep in [('quadratic',[0]),('linear_interactions',[0,1,2,5]),('flexible',list(range(7)))]:
            idx=list(range(j))+[j+k for k in keep]+list(range(j+7,xx.shape[1]))
            a=xx[:,idx];bb=np.linalg.lstsq(a,yy,rcond=None)[0];outcomes[label]=float(bb[1]-bb[0])
        rows.append(dict(subject=s,n=int(ok.sum()),errors=int(err[ok].sum()),original=float(old[0][0,0]),**outcomes))
    df=pd.DataFrame(rows);print(df.to_string(index=False));df.to_csv(out/'alpha_rt_control_participants.csv',index=False)
    ret=pd.DataFrame([dict(model=k,trials=df.n.sum(),errors=df.errors.sum(),**statsrow(df[k])) for k in ['original','quadratic','linear_interactions','flexible']]);
    for j,r in ret.iterrows():
        v=df[r.model].to_numpy();signs=2*((np.arange(2**len(v),dtype=np.uint32)[:,None]>>np.arange(len(v),dtype=np.uint32))&1).astype(float)-1;ret.loc[j,'signflip_p']=np.mean(np.abs(signs@v)>=abs(v.sum())-1e-12)
    ret.to_csv(out/'alpha_rt_control_summary.csv',index=False);print(ret.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.out)
