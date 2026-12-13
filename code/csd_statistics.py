"""Participant-level inference for the frozen focused CSD sensitivity analysis."""
from pathlib import Path
import argparse,json
from functools import lru_cache
import numpy as np,pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from csd_response import MODES, HIST, REGIONS, BANDS

COHORTS={'historical20':HIST,'historical_emg17':HIST-{1,2,6},'all23':set(range(1,24)),'emg20':set(range(1,24))-{1,2,6}}
VIEWS=['Palma','Polegar','Dorso','Mínimo']; POSTS=['Aberta','Garra','Telefone','Tesoura']; ANG=[0,60,120,180,240,300]
FIELDS=[f'{m}_{r}_{b}' for m in MODES for r in REGIONS for b in BANDS]
AUX=['ptp','eog_max','emg_max','eog_diff_ptp','eog_diff_alpha','eog_diff_beta','emg_log_ratio']

def read(p):
    trs=[];fs=[]
    for f in sorted(p.glob('*_csd.csv.gz')):
        record=f.name.split('_')[0];tr=pd.read_csv(p/f'{record}_trials.csv');a=pd.read_csv(f)
        assert not tr.duplicated(['subject','trial']).any() and not a.duplicated(['subject','trial','window']).any()
        for name in AUX:
            if name not in a:a[name]=np.nan
        trs.append(tr);fs.append(a)
    t=pd.concat(trs,ignore_index=True);a=pd.concat(fs,ignore_index=True)
    assert not t.duplicated(['subject','trial']).any(); idx=['subject','trial']; wide=a.pivot(index=idx,columns='window',values=FIELDS+AUX);wide.columns=['__'.join(x) for x in wide.columns]; return t.merge(wide.reset_index(),on=idx,validate='one_to_one')

@lru_cache(maxsize=24)
def sign_matrix(n):
    if n<=13:
        return (2*((np.arange(2**n,dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1).astype(np.int8)-1).astype(float)
    return np.random.default_rng(20261206+n).choice([-1.,1.],size=(4999,n))

def statsrow(v):
    v=np.array(v,float);n=len(v)
    if n<5:return dict(n=n,estimate=np.nan,lo=np.nan,hi=np.nan,p=np.nan,signflip_p=np.nan)
    mean=v.mean(); lo,hi=stats.t.interval(.95,n-1,loc=mean,scale=stats.sem(v));p=stats.ttest_1samp(v,0).pvalue
    signs=sign_matrix(n); count=(np.abs(np.einsum("ij,j->i",signs,v)/n)>=abs(mean)-1e-12).sum(); perm=count/len(signs) if n<=13 else (1+count)/(len(signs)+1)
    return dict(n=n,estimate=mean,lo=lo,hi=hi,p=p,signflip_p=perm,positive=int((v>0).sum()),loo_min=min((v.sum()-v)/(n-1)),loo_max=max((v.sum()-v)/(n-1)))

def select(d,common,ptp=200,q=.95,minrt=200,corrected=True):
    z=d.copy();required=['baseline','response_pre']+(['early'] if common else []);mask=z.rt_ms.between(minrt,10000)
    for w in required:mask &= z['ptp__'+w].le(ptp)
    if common:mask &= z.rt_eeg_ms.ge(1150)
    # thresholds estimated per recording, without using outcomes or laterality.
    for col in ['eog_max','emg_max','eog_diff_ptp']:
        for w in required:
            c=col+'__'+w
            for _,g in z.groupby('record'):
                v=g[c]; finite=v.notna()
                if finite.any():mask.loc[g.index] &= v.le(v.quantile(q))
    z=z.loc[mask].copy();return z

def fit(g,outs,adjust,minerr):
    ct=g.groupby(['hand','correct']).size().reindex(pd.MultiIndex.from_product([['Esquerda','Direita'],[0,1]]),fill_value=0)
    if ct.min()<minerr or len(g)<50:return None
    h=g.hand.eq('Direita').to_numpy(float)-.5;r=g.response.eq('Direita').to_numpy(float)-.5
    x=np.column_stack([h,r]+[((g.posture==p)&(g.view==v)).to_numpy(float) for p in POSTS for v in VIEWS]+[(g.angle==a).to_numpy(float) for a in ANG[1:]]+[(g.block==b).to_numpy(float) for b in [2,3]]+[((g.trial-1)%96/96-.5).to_numpy(float),np.log2(g.rt_ms.to_numpy()/1000),g.correct.eq(0).to_numpy(float)])
    # Add auxiliary magnitudes and differential channels when the entire subject's data have them.
    if adjust:
        for w in ['baseline','response_pre']:
            for col in ['eog_max','eog_diff_alpha','eog_diff_beta','emg_max','emg_log_ratio','ptp']:
                v=g[col+'__'+w].to_numpy(float)
                if np.isfinite(v).all() and np.std(v)>1e-8:
                    if col not in ['emg_log_ratio']:v=np.log1p(np.maximum(v,0))
                    if np.std(v)>1e-8:x=np.column_stack([x,(v-v.mean())/v.std()])
    y=g[outs].to_numpy(float);ok=np.isfinite(y).all(axis=1);x=x[ok];y=y[ok]
    if len(x)<50 or np.linalg.matrix_rank(x)<x.shape[1]:return None
    b=np.linalg.lstsq(x,y,rcond=None)[0];return np.vstack([b[1]-b[0],b[1]+b[0],b[1],b[0]]),len(x),int(g.correct.eq(0).sum()),int(ct.min())

def analyze(p):
    d=read(p);rows=[];people=[];retn=[]
    for label,common,ptp,q,adj,minerr in [('all',False,200,.95,True,3),('common',True,200,.95,True,3),('strict',False,150,.90,True,3),('common_strict',True,150,.90,True,3),('all_min2',False,200,.95,True,2),('common_min2',True,200,.95,True,2),('all_no_aux_cov',False,200,.95,False,3)]:
        z=select(d,common,ptp,q); zs={}; targets=['central_alpha','centroparietal_beta','occipital_alpha','central_high_frequency','spatial_alpha']
        for mode in MODES:
            for key in targets:
                c='central_alpha' if key=='spatial_alpha' else key; a=mode+'_'+c
                for outcome in ['baseline','raw','erd']+(['early','change'] if common else []):
                    vals={'baseline':z[a+'__baseline'],'raw':z[a+'__response_pre'],'erd':z[a+'__response_pre']-z[a+'__baseline'],'early':z[a+'__early']-z[a+'__baseline'],'change':z[a+'__response_pre']-z[a+'__early']}[outcome]
                    if key=='spatial_alpha':
                        b=mode+'_occipital_alpha'; vals=vals-{'baseline':z[b+'__baseline'],'raw':z[b+'__response_pre'],'erd':z[b+'__response_pre']-z[b+'__baseline'],'early':z[b+'__early']-z[b+'__baseline'],'change':z[b+'__response_pre']-z[b+'__early']}[outcome]
                    zs[f'{mode}|{key}|{outcome}']=vals
        z=pd.concat([z,pd.DataFrame(zs,index=z.index)],axis=1); outs=list(zs)
        for sub,g in z.groupby('subject'):
            res=fit(g,outs,adj,minerr)
            if res is None:continue
            a,n,err,minc=res
            for k,cont in enumerate(['error_side','correct_side','response_side','stimulus_side']):
                for i,name in enumerate(outs):
                    mode,reg,field=name.split('|');people.append(dict(analysis=label,subject=sub,mode=mode,outcome=reg,field=field,contrast=cont,effect=a[k,i],ntrials=n,nerrors=err,mincell=minc))
        I=pd.DataFrame(people)
        if I.empty:continue
        cur=I[I.analysis.eq(label)]
        for cohort,ss in COHORTS.items():
            sub=cur[cur.subject.str.extract(r'(\d+)')[0].astype(int).isin(ss)]
            for (mode,outcome,field,cont),g in sub.groupby(['mode','outcome','field','contrast']):rows.append(dict(analysis=label,cohort=cohort,mode=mode,outcome=outcome,field=field,contrast=cont,total_trials=g.ntrials.sum(),total_errors=g.nerrors.sum(),**statsrow(g.effect)))
        retn.append(z.groupby(['subject','correct','response']).size().rename('n').reset_index().assign(analysis=label));print(label,'retained',len(z),'participants',z.subject.nunique(),flush=True)
    if not rows:print('Insufficient participants for inference (pilot only)');return
    R=pd.DataFrame(rows);R['focused_holm']=np.nan
    # Primary sensitivity family: CSD EOG-corrected, historical cohort, error-side central alpha ERD
    # on all usable trials, and error-side response-minus-early alpha on nonoverlapping common trials.
    ix=R.index[R.cohort.eq('historical20')&R['mode'].eq('csd_eog')&R.outcome.eq('central_alpha')&R.contrast.eq('error_side')&((R.analysis.eq('all')&R.field.eq('erd'))|(R.analysis.eq('common')&R.field.eq('change')))]
    valid=ix[R.loc[ix,'p'].notna()];R.loc[valid,'focused_holm']=multipletests(R.loc[valid,'p'],method='holm')[1]
    R.to_csv(p/'csd_statistics.csv',index=False);pd.DataFrame(people).to_csv(p/'csd_participant.csv',index=False);pd.concat(retn,ignore_index=True).to_csv(p/'csd_retention.csv',index=False)
    print(R.loc[ix].to_string(index=False)); print('Exploratory discovery; focused validation within same participants, not an independent replication.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output');a=parser.parse_args();analyze(Path(a.output))
