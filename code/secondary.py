import numpy as np,pandas as pd,json,hashlib,itertools
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy import stats
from threadpoolctl import threadpool_limits
import os
ROOT=Path(os.environ['ALICE_DATA_ROOT']).resolve()
OUT=Path(os.environ['ALICE_OUTPUT_ROOT']).resolve()
OUT.mkdir(parents=True,exist_ok=True)
spec=json.load(open(ROOT/'design.json')); axis=[tuple(x) for x in spec['axis']];chs=spec['channels'];hist=spec['historical_ids'];manifest=json.load(open(ROOT/'manifest.json')); T=pd.read_csv(ROOT/'aligned_trials.csv'); T=T[T.subject.str[-4:].astype(int).isin(hist)]
assert hashlib.sha256((ROOT/'aligned_trials.csv').read_bytes()).hexdigest()==manifest[0]['source']['trial_table_sha256']
windows=[('baseline','stim',-600,-300),('early','stim',100,400),('response','resp',-400,-100)]
ix=[np.array([axis.index((typ,k)) for k in range(a,b,50)]) for _,typ,a,b in windows]
post=np.array([c.startswith(('CP','P','O')) for c in chs]); modes=['csd','car','csd_posterior','aux']
V=['Dorso','Mínimo','Palma','Polegar'];P=['Aberta','Garra','Telefone','Tesoura']

def load(subject):
    tt=[];aa=[]
    for q in manifest:
        if q['subject']!=subject:continue
        r=q['record'];path=ROOT/(r+'_voltage.npz');assert hashlib.sha256(path.read_bytes()).hexdigest()==q['npz_sha256'];t=T[T.record==r].copy();assert len(t)==q['trials'];
        # verify exact serialization matches the stored per-record trial file
        assert hashlib.sha256(t.to_csv(index=False).encode()).hexdigest()==q['trials_sha256'],r
        with np.load(path) as f:a={k:f[k] for k in f.files}
        assert len(t)==len(a['valid']);tt.append(t);aa.append(a)
    return pd.concat(tt,ignore_index=True),{k:np.concatenate([a[k] for a in aa]) for k in aa[0]}

def selected(t,A,long=False):
    if long:
        # exact original restrictions
        groups=[('stim',-600,-300),('stim',0,600),('resp',-600,-100)];minrt=1200
    else:
        groups=[(typ,a,b) for _,typ,a,b in windows];minrt=800
    valid=t.rt_eeg_ms.to_numpy()>=minrt
    for typ,a,b in groups:
        j=[axis.index((typ,k)) for k in range(a,b,50)]
        valid &= A['valid'][:,j].all(1)
        v=np.where(valid)[0];valid[v]&=(A['vmax'][v][:,j].max(1)-A['vmin'][v][:,j].min(1)).max(1)<=150
    return valid

def balance(y):
    _,inv,n=np.unique(y,return_inverse=True,return_counts=True);return len(y)/(len(n)*n[inv])
def auc(h,v,sel):
    if np.sum(h[sel])<3 or np.sum(~h[sel])<3:return np.nan
    return roc_auc_score(h[sel],v[sel])

def decoding(t,features):
    h=(t.hand=='Direita').to_numpy();c=t.correct.to_numpy()==1;g=np.array([(V.index(v)+P.index(p))%4 for v,p in zip(t['view'],t.posture)]);n=len(t)
    if n<40:return None
    pred=np.full((n,3),np.nan)
    for k in range(4):
        te=g==k;tr=(~te)&c
        if not te.any():continue
        if tr.sum()<20 or len(np.unique(h[tr]))<2:return None
        for j,x in enumerate(features):
            w=balance(h[tr]);s=StandardScaler().fit(x[tr],sample_weight=w);z=s.transform(x[tr]);m=Ridge(alpha=max(len(z),z.shape[1])*.5).fit(z,h[tr].astype(float),sample_weight=w);pred[te,j]=(m.predict(s.transform(x[te]))-.5)/max(np.std(m.predict(z)),1e-8)
    assert np.isfinite(pred).all()
    return {f'{a}_{win}':auc(h,pred[:,j],sel) for j,(win,*_) in enumerate(windows) for a,sel in [('correct',c),('error',~c)]}

def encoding(t,features):
    # Cross-validated cross-products between four non-overlapping sets of stimuli.
    # EEG is regressed on circular orientation controlling geometry pair, hand, block and order.
    # Voltage patterns standardized using within-fold prestimulus variability, then matched-window averages.
    g=np.array([(V.index(v)+P.index(p))%4 for v,p in zip(t['view'],t.posture)]);ang=np.deg2rad(t.angle);Y=np.c_[np.cos(ang),np.sin(ang)];n=len(t)
    geom=t['view']+'_'+t.posture;Z=pd.get_dummies(pd.DataFrame({'geometry':geom,'hand':t.hand,'block':t.block.astype(str)}),drop_first=False,dtype=float).to_numpy();Z=np.c_[Z,np.ones(n),t.trial.to_numpy()/288];
    coeff=[]
    for k in range(4):
        v=g==k
        if v.sum()<16 or len(np.unique(t.angle[v]))<6:continue
        z=Z[v];y=Y[v];q=y-z@np.linalg.lstsq(z,y,rcond=1e-8)[0]
        if np.linalg.matrix_rank(q)<2 or np.linalg.cond(q.T@q)>20:continue
        # each fold uses its own baseline scaling; no target-dependent feature selection.
        sd=features[0][v].std(0);sd=np.maximum(sd, np.median(sd)*.1+1e-8)
        b=np.array([np.linalg.lstsq(q,x[v]/sd,rcond=1e-8)[0] for x in features]);coeff.append(b)
    if len(coeff)<3:return None
    cp=np.array([(a*b).mean(axis=(1,2)) for a,b in itertools.combinations(coeff,2)])
    return dict(zip(['encode_'+w[0] for w in windows],cp.mean(0)))

def infer(x,ref=0):
    x=np.asarray(x,float);x=x[np.isfinite(x)]-ref;n=len(x)
    if n<2:return (n,np.nan,np.nan,np.nan,np.nan)
    rng=np.random.default_rng(20261212);bs=x[rng.integers(0,n,(20000,n))].mean(1)+ref
    obs=abs(x.sum());ct=0
    for start in range(0,2**n,32768):
        bits=(np.arange(start,min(start+32768,2**n),dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1;ct+=np.sum(np.abs((bits.astype(float)*2-1)@x)>=obs-1e-12)
    return n,x.mean()+ref,*np.quantile(bs,[.025,.975]),ct/2**n

if __name__=='__main__':
 with threadpool_limits(limits=1):
    rows=[]
    for subject in sorted(T.subject.unique()):
        t0,A=load(subject)
        for scope in ['original','short_matched']:
            v=selected(t0,A,long=scope=='original');t=t0[v].reset_index(drop=True)
            for mode in modes:
                x=A['aux' if mode=='aux' else 'car' if mode=='car' else 'csd'][v]
                if mode=='aux':x=x[:,:,np.isfinite(x[:,np.concatenate(ix)]).all(axis=(0,1))]
                if mode=='csd_posterior':x=x[:,:,post]
                if x.shape[-1]==0:continue
                # Match original block classifier: three 100-ms patterns flattened into one vector.
                Fs=[x[:,j].reshape(len(t),3,2,-1).mean(2).reshape(len(t),-1).astype(float) for j in ix]
                if len(t)<40:continue
                dec=decoding(t,Fs)
                enc=encoding(t,[x[:,j].mean(1).astype(float) for j in ix])
                if dec is None and enc is None:continue
                row=dict(subject=subject,scope=scope,mode=mode,n=len(t),errors=int((t.correct==0).sum()))
                if dec:row.update(dec)
                if enc:row.update(enc)
                rows.append(row)
        print(subject,flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/'secondary_participants.csv',index=False)
    r=[]
    for (scope,mode),g in d.groupby(['scope','mode']):
        tests={**{k:(g[k],0) for k in ['encode_baseline','encode_early','encode_response']},'encode_early_minus_baseline':(g.encode_early-g.encode_baseline,0),'encode_early_minus_response':(g.encode_early-g.encode_response,0),'correct_early':(g.correct_early,.5),'correct_response':(g.correct_response,.5),'correct_response_minus_early':(g.correct_response-g.correct_early,0),'error_early_physical':(g.error_early,.5),'error_response_choice':(1-g.error_response,.5),'error_transition':(g.error_early-g.error_response,0)}
        for k,(x,ref) in tests.items():
            n,mean,lo,hi,p=infer(x,ref);r.append(dict(scope=scope,mode=mode,test=k,n=n,mean=mean,lo=lo,hi=hi,p=p))
    pd.DataFrame(r).to_csv(OUT/'secondary_summary.csv',index=False)
    print(pd.DataFrame(r).to_string(index=False));print(d.groupby(['scope','mode'])[['n','errors']].sum())
