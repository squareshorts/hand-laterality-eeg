"""Trial-resolved ERP feature extraction and held-out representation tests.
Run with the private Drive mounted; no original recording is modified or exported.
"""
import argparse, json, re, zipfile, tempfile, shutil, hashlib, itertools, os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import mne
from reconstruct_eeg import parse_header, decode, prepare
HIST=set(range(1,24))-{5,17,20}
CHANNELS=['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'CP1', 'CP2', 'CP3', 'CP4', 'CP5', 'CP6', 'CPz', 'Cz', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'FC1', 'FC2', 'FC3', 'FC4', 'FC5', 'FC6', 'FT10', 'FT7', 'FT8', 'FT9', 'Fp1', 'Fp2', 'Fz', 'O1', 'O2', 'Oz', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8', 'PO10', 'PO3', 'PO4', 'PO7', 'PO8', 'PO9', 'POz', 'Pz', 'T7', 'T8', 'TP7', 'TP8']
CHANNELS=sorted(CHANNELS); assert len(CHANNELS)==58 and len(set(CHANNELS))==58
# bins are half-open, in ms relative to each event. Baseline reference interval is disjoint.
AXIS=[('stim',t) for t in range(-750,1200,50)]+[('resp',t) for t in range(-1000,-100,50)]
SPEC={'historical_ids':sorted(HIST),'channels':CHANNELS,'reference_baseline_ms':[-1000,-800],'bin_ms':50,'axis':AXIS,'response_guard_ms':100,'main_min_rt_ms':1200,'primary_windows':{'baseline':[-600,-300],'early':[100,400],'response':[-400,-100]},'ridge_alpha':'0.5 * max(number of training trials, number of features); balanced class weights','artifact_limits':{'voltage_abs_uv':100,'voltage_ptp_uv':150,'eog_ptp_uv':200},'orientation_primary':'Equal-angle within held-out geometry-fold circular cosine alignment, at least 3 folds with all 6 angles; loss gain secondary', 'notes':'Exploratory frozen before full-cohort raw voltage extraction. CSD and common average, no future-sample filtering; accuracy/choice assessed on held-out view/posture combinations. Technical pilot is one segment of S6, so cohort analyses are exploratory; split records merged by subject; sensitivity omits S6.'}

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def csd_weights():
    info=mne.create_info(CHANNELS,1000.,ch_types='eeg');info.set_montage('standard_1020',on_missing='raise');ev=mne.EvokedArray(np.eye(len(CHANNELS)),info,tmin=0.,verbose=False)
    with mne.utils.use_log_level('ERROR'):
        W=mne.preprocessing.compute_current_source_density(ev,sphere='auto',lambda2=1e-5,stiffness=4,n_legendre_terms=50).data
    assert np.max(np.abs(W.sum(axis=1)))/np.max(np.abs(W))<1e-9
    return W

def verify_markers(marker,t,record,fs):
    events={(int(sample)-1,int(code)) for code,sample in re.findall(r'Mk\d+=Stimulus,S\s*(\d+),(\d+),',marker)}
    offset=1 if record=='Alice0001' else 0
    for row in t.itertuples(index=False):
        assert (row.stimulus_sample,row.image-offset) in events,(record,row.trial,'stim')
        assert (row.response_sample,row.trigger_code) in events,(record,row.trial,'resp')
        assert abs((row.response_sample-row.stimulus_sample)*1000/fs-row.rt_eeg_ms)<1e-6

def extract(header,marker,raw,t,record):
    fs,names,scale=parse_header(header); assert fs==1000 and raw.shape[1]==len(names);verify_markers(marker,t,record,fs)
    eeg,eog,emg,good,mast,mast_ok,betas,mad=prepare(raw,names,scale,fs)
    idx=[names.index(c) for c in CHANNELS]; assert all(i in good for i in idx),f'Bad common channel in {record}'
    gi=[eeg.index(i) for i in idx]; B=betas['average_eog']; W=csd_weights()
    X=np.full((len(t),len(AXIS),len(CHANNELS)),np.nan,np.float32); aux=np.full((len(t),len(AXIS),6),np.nan,np.float32); valid=np.zeros((len(t),len(AXIS)),bool)
    vmin=np.full_like(X,np.nan);vmax=np.full_like(X,np.nan)
    def voltage(a,b):
        x=np.asarray(raw[a:b],float)*scale; ref=x[:,good].mean(1); y=x[:,eeg]-ref[:,None]
        if B is not None:y-=(x[:,eog]-ref[:,None])@B
        y=y[:,gi];y-=y.mean(1,keepdims=True)
        return x,y
    for j,row in enumerate(t.itertuples(index=False)):
        s=int(row.stimulus_sample);r=int(row.response_sample)
        if s<1000 or r>len(raw):continue
        xb,yb=voltage(s-1000,s-800); ref=yb.mean(0)
        if np.ptp(yb,axis=0).max()>150 or (eog and np.ptp(xb[:,eog],axis=0).max()>200):continue
        eog_ref=xb[:,eog].mean(0) if eog else np.array([])
        for k,(anchor,ms) in enumerate(AXIS):
            a=(s if anchor=='stim' else r)+ms;b=a+50
            if a<0 or b>len(raw):continue
            if anchor=='resp' and a<s:continue
            if (anchor=='resp' or ms>=0) and b>r-100:continue
            xx,yy=voltage(a,b);yy-=ref; lo=yy.min(0);hi=yy.max(0)
            if np.max(np.maximum(np.abs(lo),np.abs(hi)))>100 or np.max(hi-lo)>150:continue
            if eog and np.ptp(xx[:,eog],axis=0).max()>200:continue
            X[j,k]=yy.mean(0);vmin[j,k]=lo;vmax[j,k]=hi;valid[j,k]=True
            if eog:
                vals=xx[:,eog].mean(0)-eog_ref; aux[j,k,:min(3,len(vals))]=vals[:3];aux[j,k,3]=np.ptp(xx[:,eog],axis=0).max()
            if emg:
                e=xx[:,emg]-xx[:,emg].mean(0);aux[j,k,4:4+min(2,len(emg))]=np.log1p(np.sqrt((e**2).mean(0)))[:2]
    # Linear CSD of bin means. Data in microvolts and microvolts/m^2 respectively.
    C=(X@W.T).astype(np.float32)
    return dict(car=X,csd=C,aux=aux,valid=valid,vmin=vmin,vmax=vmax),dict(record=record,subject=record[:9],trials=len(t),valid_bins=int(valid.sum()),eog_channels=len(eog),emg_channels=len(emg),source_samples=len(raw))

def groups_for(typ,start,end):
    return [AXIS.index((typ,v)) for v in range(start,end,50)]

TIMEGROUPS=[('B'+str(v),'stim',v,v+100) for v in range(-600,-300,100)]+[('S'+str(v),'stim',v,v+100) for v in range(0,600,100)]+[('R'+str(v),'resp',v,v+100) for v in range(-600,-100,100)]

def make_features(A,t):
    ind=[groups_for(typ,lo,hi) for _,typ,lo,hi in TIMEGROUPS];ix=np.array(ind);allix=ix.ravel()
    valid=A['valid'][:,allix].all(1)&(t.rt_eeg_ms.to_numpy()>=1200)
    # Common sample, disjoint early and response windows; whole-window artifact screening.
    for inds in [groups_for('stim',-600,-300),groups_for('stim',0,600),groups_for('resp',-600,-100)]:
        vv=np.where(valid)[0];valid[vv]&=(A['vmax'][vv][:,inds].max(1)-A['vmin'][vv][:,inds].min(1)).max(1)<=150
    f={k:A[k][valid][:,ix].mean(2) for k in ['car','csd','aux']};return t.loc[valid].reset_index(drop=True),f

def grouping(t):
    # Fixed groups: each held-out fold excludes four view/posture pairs, both hands and all angles.
    V=['Dorso','Mínimo','Palma','Polegar'];P=['Aberta','Garra','Telefone','Tesoura'];return np.array([(V.index(v)+P.index(p))%4 for v,p in zip(t['view'],t.posture)])

def fit_ridge(x,y,z,weights=None):
    sc=StandardScaler().fit(x,sample_weight=weights);m=Ridge(alpha=max(len(x),x.shape[1])*.5).fit(sc.transform(x),y,sample_weight=weights);return m.predict(sc.transform(z)),m,sc

def balance(labels):
    _,inv,count=np.unique(labels,return_inverse=True,return_counts=True)
    return len(labels)/(len(count)*count[inv])

def analyze_subject(t,F,kind):
    if len(t)<40:return None,None
    h=(t.hand=='Direita').to_numpy();correct=t.correct.to_numpy()==1; g=grouping(t);a=np.deg2rad(t.angle.to_numpy());Y=np.c_[np.cos(a),np.sin(a)];n=len(t);nt=F.shape[1]
    if kind=='aux':
        # Only actual auxiliary channels, no data-derived missingness classifier.
        good=np.isfinite(F).all(axis=(0,1)); F=F[:,:,good]
        if F.shape[-1]==0:return None,None
    elif kind.endswith('posterior'):F=F[:,:,[i for i,c in enumerate(CHANNELS) if c.startswith(('CP','P','O'))]]
    primary_groups=[[0,1,2],[4,5,6],[11,12,13]]
    # Time-bin scores and pre-specified 300-ms block scores (equal dimensions).
    P=np.full((n,nt,nt),np.nan);orient=np.full((n,nt,2),np.nan);orient_null=np.full((n,nt,2),np.nan)
    H=np.full((n,3),np.nan);Q=np.full((n,3,2),np.nan);Q0=np.full_like(Q,np.nan)
    for k in range(4):
        tr=g!=k;te=g==k;tc=tr&correct
        if not te.any():continue
        if tr.sum()<20 or np.unique(h[tc]).size!=2 or tc.sum()<20:return None,None
        for j in range(nt):
            orient[te,j],_,_=fit_ridge(F[tr,j],Y[tr],F[te,j],balance(t.angle.to_numpy()[tr]));orient_null[te,j]=np.average(Y[tr],axis=0,weights=balance(t.angle.to_numpy()[tr]))
            _,m,sc=fit_ridge(F[tc,j],h[tc].astype(float),F[te,j],balance(h[tc]));
            # Scale by correct training-score SD to compare across folds, without test labels.
            st=m.predict(sc.transform(F[tc,j]));scale=max(st.std(),1e-8)
            for q in range(nt):P[te,j,q]=(m.predict(sc.transform(F[te,q]))-.5)/scale
        for j,inds in enumerate(primary_groups):
            Z=F[:,inds].reshape(n,-1); Q[te,j],_,_=fit_ridge(Z[tr],Y[tr],Z[te],balance(t.angle.to_numpy()[tr]));Q0[te,j]=np.average(Y[tr],axis=0,weights=balance(t.angle.to_numpy()[tr]))
            v,m,sc=fit_ridge(Z[tc],h[tc].astype(float),Z[te],balance(h[tc]));H[te,j]=(v-.5)/max(m.predict(sc.transform(Z[tc])).std(),1e-8)
    assert np.isfinite(P).all() and np.isfinite(H).all() and np.isfinite(Q).all()
    def gain(q,q0):
        L=((q-Y)**2).sum(1);L0=((q0-Y)**2).sum(1);v=pd.DataFrame({'angle':t.angle,'L':L,'L0':L0}).groupby('angle').mean();return 100*(1-v.L.mean()/v.L0.mean())
    def alignment(q):
        # Circular cosine alignment, equal angles within fold, then equal eligible folds.
        # A fold with missing angle levels does not provide a balanced orientation test.
        v=np.sum(q*Y,axis=1)/np.maximum(np.linalg.norm(q,axis=1),1e-10)
        scores=[]
        for k in range(4):
            d=pd.DataFrame({'angle':t.angle[g==k],'v':v[g==k]}).groupby('angle').v.mean()
            if len(d)==6:scores.append(d.mean())
        return float(np.mean(scores)) if len(scores)>=3 else np.nan
    def auc(v,sel):
        return float(roc_auc_score(h[sel],v[sel])) if (h&sel).sum()>=3 and (~h&sel).sum()>=3 else np.nan
    row=dict(subject=t.subject.iloc[0],mode=kind,n=n,n_errors=int((~correct).sum()),error_left=int((~correct&~h).sum()),error_right=int((~correct&h).sum()))
    for j,tag in enumerate(['baseline','early','response']):
        row['orientation_'+tag]=alignment(Q[:,j]);row['orientation_loss_gain_'+tag]=gain(Q[:,j],Q0[:,j]);row['correct_'+tag]=auc(H[:,j],correct);row['error_'+tag]=auc(H[:,j],~correct)
    for j,(label,*_) in enumerate(TIMEGROUPS):row['orientation_'+label]=alignment(orient[:,j]);row['orientation_loss_gain_'+label]=gain(orient[:,j],orient_null[:,j])
    mat=[]
    for j in range(nt):
        for k in range(nt):mat.append(dict(subject=t.subject.iloc[0],mode=kind,train=TIMEGROUPS[j][0],test=TIMEGROUPS[k][0],correct_auc=auc(P[:,j,k],correct),error_physical_auc=auc(P[:,j,k],~correct)))
    return row,pd.DataFrame(mat)

def infer(v,ref=0):
    x=np.asarray(v,float);x=x[np.isfinite(x)]-ref;n=len(x)
    if n<2:return dict(n=n,mean=float(x[0]+ref) if n else np.nan,lo=np.nan,hi=np.nan,p=np.nan)
    rng=np.random.default_rng(20261212);b=x[rng.integers(0,n,(10000,n))].mean(1)+ref;obs=abs(x.sum());count=0
    for start in range(0,2**n,32768):
        bits=(np.arange(start,min(start+32768,2**n),dtype=np.uint32)[:,None]>>np.arange(n,dtype=np.uint32))&1;count+=np.sum(np.abs((bits.astype(float)*2-1)@x)>=obs-1e-12)
    return dict(n=n,mean=float(x.mean()+ref),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)),p=count/2**n)

def summary(p):
    r=[]
    for mode,d0 in p.groupby('mode'):
      for cohort,d in [('historical',d0),('omit_pilot_subject',d0[d0.subject!='Alice0006'])]:
        tests={'orientation_early':(d.orientation_early,0),'orientation_early_minus_baseline':(d.orientation_early-d.orientation_baseline,0),'orientation_early_minus_response':(d.orientation_early-d.orientation_response,0),'correct_early':(d.correct_early,.5),'correct_response':(d.correct_response,.5),'error_early_physical':(d.error_early,.5),'error_response_choice':(1-d.error_response,.5),'error_early_minus_response':(d.error_early-d.error_response,0),'correct_baseline':(d.correct_baseline,.5),'error_baseline':(d.error_baseline,.5)}
        for name,(x,ref) in tests.items():r.append(dict(mode=mode,cohort=cohort,test=name,**infer(x,ref)))
    r=pd.DataFrame(r);r['holm_primary']=np.nan
    mask=(r['mode']=='csd')&(r.cohort=='historical')&r.test.isin(['orientation_early','orientation_early_minus_baseline','error_early_physical','error_response_choice','error_early_minus_response'])&r.p.notna();ii=r[mask].sort_values('p').index;v=np.minimum(1,np.maximum.accumulate(r.loc[ii,'p'].to_numpy()*np.arange(len(ii),0,-1)));r.loc[ii,'holm_primary']=v
    return r

def analyze(out):
    rows=[]; mats=[]; retention=[]
    for subject in sorted({p.stem[:9] for p in out.glob('Alice*_voltage.npz')}):
        paths=sorted(out.glob(subject+'*_voltage.npz'));ts=[];data=[]
        for path in paths:
            record=path.name.replace('_voltage.npz','');t=pd.read_csv(out/(record+'_trials.csv'));A=np.load(path);ts.append(t);data.append({k:A[k] for k in A.files})
        t=pd.concat(ts,ignore_index=True);A={k:np.concatenate([d[k] for d in data]) for k in data[0]};assert not t.duplicated(['subject','trial']).any();tm,F=make_features(A,t);retention.append(dict(subject=subject,matched=len(t),retained=len(tm),errors=int((tm.correct==0).sum())))
        for kind in ['csd','car','csd_posterior','aux']:
            mode=kind.split('_')[0];r,m=analyze_subject(tm,F[mode],kind)
            if r is not None:rows.append(r);mats.append(m)
        print(subject,retention[-1],flush=True)
    pd.DataFrame(retention).to_csv(out/'retention.csv',index=False)
    if not rows:raise RuntimeError('No eligible subjects')
    p=pd.DataFrame(rows);p.to_csv(out/'participant_results.csv',index=False);pd.concat(mats).to_csv(out/'temporal_generalization.csv',index=False);s=summary(p);s.to_csv(out/'cohort_summary.csv',index=False);print(s.to_string(index=False),flush=True)

def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    eegdir=root/'06_Reanalysis_and_publication'/'03_EEG_reanalysis'; tf=eegdir/'aligned_trials.csv';qf=eegdir/'feature_run_v1'/'recording_qc.csv'; assert sha(tf)=='441c91b5aa84590c02ee28b5b44f9209cb203f7d95981ac90b234a5427cfc9c0' and sha(qf)=='3e17312c08b603d957fc8b6b549c712f09203d99897e07bd636c461d625c2a08','Source tables differ from validated versions'; t=pd.read_csv(tf);qc=pd.read_csv(qf).set_index('record');t=t[t.subject.str[-4:].astype(int).isin(HIST)].copy();assert t.subject.nunique()==20 and len(t)==5732 and not t.duplicated(['subject','trial']).any()
    (out/'design.json').write_text(json.dumps(SPEC,indent=2));
    for fname in ['erp_cohort.py','reconstruct_eeg.py','validate_erp.py']:
        path=Path(__file__).with_name(fname)
        if path.exists():shutil.copyfile(path,out/fname)
    import scipy, sklearn
    (out/'versions.json').write_text(json.dumps(dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,mne=mne.__version__),indent=2))
    index={}
    archives=sorted((root/'03_Raw_data_archives').glob('raw-*.zip'));assert len(archives)==3
    for a in archives:
        with zipfile.ZipFile(a) as z:
            for i in z.infolist():
                if re.fullmatch(r'raw/Alice\d{4}b?\.(vhdr|vmrk|eeg)',i.filename,re.I):
                    assert i.filename not in index;index[i.filename]=(a,i.filename,i.file_size,i.CRC)
    def read(k):
        a,m,_,_=index[k]
        with zipfile.ZipFile(a) as z:return z.read(m)
    manifest=[]
    for record,tt in t.groupby('record',sort=True):
        prefix='raw/'+record;a,m,n,crc=index[prefix+'.eeg'];assert f'{crc:08x}'==str(qc.loc[record,'raw_member_crc32']).lower()
        target=out/(record+'_voltage.npz');status=out/(record+'_status.json');trials=out/(record+'_trials.csv');source={'archive':a.name,'member':m,'crc32':f'{crc:08x}','size':n,'trial_table_sha256':sha(tf),'spec_hash':hashlib.sha256(json.dumps(SPEC,sort_keys=True).encode()).hexdigest(),'code_sha256':sha(Path(__file__)),'reconstruction_code_sha256':sha(Path(__file__).with_name('reconstruct_eeg.py')),'header_crc32':f'{index[prefix+".vhdr"][3]:08x}','marker_crc32':f'{index[prefix+".vmrk"][3]:08x}'}
        if target.exists() and status.exists() and trials.exists():
            q=json.loads(status.read_text());
            if q.get('source')==source and q.get('npz_sha256')==sha(target) and q.get('trials_sha256')==sha(trials):manifest.append(q);print(record,'resumed',flush=True);continue
        h=decode(read(prefix+'.vhdr'));mk=decode(read(prefix+'.vmrk'));fs,names,scale=parse_header(h)
        with tempfile.TemporaryDirectory() as temp:
            local=Path(temp)/'signal.bin'
            with zipfile.ZipFile(a) as z,z.open(m) as src,local.open('wb') as dst:shutil.copyfileobj(src,dst,2**20)
            assert local.stat().st_size==n and n%(2*len(names))==0;raw=np.memmap(local,dtype='<i2',mode='r').reshape(-1,len(names));A,q=extract(h,mk,raw,tt,record);del raw
        # Save compact 50-ms features, never raw waveforms; atomically replace when complete.
        tmp=out/(record+'_tmp.npz');np.savez_compressed(tmp,**A);os.replace(tmp,target);tt.to_csv(trials,index=False);q.update(source=source,npz_sha256=sha(target),trials_sha256=sha(trials));status.write_text(json.dumps(q,indent=2));manifest.append(q);print(record,q['trials'],q['valid_bins'],flush=True)
    assert len(manifest)==t.record.nunique();(out/'manifest.json').write_text(json.dumps(manifest,indent=2));analyze(out)
    with zipfile.ZipFile(out/'erp_representation_results.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(out.glob('*')):
            if p.is_file() and p.suffix not in ['.npz','.zip'] and not p.name.endswith('_trials.csv'):z.write(p,p.name)
    # Features stay privately on Drive and may be reused for finer secondary analyses.
    print('RETURN',out/'erp_representation_results.zip',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    with threadpool_limits(limits=1):run(a.root,a.out)
