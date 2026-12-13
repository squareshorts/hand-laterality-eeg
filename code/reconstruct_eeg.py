"""Recover aligned, trial-level EEG features directly from private source ZIP archives.
No raw recordings or names leave the Drive project. Participant IDs are recording numbers.
"""
import argparse, collections, csv, io, json, pathlib, re, shutil, tempfile, zipfile, hashlib
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy import signal
from pathlib import Path

WINDOWS={'baseline_primary':(-.85,-.25),'primary':(.15,.75),
         'baseline_short':(-.75,-.25),'early':(.05,.55),'late':(.45,.95),
         'response_pre':(-.60,-.10)}
PAIRS={'primary':'baseline_primary','early':'baseline_short','late':'baseline_short','response_pre':'baseline_short'}
BANDS={'alpha':(8,12),'beta':(14,25),'alpha_thesis':(8.3,11.7),'beta_thesis':(14.2,24.2),'high_frequency':(30,45)}
ROI={'central_left':['C5','C3','C1'],'central_right':['C2','C4','C6'],
     'centroparietal_left':['CP5','CP3','CP1'],'centroparietal_right':['CP2','CP4','CP6'],
     'parietal_left':['P5','P3','P1'],'parietal_right':['P2','P4','P6'],
     'occipital_left':['PO7','PO3','O1'],'occipital_right':['O2','PO4','PO8'],
     'frontal_left':['F5','F3','F1'],'frontal_right':['F2','F4','F6']}
MODES=['average_eog','average_uncorrected','mastoids_eog']


def load_behavior(path):
    with zipfile.ZipFile(path) as z:
        pick=lambda n:next(i for i in z.namelist() if Path(i).name==n)
        cols=['date','time','player','map','phase','assignment_code','block_code','image','response','rt_ms']
        d=pd.read_csv(io.BytesIO(z.read(pick('logJogo.csv'))),header=None,names=cols)
        m=pd.read_excel(io.BytesIO(z.read(pick('Atributos das mãos.xlsx'))));m.columns=['hand','posture','view','angle','image']
    d['player']=d.player.str.strip().str.casefold()
    d=d.merge(m,on='image',how='left',validate='many_to_one')
    d['correct']=(d.response.str.casefold()==d.hand.str.casefold()).astype(int)
    d['day']=pd.to_datetime(d.date,dayfirst=True).dt.strftime('%Y%m%d')
    d['trial']=d.groupby('player',sort=False).cumcount()+1
    assert len(d)==7353 and d.hand.notna().all()
    return d


def parse_header(h):
    if re.search(r'^DataOrientation=MULTIPLEXED',h,re.M) is None or re.search(r'^BinaryFormat=INT_16',h,re.M) is None: raise ValueError('Unsupported binary layout')
    fs=1e6/float(re.search(r'^SamplingInterval=([^\r\n]+)',h,re.M).group(1))
    channels=re.findall(r'^Ch\d+=([^,]+),[^,]*,([^,]+),([^\r\n,]+)',h,re.M)
    names=[x[0] for x in channels]; scale=np.array([float(x[1]) for x in channels]);
    if any(x[2] not in ('µV','uV','μV') for x in channels):raise ValueError('Unsupported channel unit')
    assert len(names)==int(re.search(r'^NumberOfChannels=(\d+)',h,re.M).group(1))
    return fs,names,scale


def align(marker,behavior,record,fs):
    day=re.search(r'New Segment,,\d+,\d+,\d+,(\d{8})',marker).group(1)
    events=[(int(c),int(t)-1) for c,t in re.findall(r'Mk\d+=Stimulus,S\s*(\d+),(\d+),',marker)]
    offset=1 if record=='Alice0001' else 0
    stim=[(i,c+offset,t) for i,(c,t) in enumerate(events) if 1-offset<=c<=192-offset]
    # Date grounds the match; sequence, response side, accuracy and reaction time verify it independently.
    matches=[]
    for _,g in behavior[behavior.day==day].groupby('player',sort=False):
        g=g.reset_index(drop=True); sm=SequenceMatcher(None,[x[1] for x in stim],g.image.tolist(),autojunk=False)
        pairs=[(i+k,j+k) for i,j,n in sm.get_matching_blocks() for k in range(n)]
        rows=[]
        for i,j in pairs:
            ei,im,s=stim[i]; row=g.iloc[j]
            if ei+1>=len(events):continue
            c,t=events[ei+1]
            # Extra trigger bit 10 is seen on occasional responses. Lower digit gives response class.
            if c not in (201,202,203,204,211,212,213,214):continue
            base=c%10; side='Direita' if base in (1,2) else 'Esquerda'; correct=int(base in (2,4))
            rt_eeg=(t-s)*1000/fs; err=rt_eeg-row.rt_ms
            if side!=row.response or correct!=row.correct or abs(err)>150:continue
            rows.append(dict(record=record,subject=record[:9],trial=int(row.trial),block=(int(row.trial)-1)//96+1,image=int(im),hand=row.hand,posture=row.posture,view=row['view'],angle=int(row.angle),response=row.response,correct=int(row.correct),rt_ms=int(row.rt_ms),rt_eeg_ms=float(rt_eeg),marker_offset_ms=float(err),stimulus_sample=s,response_sample=t,trigger_code=c))
        matches.append((len(rows),rows,len(g)))
    matches.sort(key=lambda x:x[0],reverse=True)
    if not matches or (len(matches)>1 and matches[0][0]==matches[1][0]):raise ValueError('No unique date/sequence/response match')
    n,rows,nlog=matches[0]
    # Full recordings must have complete experimental log; pilot segments can be partial.
    return pd.DataFrame(rows),dict(record=record,stimulus_markers=len(stim),matched_trials=n,log_trials=nlog,median_offset_ms=float(np.median([r['marker_offset_ms'] for r in rows])) if n else None,max_abs_offset_ms=float(max(abs(r['marker_offset_ms']) for r in rows)) if n else None)


def power(x,fs,lo,hi):
    n=len(x); nfft=max(2048,2**int(np.ceil(np.log2(n)))); taper=signal.windows.hann(n,sym=False)
    xx=signal.detrend(x,axis=0,type='linear')*taper[:,None]
    f=np.fft.rfftfreq(nfft,1/fs); p=np.abs(np.fft.rfft(xx,n=nfft,axis=0))**2/(fs*np.sum(taper*taper))
    p[1:-1]*=2
    return p[(f>=lo)&(f<=hi)].sum(axis=0)*(fs/nfft)


def prepare(raw,names,scale,fs):
    # Estimate session-wide channel quality and ocular regression from independently detrended 1 s segments.
    eeg=[i for i,n in enumerate(names) if not n.upper().startswith(('EOG','EMG','ECG','AUX'))]
    eog=[i for i,n in enumerate(names) if n.upper().startswith('EOG')]
    emg=[i for i,n in enumerate(names) if n.upper().startswith('EMG')]
    step=max(1,int(fs//100)); sec=int(fs); rows=[]
    for s in range(0,len(raw)-sec+1,sec):
        w=np.asarray(raw[s:s+sec:step],dtype=float)*scale
        rows.append(signal.detrend(w,axis=0,type='linear'))
    sample=np.concatenate(rows,axis=0)
    mad=1.4826*np.median(np.abs(sample-np.median(sample,axis=0)),axis=0)
    med=np.median(mad[eeg]); good=[i for i in eeg if mad[i]>=max(.05,.05*med) and mad[i]<=max(35,5*med)]
    if len(good)<20:raise ValueError('Too few globally usable EEG channels')
    avg=sample[:,good].mean(axis=1); mast=[names.index(x) for x in ['TP9','TP10'] if x in names]
    mast_ok=len(mast)==2 and all(i in good for i in mast)
    refs={'average_eog':avg,'average_uncorrected':avg,'mastoids_eog':sample[:,mast].mean(axis=1) if mast_ok else None}
    betas={}
    for mode,ref in refs.items():
        if ref is None or not eog or mode.endswith('uncorrected'):
            betas[mode]=None;continue
        X=sample[:,eog]-ref[:,None]; Y=sample[:,eeg]-ref[:,None]
        # Fit all channels with robust clipping by channel; coefficient estimates use no task labels.
        valid=np.max(np.abs(X),axis=1)<300
        beta=np.zeros((len(eog),len(eeg)))
        for j in range(len(eeg)):
            v=valid & (np.abs(Y[:,j])<max(100,8*mad[eeg[j]]))
            if v.sum()>100: beta[:,j]=np.linalg.lstsq(X[v],Y[v,j],rcond=1e-6)[0]
        betas[mode]=beta
    return eeg,eog,emg,good,mast,mast_ok,betas,mad


def compute_record(header,marker,raw,behavior,record,out):
    fs,names,scale=parse_header(header)
    if raw.ndim!=2 or raw.shape[1]!=len(names):raise ValueError('Signal/header mismatch')
    trials,q=align(marker,behavior,record,fs)
    if trials.empty:raise ValueError('No aligned trials')
    if not set(trials['view'])<= {'Dorso','Palma','Polegar','Mínimo'} or not set(trials['posture'])<= {'Aberta','Garra','Telefone','Tesoura'}:raise ValueError('Invalid stimulus attributes')
    if trials.duplicated(['subject','trial']).any():raise ValueError('Duplicate trial mapping')
    eeg,eog,emg,good,mast,mast_ok,betas,mad=prepare(raw,names,scale,fs)
    ch=[names[i] for i in eeg]; g=np.array([i in good for i in eeg]);
    vals=np.full((len(trials),len(MODES),len(PAIRS),len(BANDS),len(eeg)),np.nan,np.float32)
    base=np.full_like(vals,np.nan); ptp=np.full((len(trials),len(MODES),len(PAIRS),len(eeg)),np.nan,np.float32)
    auxiliary=[]
    for j,r in enumerate(trials.itertuples(index=False)):
        cache={}; aux=dict(record=record,trial=r.trial)
        for w,(a,b) in WINDOWS.items():
            anchor=r.response_sample if w=='response_pre' else r.stimulus_sample
            st=anchor+int(round(a*fs)); en=anchor+int(round(b*fs));
            # 100 ms guard interval before pedal response for all stimulus-locked activity windows.
            # Response-locked window must also lie fully after stimulus onset (50 ms guard).
            valid=(st>=0 and en<=len(raw) and en>st and (w.startswith('baseline') or (en<=r.response_sample-int(round(.10*fs)) and st>=r.stimulus_sample+int(round(.05*fs)))))
            aux[w+'_valid']=bool(valid)
            if not valid:continue
            x=np.asarray(raw[st:en],dtype=float)*scale
            xd=signal.detrend(x,axis=0,type='linear')
            aux[w+'_eog_ptp']=float(np.max(np.ptp(xd[:,eog],axis=0))) if eog else np.nan
            aux[w+'_emg_power']=float(np.mean(power(xd[:,emg],fs,70,110))) if emg else np.nan
            for mode in MODES:
                if mode=='mastoids_eog' and not mast_ok:continue
                ref=xd[:,mast].mean(axis=1) if mode=='mastoids_eog' else xd[:,good].mean(axis=1)
                Y=xd[:,eeg]-ref[:,None]
                if betas[mode] is not None:Y=Y-(xd[:,eog]-ref[:,None])@betas[mode]
                Y=signal.detrend(Y,axis=0,type='linear'); pp=np.ptp(Y,axis=0)
                # Retain power and artifact measures separately for sensitivity thresholds.
                n=len(Y); nfft=max(2048,2**int(np.ceil(np.log2(n)))); taper=signal.windows.hann(n,sym=False)
                f=np.fft.rfftfreq(nfft,1/fs); p=np.abs(np.fft.rfft(Y*taper[:,None],n=nfft,axis=0))**2/(fs*np.sum(taper*taper));p[1:-1]*=2
                powers=np.array([p[(f>=lo)&(f<=hi)].sum(axis=0)*fs/nfft for lo,hi in BANDS.values()]);powers[:,~g]=np.nan; pp[~g]=np.nan
                cache[(w,mode)]=(powers,pp)
        for k,mode in enumerate(MODES):
            for l,(w,b) in enumerate(PAIRS.items()):
                if (w,mode) not in cache or (b,mode) not in cache:continue
                a,p1=cache[(w,mode)]; bb,p0=cache[(b,mode)]
                with np.errstate(divide='ignore',invalid='ignore'):
                    vals[j,k,l]=10*np.log10(a/bb);base[j,k,l]=10*np.log10(bb)
                ptp[j,k,l]=np.maximum(p1,p0)
        auxiliary.append(aux)
    out.mkdir(parents=True,exist_ok=True)
    trials.to_csv(out/f'{record}_trials.csv',index=False)
    pd.DataFrame(auxiliary).to_csv(out/f'{record}_aux.csv',index=False)
    np.savez_compressed(out/f'{record}_features.npz',erd_db=vals,baseline_db=base,peak_to_peak_uv=ptp,channels=np.array(ch),modes=np.array(MODES),windows=np.array(list(PAIRS)),bands=np.array(list(BANDS)),good_channels=g)
    q.update(sfreq=fs,channels=len(names),eeg_channels=len(eeg),eog_channels=len(eog),emg_channels=len(emg),good_eeg_channels=len(good),duration_seconds=len(raw)/fs,mastoid_reference_available=mast_ok,excluded_global_channels=[names[i] for i in eeg if i not in good],primary_window_eligible=int(pd.DataFrame(auxiliary).primary_valid.sum()),status='ok')
    return q


def decode(b):
    for enc in ('utf-8-sig','cp1252','latin1'):
        try:return b.decode(enc)
        except UnicodeError:pass
    raise ValueError('Cannot decode text')


def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    behavior=load_behavior(next(root.glob('04_Game_data/dado_jogo*.zip')))
    raw_dir=root/'03_Raw_data_archives'; arc=sorted(raw_dir.glob('raw-*.zip'))
    if len(arc)!=3:raise RuntimeError(f'Expected 3 raw ZIPs, found {len(arc)}')
    index={}
    for a in arc:
        with zipfile.ZipFile(a) as z:
            for i in z.infolist():
                # Select numbered recordings only, exclude redundant nested copy.
                if re.fullmatch(r'raw/Alice\d{4}b?\.(vhdr|vmrk|eeg)',i.filename,re.I):
                    if i.filename in index:raise RuntimeError('Ambiguous archive member')
                    index[i.filename]=(a,i.filename,i.file_size,i.CRC)
    records=sorted({Path(n).stem for n in index})
    print('Found',len(records),'recordings (23 numbered IDs plus split 0006b)')
    results=[]
    # Recover original scripts for cohort determination, without executing archived software.
    scripts=out/'original_protocol_files';scripts.mkdir(exist_ok=True)
    selected={'comportamento7.m','Alice_preprocessing.m','preprocessing_alice1.m','preprocessing_alice2.m','preprocessing_alice3.m','preprocessing_alice5.m','preprocessing_alice5_2.m','newtimef_paper.m','alice_features_extraction.m','alice_features_extraction_newtimef.m','trials2remove.xlsx','Atributos das mãos2.xlsx','timeFeaturesExtraction.xlsx','photo_test.m'}
    for a in sorted((root/'01_Alice_export_20261206T210239').glob('*.zip')):
        with zipfile.ZipFile(a) as z:
            for i in z.infolist():
                if Path(i.filename).name in selected and i.file_size<2*1024*1024 and not i.is_dir():
                    dest=scripts/(hashlib.sha256(i.filename.encode()).hexdigest()[:10]+'_'+Path(i.filename).name)
                    dest.write_bytes(z.read(i))
    def read(key):
        a,m,_,_=index[key]
        with zipfile.ZipFile(a) as z:return z.read(m)
    for record in records:
        prefix='raw/'+record
        if not all(prefix+ext in index for ext in ('.vhdr','.vmrk','.eeg')):
            results.append(dict(record=record,status='missing_triplet'));continue
        try:
            h=decode(read(prefix+'.vhdr'));mark=decode(read(prefix+'.vmrk'));fs,names,scale=parse_header(h)
            # Resume from completed per-record feature bundles.
            status_path=out/f'{record}_status.json'
            if status_path.exists() and all((out/f'{record}_{suffix}').exists() for suffix in ('trials.csv','aux.csv','features.npz')):
                q=json.loads(status_path.read_text());results.append(q);print(record,'resumed',flush=True);continue
            # Primary cohort prioritizes all 20 full 66-channel EEG+EMG recordings. Process other raw sessions separately as well.
            # One file streamed to local temporary disk at a time; ZIP CRC validated automatically at EOF.
            a,m,n,crc=index[prefix+'.eeg']
            with tempfile.TemporaryDirectory() as td:
                local=Path(td)/'signal.bin'
                with zipfile.ZipFile(a) as z,z.open(m) as src,local.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                if local.stat().st_size!=n or n%(2*len(names)):raise ValueError('Signal length mismatch')
                raw=np.memmap(local,dtype='<i2',mode='r').reshape(-1,len(names))
                q=compute_record(h,mark,raw,behavior,record,out);del raw
            q['raw_member_crc32']=f'{crc:08x}';status_path.write_text(json.dumps(q,indent=2));results.append(q);print(record,q['matched_trials'],q['primary_window_eligible'],q['good_eeg_channels'],flush=True)
        except Exception as e:
            q=dict(record=record,status='failed',error=str(e));results.append(q);print(q,flush=True)
        pd.DataFrame(results).to_csv(out/'recording_qc.csv',index=False)
    pd.DataFrame(results).to_csv(out/'recording_qc.csv',index=False)
    (out/'analysis_design.json').write_text(json.dumps(dict(windows=WINDOWS,pairs=PAIRS,bands=BANDS,regions=ROI,modes=MODES,notes='All effects exploratory; same-duration detrended Hann windows, response guard; original cohort pending. Peak-to-peak, baseline powers and EOG/EMG measures exported for rejection and sensitivity analyses.'),indent=2))
    target=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out))
    print('SAVED',target,'bytes',target.stat().st_size,flush=True)
    return target

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root');ap.add_argument('out');a=ap.parse_args();run(a.root,a.out)
