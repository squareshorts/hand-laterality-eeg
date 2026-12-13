"""Focused response-laterality validation on original BrainVision signals.
Uses only pre-specified windows, fixed symmetric ROIs, and reference-invariant CSD.
The hypothesis was discovered in the same dataset: this is a sensitivity analysis, not independent confirmation.
"""
from pathlib import Path
import argparse, tempfile, zipfile, shutil, re, json, hashlib, warnings, os
import numpy as np, pandas as pd
from scipy import signal, stats
import mne
from reconstruct_eeg import load_behavior, parse_header, align, decode, prepare, power, ROI

WINDOWS={'baseline':(-.75,-.25),'early':(.05,.55),'response_pre':(-.60,-.10)}
BANDS={'alpha':(8,12),'beta':(14,25),'high_frequency':(30,45)}
REGIONS={r:(ROI[r+'_left'],ROI[r+'_right']) for r in ['central','centroparietal','occipital','frontal','parietal']}
MODES=['average_eog','mastoids_eog','csd_eog','csd_uncorrected','csd_lambda4']
HIST=set(range(1,24))-{5,17,20}

def csd_weights(chs,reg):
    info=mne.create_info(chs,1000.,ch_types='eeg'); info.set_montage('standard_1020',on_missing='raise')
    ev=mne.EvokedArray(np.eye(len(chs)),info,tmin=0.,verbose=False)
    with mne.utils.use_log_level('ERROR'):
        w=mne.preprocessing.compute_current_source_density(ev,sphere='auto',lambda2=reg,stiffness=4,n_legendre_terms=50).data
    assert np.max(np.abs(w.sum(axis=1)))/np.max(np.abs(w))<1e-9,'CSD not reference invariant'
    return w

def extract(h,marker,raw,behavior,record):
    fs,names,scale=parse_header(h); trials,q=align(marker,behavior,record,fs)
    eeg,eog,emg,good,mast,mast_ok,betas,mad=prepare(raw,names,scale,fs)
    chs=[names[i] for i in eeg]; gi=[eeg.index(i) for i in good]; gc=[chs[j] for j in gi]
    w1=csd_weights(gc,1e-5); w2=csd_weights(gc,1e-4)
    for lr in REGIONS.values():
        assert all(x in gc for x in lr[0]+lr[1]),'Missing predefined ROI electrode'
    regidx={r:([gc.index(x) for x in lr[0]],[gc.index(x) for x in lr[1]]) for r,lr in REGIONS.items()}
    used=sorted(set(sum([list(l)+list(r) for l,r in regidx.values()],[]))); ix={v:i for i,v in enumerate(used)}
    ind={r:([ix[x] for x in l],[ix[x] for x in rr]) for r,(l,rr) in regidx.items()}
    # Compare methods on the same original-voltage artifact screen.
    out=[]
    for trial in trials.itertuples(index=False):
        for wn,(a,b) in WINDOWS.items():
            anchor=trial.response_sample if wn=='response_pre' else trial.stimulus_sample
            st=anchor+round(a*fs); en=anchor+round(b*fs)
            valid=st>=0 and en<=len(raw) and en>st and (wn=='baseline' or (st>=trial.stimulus_sample+round(.05*fs) and en<=trial.response_sample-round(.10*fs)))
            if not valid:continue
            x=signal.detrend(np.asarray(raw[st:en],dtype=float)*scale,axis=0,type='linear')
            avg=x[:,good].mean(axis=1); y=x[:,eeg]-avg[:,None]; corr=y-(x[:,eog]-avg[:,None])@betas['average_eog'] if betas['average_eog'] is not None else y
            corr=corr[:,gi]; y=y[:,gi]
            if mast_ok:
                ma=x[:,mast].mean(axis=1); m=x[:,eeg]-ma[:,None]; m=m-(x[:,eog]-ma[:,None])@betas['mastoids_eog'] if betas['mastoids_eog'] is not None else m; m=m[:,gi]
            else:m=np.full_like(corr,np.nan)
            item=dict(record=record,subject=trial.subject,trial=trial.trial,window=wn,ptp=float(np.max(np.ptp(corr[:,used],axis=0))),eog_max=float(np.max(np.ptp(x[:,eog],axis=0))) if eog else np.nan,emg_max=float(np.max(power(x[:,emg],fs,70,110))) if emg else np.nan)
            # Separate bilateral auxiliary channels; signs are not interpreted anatomically without documentation.
            if len(eog)>=2:
                xx=x[:,eog[0]]-x[:,eog[1]];item['eog_diff_ptp']=float(np.ptp(xx));item['eog_diff_alpha']=float(power(xx[:,None],fs,8,12)[0]);item['eog_diff_beta']=float(power(xx[:,None],fs,14,25)[0])
            if len(emg)==2:
                mm=power(x[:,emg],fs,70,110);item['emg_log_ratio']=float(np.log((mm[1]+1e-12)/(mm[0]+1e-12)))
            n=len(corr); nfft=max(2048,2**int(np.ceil(np.log2(n)))); taper=signal.windows.hann(n,sym=False); freqs=np.fft.rfftfreq(nfft,1/fs)
            def fft(z):return np.fft.rfft(signal.detrend(z,axis=0,type='linear')*taper[:,None],n=nfft,axis=0)
            # CSD is linear, so it can be applied to complex spectral coefficients directly.
            fc=fft(corr); fu=fft(y); fm=fft(m)
            for mode,ff in [('average_eog',fc[:,used]),('mastoids_eog',fm[:,used]),('csd_eog',fc@w1[used,:].T),('csd_uncorrected',fu@w1[used,:].T),('csd_lambda4',fc@w2[used,:].T)]:
                pp=np.abs(ff)**2/(fs*np.sum(taper*taper));pp[1:-1]*=2
                for band,(lo,hi) in BANDS.items():
                    pw=pp[(freqs>=lo)&(freqs<=hi)].sum(axis=0)*fs/nfft
                    with np.errstate(divide='ignore',invalid='ignore'):db=10*np.log10(pw)
                    for rg,(li,ri) in ind.items():
                        item[f'{mode}_{rg}_{band}']=float(np.mean(db[ri])-np.mean(db[li]))
            out.append(item)
    q.update(record=record,status='ok',nrows=len(out),nchannels=len(gc),n_eog=len(eog),n_emg=len(emg),csd_error=float(np.max(np.abs(w1.sum(axis=1)))/np.max(np.abs(w1))),eog_names=[names[i] for i in eog],emg_names=[names[i] for i in emg]);return trials,pd.DataFrame(out),q

def run(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    behavior=load_behavior(next(root.glob('04_Game_data/dado_jogo*.zip')));index={}
    for a in sorted((root/'03_Raw_data_archives').glob('raw-*.zip')):
        with zipfile.ZipFile(a) as z:
            for i in z.infolist():
                if re.fullmatch(r'raw/Alice\d{4}b?\.(vhdr|vmrk|eeg)',i.filename,re.I):
                    if i.filename in index:raise RuntimeError('Ambiguous input')
                    index[i.filename]=(a,i.filename,i.file_size,i.CRC)
    records=sorted({Path(n).stem for n in index}); assert len(records)==24
    def read(key):
        a,m,_,_=index[key]
        with zipfile.ZipFile(a) as z:return z.read(m)
    for record in records:
        status=out/f'{record}_status.json';feat=out/f'{record}_csd.csv.gz';tr=out/f'{record}_trials.csv'
        if status.exists() and feat.exists() and tr.exists() and json.loads(status.read_text()).get('status')=='ok':print(record,'resumed',flush=True);continue
        prefix='raw/'+record
        try:
            h=decode(read(prefix+'.vhdr'));mark=decode(read(prefix+'.vmrk'));fs,names,scale=parse_header(h); a,m,n,crc=index[prefix+'.eeg']
            with tempfile.TemporaryDirectory() as td:
                local=Path(td)/'signal.bin'
                with zipfile.ZipFile(a) as z,z.open(m) as src,local.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
                if local.stat().st_size!=n or n%(2*len(names)):raise RuntimeError('Signal size mismatch')
                raw=np.memmap(local,dtype='<i2',mode='r').reshape(-1,len(names)); t,f,q=extract(h,mark,raw,behavior,record);del raw
            t.to_csv(tr,index=False);f.to_csv(feat,index=False,compression='gzip');q['crc32']=f'{crc:08x}';status.write_text(json.dumps(q,indent=2));print(record,len(t),len(f),flush=True)
        except Exception as e:status.write_text(json.dumps(dict(record=record,status='failed',error=repr(e))));print(record,'FAILED',e,flush=True)
    qc=pd.DataFrame([json.loads(p.read_text()) for p in sorted(out.glob('*_status.json'))]);qc.to_csv(out/'csd_qc.csv',index=False);print(qc[['record','status','matched_trials','nrows']].to_string(index=False))
    assert (qc.status=='ok').sum()==24,'Incomplete extraction; inspect status files and rerun failed recordings'
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('out');a=p.parse_args();run(a.root,a.out)
