from secondary import *

def predict(t,X,U,mode):
    h=(t.hand=='Direita').to_numpy();c=t.correct.to_numpy()==1;g=np.array([(V.index(v)+P.index(p))%4 for v,p in zip(t['view'],t.posture)]);n=len(t)
    res={k:np.full(n,np.nan) for k in ['aux','eeg','residual','combined']}
    for k in range(4):
        te=g==k;tr=(~te)&c
        if not te.any():continue
        if tr.sum()<20 or len(np.unique(h[tr]))<2:return None
        w=balance(h[tr]);us=StandardScaler().fit(U[tr],sample_weight=w);xs=StandardScaler().fit(X[tr],sample_weight=w)
        u=us.transform(U);x=xs.transform(X)
        # Train-only regularized linear regression of EEG on auxiliary measurements.
        # Includes temporal bins independently, plus cross-bin covariates.
        m=Ridge(alpha=max(1.,len(u[tr])*.01)).fit(u[tr],x[tr]);z=x-m.predict(u)
        for key,F in [('aux',u),('eeg',x),('residual',z),('combined',np.c_[z/np.sqrt(z.shape[1]),u/np.sqrt(u.shape[1])])]:
            if key=='combined':
                # Unit total block variance after standardization, not a 174-vs-18 feature-count advantage.
                model=Ridge(alpha=.5*len(F[tr])/max(1.,F.shape[1]/2)).fit(F[tr],h[tr].astype(float),sample_weight=w)
            else:
                sc=StandardScaler().fit(F[tr],sample_weight=w);F=sc.transform(F);model=Ridge(alpha=.5*max(len(F[tr]),F.shape[1])).fit(F[tr],h[tr].astype(float),sample_weight=w)
            res[key][te]=(model.predict(F[te])-.5)/max(np.std(model.predict(F[tr])),1e-8)
    if not all(np.isfinite(x).all() for x in res.values()):return None
    return {k+'_'+label:(auc(h,v,c) if label=='correct' else 1-auc(h,v,~c)) for k,v in res.items() for label in ['correct','error']}

if __name__=='__main__':
 with threadpool_limits(limits=1):
    rows=[];enc=[]
    for subject in sorted(T.subject.unique()):
        t0,A=load(subject)
        for scope in ['original','short_matched']:
            v=selected(t0,A,long=scope=='original');t=t0[v].reset_index(drop=True)
            if len(t)<40:continue
            for mode in ['csd','car','csd_posterior']:
                x=A['car' if mode=='car' else 'csd'][v];
                if mode=='csd_posterior':x=x[:,:,post]
                f=[x[:,j].reshape(len(t),3,2,-1).mean(2).reshape(len(t),-1).astype(float) for j in ix]
                e=encoding(t,f)
                if e:enc.append(dict(subject=subject,scope=scope,mode=mode,**e))
                u=A['aux'][v];good=np.isfinite(u[:,np.concatenate(ix)]).all(axis=(0,1));u=u[:,:,good];
                if not u.shape[-1]:continue
                uf=[u[:,j].reshape(len(t),3,2,-1).mean(2).reshape(len(t),-1).astype(float) for j in ix]
                for j,(win,*_) in enumerate(windows):
                    a=predict(t,f[j],uf[j],mode)
                    if a:rows.append(dict(subject=subject,scope=scope,mode=mode,win=win,n=len(t),errors=int((t.correct==0).sum()),**a))
        print(subject,flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/'aux_control_participants.csv',index=False);en=pd.DataFrame(enc);en.to_csv(OUT/'encoding_timepattern_participants.csv',index=False)
    r=[]
    for (scope,mode,win),g in d.groupby(['scope','mode','win']):
        for label in ['correct','error']:
            for k in ['aux','eeg','residual','combined']:
                n,mean,lo,hi,p=infer(g[k+'_'+label],.5);r.append(dict(scope=scope,mode=mode,win=win,test=k+'_'+label,n=n,mean=mean,lo=lo,hi=hi,p=p))
            for k in ['eeg','residual','combined']:
                n,mean,lo,hi,p=infer(g[k+'_'+label]-g['aux_'+label]);r.append(dict(scope=scope,mode=mode,win=win,test=k+'_minus_aux_'+label,n=n,mean=mean,lo=lo,hi=hi,p=p))
    r=pd.DataFrame(r);r.to_csv(OUT/'aux_control_summary.csv',index=False)
    z=[]
    for (scope,mode),g in en.groupby(['scope','mode']):
        for k,x in [('early',g.encode_early),('early_minus_baseline',g.encode_early-g.encode_baseline),('early_minus_response',g.encode_early-g.encode_response)]:
            n,mean,lo,hi,p=infer(x);z.append(dict(scope=scope,mode=mode,test=k,n=n,mean=mean,lo=lo,hi=hi,p=p))
    z=pd.DataFrame(z);z.to_csv(OUT/'encoding_timepattern_summary.csv',index=False)
    print(r[(r.scope=='short_matched')&(r.win=='response')].to_string(index=False));print(z.to_string(index=False))
