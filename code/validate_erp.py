import itertools, numpy as np, pandas as pd
import erp_cohort as e
from threadpoolctl import threadpool_limits
rng=np.random.default_rng(4312)
t=pd.DataFrame(itertools.product(['Direita','Esquerda'],['Dorso','M\u00ednimo','Palma','Polegar'],['Aberta','Garra','Telefone','Tesoura'],[0,60,120,180,240,300]),columns=['hand','view','posture','angle']);t['subject']='synthetic';t['correct']=(rng.random(len(t))>.2).astype(int);h=np.where(t.hand=='Direita',1,-1);choice=h*np.where(t.correct,1,-1);ang=np.deg2rad(t.angle.to_numpy());g=e.grouping(t)
for k in range(4):
 assert set(zip(t.loc[g==k,'view'],t.loc[g==k,'posture'])).isdisjoint(set(zip(t.loc[g!=k,'view'],t.loc[g!=k,'posture'])))
F=rng.normal(size=(len(t),14,58));F[:,4:7,0]+=3*np.cos(ang)[:,None];F[:,4:7,1]+=3*np.sin(ang)[:,None];F[:,4:7,2]+=3*h[:,None];F[:,11:14,2]+=3*choice[:,None]
with threadpool_limits(limits=1):r,m=e.analyze_subject(t,F,'csd')
print({k:r[k] for k in ['orientation_early','orientation_baseline','orientation_loss_gain_early','error_early','error_response']})
assert r['orientation_early']>.6 and r['error_early']>.8 and r['error_response']<.2
assert len(m)==14**2 and e.infer(np.array([1,1,1]))['p']==.25
print('Synthetic orientation and choice-transition recovery, disjoint stimulus folds and sign-flip check passed.')
