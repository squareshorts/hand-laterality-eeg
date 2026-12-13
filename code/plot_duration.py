"""Create vector figures from the public aggregate result tables."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

def plot(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':10,'axes.titlesize':11})
    c1='#2166ac';c2='#b35806';t=np.linspace(0,1.4,600);f=lambda x:3*np.exp(-((x-.55)/.24)**2)-2*np.exp(-((x-.95)/.26)**2)
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8),gridspec_kw={'width_ratios':[1.3,1]},layout='constrained')
    a=ax[0];a.plot(t,f(t),c='0.18',lw=1.8);a.axhline(0,c='0.8',lw=.7);a.axvspan(.85-.4,.85-.1,color=c1,alpha=.15);a.axvspan(1.2-.4,1.2-.1,color=c2,alpha=.15);a.axvline(.85,c=c1,ls=':',lw=1.5);a.axvline(1.2,c=c2,ls=':',lw=1.5);a.set(xlabel='Time after stimulus (s)',ylabel='Shared waveform (a.u.)',title='A   Stimulus-aligned activity',xlim=(0,1.4));
    b=ax[1];q=np.linspace(-.4,-.1,200)
    for rt,c,label in [(.85,c1,'RT = 0.85 s'),(1.2,c2,'RT = 1.20 s')]:b.plot(q,f(rt+q),c=c,lw=2,label=label)
    b.set(xlabel='Time before response (s)',title='B   Response-aligned features',xlim=(-.4,-.1));b.axhline(0,c='0.8',lw=.7);b.legend(frameon=False,fontsize=8,loc='best');fig.savefig(out/'figure1.pdf',bbox_inches='tight');plt.close(fig)
    d=pd.read_csv(root/'duration_calibrated_summary.csv');e=pd.read_csv(root/'duration_template_summary.csv');fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),layout='constrained',gridspec_kw={'width_ratios':[1.3,1]});
    for a in ax:a.axhline(0,color='0.4',lw=.8,ls='--');a.set_ylabel('Incremental error reduction (%)');a.grid(axis='y',alpha=.14)
    for j,(mode,c,label) in enumerate([('csd',c1,'CSD'),('car',c2,'CAR')]):
        z=d[(d['mode']==mode)&(d.rtmin==800)&(d.metric=='gain')].set_index('window').loc[['base','early','middle','late']];x=np.arange(4)+(-.11 if j==0 else .11);ax[0].errorbar(x,z['mean'],yerr=[z['mean']-z.lo,z.hi-z['mean']],fmt='o',color=c,lw=1.6,capsize=3,label=label)
        z=e[(e['mode']==mode)&(e.metric=='gain')].set_index('window').loc[['actual','residual']];x=np.arange(2)+(-.11 if j==0 else .11);ax[1].errorbar(x,z['mean'],yerr=[z['mean']-z.lo,z.hi-z['mean']],fmt='o',color=c,lw=1.6,capsize=3)
    ax[0].set_xticks(range(4),['Baseline','Early','Middle','Pre-response'],rotation=20,ha='right');ax[0].set_title('A   Four EEG intervals');ax[0].set_ylim(-1.3,5.8);ax[0].legend(loc='upper left',frameon=False);ax[1].set_xticks(range(2),['Observed','Template\nsubtracted']);ax[1].set_title('B   Matched template control');ax[1].set_ylim(-2.1,8.1);fig.savefig(out/'figure2.pdf',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('out',type=Path);p=a.parse_args();plot(p.root,p.out)
