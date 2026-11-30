#!/usr/bin/env python3
"""Exploratory secondary analysis; no training or checkpoint inference."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, balanced_accuracy_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K=['init','order']; SOURCE='557b2bd59be1478968a1b3bf3d20619123582fa1'
PARENT='a46fbfd0875a028fef752eafd67e6dbce1d14f88'
METRICS=['event_accuracy','role_accuracy','role_probability','event_nll','role_nll','C_query']
TIMES=[800,1600,3200,6400,12800]
OFFSETS=np.arange(-6400,25601,800)

def aligned(b,a,out):
    rows=[]
    for threshold in [90,95,99]:
        for anchor in ['first','sustained']:
            col=f'event_accuracy_{threshold}_{anchor}'
            for k,z in b.groupby(K):
                x=a.loc[(a.init==k[0])&(a.order==k[1]),col].iloc[0]
                if pd.isna(x): continue
                z=z.sort_values('step'); t=z.step.to_numpy()
                for off in OFFSETS:
                    target=x+off
                    if target<t[0] or target>t[-1]: continue
                    # Last observed measurement, no interpolation or extrapolation.
                    j=np.searchsorted(t,target,side='right')-1
                    row=z.iloc[j]
                    rows.append(dict(init=k[0],order=k[1],group=row.group,threshold=threshold,anchor=anchor,offset=off,anchor_step=x,observed_step=t[j],lag=target-t[j],**{m:row[m] for m in METRICS}))
    d=pd.DataFrame(rows); d.to_csv(out/'aligned_model.csv',index=False)
    s=d.groupby(['threshold','anchor','offset','group'])[METRICS].agg(['mean','median','count']).reset_index(); s.to_csv(out/'aligned_summary.csv',index=False)
    for anchor in ['first','sustained']:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for label,z in d[(d.threshold==95)&(d.anchor==anchor)].groupby('group'):
            q=z.groupby('offset').role_accuracy; ax.plot(q.mean().index,q.mean(),label=label); ax.fill_between(q.mean().index,q.quantile(.25),q.quantile(.75),alpha=.12)
        ax.axvline(0,color='gray',linestyle=':'); ax.set(xlabel='Updates relative to event acquisition',ylabel='Conditional role accuracy'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'aligned_role_{anchor}.png',dpi=180); plt.close(fig)
    # Time at risk: compare observed role acquisition with administrative censoring.
    lag=[]
    for th in [90,95,99]:
        for row in a.itertuples(index=False):
            e=getattr(row,f'event_accuracy_{th}_first'); r=getattr(row,f'role_accuracy_{th}_first')
            if pd.isna(e): continue
            end=b.step.max(); lag.append(dict(init=row.init,order=row.order,group=row.group,threshold=th,event_step=e,role_step=r,role_observed=not pd.isna(r),delay=(r if not pd.isna(r) else end)-e))
    pd.DataFrame(lag).to_csv(out/'role_delay_censoring.csv',index=False)

def prediction(b,g,o,out):
    records=[]; scores=[]
    # Fixed feature sets, regularization; no tuning on held-out folds.
    for t in TIMES:
        x=b[b.step==t][K+['event_accuracy','event_nll','role_accuracy','role_nll']].copy()
        h=g[(g.step==t)&(g.component=='all')].copy()
        for c in ['event_norm','role_norm']: h[c]=np.log10(h[c].clip(lower=1e-10))
        h=h.groupby(K)[['event_norm','role_norm','cosine']].mean().reset_index()
        x=x.merge(h,on=K,validate='one_to_one').merge(o,on=K,validate='one_to_one')
        assert len(x)==64
        sets={'event':['event_accuracy','event_nll'],'behavior':['event_accuracy','event_nll','role_accuracy','role_nll'],'gradient':['event_norm','role_norm','cosine'],'combined':['event_accuracy','event_nll','role_accuracy','role_nll','event_norm','role_norm','cosine']}
        for cohort in ['all','extremes']:
            z=x if cohort=='all' else x[x.group!='intermediate']; z=z.reset_index(drop=True)
            y=z.success.astype(int).to_numpy()
            for axis in K:
                for name,cols in {'baseline':[],**sets}.items():
                    pred=np.full(len(z),np.nan)
                    for tr,te in LeaveOneGroupOut().split(z,y,z[axis]):
                        assert len(np.unique(y[tr]))==2
                        if not cols: pred[te]=y[tr].mean()
                        else:
                            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,solver='lbfgs',max_iter=2000))
                            model.fit(z.loc[tr,cols],y[tr]); pred[te]=model.predict_proba(z.loc[te,cols])[:,1]
                    assert np.isfinite(pred).all()
                    scores.append(dict(step=t,cohort=cohort,held_out=axis,features=name,n=len(z),auc=roc_auc_score(y,pred),brier=brier_score_loss(y,pred),log_loss=log_loss(y,pred,labels=[0,1]),balanced_accuracy=balanced_accuracy_score(y,pred>=.5)))
                    for j,row in z.iterrows(): records.append(dict(step=t,cohort=cohort,held_out=axis,features=name,init=row.init,order=row.order,y=y[j],probability=pred[j]))
    s=pd.DataFrame(scores); s.to_csv(out/'prediction_metrics.csv',index=False); pd.DataFrame(records).to_csv(out/'prediction_oof.csv',index=False)
    for axis in K:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for name,z in s[(s.cohort=='all')&(s.held_out==axis)].groupby('features'): ax.plot(z.step,z.brier,marker='o',label=name)
        ax.set(xlabel='Training updates',ylabel='Out-of-fold Brier score (lower is better)'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'prediction_{axis}.png',dpi=180); plt.close(fig)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=Path('reports/role_learning_origins_analysis_v0')); p.add_argument('--out',type=Path,default=Path('reports/role_learning_paths_v0')); args=p.parse_args()
    assert args.input.resolve()!=args.out.resolve(); args.out.mkdir(parents=True,exist_ok=True)
    names=['behavior_model_step.csv','acquisition.csv','gradient_raw.csv','outcomes.csv','summary.json']; hashes={n:hashlib.sha256((args.input/n).read_bytes()).hexdigest() for n in names}
    b,a,g,o=[pd.read_csv(args.input/n) for n in names[:-1]]
    assert json.loads((args.input/'summary.json').read_text())['source']==SOURCE
    assert len(b)==6208 and len(a)==len(o)==64 and len(g)==17408
    assert not b.duplicated(K+['step']).any() and not g.duplicated(K+['step','voice','component']).any()
    assert o.group.value_counts().to_dict()=={'success':41,'collapse':15,'intermediate':8}
    aligned(b,a,args.out); prediction(b,g,o,args.out)
    manifest=dict(source=SOURCE,parent_analysis_commit=PARENT,input_sha256=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,sklearn=sklearn.__version__,limitations=['Exploratory retrospective analysis; no external validation','Event alignment conditions on observed acquisition; sustained anchor uses future data and is descriptive only','Varying follow-up coverage; no extrapolation; inspect counts','Held-out initialization and stream tested separately, not jointly','Diagnostic gradients do not establish causal learning effectiveness','Feature sets fixed for this analysis after inspecting prior results'])
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2)); print('Outputs:',args.out)
if __name__=='__main__': main()
