#!/usr/bin/env python3
"""Read-only secondary analysis of the frozen ROLE-LEARNING-ORIGINS-v0 study."""
import argparse, json, subprocess, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REF='557b2bd59be1478968a1b3bf3d20619123582fa1'
ROOT='reports/role_learning_origins_v0'
KEY=['init','order']
HELD=['unseen_quartets_rich','unseen_roles_rich']
EPS=1e-10

def git(*args):
    return subprocess.check_output(['git',*args])

def load(path):
    return json.loads(git('show',f'{REF}:{ROOT}/{path}'))

def reports():
    paths=git('ls-tree','-r','--name-only',REF,'--',ROOT+'/per_run').decode().splitlines()
    paths=[p for p in paths if re.search(r'/i\d+_d\d+/step\d+\.json$',p)]
    # One Git process for all reports, rather than 6208 subprocesses.
    with subprocess.Popen(['git','cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        for path in paths:
            p.stdin.write(f'{REF}:{path}\n'.encode()); p.stdin.flush()
            header=p.stdout.readline().split()
            if len(header)!=3 or header[1]!=b'blob': raise ValueError((path,header))
            raw=p.stdout.read(int(header[2])); assert p.stdout.read(1)==b'\n'
            yield path,json.loads(raw)
        p.stdin.close()
        if p.wait(): raise RuntimeError('git cat-file failed')

def first(t,good):
    return int(t[np.flatnonzero(good)[0]]) if np.any(good) else np.nan

def sustained(t,good):
    return first(t,np.logical_and.accumulate(good[::-1])[::-1])

def contrasts(df,pairs,metrics,group,output):
    idx=KEY+group
    left=df[idx+metrics].rename(columns={'init':'s_init','order':'s_order',**{m:m+'_s' for m in metrics}})
    right=df[idx+metrics].rename(columns={'init':'c_init','order':'c_order',**{m:m+'_c' for m in metrics}})
    z=pairs.merge(left,on=['s_init','s_order']).merge(right,on=['c_init','c_order']+group)
    for m in metrics: z[m]=z[m+'_s']-z[m+'_c']
    cols=['axis','stratum','s_init','s_order','c_init','c_order']+group+metrics
    z[cols].to_csv(output/'pairs.csv',index=False)
    strata=z.groupby(['axis','stratum']+group,dropna=False)[metrics].mean().reset_index()
    strata.to_csv(output/'strata.csv',index=False)
    aggregate = (
        strata.rename(columns={'axis': 'match_axis'})
        .groupby(['match_axis'] + group)[metrics]
        .agg(['mean', 'median', 'std', 'count'])
    )
    aggregate.to_csv(output/'aggregate.csv')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=Path('reports/role_learning_origins_analysis_v0')); args=ap.parse_args()
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    manifest=load('study_manifest.json'); protocol=manifest['protocol']; summary=load('analysis_summary.json')
    assert manifest['protocol_digest']==summary['protocol_digest']
    expected={(i,d,t) for i in protocol['init'] for d in protocol['order'] for t in protocol['steps']}
    gs=set(protocol['gradient_steps']); seen=set(); b=[]; g=[]; final=[]; losses=[]; gradient_seen=set(); grad_schema=None
    import hashlib
    schedule_prefixes = {}
    empty_digest = hashlib.sha256(b'').hexdigest()
    final_step = max(protocol['steps'])

    for path,r in reports():
        i,d,t=r['init'],r['order'],r['step']; k=(i,d,t); base=dict(init=i,order=d,step=t)
        assert k in expected and k not in seen, path; seen.add(k)
        assert r['protocol_digest']==manifest['protocol_digest'] and not r['pilot'],path
        assert r['initial_hash']==protocol['initial_hashes'][str(i)],path
        schedule_digest = r['schedule_digest']

        # Models sharing a stream must have identical
        # cumulative schedule hashes at each checkpoint.
        assert schedule_prefixes.setdefault(
            (d, t), schedule_digest
        ) == schedule_digest, path

        if t == 0:
            assert schedule_digest == empty_digest, path

        if t == final_step:
            assert schedule_digest == protocol[
                'schedule_hashes'
            ][str(d)], path
        losses.append(dict(**base,training_loss=r['mean_training_loss']))
        for pop,voices in r['native'].items():
            for voice,m in voices.items(): b.append(dict(**base,population=pop,voice=voice,**m))
        if r['full_final'] is not None:
            assert t==max(protocol['steps']),path
            for pop,voices in r['full_final'].items():
                for voice,m in voices.items(): final.append(dict(**base,population=pop,voice=voice,**m))
        if r['gradient']:
            assert t in gs,path; gradient_seen.add(k)
            schema={(v,c) for v,groups in r['gradient'].items() for c in groups}
            if grad_schema is None: grad_schema=schema
            assert schema==grad_schema,path
            for voice,groups in r['gradient'].items():
                for component,m in groups.items():
                    e,q,c=m['event_norm'],m['role_norm'],m['cosine']; valid=e>EPS and q>EPS and c is not None and np.isfinite(c)
                    g.append(dict(**base,voice=voice,component=component,event_norm=e,role_norm=q,cosine=c if valid else np.nan,ratio=q/e if e>EPS else np.nan,dot=e*q*c if valid else np.nan,negative=float(c<0) if valid else np.nan,valid_cosine=valid))
    assert seen==expected, f'Missing reports: {expected-seen}'
    assert gradient_seen=={k for k in expected if k[2] in gs}
    b=pd.DataFrame(b); g=pd.DataFrame(g); f=pd.DataFrame(final); losses=pd.DataFrame(losses)
    assert len(b)==len(expected)*6 and not b.duplicated(KEY+['step','population','voice']).any()
    h=f[f.population.isin(HELD)]; assert len(h)==64*4 and not h.duplicated(KEY+['population','voice']).any()
    outcome=h.groupby(KEY).agg(final_joint=('C_query','mean'),success=('C_query',lambda s: bool((s>=.95).all()))).reset_index()
    for a,i in enumerate(summary['init']):
        for j,d in enumerate(summary['order']):
            r=outcome[(outcome.init==i)&(outcome.order==d)].iloc[0]
            assert np.isclose(r.final_joint,summary['final_joint'][a][j]) and r.success==summary['success'][a][j]
    outcome['group']=np.select([outcome.success,outcome.final_joint<=.001],['success','collapse'],default='intermediate')
    outcome.to_csv(out/'outcomes.csv',index=False)
    metrics=['event_accuracy','role_accuracy','role_probability','event_nll','role_nll','C_query','joint_full','both_pairs_collapsed']
    b=b.merge(outcome,on=KEY); g=g.merge(outcome,on=KEY); f=f.merge(outcome,on=KEY)
    b.to_csv(out/'behavior_raw.csv',index=False); g.to_csv(out/'gradient_raw.csv',index=False); f.to_csv(out/'final_raw.csv',index=False)
    h=b[b.population.isin(HELD)]; group=h.groupby(KEY+['step','group']); agg=group[metrics].mean().reset_index().merge(losses,on=KEY+['step']); minima=group[metrics].min().reset_index()
    agg.to_csv(out/'behavior_model_step.csv',index=False)
    hfinal=f[f.population.isin(HELD)].groupby(KEY+['group'])[metrics].mean().reset_index()
    hfinal.groupby('group')[metrics].agg(['mean','median','std','count']).to_csv(out/'final_group_summary.csv')
    rows=[]
    for (i,d,grp),z in minima.groupby(KEY+['group']):
        z=z.sort_values('step'); t=z.step.to_numpy(); rec=dict(init=i,order=d,group=grp)
        for th in [.9,.95,.99]:
            for m in ['event_accuracy','role_accuracy','C_query']:
                good=z[m].to_numpy()>=th; label=f'{m}_{int(th*100)}'; rec[label+'_first']=first(t,good); rec[label+'_sustained']=sustained(t,good)
        rows.append(rec)
    acq=pd.DataFrame(rows); acq.to_csv(out/'acquisition.csv',index=False)
    peak=agg.groupby(KEY+['group']).agg(peak_joint=('C_query','max')).reset_index().merge(agg[agg.step==max(protocol['steps'])][KEY+['C_query']].rename(columns={'C_query':'final_sample_joint'}),on=KEY); peak['drop']=peak.peak_joint-peak.final_sample_joint; peak.to_csv(out/'instability.csv',index=False)
    pairs=[]
    for axis in KEY:
        for stratum,z in outcome.groupby(axis):
            for s in z[z.group=='success'].itertuples():
                for c in z[z.group=='collapse'].itertuples(): pairs.append(dict(axis=axis,stratum=stratum,s_init=s.init,s_order=s.order,c_init=c.init,c_order=c.order))
    pairs=pd.DataFrame(pairs); pairs.to_csv(out/'matched_pairs.csv',index=False)
    for sub,df,ms,groups in [('behavior_matched',agg,metrics+['training_loss'],['step']),('gradient_matched',g,['event_norm','role_norm','cosine','ratio','dot','negative'],['step','voice','component'])]:
        dest=out/sub; dest.mkdir(exist_ok=True); contrasts(df,pairs,ms,groups,dest)
    g.groupby(['group','step','voice','component'])[['event_norm','role_norm','cosine','ratio','dot','negative']].agg(['mean','median','std','count']).to_csv(out/'gradient_group_summary.csv')
    for m in ['event_accuracy','role_accuracy','C_query','event_nll','role_nll']:
        fig,ax=plt.subplots(figsize=(8,4.5))
        for label,z in agg.groupby('group'):
            q=z.groupby('step')[m]; avg=q.mean(); ax.plot(avg.index,avg,label=f'{label} (n={z[KEY].drop_duplicates().shape[0]})'); ax.fill_between(avg.index,q.quantile(.25),q.quantile(.75),alpha=.12)
        ax.set(xlabel='Training updates',ylabel=m); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{m}.png',dpi=200); plt.close(fig)
    for voice in sorted(g.voice.unique()):
        for component in sorted(g.component.unique()):
            z=g[(g.voice==voice)&(g.component==component)]
            fig,axes=plt.subplots(1,3,figsize=(13,4))
            for ax,m in zip(axes,['event_norm','role_norm','cosine']):
                for label,a in z.groupby('group'):
                    q=a.groupby('step')[m]; med=q.median(); ax.plot(med.index,med,marker='o',label=label); ax.fill_between(med.index,q.quantile(.25),q.quantile(.75),alpha=.12)
                if m!='cosine': ax.set_yscale('symlog',linthresh=EPS)
                else: ax.axhline(0,linestyle=':',color='gray')
                ax.set(xlabel='Updates',ylabel=m)
            axes[0].legend(); fig.suptitle(f'{voice} / {component}'); fig.tight_layout(); fig.savefig(out/f'gradient_{voice}_{component}.png',dpi=150); plt.close(fig)
    result=dict(source=REF,protocol_digest=manifest['protocol_digest'],reports=len(seen),gradient_reports=len(gradient_seen),behavior_rows=len(b),gradient_rows=len(g),groups=outcome.group.value_counts().to_dict(),pairs=pairs.axis.value_counts().to_dict(),invalid_cosines=int((~g.valid_cosine).sum()),collapse_definition='final mean heldout C_query <= 0.001',thresholds=[.9,.95,.99],limitations=['Retrospective outcome grouping','Diagnostic gradients on fixed train-seen examples','Matched pairs overlap; stratum summaries are descriptive','No causal or independent predictive validation'])
    (out/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print('Outputs:',out)

if __name__=='__main__': main()
