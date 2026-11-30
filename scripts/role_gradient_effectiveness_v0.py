#!/usr/bin/env python3
"""Selected-cohort engineering pilot. Never writes to the original repository."""
import argparse, csv, hashlib, json, math, os, subprocess, sys
from pathlib import Path
import torch

SOURCE = '557b2bd59be1478968a1b3bf3d20619123582fa1'
DIGEST = '45d4a7e7308439572f339c0642b1df7a923eb6a1591207f29f6bd0ff1a9bb7f4'
RUNS = [(38106,39104,'collapse'),(38106,39108,'success'),(38104,39105,'collapse'),(38104,39103,'success')]
STEPS = [0,3200,6400,12800,25600,51200]
POPS = ['train_seen_rich','unseen_roles_rich','unseen_quartets_rich']
RADII = [.01,.1]
EPS=1e-12

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x): return float(torch.linalg.vector_norm(x))
def cosine(x,y):
    n=norm(x)*norm(y)
    return float(torch.dot(x,y))/n if n>EPS else None

def coherence(x):
    ns=torch.linalg.vector_norm(x,dim=1); good=ns>EPS
    unit=x[good]/ns[good,None]; n=len(unit)
    c=(float(unit.sum(0).square().sum())-n)/(n*(n-1)) if n>1 else None
    den=float(ns.mean()); m=x.mean(0)
    return {'mean_pair_cosine':c,'coherence':norm(m)/den if den>EPS else None,'mean_individual_norm':den,'mean_gradient_norm':norm(m),'nonzero_quartets':n}

def vectors(model,enc,device,loss_parts):
    a,ro,y,_=enc; z=model(a.to(device),ro.to(device)); losses=loss_parts(z,y.to(device)); pp=list(model.parameters())
    out=[]
    for j,L in enumerate(losses):
        gg=torch.autograd.grad(L,pp,retain_graph=j==0,allow_unused=True)
        v=torch.cat([(torch.zeros_like(p) if g is None else g).detach().cpu().double().flatten() for p,g in zip(pp,gg)])
        assert torch.isfinite(v).all(); out.append(v)
    return out

def groups(model):
    by={}; start=0
    for name,p in model.named_parameters():
        end=start+p.numel(); key='.'.join(name.split('.')[:3]) if name.startswith('blocks.') else name.split('.')[0]
        by.setdefault(key,[]).append(torch.arange(start,end)); start=end
    return {'all':torch.arange(start),**{k:torch.cat(v) for k,v in by.items()}}

def evaluate(model,encs,device,repair):
    with torch.no_grad(): return {k:repair.metrics(model,e,device) for k,e in encs.items()}

def perturb(model,base,direction,radius):
    n=norm(direction); assert n>EPS
    with torch.no_grad():
        start=0
        for name,p in model.named_parameters():
            end=start+p.numel(); p.copy_(base[name]+(direction[start:end].reshape(p.shape)*(radius/n)).to(p)); start=end
    assert start==direction.numel()

def dump(path,rows):
    assert rows
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def smoke():
    x=torch.tensor([[1.,0.],[1.,0.]],dtype=torch.double); assert abs(coherence(x)['mean_pair_cosine']-1)<1e-10
    x[1]*=-1; assert coherence(x)['coherence']==0 and abs(coherence(x)['mean_pair_cosine']+1)<1e-10
    model=torch.nn.Linear(2,2); base={k:v.detach().clone() for k,v in model.state_dict().items()}; v=torch.ones(sum(p.numel() for p in model.parameters()),dtype=torch.double)
    perturb(model,base,v,.1); delta=torch.cat([(p-base[k]).flatten() for k,p in model.named_parameters()]); assert abs(norm(delta)-.1)<1e-6
    model.load_state_dict(base); assert all(torch.equal(v,model.state_dict()[k]) for k,v in base.items()); print('SMOKE PASS')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path.home()/'Research/llm-relational-mechanisms'); ap.add_argument('--out',type=Path,default=Path('reports/role_gradient_effectiveness_v0')); ap.add_argument('--device',choices=['cpu','mps'],default='mps'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--quick',action='store_true'); args=ap.parse_args()
    if args.smoke: smoke(); return
    root=args.root.resolve(); out=args.out.resolve(); assert root not in out.parents and out!=root
    assert not out.exists(),f'Output already exists: {out}; choose a fresh path'
    git=lambda *a:subprocess.check_output(['git','-C',str(root),*a])
    assert git('rev-parse','HEAD').decode().strip()==SOURCE
    assert not git('diff','HEAD','--name-only').strip(), 'Tracked source changes in original repository'
    sys.dont_write_bytecode=True; sys.path.insert(0,str(root/'scripts'))
    import role_learning_origins_v0 as origins
    rep,repair,p,r=origins.parents(); m,data=origins.setup(); train,training,vocab,full,small=data
    archived=json.loads(git('show',f'{SOURCE}:reports/role_learning_origins_v0/study_manifest.json'))
    assert m==archived and m['protocol_digest']==DIGEST
    device=torch.device(args.device); torch.set_num_threads(2)
    if args.device=='mps': assert torch.backends.mps.is_available()
    out.mkdir(parents=True); co=[]; al=[]; effects=[]; checks=[]; files={}
    runs=RUNS[:1] if args.quick else RUNS; steps=[6400] if args.quick else STEPS
    # 16 complete quartets per voice/population for gradient geometry.
    # The update direction uses only the first 16 train-seen quartets; evaluation
    # uses distinct train-seen quartets and both existing held-out populations.
    encs={f'{pop}/{v}':origins.subset(small[pop][v],range(16,128) if pop=='train_seen_rich' else range(128)) for pop in POPS for v in p.VOICES}
    for i,d,label in runs:
        for t in steps:
            ident=dict(init=i,order=d,group=label,step=t); run=f'i{i}_d{d}'; path=root/'results/role_learning_origins_v0'/run/f'step{t}.pt'
            files[str(path.relative_to(root))]=sha(path); state=torch.load(path,map_location='cpu',weights_only=True)
            q=json.loads(git('show',f'{SOURCE}:reports/role_learning_origins_v0/per_run/{run}/step{t}.json'))
            assert state['report']==q and (state['init'],state['order'],state['step'],state['pilot'],state['protocol_digest'],state['schedule_digest'])==(i,d,t,False,DIGEST,q['schedule_digest'])
            model=origins.make_model(p,vocab,i,device); model.load_state_dict(state['model'],strict=True); model.eval(); base={k:v.detach().clone() for k,v in model.state_dict().items()}; before_hash=origins.state_hash(model); idx=groups(model)
            if t==0: assert before_hash==m['protocol']['initial_hashes'][str(i)]
            # Reproduction gates for each selected snapshot, both voices.
            for voice in p.VOICES:
                e=small['train_seen_rich'][voice]
                with torch.no_grad(): actual=repair.metrics(model,e,device)
                prior=q['native']['train_seen_rich'][voice]
                for key in ['event_accuracy','role_accuracy','C_query','event_nll','role_nll']:
                    diff=abs(actual[key]-prior[key]); tol=.004 if key in ['event_accuracy','role_accuracy','C_query'] else 1e-4
                    checks.append(dict(**ident,voice=voice,metric=key,original=prior[key],actual=actual[key],abs_error=diff,tolerance=tol)); assert diff<=tol,(ident,voice,key,diff)
                stats=origins.grad_stats(model,tuple(x[:64] for x in e),device,repair.loss_parts)
                for comp,vals in stats.items():
                    for key,v in vals.items():
                        old=q['gradient'][voice][comp][key]
                        if old is None or v is None:
                            assert old is None and v is None; continue
                        tol=1e-3 if key=='cosine' else 1e-5+1e-3*abs(old)
                        diff=abs(v-old); checks.append(dict(**ident,voice=voice,metric=f'{comp}/{key}',original=old,actual=v,abs_error=diff,tolerance=tol)); assert diff<=tol,(ident,voice,comp,key,diff)
            means={}; events={}
            for pop in POPS:
                for voice in p.VOICES:
                    e=small[pop][voice]; stack=[]; ev=[]
                    for j in range(16):
                        x,y=vectors(model,origins.subset(e,[j]),device,repair.loss_parts); ev.append(x); stack.append(y)
                    x=torch.stack(stack); means[pop,voice]=x.mean(0); events[pop,voice]=torch.stack(ev).mean(0)
                    # Confirm quartet averaging equals the direct batch gradient.
                    _, direct=vectors(model,origins.subset(e,range(16)),device,repair.loss_parts)
                    assert norm(direct-means[pop,voice])<=1e-5+1e-3*norm(direct)
                    for comp,ix in idx.items(): co.append(dict(**ident,population=pop,voice=voice,component=comp,**coherence(x[:,ix])))
            for comp,ix in idx.items():
                for pop in POPS:
                    a,b=[means[pop,v][ix] for v in p.VOICES]; al.append(dict(**ident,component=comp,comparison=f'{pop}/AP-PA',cosine=cosine(a,b),dot=float(a@b)))
                for pop in POPS[1:]:
                    for v in p.VOICES:
                        a,b=means[POPS[0],v][ix],means[pop,v][ix]; al.append(dict(**ident,component=comp,comparison=f'train-to-{pop}/{v}',cosine=cosine(a,b),dot=float(a@b)))
            baseline=evaluate(model,encs,device,repair)
            role=torch.stack([means[POPS[0],v] for v in p.VOICES]).mean(0); event=torch.stack([events[POPS[0],v] for v in p.VOICES]).mean(0)
            directions={'role':-role,'event':-event,'joint':-(role+event),'reverse_role':role}
            for seed in range(3): directions[f'random_{seed}']=torch.randn(role.shape,generator=torch.Generator().manual_seed(76500+seed),dtype=torch.double)
            for radius in RADII:
                for arm,direction in directions.items():
                    if norm(direction)<=EPS: continue
                    try:
                        perturb(model,base,direction,radius); actual_delta=math.sqrt(sum(float((p.detach()-base[k]).cpu().double().square().sum()) for k,p in model.named_parameters())); assert abs(actual_delta-radius)<1e-5
                        after=evaluate(model,encs,device,repair)
                        for k,vals in after.items():
                            pop,v=k.split('/'); old=baseline[k]
                            effects.append(dict(**ident,radius=radius,actual_radius=actual_delta,arm=arm,population=pop,voice=v,**{f'baseline_{z}':old[z] for z in ['role_nll','event_nll','role_accuracy','event_accuracy','C_query']},**{f'delta_{z}':vals[z]-old[z] for z in ['role_nll','event_nll','role_accuracy','event_accuracy','C_query']}))
                    finally: model.load_state_dict(base,strict=True)
                    assert origins.state_hash(model)==before_hash
            print('PASS',run,t,flush=True)
            for name,rows in [('coherence',co),('alignment',al),('interventions',effects),('reproduction',checks)]: dump(out/f'{name}.csv',rows)
    manifest=dict(source=SOURCE,protocol_digest=DIGEST,classification='retrospectively selected engineering pilot',runs=runs,steps=steps,device=str(device),torch=str(torch.__version__),python=sys.version,checkpoint_sha256=files,script_sha256=sha(Path(__file__)),quartets_per_gradient=16,update_radii=RADII,notes=['No optimizer updates or checkpoint writes','Held-out gradient directions are diagnostic only and never used to update parameters','Previously reused benchmark, not external replication','Norm-matched Euclidean perturbations, not AdamW training steps','No full cohort inference'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); print('COMPLETE',out)
if __name__=='__main__': main()
