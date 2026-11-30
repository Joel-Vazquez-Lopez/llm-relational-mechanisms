#!/usr/bin/env python3
"""EXP-107 v0: READ-ONLY development-only EXP-106 counterfactual diagnostic.

Loads existing EXP-106 checkpoints. Does not train, alter checkpoints,
render reserved identities, construct LI modifiers, or access protected tests.
Counterfactuals derive solely from EXP-106's existing 288 development sources.

python3 scripts/exp107_counterfactual_diagnostic_v0.py --phase prepare
python3 scripts/exp107_counterfactual_diagnostic_v0.py --phase smoke --device cpu
python3 scripts/exp107_counterfactual_diagnostic_v0.py --phase run --seed 10817 --device mps
python3 scripts/exp107_counterfactual_diagnostic_v0.py --phase run --seed 10811 --device mps
python3 scripts/exp107_counterfactual_diagnostic_v0.py --phase summary
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import torch

import exp105_generator_preflight as gen
import exp105_development_pilot_v0 as pilot
import exp106_voice_recombination_pilot_v0 as exp106

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/exp107/voice_recombination_counterfactual_v0'
OPS = ('identity', 'rename_cycle', 'reverse_roles_first', 'reverse_roles_second',
       'swap_event_order', 'flip_first_voice', 'flip_second_voice')
CHANGED_QUERY_INDEX = {
    'identity':(0,1,2,3), 'rename_cycle':(0,1,2,3),
    'reverse_roles_first':(0,1), 'reverse_roles_second':(2,3),
    'swap_event_order':(0,1,2,3), 'flip_first_voice':(0,1),
    'flip_second_voice':(2,3),
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def source_corpus():
    """Exactly EXP-106 familiar development examples; no LI pool constructed."""
    originals = exp106.dev_sources()
    _, dev_sets, _ = gen.partitions()
    events_by_core = {core_id:evs for _,core_id,evs in gen.cores(dev_sets, 'dev')}
    assert len(originals)==288 and Counter(x.voice for x in originals)==Counter({'AA':72,'PA':72,'AP':72,'PP':72})
    result, meta = [], []
    for idx, base in enumerate(originals):
        evs=events_by_core[base.core_id]
        assert gen.make_source(evs,base.voice,base.mods,base.group,base.core_id)==base
        names=tuple(base.gold)
        name_cycle=dict(zip(names, names[1:]+names[:1]))
        for op in OPS:
            transformed=(evs[0],evs[1])
            voice=base.voice
            if op=='rename_cycle':
                transformed=tuple(replace(e,
                    agent=name_cycle[e.agent], patient=name_cycle[e.patient],
                    gate_owner=name_cycle[e.gate_owner], near_person=name_cycle[e.near_person])
                    for e in evs)
            elif op=='reverse_roles_first':
                e=transformed[0]
                transformed=(replace(e,agent=e.patient,patient=e.agent),transformed[1])
            elif op=='reverse_roles_second':
                e=transformed[1]
                transformed=(transformed[0],replace(e,agent=e.patient,patient=e.agent))
            elif op=='swap_event_order':
                transformed=(transformed[1],transformed[0])
                voice=base.voice[::-1]
            elif op=='flip_first_voice':
                voice=('P' if voice[0]=='A' else 'A')+voice[1]
            elif op=='flip_second_voice':
                voice=voice[0]+('P' if voice[1]=='A' else 'A')
            src=gen.make_source(transformed,voice,base.mods,base.group,base.core_id)
            assert all(m in ('bare','L','I') for m in src.mods)
            assert set(src.gold)==set(base.gold)
            assert gen.parse_independent(src.text)==src.gold
            if op=='identity': assert src==base
            else: assert src.text!=base.text
            if op in ('flip_first_voice','flip_second_voice'):
                assert src.gold==base.gold
            if op in ('reverse_roles_first','reverse_roles_second','swap_event_order','rename_cycle'):
                assert src.gold!=base.gold
            result.append(src)
            meta.append({'base_index':idx,'op':op,'original_voice':base.voice,'new_voice':src.voice})
    assert len(result)==288*len(OPS)
    # Some transformations can coincide with other development surfaces. Keep
    # paired analysis by original anchor, and report duplicate surface counts.
    labels_by_surface={}
    for r in result:
        if r.text in labels_by_surface:
            assert labels_by_surface[r.text]==r.gold
        labels_by_surface[r.text]=r.gold
    return originals,result,meta,{'total_cases':len(result),
        'distinct_surface_cases':len(labels_by_surface),
        'duplicates_from_transformations':len(result)-len(labels_by_surface)}


def score_bools(items):
    n=len(items)
    return None if not n else round(sum(bool(x) for x in items)/n,6)


def decode_model(model, sources, vocab, device, chunk=128):
    """Candidate-restricted predictions and separate full-vocabulary accuracy."""
    x, readout, truth, choices=pilot.encode_sources(sources,vocab)
    predicted=[]
    full=[]
    model.eval()
    with torch.inference_mode():
        for st in range(0,len(truth),chunk):
            ed=min(st+chunk,len(truth))
            logits=model(x[st:ed].to(device),readout[st:ed].to(device)).float()
            c=choices[st:ed].to(device)
            p=c.gather(1,logits.gather(1,c).argmax(1,keepdim=True)).flatten()
            predicted.extend(p.cpu().tolist())
            full.extend(logits.argmax(1).cpu().tolist())
    return [tuple(predicted[i:i+4]) for i in range(0,len(predicted),4)], \
           [tuple(full[i:i+4]) for i in range(0,len(full),4)], \
           [tuple(truth[i:i+4].tolist()) for i in range(0,len(truth),4)]


def metric_group(pred, full, gold):
    n=len(pred)
    assert len(full)==len(gold)==n
    if not n:return {'n':0}
    good=[tuple(p[i]==g[i] for i in range(4)) for p,g in zip(pred,gold)]
    evt_wrong=0; role_wrong=0; copies=0
    for p,g in zip(pred,gold):
        for i in range(4):
            if p[i]==g[i]:pass
            elif p[i] not in g[(i//2)*2:(i//2)*2+2]:evt_wrong+=1
            else:role_wrong+=1
        copies += (p[0]==p[1]) + (p[2]==p[3])
    return {'n':n,'C_query':score_bools([all(z) for z in good]),
        'accuracy4':score_bools([v for z in good for v in z]),
        'full_vocab_accuracy':score_bools([f[i]==g[i] for f,g in zip(full,gold) for i in range(4)]),
        'wrong_event_rate':round(evt_wrong/(n*4),6),
        'wrong_role_rate':round(role_wrong/(n*4),6),
        'same_answer_rate':round(copies/(n*2),6)}


def expected_pred(base_prediction, op, base_src, variant_src, vocab):
    """Transform previous answers according to semantic counterfactual."""
    if op=='rename_cycle':
        names=tuple(base_src.gold)
        name_cycle=dict(zip(names,names[1:]+names[:1]))
        id_map={vocab[a]:vocab[b] for a,b in name_cycle.items()}
        return tuple(id_map[x] for x in base_prediction)
    if op=='reverse_roles_first':
        return (base_prediction[1],base_prediction[0],base_prediction[2],base_prediction[3])
    if op=='reverse_roles_second':
        return (base_prediction[0],base_prediction[1],base_prediction[3],base_prediction[2])
    if op=='swap_event_order':
        return base_prediction[2:]+base_prediction[:2]
    # Voice flips should not change participant identities or event labels.
    return base_prediction


def summarize(pred, full, gold, originals, corpus, meta, vocab):
    assert len(pred)==len(corpus)==len(meta)==len(gold)
    by_case=defaultdict(list)
    for i,z in enumerate(meta):by_case[(z['op'],z['original_voice'])].append(i)
    out={'operations':{},'paired':{},'voice_summary':{}}
    for op in OPS:
        out['operations'][op]={}
        out['paired'][op]={}
        for voice in ('AA','PA','AP','PP'):
            ids=by_case[(op,voice)]
            out['operations'][op][voice]=metric_group([pred[i] for i in ids],
                [full[i] for i in ids],[gold[i] for i in ids])
            if op=='identity':continue
            iseq=[]; allcorrect=[]; strict_pair=[]; targeted=[]; targeted_pair=[]
            for i in ids:
                z=meta[i]
                b=i-(OPS.index(op)) # identity always first case in each 7-case anchor.
                assert meta[b]['op']=='identity' and meta[b]['base_index']==z['base_index']
                target=expected_pred(pred[b],op,originals[z['base_index']],corpus[i],vocab)
                iseq.append(pred[i]==target)
                allcorrect.append(all(pred[i][j]==gold[i][j] for j in range(4)))
                strict_pair.append(all(pred[b][j]==gold[b][j] for j in range(4)) and
                                   all(pred[i][j]==gold[i][j] for j in range(4)))
                qs=CHANGED_QUERY_INDEX[op]
                targeted.append(all(pred[i][j]==gold[i][j] for j in qs))
                targeted_pair.append(all(pred[b][j]==gold[b][j] for j in qs) and
                                     all(pred[i][j]==gold[i][j] for j in qs))
            out['paired'][op][voice]={'n_pairs':len(ids),
                'full_prediction_equivariance':score_bools(iseq),
                'transformed_C_query':score_bools(allcorrect),
                'joint_base_and_transformed_C_query':score_bools(strict_pair),
                'targeted_query_correct':score_bools(targeted),
                'joint_targeted_query_correct':score_bools(targeted_pair)}
    return out


def prepare():
    originals, variants, meta, counts=source_corpus()
    return originals,variants,meta,counts


def run(seed,device,smoke=False):
    # Reconstruct vocab only through ORIGINAL EXP-106 code, never a new generator.
    common,dose,bp,dp,dev,vocab,_=exp106.setup()
    original,variants,meta,counts=prepare()
    assert [(s.text,s.gold) for s in original]==[(s.text,s.gold) for s in dev]
    proto=exp106.protocol(common,dose,dev,vocab,gen.partitions()[2]['partition_digest'])
    manifest=exp106.load_audit(proto)
    out=OUT/f'seed{seed}_{device.type}_step6400.json'
    if not smoke and out.exists():
        raise FileExistsError('Output exists; refusing overwrite: '+str(out))
    if smoke:
        model=pilot.Model(len(vocab)).to(device)
        select=[i for i,x in enumerate(meta) if x['base_index']<3]
        sources=[variants[i] for i in select]
        pred,full,gold=decode_model(model,sources,vocab,device)
        result=summarize(pred,full,gold,original[:3],sources,
                         [{'base_index':m['base_index'],'op':m['op'],
                           'original_voice':m['original_voice']} for m in (meta[i] for i in select)],vocab)
        # Verify our decoder exactly reproduces the original score implementation.
        idx=[i for i,m in enumerate(meta[:len(select)]) if m['op']=='identity']
        baseline=[sources[i] for i in idx]
        native=pilot.score(model,pilot.encode_sources(baseline,vocab),baseline,device,len(vocab))
        decoded=metric_group([pred[i] for i in idx],[full[i] for i in idx],[gold[i] for i in idx])
        for k in ('C_query','accuracy4','wrong_event_rate','wrong_role_rate',
                  'same_answer_rate','full_vocab_accuracy'):
            assert abs(native[k]-decoded[k])<0.000002, (k,native[k],decoded[k])
        assert len(pred)==3*len(OPS)
        print('SMOKE PASS: 3 development anchors × 7 transformations, random model; no checkpoint changed')
        return
    ckpt=exp106.CKPT/f'seed{seed}_{device.type}_step6400.pt'
    training_report=exp106.OUT/f'seed{seed}_{device.type}_step6400.json'
    if not ckpt.is_file() or not training_report.is_file():
        raise FileNotFoundError('EXP-106 checkpoint/report missing: '+str(ckpt))
    report=json.loads(training_report.read_text())
    saved=torch.load(ckpt,map_location='cpu',weights_only=True)
    expected_digest=exp106.digest(proto)
    assert report['protocol_digest']==expected_digest==saved['protocol_digest']
    assert report['seed']==saved['seed']==seed and report['step']==saved['step']==6400
    assert manifest['seeds'][str(seed)]['schedule_sha256']==report['schedule_sha256']
    results={}
    for arm in exp106.ARMS:
        model=pilot.Model(len(vocab))
        model.load_state_dict(saved['models'][arm],strict=True)
        model=model.to(device)
        pred,full,gold=decode_model(model,variants,vocab,device)
        entry=summarize(pred,full,gold,original,variants,meta,vocab)
        # Critical: do not publish counterfactual numbers if the unchanged
        # baseline cannot be exactly recovered from the original checkpoint.
        old=report['history'][-1]['metrics'][arm]['per_voice_C_query']
        for voice in ('AA','PA','AP','PP'):
            got=entry['operations']['identity'][voice]['C_query']
            assert abs(got-old[voice])<0.000002, f'Baseline mismatch {arm}/{voice}: {got} vs {old[voice]}'
        results[arm]=entry
        print(f'SEED {seed} ARM {arm} '+ ' '.join(
            f'{v}: original={entry["operations"]["identity"][v]["C_query"]:.3f} '
            f'rename={entry["paired"]["rename_cycle"][v]["joint_base_and_transformed_C_query"]:.3f} '
            f'role2={entry["paired"]["reverse_roles_second"][v]["joint_targeted_query_correct"]:.3f} '
            f'order={entry["paired"]["swap_event_order"][v]["joint_base_and_transformed_C_query"]:.3f}'
            for v in ('AA','PA','AP','PP')),flush=True)
    new={'study':'EXP-107','stage':'UNFROZEN_EXPLORATORY_READ_ONLY_DIAGNOSTIC_V0',
         'seed':seed,'device':str(device),'train_step':6400,
         'source':'EXP-106 v0 saved checkpoint','source_protocol_digest':expected_digest,
         'source_training_report_digest':sha256(training_report.read_bytes()).hexdigest(),
         'source_checkpoint_sha256':sha256(ckpt.read_bytes()).hexdigest(),
         'counterfactual_digest':digest([(v.text,v.gold,m) for v,m in zip(variants,meta)]),
         'cases':counts,'operations':list(OPS),'results':results,
         'limitations':['Cases are transformations of reused familiar-development examples: exploratory, not independent test data.',
                        'Same grammar and same lexical inventory; name rotation is within existing four-name set.',
                        'Voice flips may coincide with already-inspected development conditions.',
                        'Joint correctness can reflect initial competence; descriptive, not a causal mechanistic attribution.',
                        'No retraining or independent numerical replication here.'],
         'no_LI_scoring':True,'no_protected_evaluation':True}
    OUT.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:json.dump(new,f,indent=2,sort_keys=True);f.write('\n')
    print('SAVED',out)
    print('READ-ONLY TO EXP-106 CHECKPOINTS; NO LI, RESERVED OR PROTECTED TESTS')


def summary():
    for seed in exp106.SEEDS:
        for path in sorted(OUT.glob(f'seed{seed}_*_step6400.json')):
            doc=json.loads(path.read_text())
            assert doc['study']=='EXP-107' and doc['no_LI_scoring'] and doc['no_protected_evaluation']
            print(f'SEED {seed} device={doc["device"]}')
            for arm in exp106.ARMS:
                r=doc['results'][arm]
                print(' ',arm, ' AP original',r['operations']['identity']['AP']['C_query'],
                      'AP rename joint',r['paired']['rename_cycle']['AP']['joint_base_and_transformed_C_query'],
                      'AP order joint',r['paired']['swap_event_order']['AP']['joint_base_and_transformed_C_query'],
                      'AP role2 joint',r['paired']['reverse_roles_second']['AP']['joint_targeted_query_correct'])
    print('Exploratory development diagnostics only; do not use as independent confirmatory evidence.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',required=True,choices=('prepare','smoke','run','summary'))
    ap.add_argument('--seed',type=int,choices=exp106.SEEDS,default=10817)
    ap.add_argument('--device',choices=('cpu','mps','cuda','auto'),default='auto')
    args=ap.parse_args()
    if args.phase=='prepare':
        _,variants,_,counts=prepare()
        print('PREPARE PASS: 288 original development sources × 7 transformations =',len(variants))
        print(json.dumps(counts,sort_keys=True))
        print('NO CHECKPOINT READ OR TRAINING; NO LI OR PROTECTED/RESERVED EXAMPLES')
    elif args.phase=='summary':summary()
    else:run(args.seed,pilot.get_device(args.device),smoke=args.phase=='smoke')

if __name__=='__main__':main()
