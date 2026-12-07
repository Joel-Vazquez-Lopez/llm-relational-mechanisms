"""Derive table-ready summaries from archived files, without fitting or inference."""
import argparse
import csv
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / 'papers/order-to-role'
OUT = ROOT / 'results/tables'
CONFIG = [('Gemma','google__gemma-4-31B-it',28),('Qwen3.8','Qwen__Qwen3.8-27B',29),
          ('phi-4','microsoft__phi-4',15),('OLMo','allenai__Olmo-3.1-32B-Instruct',18),
          ('Granite','ibm-granite__granite-4.2-30b',37),('Llama 3.3 70B','meta-llama__Llama-3.3-70B-Instruct',34),
          ('Qwen2.5 72B','Qwen__Qwen2.5-72B-Instruct',48)]


def write(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def raw(name):
    p = REPO / 'results' / name
    return json.loads(p.read_text()), str(p.relative_to(REPO))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=OUT, help="Existing input tables and destination for derived CSVs")
    OUT = parser.parse_args().tables
    OUT.mkdir(parents=True, exist_ok=True)
    dev=[]
    core=list(csv.DictReader((OUT/'role_code_dev.csv').open()))
    large=list(csv.DictReader((OUT/'big_models_dev_exploratory.csv').open()))
    for model,slug,layer in CONFIG:
        for stimuli in ['core','BX']:
            if model in [r['model'] for r in core]:
                row=next(r for r in core if r['model']==model)
                name=row['core_file' if stimuli=='core' else 'bx_file']
            elif stimuli=='core':name=next(r['otr03_file'] for r in large if r['model']==model)
            else:continue  # No 70B BX development run is archived; never substitute test0.
            d,source=raw(name);li=min(range(len(d['layers'])),key=lambda i:abs(d['layers'][i]-layer))
            n_layers=int(next(r['n_layers'] for r in core+large if r['model']==model))
            p=d['profile'];dev.append(dict(model=model,stimuli=stimuli,layer=d['layers'][li],n_layers=n_layers,
                  role=p['role']['coef'][li],role_lo=p['role']['ci95'][li][0],role_hi=p['role']['ci95'][li][1],
                  function=p['function']['coef'][li],order=p['order']['coef'][li],source=source))
    write('paper_dev_coefficients.csv',dev)
    gate=[]
    for model,slug,_ in CONFIG[:5]+[('gpt-oss-20b','openai__gpt-oss-20b',0)]:
        candidates=[]
        for p in (REPO/'results').glob('battery_'+slug+'*.json'):
            d=json.loads(p.read_text())
            if len(d.get('runs',[]))>2:candidates.append((p,d))
        p,d=sorted(candidates,key=lambda x:x[0].name)[-1]
        record=dict(model=model,ordinary=None,n_ordinary=None,working=None,n_working=None,ordinary_source='',working_source='',inclusion='')
        for label,key in [('ordinary','B0'),('working','B3')]:
            run=next(x for x in d['runs'] if x['id']==key);data,source=raw(run['file'])
            record[label]=data['generation_accuracy'];record['n_'+label]=data['n'];record[label+'_source']=source
        record['inclusion']='included' if record['ordinary']>=.8 and record['working']>=.9 else 'excluded'
        gate.append(record)
    for model,slug,_ in CONFIG[5:]:
        p=next((REPO/'results').glob('otrgen_'+slug+'_dev_q-who-was-the-ing-done-by*.json'));d=json.loads(p.read_text())
        gate.append(dict(model=model,ordinary=None,n_ordinary=None,working=d['generation_accuracy'],n_working=d['n'],ordinary_source='',working_source=str(p.relative_to(REPO)),inclusion='separate addendum; no ordinary gate record'))
    write('inclusion_gate_dev.csv',gate)
    knock=[]
    for r in csv.DictReader((ROOT/'supplementary/tables/st16_knockout_dev.csv').open()):
        if r['k']=='20' and r['question'] in ['working','ordinary']:
            knock.append(dict(model=r['model'],question=r['question'],top_removed=1-float(r['top_margin_retained']),
                              random_removed=1-float(r['random_margin_retained']),baseline_agent_share=r['baseline_agent_share'],
                              top_agent_share=r['top_agent_share'],n_eval=r['n_eval'],source='papers/order-to-role/supplementary/tables/st16_knockout_dev.csv'))
    write('otr12_knockout_dev.csv',knock)
    print('Derived',len(dev),'dev rows,',len(gate),'gate rows,',len(knock),'knockout rows')


if __name__=='__main__':main()
