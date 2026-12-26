"""Compare both step-size policies after checking paired inputs on all settings."""
from pathlib import Path
import sys,json
import numpy as np
from score_learning import score,write,compare
from validate_learning import validate
from more_learning import recipes

def records(file):
    with file.open() as f:
        model=json.loads(next(f))['model']
        for line in f:
            d=json.loads(line)
            if 'lesson' in d:
                packet=d
                lesson=d['lesson']
            elif 'teacher_gap' in d:
                band,site=d['config']
            elif 'rule' in d:
                if 'batch' in d:
                    print(model,band,site,'max |single minus batched|',
                          max(item['maxdiff'] for item in d['batch'].values()),
                          'winners changed',sum(item['top'] for item in d['batch'].values()))
                for freeze in [0,1]:
                    a=d['frozen'] if freeze else d
                    assert np.isfinite(a['kl']+a['audit']).all()
                    row=dict(model=model,seed=lesson['seed'],index=lesson['index'],band=band,site=site,
                      rule=d['rule'],kl=np.mean(a['kl']),miss=np.max(np.abs(np.array(d['kl'])/.01-1)),
                      audit=np.mean(a['audit']),audit_max=np.max(a['audit']),step=np.mean(d['norm']),
                      freeze=freeze,actual_miss=np.max(np.abs(np.array(a['kl'])/.01-1)))
                    for kind,prefix in [('transfer',''),('near','near_')]:
                        result=score(packet['test'],packet['base'],a,kind)
                        row.update({prefix+k:v for k,v in result.items()})
                    yield row

def analyze(folder,configs):
    files=sorted(folder.glob('*.development.txt'))
    print(validate(files,'HR',sites=configs,rules=recipes()))
    rows=[r for f in files for r in records(f)]
    write(rows,folder/'lessons.csv')
    stats,frozen=[compare([r for r in rows if r['freeze']==i]) for i in (0,1)]
    table=[]
    for key,s in stats.items():
        m,b,site,rule=key
        ref=stats[m,b,site,'full']
        end=stats[m,b,site,'ordinary']
        item=dict(model=m,band=b,site=site,rule=rule,**s)
        item['partner_gain']=ref['partner']-s['partner']
        item['first_change']=s['self_conflict']-end['self_conflict']
        item['other_change']=s['other_conflict']-end['other_conflict']
        item['both']=min(item['first_change'],item['other_change'])>0
        item['common_gain']=frozen[key]['dL']
        item['promising']=s['screen'] and item['partner_gain']>=0 and s['dJ']>0 and item['common_gain']>0 and item['both']
        table.append(item)
    write(table,folder/'means.csv')
    for r in table:
        if r['rule']=='full' or r['promising']:
            print(*(f'{r[k]:.3f}' if isinstance(r[k],float) else r[k] for k in
                'model band site rule own1 own2 leak partner joint dL partner_gain d1 d2 common_gain'.split()))
    print(len(rows),'rows',sum(r['promising'] for r in table),'promising model settings')

if __name__=='__main__':
    analyze(Path(sys.argv[1]),[tuple(arg.split('-')) for arg in sys.argv[2:]])
