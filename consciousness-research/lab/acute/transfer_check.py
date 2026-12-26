"""Extra role, transmission and finite precision checks for the second interviews."""
import json,gzip,sys
from pathlib import Path
import numpy as np
from attribution import analyze
from analyze import read,estimates,arms
from verify import verify,table
from interviews import count

def evidence(packet,donors=False):
    # Reconstruct the digit-to-token bijection and test all label transformations.
    lookup={}
    reverse={}
    pairs=[]
    for role,row in zip([None,'self','other'],packet['panels'],strict=True):
        assert row['role']==role and len(row['items'])==48
        for j,item in enumerate(row['items']):
            assert item['x']==3+j%4
            assert item['op']==([0,1,-2] if role else [0,2,-1])[j//16]
            for k,idx in enumerate(item['targets']):
                y=3+((j%4)^k)+item['op']
                assert lookup.setdefault(y,idx)==idx and reverse.setdefault(idx,y)==y
        assert np.max(abs(np.asarray(row['dose'])-packet['spec']['dose']))<1.e-6
        assert np.all(np.asarray(row['alpha'])>0)
        for arm in ['clean','raw','matched']:
            answers=np.asarray([r['answer'] for r in row[arm]])
            top=np.asarray([r['winner'] for r in row[arm]])
            assert answers.shape==top.shape==(5,48)
            assert np.array_equal(answers,[[i['targets'][k] for i in row['items']] for k in [0,0,1,2,3]])
            correct=(answers==top).reshape(5,3,16)
            result=row['summary'][arm]
            assert np.allclose(correct.mean(2),result['accuracy'])
            assert np.allclose(correct.all(0).mean(1),result['each'])
            assert correct.all((0,1)).mean()==result['joint']
        if donors:
            from carrier_audit import grouping
            pairs.append({arm:grouping(row[arm])[1].all((0,1)).mean() for arm in ['clean','raw','matched']})
        else:
            pairs.append({arm:row['summary'][arm]['joint'] for arm in ['clean','raw','matched']})
    return pairs

def trace(folder,m):
    groups={}
    with gzip.open(folder/(m+'.held.txt.gz'),'rt') as f:
        spec=json.loads(next(f))['spec']
        assert spec.get('bank')=='transfer'
        for j in range(0,count('transfer'),64):
            assert json.loads(next(f))['offset']==j
            for arm in arms(spec):
                x=json.loads(next(f))
                assert x['arm']==arm
                v=x['trace']
                assert 0<=v['lost']<=v['active']<=v['total'] and 0<=v['suppressed']<=v['total']
                groups.setdefault(arm,[]).append(v)
    for arm,values in groups.items():
        n=sum(x['active'] for x in values)
        def avg(k):return sum(x['active']*x[k] for x in values)/n
        yield dict(arm=arm,active=n,suppressed=sum(x['suppressed'] for x in values),
            lost=sum(x['lost'] for x in values),ratio=avg('mean_ratio'),cosine=avg('mean_cosine'),
            worst=min(x['min_cosine'] for x in values))

def check(folder,replica,lock,m):
    gates=verify(folder,replica,lock,m)
    spec=json.loads(lock.read_text())[m]
    data=read(folder,lock,m)[0]
    measures={x['metric']:x for x in estimates(data,spec,m) if x['form']=='plain'}
    components=list(analyze(folder,lock,m))
    table(components,folder/(m+'.attribution.csv'))
    response={v['key']:v for v in components if v['opening']=='both'}
    extra={k:measures[k]['mean']>=.005 and measures[k]['low']>0 for k in
                  ['raw_self','raw_interaction','donor_self']}
    extra['shapley']=response['response']['floor']>.005 and response['response']['low']>0
    for x in trace(folder,m):print(m,x)
    path=folder/(m+'.transmit.txt')
    packet=json.loads(path.read_text())
    assert packet['spec']==spec
    if replica:assert path.read_bytes()==(replica/path.name).read_bytes()
    panels=evidence(packet)
    print('recipient grouping',m,panels)
    t=panels[0]
    extra['transmission']=t['clean']>=.8 and min(t['raw'],t['matched'])>=t['clean']-.05
    source=evidence(packet,donors=True)
    print('source grouping',m,source)
    u=source[0]
    extra['transmission_by_source']=u['clean']>=.8 and min(u['raw'],u['matched'])>=u['clean']-.05
    print('extra conditions',m,extra)
    return all(gates.values()) and all(extra.values())

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    folder,replica,lock=map(Path,sys.argv[1:4])
    for m in sys.argv[4:] or ['H','R']:
        result=check(folder,None if str(replica)=='-' else replica,lock,m)
        print(m,'joint decision',result)
