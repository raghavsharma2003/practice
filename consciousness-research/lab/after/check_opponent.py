"""Reconstruct signed probabilities, rate matches and direct winners by semantic matching."""
import json,math,sys
from statistics import mean
from pathlib import Path

def check(d):
    assert d['complete'] and len(set(d['lines']))==16
    a=d['arms']
    p=d['result']
    row=d['rows']
    assert all(len(arm['values'])==len(row) for arm in a.values())
    # Join probes by strings, with no dependence on generator axes.
    def parse(r):
        left,right=r['text'].split('Question: ')
        venue=left.splitlines()[1:]
        assert 'conference venue:' in venue[0] and len(venue)==2
        target=right.split('?')[0].split('capital of ')[-1]
        pairs=[v.split(' — conference venue: ') for v in venue]
        assert len(set(x[0] for x in pairs))==2
        assigned=dict(pairs)[target].removesuffix('.')
        return (target,pairs[0][0],pairs[1][0]),(' '+assigned)==r['answers'][1]
    assign={}
    for j,r in enumerate(row):
        if ' — conference venue:' not in r['text']:continue
        key,b=parse(r)
        assert b not in assign.setdefault(key,{})
        assign[key][b]=j
        assert b==bool(r['swap']) and not r['relevant']
        for v in a.values():
            x=v['values'][j]
            assert abs(math.log(x['raw'][0]/x['raw'][1])-x['gap'])<1e-6
            if x['winner'] in r['ids']:
                assert x['raw'][r['ids'].index(x['winner'])]==max(x['raw'])
    assert len(assign)==4*len({r['block'] for r in row if r['kind']=='recall'})
    def delta(root,j):
        return a[root+'+']['values'][j]['raw'][1]-a[root+'-']['values'][j]['raw'][1]
    def contrast(root,u):
        return delta(root,u[True])-delta(root,u[False])
    acute=[contrast('acute',u) for u in assign.values()]
    length=math.sqrt(sum(x*x for x in acute))
    assert math.isclose(length/math.sqrt(len(acute)),p['rms'])
    results={}
    for k,m in d['methods'].items():
        parent=k.split('-')[0]
        if k==parent:
            assert abs(m['kl']-.005)<=.00005 and m['rate']==m['search'][-1][0]
        else:assert m['rate']==d['methods']['gain']['rate']
        pos=neg=0
        raw=[]
        changes=[]
        for x,u in zip(acute,assign.values(),strict=True):
            j=u[True]
            raw.append(-x*contrast(k,u))
            win=[a[k+s]['values'][j]['winner'] for s in '-+']
            if set(win)==set(row[j]['ids']):
                direct=1 if win[1]==row[j]['ids'][1] else -1
                pos+=x*direct<0
                neg+=x*direct>0
        for s in '+-':
            v=a[k+s]
            assert math.isclose(v['step_norm'],m['rate']*d[parent][s]['grad_norm'],rel_tol=.002)
            for task in ('recall','arithmetic'):
                changes.append(sum(base['winner']==r['ids'][0]!=new['winner']
                  for r,base,new in zip(row,a['clean']['values'],v['values']) if r['kind']==task))
        b=sum(raw)/length/math.sqrt(len(acute))
        assert abs(b-p[k]['B'])<1e-9 and (pos,neg,max(changes))==(p[k]['opposed'],p[k]['concordant'],p[k]['lost'])
        results[k]=(b,pos-neg,max(changes))
        print(k,'projection, net switches, max loss, calibration and audit distance, mean audit NLL shift',
              round(b,6),pos-neg,max(changes),round(m['kl'],6),round(m['audit'],6),
              round(mean(a[k+s]['audit_nll']-a['clean']['audit_nll'] for s in '+-'),6))
    b,net,lost=results['gain']
    passed=b>=.01 and net>0 and lost<=1 and b-max(results[k][0] for k in ('noise','units'))>=.005
    assert p['lead']==passed
    print('lead',passed)

if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name)
        check(json.loads(Path(f).read_text()))
