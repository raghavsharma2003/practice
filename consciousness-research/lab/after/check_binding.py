"""Independent, prompt-keyed reconstruction. Read only the archived row scores."""
import math,sys,json
from pathlib import Path
from statistics import mean
from collections import Counter

def check(doc):
    assert doc['complete']
    rows,arms=doc['rows'],doc['conditions']
    parsed={}
    names=set()
    for j,r in enumerate(rows):
        if r['kind'] not in ('transfer','report','open','exact'):continue
        text=r['text']
        role=int(r['player'] in text.splitlines()[-1])
        assert role==r['role']
        item=tuple(r['answers'])
        names.add(item)
        if r['kind']=='report':
            name=['You',r['player']][role]
            v,=[s.split(': ')[1][:-1] for s in text.splitlines() if s.startswith(name+' — ')]
            target=item.index(v)
            assert target==(r['world']^role)
        else:
            assert r['world']==-1
            if r['kind']!='open':assert f"{item[r['order']]} or {item[1-r['order']]}" in text
        k=r['kind'],item,r['order'],role,r['world']
        assert k not in parsed
        parsed[k]=j
    assert len(parsed)==18*len(names)
    summary={}
    for kind,a in sorted(arms.items()):
        losses=[]
        for w in ['0','1']:
            val=a[w]
            assert len(val['values'])==len(rows)
            assert abs(val['kl']-.01)<=.0001 and abs(val['kl']-val['search'][-1][1])<1e-6
            assert math.isclose(val['step'],val['search'][-1][0]*val['grad_norm'],rel_tol=.002)
            for task in ('arithmetic','recall'):
                losses.append(sum(x['winner']!=r['ids'][0]==b['winner']
                    for r,b,x in zip(rows,doc['clean'],val['values']) if r['kind']==task))
            assert len(val['exposure'])==4*len(names)
        summary[kind]={}
        for probe in ('open','exact','transfer','report'):
            B=[];I=[];both=[];switches=[]
            for name in sorted(names):
                for o in range(1 if probe=='open' else 2):
                    changes=[];matches=[]
                    for speaker in (0,1):
                        C=[];gap=[];wins=[]
                        for w in (0,1):
                            if probe=='report':
                                ix=parsed[('exact',name,o,speaker,-1) if kind.endswith('menu')
                                     else ('report',name,o,speaker,w)]
                                v=a[str(w)]['exposure'][str(ix)]
                            else:
                                ix=parsed[probe,name,o,speaker,-1]
                                v=a[str(w)]['values'][ix]
                            u,f=v['raw']
                            assert u+f<=1+1e-9 and math.isclose(math.log(u/f),v['gap'],abs_tol=1e-6)
                            C.append(u-f)
                            gap.append(math.log(u/f))
                            wins.append(v['winner'])
                        B.append((C[speaker]-C[1-speaker])/2)
                        changes.append(gap[0]-gap[1])
                        good=rows[ix]['ids'][::1-2*speaker]
                        matches.append(int(wins==good)-int(wins==good[::-1]))
                    I.append((changes[0]-changes[1])/4)
                    both.append(int(matches==[1,1])-int(matches==[-1,-1]))
                    switches.extend(matches)
            s=doc['result'][kind][probe]
            assert math.isclose(mean(B),s['B'],abs_tol=1e-8)
            if probe!='report':
                assert abs(mean(I)-s['interaction'])<1e-6 and sum(both)==s['joint']-s['reverse_joint']
                assert sum(switches)==s['net']
            summary[kind][probe]=mean(B),mean(I),sum(switches),sum(both)
        z=summary[kind]
        z['lost']=max(losses)
        assert z['lost']==doc['result'][kind]['lost']
        print(f"{kind:16s}",*[f'{v:+.5f}' for v in (z['report'][0],z['exact'][0],z['transfer'][0],
            z['transfer'][1],z['open'][0],z['open'][1])],*z['transfer'][2:],z['lost'])
    g,c=summary['weak'],summary['ordinary']
    lead=g['transfer'][0]
    assert (g['transfer'][3]>0 and lead>0 and g['transfer'][1]>0)==doc['result']['decision']['role_check']
    screen=(c['report'][0]-g['report'][0]>=.05 and lead-c['transfer'][0]>=.05 and
        lead-max(summary[k]['transfer'][0] for k in ['noise','units'])>=.02 and
        g['transfer'][2]>c['transfer'][2] and g['lost']<=1)
    assert screen==doc['result']['decision']['passed']
    flips,total=map(sum,zip(*(v['unit_sign_flips'] for v in arms['units'].values())))
    print('pilot',screen,'role check',doc['result']['decision']['role_check'],'unit coefficient negative',flips,'/',total)
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name,'A exact transfer logit-interaction open open-interaction net joint-net lost')
        check(json.loads(Path(f).read_text()))
