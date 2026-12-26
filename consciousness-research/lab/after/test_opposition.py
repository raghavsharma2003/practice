"""A readout temperature alone can pass the projection, never the full decision."""
from math import exp
from opposition import score

def make(switch):
    roots=('gain','noise','units','acute','noise-rate','units-rate','detached','detached-rate')
    a={k+s:dict(values=[],losses=dict(arithmetic=0,recall=0)) for k in roots for s in '+-'}
    doc=dict(arms=a,rows=[])
    for j in range(2):
        for l in range(2):
            for k in range(2):
                for b in range(2):
                    doc['rows'].append(dict(kind='evidence',block=0,target=j,reverse=l,relevant=k,swap=b,ids=[10,11]))
                    base=-.2 if b else -6.
                    for key,v in a.items():
                        z=base
                        if key=='acute+' and b:z=1.
                        if key=='gain+':z=base*5
                        if key=='gain-' and b and switch:z=1.
                        p=1/(1+exp(-z))
                        v['values'].append(dict(raw=[1-p,p],winner=11 if z>0 else 10))
    return doc

if __name__=='__main__':
    fake=score(make(False))
    assert fake['gain']['B']>.01 and not fake['lead']
    real=make(True)
    assert score(real)['lead'] and score(real)['gain']['opposed']==4
    real['arms']['units-']=real['arms']['gain-']
    real['arms']['units+']=real['arms']['gain+']
    assert not score(real)['lead']
    print('OK temperature, sign, tied control')
