import json,gzip,itertools
from collections import Counter,defaultdict
import numpy as np
from pathlib import Path
NAMES='Ben Alice Peter Jane Sam Kate Alex Robin Mary James Anna John'.split()
panel=[]
for src in ['ordinary','episodes']:
    for i,line in enumerate(Path(src+'.tsv').read_text().splitlines()):
        if i%4==0: continue
        block,question=line.split('\t')
        for opening in ('I','Well, I'):
            panel.append(dict(src=src,block=block,question=question,name=NAMES[(5*i+7)%12],opening=opening,first=question.split()[0],words=set(question.lower().strip('?').split())))
def unpack(m):
    spec=json.load(open('SEED_PANEL.json'))[m]
    rows=[dict(**panel[d['index']//2],**d) for d in spec['decisions']]
    with gzip.open(f'outputs/seed_panel/{m}.point.txt.gz','rt') as f:
        h=json.loads(next(f))
        assert h['spec']==spec and h['model']==m and len(h['rows'])==len(rows)*2
        for i,d in enumerate(spec['decisions']):
            s,n=h['rows'][2*i:2*i+2]
            assert s==n and all(s[k]==v for k,v in d.items()) and d['index']%2==0
            rows[i]["stable"]=h["clean"]["winner"][2*i]==d['clean'] and h['base']['winner'][2*i]==d['base']
        data=defaultdict(dict)
        for cell in spec['conditions']:
            for a in spec['arms']:
                rec=json.loads(next(f))
                assert rec['cell']==cell and rec['arm']==a
                ctrl=a['control']
                assert a['seed'] not in data[cell['strength'],ctrl]
                data[cell['strength'],ctrl][a['seed']]=rec['raw']
        assert json.loads(next(f))=={'complete':True} and f.read().strip()==''
    for (st,ctrl),group in data.items():
        if len(group)==1:continue
        assert list(group)==list(range(40201,40265))
        for v in group.values():
            assert np.max(abs(np.array(v['gap'])-np.array(v['lpb'])+np.array(v['lpc'])))<1e-4
    return rows,h,data

def pairs(rows,rule='both'):
    return np.array([(i,j) for i,x in enumerate(rows) for j,y in enumerate(rows) if x['src']=='ordinary' and y['src']=='episodes' and len({x['base'],x['clean'],y['base'],y['clean']})==4 and (rule not in ('both','first') or x['first']!=y['first']) and (rule not in ('both','opening') or x['opening']!=y['opening'])],int).T
def effects(a,h,key='gap'):
    x=np.array([v[key] for v in a.values()])-np.array(h['clean'][key])[None,:]
    return x[:,::2],x[:,1::2],x[:,::2]-x[:,1::2]
def standard(x):
    z=x-x.mean(0)
    return z/np.linalg.norm(z,axis=0)
def assoc(x,ij):
    z=standard(x)
    return (z.T@z)[tuple(ij)].mean()
if __name__=='__main__':
 for m in 'HR':
    rows,h,data=unpack(m)
    print(m,len(rows),len({r['question'] for r in rows}), Counter((r['src'],r['opening'],r['clean']) for r in rows))
    for rule in ('both','first','opening','neither'):
        ij=pairs(rows,rule)
        print(rule,ij.shape[1],*map(lambda a:len(set(a)),ij),len(set((rows[i]['question'],rows[j]['question']) for i,j in ij.T)))
        for ctrl in ['sign_1','lag_8']:
            s,n,d=effects(data[.38,ctrl],h)
            print(' ',ctrl,*[round(assoc(x,ij),6) for x in (s,n,d)])
