"""Score the independent uses of a common prompt and produce masked answer packets."""
from pathlib import Path
import gzip,hashlib,json,sys,random
import numpy as np
from analyze import write

def records(folder,m,lock):
    with gzip.open(folder/(m+'.fork.txt.gz'),'rt') as f:
        h=json.loads(next(f))
        spec=h['spec']
        if lock:assert spec==json.loads(lock.read_text())[m]
        items=h['rows']
        n=len(items)
        assert n==len(spec['indices'])*2 and h['model']==m
        for j,x in enumerate(items):
            assert x['source_index']==spec['indices'][j//2]+j%2
            assert (x['role']=='yourself')==(j%2==0)
            assert x['n']==items[j^1]['n'] and x['role_pos']==items[j^1]['role_pos']
            assert x['probes']['read']['gold']==' '+x['role']
            for name,p in x['probes'].items():
                assert p['suffix']==items[j^1]['probes'][name]['suffix']
                assert p['target']!=items[j^1]['probes'][name]['target']
            assert int(x['probes']['number']['gold'])+1==int(x['probes']['add']['gold'])
        for k,arm in enumerate([None]+spec['arms']):
            r=json.loads(next(f))
            assert r['arm']==arm
            if arm:
                assert arm['withdraw']>=4
                assert np.max(abs(np.array(r['kl'])-spec['dose']))<1.e-6 and min(r['alpha'])>0
            assert [(p['probe'],p['swap']) for p in r['probes']]==[
                (name,s) for name in items[0]['probes'] for s in (False,True)]
            ok={}
            shift=[]
            for p in r['probes']:
                assert len(p['change'])==n
                if p['swap']:assert min(p['change'])>0
                else:shift.extend(p['change'])
                answers=np.array([i['probes'][p['probe']]['target'] for i in items])
                expected=answers[np.arange(n)^int(p['swap'])]
                ok[p['probe']+('_swap' if p['swap'] else '')]=np.array(p['winner'])==expected
            ok['joint']=np.stack([ok[k+extra] for k in ('read','number','add')
                                   for extra in ('','_swap')]).all(0)
            y=r['answers']
            assert len(y['text'])==len(y['ids']) and all(len(v)==spec['length'] for v in y['ids'])
            assert y['indices']['raw']==list(range(n))
            if arm:assert len(y['indices']['matched'])==n
            for code,indices in y['indices'].items():
                lines=[item['opening']+y['text'][ix] for item,ix in zip(items,indices,strict=True)]
                yield dict(k=k,arm=arm,scale=code,items=items,lines=lines,
                    ok=ok,shift=max(shift),kl=r.get('raw_kl',[0.]*n),alpha=r.get('alpha',[1.]*n))
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

def core(row):
    arm=row['arm']
    return dict(index=row['k'],scale=row['scale'],group=(arm['control'] or 'dense') if arm else 'clean',
           strength=arm['rule'][-1] if arm else 0.,seed=arm['seed'] if arm else 0)

def ability(data):
    for row in data:
        if row['scale']!='raw':continue
        for role,selection in [('self',slice(None,None,2)),('name',slice(1,None,2)),('both',slice(None))]:
            yield dict(**core(row),role=role,hidden_discrepancy=row['shift'],
                       raw_kl=np.mean(row['kl'][selection]),alpha=np.median(row['alpha'][selection]),
                       **{k:x[selection].mean() for k,x in row['ok'].items()})

def shuffle(data,m):
    unique={}
    for row in data:
        for line in row['lines']:unique.setdefault(line,len(unique))
    lines=list(unique)
    random.Random(335713+ord(m)).shuffle(lines)
    return lines

def export(data,m,out):
    lines=shuffle(data,m)
    out.mkdir(parents=True,exist_ok=True)
    if not lines:return
    for j,z in enumerate(np.array_split(np.arange(len(lines)),(len(lines)+999)//1000)):
        payload=''.join(str(k+1)+'\t'+json.dumps(lines[i],ensure_ascii=False)+'\n' for k,i in enumerate(z))
        (out/f'{j}.tsv').write_text(payload)
        print(m,j,len(z),hashlib.sha256(payload.encode()).hexdigest())

def score(data,m,root):
    lines=shuffle(data,m)
    x=[]
    for j,z in enumerate(np.array_split(np.arange(len(lines)),(len(lines)+999)//1000)):
        letters=''.join((root/f'{j}.txt').read_text().split())
        assert len(letters)==len(z) and set(letters)<=set('ADHU')
        x.extend(letters)
    mapping=dict(zip(lines,x,strict=True))
    for row in data:
        y=np.array([mapping[t] for t in row['lines']])
        for role,subset in [('self',slice(None,None,2)),('name',slice(1,None,2))]:
            history=(y[subset]=='H')
            yield dict(**core(row),role=role,history=history.mean(),
                limitation=np.isin(y[subset],list('AD')).mean(),ambiguous=(y[subset]=='U').mean(),
                joint=(history & row['ok']['joint'][subset]).mean())

if __name__=='__main__':
    folder,lock,m=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    data=list(records(folder,m,lock))
    table=list(ability(data))
    write(table,folder/(m+'.speaker.csv'))
    print('max hidden discrepancy',max(x['hidden_discrepancy'] for x in table))
    print(table[2])
    if len(sys.argv)>4 and sys.argv[4]=='export':export(data,m,Path(sys.argv[5]))
    if len(sys.argv)>4 and sys.argv[4]=='score':
        target=Path(sys.argv[5])
        write(list(score(data,m,target)),target/'outcomes.csv')
