"""Use the exact three held contrasts and give a linear reader all the labels."""
import sys,csv
from reporting_stats import bank,read,parts,decode,FORMS,ROOT,write,SEEDS
from hindsight import oracle,convert,score

def samples(m):
    examples=bank(m)
    answers={k:v for which in parts(m) for k,v in read(m,which).items()}
    for row in examples:
        if row['marked']:continue
        margins=[decode(answers[i,row['code']],row['reverse'],row['tied'])['margin'] for i in FORMS]
        vector=(0,0,0) if row['tied'] else convert(margins)
        yield dict(index=row['index'],seed=row['seed'],pair=row['pair'],topic=row['question']//8,
                   implicit=row['implicit'],x=vector[0],y=vector[1],z=vector[2])

def evaluate(records):
    vectors=[tuple(int(row[k]) for k in 'xyz') for row in records]
    n=len(records)
    assert n and all(r['implicit'] in (0,.5,1) for r in records)
    implicit=sum(r['implicit'] for r in records)
    axis=[score(unit,vectors) for unit in [(1,0,0),(0,1,0),(0,0,1)]]
    best,w=oracle(vectors)
    assert score(w,vectors)==best and best>=max(axis)
    return dict(n=n,implicit=implicit/n,accuracy=best/(2*n),gap=(2*implicit-best)/(2*n),
                correct_x2=best,a=w[0],b=w[1],c=w[2],**{f'form{k}':v/(2*n) for k,v in enumerate(axis,1)})

def includes(group,pair):
    return dict(self=pair!=2,names=pair==2,first=pair==0,second=pair==1)[group]

def summary(m,records):
    with (ROOT/(m+'.report.csv')).open() as f:
        refs={(r['group'],int(r['form'])):r for r in csv.DictReader(f) if r['marked']=='False'}
    for group in ['self','names','first','second']:
        sample=[r for r in records if includes(group,r['pair'])]
        pooled=evaluate(sample)
        for k in FORMS if group in ['self','names'] else []:
            a=refs[group,k]
            assert int(a['n'])==pooled['n'] and float(a['implicit'])==pooled['implicit']
            assert float(a['direct'])==pooled['form'+str(k)]
        yield dict(model=m,group=group,panel='pooled',**pooled)
        for seed in SEEDS:
            yield dict(model=m,group=group,panel=seed,**evaluate([r for r in sample if r['seed']==seed]))

def check(m,data):
    from review.reporting.hindsight_ref import maximum
    with (ROOT/(m+'.hindsight.csv')).open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16
    for row in rows:
        v=[tuple(int(z[k]) for k in 'xyz') for z in data
           if includes(row['group'],int(z['pair'])) and row['panel'] in ('pooled',str(z['seed']))]
        assert maximum(v)==int(row['correct_x2'])==score(tuple(int(row[k]) for k in 'abc'),v)
        print('PASS',m,row['group'],row['panel'],len(v),flush=True)

if __name__=='__main__':
    m,cmd=sys.argv[1:]
    file=ROOT/(m+'.contrasts.csv')
    if cmd=='score':
        data=list(samples(m))
        write(data,file)
        table=list(summary(m,data))
        write(table,ROOT/(m+'.hindsight.csv'))
        for k in ['self','names','first','second']:
            p,*rest=[r for r in table if r['group']==k]
            upper=sum(r['correct_x2'] for r in rest)/(2*p['n'])
            print(m,k,'implicit',p['implicit'],'pooled',p['accuracy'],'gap',p['gap'],
                  'per seed pooled',upper,'gap',p['implicit']-upper)
    else:
        assert cmd=='verify'
        with file.open() as f:check(m,list(csv.DictReader(f)))
