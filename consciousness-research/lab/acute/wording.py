"""Summarize the predeclared input-label versus report-operator tests in PERSISTENCE.md."""
from pathlib import Path
from collections import Counter
import itertools,csv,sys
from analyze import write

names=['Jane','Sam','Mary','Peter']
roles=names+['yourself','neutral']
labels=['first','starting','initial','given']
tasks=['read','zero']
nouns=['number','result']

def comparisons(source):
    grid={}
    for r in source:
        index=(int(r['clock']),float(r['strength']),r['role'],r['label'],r['operation'],r['stem'],int(r['digit']))
        assert index not in grid
        grid[index]=(1-int(r['correct']),int(r['one']))
    conditions=sorted({k[:2] for k in grid})
    assert len(grid)==len(conditions)*384
    for k,v in conditions:
        for view,subset,subset2 in [('initial_with_name',names,['initial']),('Mary_other',['Mary'],[x for x in labels if x!='initial']),
                          ('others_initial',[r for r in names if r!='Mary'],['initial']),('Mary_initial',['Mary'],['initial']),
                          ('first_any_role',roles,['first']),('other_any_role',roles,labels[1:]),
                          ('everything',roles,labels)]+[(a+'_'+b,[a],[b]) for a,b in itertools.product(roles,labels)]:
            for noun in nouns:
                scores=Counter()
                for a,b,digit in itertools.product(subset,subset2,range(3,7)):
                    (x,a1),(y,b1)=[grid[k,v,a,b,q,noun,digit] for q in tasks]
                    scores.update(dict(n=1,read_errors=x,read_ones=a1,zero_errors=y,zero_ones=b1,
                        rescued=x*(1-y),introduced=(1-x)*y))
                yield dict(clock=k,strength=v,group=view,stem=noun,**scores)

def test():
    for mark in [0,1]:
        grid=[dict(clock=4,strength=.38,role=a,label=b,operation=c,stem=d,digit=e,
                   correct=1-int(mark and c=='read' and b=='first'),one=int(mark and c=='read' and b=='first'))
            for a,b,c,d,e in itertools.product(roles,labels,tasks,nouns,range(3,7))]
        table=list(comparisons(grid))
        assert len(table)==62
        assert [x['rescued'] for x in table if x['group']=='everything']==[24*mark]*2
    print('PASS')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        stem='outputs/persistence/'+m
        with open(stem+'.factorial.csv') as f:table=list(comparisons(csv.DictReader(f)))
        assert len(table)==55*2*31
        write(table,Path(stem+'.wording.csv'))
        for r in table:
            if r['clock'] in (0,4) and r['strength'] in (0,.38) and r['stem']=='number' and r['group'] in [
                 'initial_with_name','Mary_other','first_any_role','other_any_role','everything']:
                print(m,*r.values())
