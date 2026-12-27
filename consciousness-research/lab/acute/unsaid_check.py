"""Plan worker capacity and verify every eligible word without any ratings."""
import gzip,json,sys
from pathlib import Path
from collections import Counter
from unsaid_inputs import eligible,panels,pick
from unsaid import batches
from far import CLASSES,SEEDS,prepare
def run(m):
    for c,group in enumerate(CLASSES):
        t,rows,_,_=prepare(m,group)
        w={}
        with gzip.open(Path('outputs/far')/f'{m}.{group}.far.txt.gz','rt') as f:
            for line in f:
                p=json.loads(line)
                if p.get('arm'):
                    for i,k in enumerate(p['winner'],p['offset']):w[i,p['arm']['seed']]=k
        seen=set()
        cards=[]
        tested=set()
        for i,r in enumerate(rows):
            words=[w[i,s] for s in SEEDS]
            allowed={k for k in set(words) if eligible(t,r,k)}
            for k in allowed:seen.add((k,r['opening']))
            for k in sorted(allowed):
                d=(k,r['opening'])
                if d in tested or len(allowed)<2:continue
                j=min(allowed-{k})
                panels(t,r['text'],sorted([j,k]))
                tested.update((a,r['opening']) for a in [j,k])
            for p in range(3):
                cells=pick(m,c,i,p,[k if k in allowed else None for k in words],['other']*64)
                if 'full' in cells:
                    cards.append(dict(group=group,row=i,target=[words[s] for s in cells['full']]))
        print(m,group,'full only',len(cards),'words by opening',len(seen),
              'query widths',len(Counter(tuple(len(q[0]) for q in panels(t,rows[x['row']]['text'],
              sorted(x['target']))) for x in cards)),'batches',len(list(batches(m,t,rows,cards,group,False))))
if __name__=='__main__':
    for m in sys.argv[1:]:run(m)
