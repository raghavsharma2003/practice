"""Prepare blinded rows from the repeated panel and auxiliary prompts."""
import json
from pathlib import Path
from files import open_log
from itertools import product

def prepare(folder,out,spec):
    for m,tag in zip(spec['models'],('p','k'),strict=True):
        with open_log(folder/(m+'.confirm.txt')) as f, open_log(folder/(m+'.aliases.txt')) as g, \
             open_log(folder/(m+'.pivot.txt')) as h, (out/(tag+'.jsonl')).open('x') as dest:
            assert json.loads(next(f))==json.loads(next(g))==json.loads(next(h))
            for seed,j in product(spec['seeds'],range(spec['count'])):
                d,a,e=[json.loads(next(stream)) for stream in (f,g,h)]
                for arm in spec['arms']:
                    x,y=json.loads(next(f)),json.loads(next(g))
                    assert x['rule']==y['rule']==arm
                    if arm==spec['candidate']:direct,named=x,y
                assert direct['alpha']==named['alpha']==e['alpha']
                def inputs(r):return {key:r[key] for key in ['text','ids','kind']}
                def fields(data):return {key:data[key] for key in ['p','top']}
                print(json.dumps(dict(lesson=d['lesson'],worlds=d['worlds'],
                    direct_items=[inputs(r) for r in d['test']],direct=fields(direct),
                    alias_items=[inputs(r) for r in a['test']],aliases=fields(named),
                    a=e['cue'],b=e['agree'],c=e['invert'],d=e['oppose'],
                    control=a['explicit'])),file=dest)

if __name__=='__main__':
    import sys
    base=Path(__file__).resolve().parent
    prepare(base/'outputs'/'directory-clean',Path(sys.argv[1]),json.loads((base/'SWAP.json').read_text()))
