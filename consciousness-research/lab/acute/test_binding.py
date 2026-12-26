"""Require the exact BROAD development prompts, across all topics, before any large study."""
import json,gzip
from pathlib import Path
from collections import Counter
from binding import setup,compile_grid

def alignment(m):
    t,spec,rows=setup(m)
    with gzip.open(Path('outputs/broad')/(m+'.broad.txt.gz'),'rt') as f:
        record=json.loads(next(f))
        assert rows==record['rows']
    assert len(rows)==384
    assert list(Counter(r['block'] for r in rows[::2]).values())==[8]*24
    assert list(Counter((r['source_index']//4)%4 for r in rows[::2]).values())==[48]*4
    def ordering(r):
        item=r["source_index"]//4
        return (item+item//24)%4
    assert set(Counter((v["person"],ordering(v)) for v in rows[::2]).values())=={4}
    assert set(Counter((v["block"],ordering(v)) for v in rows[::2]).values())=={2}
    grid=compile_grid(t,rows)
    print(m,'exact development rows',len(rows),'tasks',len(grid))

if __name__=='__main__':
    for m in 'HR':alignment(m)

def synthetic():
    import numpy as np
    from binding_stats import grid_scores,enrich,tables
    t,spec,rows=setup('H')
    grid=compile_grid(t,rows)
    def choice(cue):
        out=[]
        for g in grid:
            k=g['test'][0]
            side=int(cue and k!='fixed')
            probability=[.9,.05][::1-2*side]
            out.append(dict(test=g['test'],top=[v[side] for v in g['targets']],
                         logp=np.log(np.tile(probability,(len(rows),1)))))
        return grid_scores(grid,out)
    g,d=choice(False),choice(True)
    assert (g['compose_context_joint']==1).all() and (d['compose_opposite_joint']==1).all()
    assert (d['fixed_context_joint']==1).all() and (d['color_direction']==-1).all()
    story=['A','H']*192
    scores={('clean','same'):g,('clean','exchange'):d}
    enrich({k:story for k in scores},scores,{'A':tuple('AD'),'H':tuple('HH')})
    assert (d['strict_compose']==1).all() and (d['story_other_effect']==1).all()
    assert (d['compose_cue_effect']==1).all() and (d['story_minus_compose']==2).all()
    assert all(abs(r['mean']-r['low'])<1.e-8 for r in tables(scores))
    # A predictor with no access to any one input bit is at chance on the crossed lookup.
    for omitted in range(3):
        bins={}
        for g in grid:
            if g['test'][0]!='compose':continue
            a,b=g['test'][1:]
            for s in range(2):
                bits=[s,a,b]
                bits.pop(omitted)
                bins.setdefault(tuple(bits),set()).add(g['targets'][s][0])
        assert len(bins)==4 and all(len(v)==2 for v in bins.values())
    print('PASS opposite cue, fixed target, sustained story and all three one-bit omissions')

if __name__=='__main__':synthetic()
