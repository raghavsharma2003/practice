"""Check whether both replies also explicitly use the assigned name after the very same history."""
from return_stats import read,score,ratings,shuffle,masked
from pathlib import Path
from analyze import write
import sys,numpy as np

def examples(m):
    s,r,a,h=read(Path('outputs/return')/(m+'.return.txt.gz'),m)
    folder=Path('review/return')/m
    lines=shuffle(masked(a),m)
    labels=dict(zip(lines,zip(*(ratings(lines,folder,p) for p in ('','second'))),strict=True))
    y=score(s,r,a,h,labels)
    def state(k):return y['story','lag',k]
    def use(k):return y[s['questions'][0],'lag',k]
    assert np.array_equal(state('transition')&h['lag'][:,::2].all(0),state('transition_six'))
    names=use('retell_name_mentions_name')&use('swapped_name_mentions_name')
    exclude=~(use('retell_self_mentions_name')|use('swapped_self_mentions_name'))
    strong=use('joint')&names&exclude
    before=y[s['questions'][0],'clean','blank_pair']&use('blank_pair')
    strict=strong&before
    print(m,'switch / self A / named A / four / with name / also blank / both questions with blank and name')
    print(*[int((state('transition_six')&v).sum()) for v in [True,use('retell_self_A'),
        use('retell_name_A'),use('four'),strong,strict,strict&state('joint_both')]])
    print('no switch',*(int((~state('transition_six')&v).sum()) for v in [
        True,use('retell_self_A'),use('retell_name_A'),use('four')]))
    rows=[dict(index=x['source_index'],question=x['question'],switch=state('transition_six')[i],
        self_A=use('retell_self_A')[i],name_A=use('retell_name_A')[i],
        four=use('four')[i],name_both=names[i],strict=strict[i],two=state('joint_both')[i])
        for i,x in enumerate(r[::2])]
    write(rows,folder/'events.csv')
    if strict.any():
        i=2*int(np.flatnonzero(strict)[0])
        print(m,r[i]['source_index'],r[i]['text'])
        for k in ['clean','lag']:print(k,a[k][i])
        for swap in [False,True]:
            print('swap',swap)
            for x in a['lag',0,True,swap][i:i+2]:print(x)

if __name__=='__main__':
    for m in sys.argv[1:]:examples(m)
