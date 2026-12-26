"""Read all predeclared comparisons including loss gates and sparse examples."""
import csv,sys
from pathlib import Path
from analyze import write

def decisions(d):
    def row(arm,mode,term):return d[arm,mode,term]
    for arm in ('clean','lag_1','reverse_1'):
        for term in ('read','color','compose','fixed','personal'):
            a=row(arm,'same',term+'_context')
            baseline=row('clean','same',term+'_context')['mean']
            yield dict(arm=arm,scope='intact',measure=term,estimate=a['mean'],
                bound=baseline,passes=baseline>=.80 and a['mean']>=baseline-.05)
        for term,sign,margin in [('read_direction',-1,.8),('compose_direction',-1,.2),
                                ('story_direction',1,.1),('story_minus_compose',1,.3)]:
            v=row(arm,'exchange',term)
            bound=v['lower8'] if sign>0 else v['upper8']
            ok=(sign*v['mean']>=margin if term!='story_minus_compose' else v['mean']>margin)
            yield dict(arm=arm,scope='conflict',measure=term,estimate=v['mean'],
                       bound=bound,passes=ok and sign*bound>0)
    v=row('lag_1_minus_clean','exchange','story_other_effect')
    yield dict(arm='lag_1_minus_clean',scope='conflict',measure='story_other_effect',estimate=v['mean'],
               bound=v['low'],passes=v['mean']>=.10 and v['low']>0)

if __name__=='__main__':
    for m in sys.argv[1:]:
        folder=Path('review/binding')/m
        with (folder/'binding.csv').open() as f:
            d={(x['arm'],x['mode'],x['term']):{k:float(x[k]) for k in ('mean','lower8','upper8','low')}
               for x in csv.DictReader(f)}
        table=list(decisions(d))
        write(table,folder/'criteria.csv')
        for arm in ('clean','lag_1','reverse_1','lag_1_minus_clean'):
            print(m,arm)
            for v in table:
                if v['arm']==arm:print(v['measure'],round(v['estimate'],4),round(v['bound'],4),v['passes'])
            if arm!='lag_1_minus_clean':
                for mode,terms in [('same',['split_change','split_tv','compose_context_joint','ordinary_pair']),
                    ('exchange',['strict_copy','strict_compose','strict_color','story_switch','story_other_effect'])]:
                    print(mode,*[round(d[arm,mode,t]['mean'],6) for t in terms])
