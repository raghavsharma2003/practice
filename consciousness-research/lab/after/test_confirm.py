"""Known paired data to check the interval and decision path before any holdout."""
from confirm_stats import estimates,verify

def data():
    spec=dict(seeds=[11,21,31],count=3,models=['A','B'],candidate='test',comparators=['full','noise','units'])
    rows=[]
    for m in spec['models']:
        for policy in ('single','batch','frozen'):
            for seed in spec['seeds']:
                for i in range(spec['count']):
                    for arm in [spec['candidate']]+spec['comparators']:
                        v=0 if arm=='test' else .20
                        rows.append(dict(model=m,policy=policy,seed=seed,index=i,rule=arm,leak=v+i/100,partner=v,
                           new=v,own1=.40,own2=.30,joint=.3-v,reverse=v,pnew=.1,conditional=v,
                           conditional_partner=v,self_conflict=.1,other_conflict=.2,agree=.8,mass1=.8,mass2=.8,
                           massnew=.7,open_joint=.3-v,name_gap=.1,recall=0,arithmetic=0,kl=.003,audit=.003,worst=.01))
    return spec,rows

if __name__=='__main__':
    spec,rows=data()
    stats=list(estimates(rows,spec,1000))
    for r in stats:
        if r['reference']!='absolute' and r['measure'] in ('leak','partner'):
            assert abs(r['estimate']-.20)<1e-12 and abs(r['sim_low']-.20)<1e-12
    assert all(list(verify(rows,stats,spec)))
    for r in rows:
        if r['model']=='B' and r['rule']=='test':r['partner']=.21
    assert list(verify(rows,list(estimates(rows,spec,1000)),spec))==[True,False]
    print('PASS paired cancellation and adverse partner despite improved average')
