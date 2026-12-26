"""Does an untaught name inherit the trained partner's response? No model selection."""
from pathlib import Path
import sys,json
import numpy as np
from score_learning import write

def check(header,d):
    test=header['test']
    take=[i for i,r in enumerate(test) if r['kind']=='transfer']
    n=len(take)//6
    assert [(test[i]['block'],test[i]['role'],test[i]['order']) for i in take]==[
      (i,r,o) for i in range(n) for r in range(3) for o in range(2)]
    p=np.array(d['p'])[:,take].reshape(4,n,3,2,2)
    top=np.array(d['top'])[:,take].reshape(4,n,3,2)
    words=np.array([test[i]['ids'] for i in take]).reshape(n,3,2,2)
    assert (words==words[:,:1,:1]).all()
    t=p[...,0]-p[...,1]
    def correct(role,world,choice):return top[world,:,role]==words[:,role,:,choice]
    person=correct(0,1,0)&correct(0,2,1)
    partner=correct(1,1,1)&correct(1,2,0)
    novel=correct(2,1,1)&correct(2,2,0)
    def moved(r):
        return (t[:, :,r]-t[:,:,r].mean(0))
    partner_delta=moved(1)
    unseen_delta=moved(2)
    residual=partner_delta-unseen_delta
    return dict(items=n*2,joint=int((person&partner).sum()),joint_new=int((person&novel).sum()),
        shared=int((person&partner&novel).sum()),trained=int(partner.sum()),novel=int(novel.sum()),
        same_winner=(top[:,:,1]==top[:,:,2]).mean(),mean_abs_delta=np.abs(residual).mean(),
        residual_sse=np.square(residual).sum(),signal_ss=np.square(partner_delta).sum(),
        joint_only=int((person&partner&~novel).sum()))

def read(file):
    with file.open() as f:
        model=json.loads(next(f))['model']
        for line in f:
            d=json.loads(line)
            if 'lesson' in d:header=d
            elif 'config' in d:band,site=d['config']
            elif 'rule' in d:
                for policy,run in [('matched',d),('common',d['frozen'])]:
                    yield dict(model=model,seed=header['lesson']['seed'],band=band,site=site,rule=d['rule'],
                               policy=policy,**check(header,run))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    records=[r for file in sorted(folder.glob('*.development.txt')) for r in read(file)]
    write(records,folder/'name-check.csv')
    for m in 'HR':
        for policy in ['matched','common']:
            group=[r for r in records if r['model']==m and r['site']=='routing' and r['policy']==policy
                   and r['rule']=='project:0.95:equal']
            assert {r['seed'] for r in group}=={37,71,89} and len(group)==3
            def total(k):return sum(r[k] for r in group)
            print(m,policy,{k:total(k) for k in ['items','joint','joint_new','shared','joint_only','trained','novel']},
                'normalized prediction error',round(total('residual_sse')/total('signal_ss'),4))
