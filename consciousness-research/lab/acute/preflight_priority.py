"""Run with preflight_priority.sh from a clean worker archive via standard input."""
import json,sys
from collections import Counter
from pathlib import Path

def training_inputs(m):
    from unsaid_train import training
    from far import prepare
    _,rows,arms,width=training(m)
    _,test,_,_=prepare(m,'sign')
    assert (len(rows),len(arms),width)==(96,64,96)
    assert {r['question'] for r in rows}.isdisjoint(r['question'] for r in test)
    print(m,'verified training inputs and disjoint questions')

def report_inputs(m):
    from unsaid import batches
    from unsaid_train import roster
    from far import prepare,CLASSES
    for group in CLASSES:
        t,rows,_,_=prepare(m,group)
        trial=roster(m,t,rows)
        expected={i for i,p in enumerate(trial) if p['group']==group}
        counts=[]
        for rev in (False,True):
            found=set()
            n=0
            for width,size,batch in batches(m,t,rows,trial,group,rev):
                assert len(batch)==32 and 1<=size<=32
                n+=1
                assert len({tuple(len(r[0]) for r in query) for _,_,_,query in batch})==1
                for i,ids,p,query in batch:
                    assert p==trial[i] and i in expected and len(ids)<=width and len(query)==26
                    found.add(i)
            assert found==expected
            counts.append(n)
        assert counts[0]==counts[1]
        print(m,group,len(expected),'games',counts[0],'batches per ordering')

def interview_inputs(m):
    from unseeded import tokenizer,trace,spec,ORDERS,PARTS,ARMS,controls
    t=tokenizer(m,1)
    token=t.encode(' word',add_special_tokens=False)
    assert len(token)==1 and token[0] not in controls(t)
    sizes=Counter()
    def fixed(h,alt,arm,budget,ids):
        assert len(ids)==24
        sizes.update([max(map(len,ids))])
        return [token*budget for _ in ids]
    for order in ORDERS:
        for part in PARTS:
            s,rows=spec(m,order,part)
            r=trace(t,s,rows,fixed)
            assert set(r['final'])=={(alt,arm) for alt in (True,False) for arm in ARMS}
    print(m,'all rolling paths with full-length stand-ins, widest input',max(sizes))

def passage_inputs(m):
    from passage import tokenizer,groups,spec,words,SEEDS
    from passage_steps import trace
    from passage_inputs import calibration
    t=tokenizer(m,1)
    s=spec(m)
    assert s['words']==words(t)
    fresh=json.loads(json.dumps(calibration(m,t)))
    assert sorted(map(int,fresh['splits']))==list(SEEDS)
    assert all(s[k]==v for k,v in fresh.items())
    expected=Counter((r['index'],r['name']) for r in s['rows'])
    for rev in (False,True):
        got=Counter()
        for width,batch,rows in groups(s,rev):
            assert max(len(r['ids']) for r in rows)<=width and len(rows)<=batch
            got.update((r['index'],r['name']) for r in rows)
        assert got==expected
    print(m,len(expected)//2,'paired prompts, lens vocabulary and all calibration splits')

if __name__=='__main__':
    stage,mode=sys.argv[1:]
    test={('unsaid','train'):training_inputs,('unsaid','chat'):report_inputs,
          ('unseeded','chat'):interview_inputs,('passage','chat'):passage_inputs}
    assert not Path('outputs').exists()
    for model in 'HR':test[stage,mode](model)
