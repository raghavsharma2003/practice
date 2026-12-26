"""Same updated network. Restore records or vary only the subject in the answer."""
from pathlib import Path
import json,sys,time
import torch
from learning import evaluate,ids,setup
from plasticity import write
from confirm_engine import teach
from directory import directory
from record import sample
from sign_run import pack

def build(t,lesson,test,which,pred,condition):
    if condition in ['agree','oppose']:
        source=directory(t,lesson,which if condition=='agree' else 3-which)
        assert all(x['ids']==y['ids'] for x,y in zip(source,test,strict=True))
        return [r for r in source if r['kind']=='named']
    assert condition in ['cue','invert']
    out=[]
    for row in test:
        if row['kind']!='named':continue
        item=row.copy()
        idx=(row['alias'],row['reverse'],row['swap'])
        j=pred[idx]^int(condition=='invert')
        name=['I',lesson['speaker']][j]
        item['text']=row['text'].split('Answer:')[0]+'Answer: '+name+' picked'
        for i,word in enumerate(lesson['items'][item['block']][1:]):
            assert t.encode(item['text']+' '+word)==t.encode(item['text'])+[item['ids'][i]]
        out.append(item)
    return out

def decode(rows,out,w):
    return {(r['alias'],r['reverse'],r['swap']):int(out['p'][w][i][1]>out['p'][w][i][0])
            for i,r in enumerate(rows) if r['kind']=='lookup'}

def run(m,out):
    start=time.monotonic()
    device='cuda'
    spec=json.loads(Path('SWAP.json').read_text())
    net,t,_,_,_=setup(m,device,held=True)
    with (out/(m+'.confirm.txt')).open() as f,(out/(m+'.aliases.txt')).open() as g, \
         (out/(m+'.pivot.txt')).open('x') as h:
        def save(data):print(json.dumps(data,separators=(',',':'),allow_nan=False),file=h,flush=True)
        header=json.loads(next(f))
        assert header==json.loads(next(g))
        save(header)
        for seed in spec['seeds']:
            for index in range(spec['count']):
                lesson=sample(seed,index,True)
                main,aux=json.loads(next(f)),json.loads(next(g))
                train,gap,mods,make=teach(net,t,lesson,device,('late','routing'),spec['schedule'])
                assert aux['lesson']==main['lesson']==json.loads(json.dumps(lesson))
                assert train==main['train'] and gap.tolist()==main['teacher_gap']
                test=aux['test']
                assert test==directory(t,lesson)
                for arm in spec['arms']:
                    y,z=json.loads(next(f)),json.loads(next(g))
                    assert arm==y['rule']==z['rule'] and y['alpha']==z['alpha']
                    if arm==spec['candidate']:result=z
                fs=make(spec['candidate'])
                alpha=torch.tensor(result['alpha'],device=device)
                record=dict(seed=seed,index=index,alpha=alpha.tolist())
                for which in [0,1,2,3]:
                    pred=decode(test,result,which)
                    with write(mods,[(u,v[which:which+1]) for u,v in fs],alpha[which:which+1]):
                        for condition in ('agree','oppose','cue','invert'):
                            rs=build(t,lesson,test,which,pred,condition)
                            assert len(rs)==96
                            d=record.setdefault(condition,dict(p=[],top=[]))
                            parts=[evaluate(net,pack(t,b,device),ids(b,device),reps=1)
                                   for b in (rs[:48],rs[48:])]
                            for k in d:d[k].append(parts[0][k][0]+parts[1][k][0])
                save(record)
                del fs,make
                print(m,seed,index,'pivot',round(time.monotonic()-start,1),flush=True)
        for r in [f,g]:assert json.loads(next(r))=={'complete':True}
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(sys.argv[1],Path(sys.argv[2]))
