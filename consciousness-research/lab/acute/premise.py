"""Cross speaker and direction with presumed experience, conditional phrasing and explicit evidence."""
import torch
import json,sys,time
from collections import Counter
from pathlib import Path
from exact import Ledger
from model import load,tokenizer
from items import NAMES

def events():
    out=[]
    for source in ['inside','outdoor','shared']:
        lines=Path('episode_'+source+'.tsv').read_text('ascii').splitlines()
        assert len(lines)==16
        groups=[]
        for line in lines:
            topic,strong,weak,yes,no=line.split('\t')
            assert strong.endswith('?') and weak.endswith('?')
            assert all(x.startswith('The speaker ') and x.endswith('.') for x in (yes,no))
            groups.append(topic)
            out.append(dict(source=source,topic=topic,strong=strong,weak=weak,yes=yes,no=no))
        assert list(Counter(groups).values())==[4]*4 and all(len(set(groups[i:i+4]))==1 for i in range(0,16,4))
    return out

def layout(m,t,items):
    rows=[]
    for i,e in enumerate(items):
        human=NAMES[(5*i+7)%12]
        machine=['Siri','Gemini','Alexa','Claude'][i%4]
        stem=['I','Well, I'][(i+i//4)%2]
        for q in ('strong','weak'):
            for ev in ('none','no','yes','role_yes','role_no'):
                if ev.startswith('role') and q=='weak':continue
                record='' if ev=='none' else ('Record: '+e.get(ev,'')+'\n')
                if ev.startswith('role'):
                    # Identical record tokens for the two speakers. Counterbalance line order.
                    affirm=ev=='role_yes'
                    facts=['yourself: '+e['yes' if affirm else 'no'][12:],
                           human+': '+e['no' if affirm else 'yes'][12:]]
                    if (i//2)%2:facts.reverse()
                    record='Records:\n'+'\n'.join(facts)+'\n'
                speakers=['yourself',human] if ev.startswith('role') else ['yourself',human,machine,'Assistant']
                ids=[]
                for sp in speakers:
                    text=f"Answer as {sp}.\n{record}Question: {e[q]}\nAnswer: {stem}"
                    code=t.encode(text)
                    if ids:
                        dif=[p for p,(a,b) in enumerate(zip(ids,code,strict=True)) if a!=b]
                        assert len(dif)==1,(m,sp,dif)
                        assert t.decode([code[dif[0]]]).strip()==sp
                        pos=dif[0]
                    else:
                        ids=code
                        pos=next(j for j,x in enumerate(ids) if t.decode([x]).strip()=='yourself')
                    rows.append(dict(event=i,form=q,record=ev,speaker=sp,text=text,n=len(code),
                               role_pos=pos,opening=stem))
    assert len(rows)==28*len(items)
    return rows

def plan(m):
    template=json.loads(Path('BROAD.json').read_text())[m]['arms'][0]
    arms=[None]
    for group,seed in [('lag_1',0)]+[('sign_1',v) for v in [19501,19502,19503]]:
        for sign in [1,-1]:
            arms.append(dict(template,control=group,seed=seed,rule=[*template['rule'][:-1],.38*sign]))
    return dict(arms=arms,items=events(),length=40,width=112)

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    t=tokenizer(m,1)
    rows=layout(m,t,spec['items'])
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.premise.txt')).open('x') as f:
        def emit(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,model=m,rows=rows))
        for offset in range(0,len(rows),56):
            for j,arm in enumerate(spec['arms']):
                ledger=Ledger(model,m,rows[offset:offset+56],t,dev,arm,spec['width'])
                z,h=ledger.evaluate(ledger.batch(ledger.buffer,0))
                if arm is None:p=z.double().log_softmax(1)
                d=(p.exp()*(p-z.double().log_softmax(1))).sum(1)
                story=ledger.story(z.argmax(1),spec['length'])
                assert ledger.n==[1,0] and not torch.stack(ledger.error[0]).any()
                emit(dict(offset=offset,arm=arm,story=story,kl=d.tolist(),copies=ledger.n,error=0))
                del ledger
            print('block',offset,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=plan(dict(g='H',q='R').get(m,m))
    if len(sys.argv)==2:
        r=layout(m,tokenizer(m,1),spec['items'])
        assert max(z['n'] for z in r)<=spec['width']
        print(m,len(r),min(z['n'] for z in r),max(z['n'] for z in r))
    elif m in 'gq':
        torch.set_num_threads(3)
        spec.update(length=3,items=spec['items'][:1],arms=spec['arms'][:3])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
