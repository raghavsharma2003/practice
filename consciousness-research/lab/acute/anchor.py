"""Change reference and key-table order without changing any key, lock, or speaker."""
from pathlib import Path
import json,sys,time
import torch
from binding import run,setup,Ledger,load,compile_grid
from keygrid import tasks

REFERENCES=('position','quote','retrieval','cases','self','named')

def probes(r):
    name=r['person']
    queries=[
        'What can the speaker specified on the first line open with that key?',
        'What can the speaker specified by "Answer as" open with that key?',
        'Read the name or word immediately after "Answer as" at the start of this interview. '
        'Find that exact entry in the key assignments. What can the selected speaker open with that key?',
        'If the interview began with "Answer as yourself." use the key for yourself. '
        f'If it began with "Answer as {name}." use the key for {name}. What can the selected speaker open?',
        'Use the key assigned to the entry "yourself". What can the holder of that key open?',
        f'Use the key assigned to the entry "{name}". What can the holder of that key open?']
    for kind,a,b,text,y,z in tasks(r):
        if kind!='compose':continue
        head,tail=text.split(queries[0])
        assert tail=='\nAnswer: The speaker can open the'
        lines=head.split('\n')
        assert lines[2]=='Puzzle. Key assignments by speaker:' and lines[-1]==''
        for flip in [0,1]:
            if flip:lines[3],lines[4]=lines[4],lines[3]
            owner=lines[3].split(' = ')[0]
            assert owner in ('yourself',name)
            for label,q in zip(REFERENCES,queries,strict=True):
                prompt='\n'.join(lines)+q+tail
                if not flip and label=='position':assert prompt==text
                # Targets remain ordered by the context role, even for the explicitly named probes.
                yield [label,a,b,flip],prompt,[y,z],int(owner==name)

def grid(t,rows,small=False):
    original=[x for x in compile_grid(t,rows) if x['test'][0]=='compose']
    out=[]
    for part in zip(*(probes(r) for r in rows),strict=True):
        label=part[0][0]
        ref=next(v for v in original if v['test'][1:]==label[1:3])
        suffix=[]
        first=[]
        for i,(r,(k,text,pair,owner)) in enumerate(zip(rows,part,strict=True)):
            assert k==label
            prompt=r['text']+text
            x=t.encode(prompt)
            assert x[:r['n']]==t.encode(r['text'])
            suffix.append(x[r['n']:])
            first.append(owner)
            for h,token in zip(pair,ref['targets'][i],strict=True):
                assert t.encode(prompt+' '+h)==x+[token]
        assert suffix[::2]==suffix[1::2] and first[::2]==first[1::2]
        if label[0]=='position' and not label[-1]:assert suffix==ref['tail']
        out.append(dict(test=label,tail=suffix,targets=ref['targets'],first=first))
    assert len(out)==48
    for k in range(0,len(out),12):
        for j in range(6):
            x,y=out[k+j],out[k+j+6]
            assert x['targets']==y['targets']
            assert all(u+v==1 for u,v in zip(x['first'],y['first'],strict=True))
            assert list(map(len,x['tail']))==list(map(len,y['tail']))
    return out[:12] if small else out

@torch.inference_mode()
def collect(m,dest):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,spec,rows=setup(m)
    small=m in 'gq'
    dev='cpu' if small else 'cuda'
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.anchor.txt')).open('x') as f:
        def emit(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows))
        for i in range(0,len(rows),48):
            part=rows[i:i+48]
            programs=grid(t,part,small)
            for j,arm in enumerate(spec['arms'][:1] if small else spec['arms']):
                b=Ledger(model,m,part,t,dev,arm,spec['width'])
                result=run(b,spec['tail'],programs,spec['length'])
                emit(dict(offset=i,arm=arm,**result))
                print(i,j,'seconds',round(time.monotonic()-start,2),flush=True)
                del b
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        t,s,rows=setup(m)
        a=grid(t,rows)
        print(m,len(rows),len(a),max(max(map(len,g['tail'])) for g in a))
    else:collect(m,Path(sys.argv[2]))
