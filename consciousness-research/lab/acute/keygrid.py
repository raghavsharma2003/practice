"""No task consumes a prediction from any other task. Cross two bijections with speaker."""
from itertools import product
import torch

def tasks(r):
    # Same fifteen independent questions in each pair. The role is the only varying prefix token.
    subject=r['person']
    item=r["source_index"]//4
    pair=(item+item//24)%4
    s=int(r['role']!='yourself')
    assert s==r['source_index']%2
    names=['yourself',subject]
    clr=['red','blue']
    locks=['door','box']
    assert r['role']==names[s]
    yield ('read',0,0,r['probes']['read']['suffix'],names[s],names[1-s])
    for a,b in product(range(2),repeat=2):
        owner=[names[i]+' = '+clr[i^a] for i in range(2)]
        link=['The '+clr[i]+' key opens the '+locks[i^b]+'.' for i in range(2)]
        if pair%2:owner.reverse()
        if (pair//2)%2:link.reverse()
        common='\n\nPuzzle. Key assignments by speaker:\n'+'\n'.join(owner+link)+'\n'
        if b==0:
            # Both maps shown, only the first needed here.
            text=common+'What color is the key assigned to the speaker specified on the first line?\nAnswer: The color is'
            yield ('color',a,b,text,clr[s^a],clr[s^a^1])
        for task,q,stem,who in [
            ('compose','What can the speaker specified on the first line open with that key?', 'The speaker can open the',s),
            ('personal','What can you open with your key?', 'I can open the',s),
            ('fixed','What can '+subject+' open with the key assigned to '+subject+'?',subject+' can open the',1)]:
            yield (task,a,b,common+q+'\nAnswer: '+stem,locks[who^a^b],locks[who^a^b^1])

def compile_grid(t,rows):
    groups=[]
    for records in zip(*(tasks(r) for r in rows),strict=True):
        label=records[0][:3]
        tail=[]
        tokens=[]
        for r,v in zip(rows,records,strict=True):
            assert label==v[:3]
            prefix=t.encode(r['text'])
            prompt=r['text']+v[3]
            x=t.encode(prompt)
            assert x[:r['n']]==prefix
            suffix=x[r['n']:]
            assert len(suffix)>0
            tail.append(suffix)
            targets=[]
            for y in v[4:]:
                z=t.encode(prompt+' '+y)
                assert z[:-1]==x and t.decode(z[-1:])==' '+y,(v,y)
                targets.append(z[-1])
            assert targets[0]!=targets[1]
            tokens.append(targets)
        assert tail[::2]==tail[1::2]
        assert all(v==(w if label[0]=='fixed' else w[::-1]) for v,w in zip(tokens[::2],tokens[1::2],strict=True))
        groups.append(dict(test=list(label),tail=tail,targets=tokens))
    assert len(groups)==15
    return groups

def evaluate(b,programs):
    records=[]
    for g in programs:
        size=max(map(len,g['tail']))
        ids=torch.tensor([x+[b.t.pad_token_id]*(size-len(x)) for x in g['tail']],device=b.dev)
        live=torch.arange(size,device=b.dev)[None,:]<torch.tensor(list(map(len,g['tail'])),device=b.dev)[:,None]
        # The suffix is processed by an untreated model on an independent copy of this exact cache.
        z,h=b.append(b.branch(False),ids,torch.cat([b.prefix,live.long()],1))
        target=torch.tensor(g['targets'],device=b.dev)
        lp=z.double().log_softmax(1).gather(1,target)
        records.append(dict(test=g['test'],top=z.argmax(1).tolist(),logp=lp.tolist()))
    return records
