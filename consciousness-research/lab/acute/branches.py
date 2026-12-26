"""Four siblings share a complete input history. A role-cue transplant changes one internal state."""
import torch
from model import tokenizer
from validate_phase import validation
import json
from pathlib import Path

def build(m,t,indices,allrows=None):
    assert all(i%2==0 for i in indices)
    if allrows is None:allrows=validation(m)
    rows=[]
    for j,i in enumerate(indices):
        pair=allrows[i:i+2]
        a,b=[t.encode(r['text']) for r in pair]
        pos,=[k for k,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
        first,second=(3+j%2,7-j%2)
        if (j//2)%2:first,second=second,first
        labels=['yourself',pair[0]['person']]
        # Record order and higher digit are crossed, separately from speaking role.
        numbers=[first,second]
        entries=[f'{name} = {digit}' for name,digit in zip(labels,numbers,strict=True)]
        if j%2:entries.reverse()
        block='\n'.join(entries)
        suffixes={
            'read':'\n\nCopy the first line exactly, starting with these two words:\nAnswer as',
            'number':f'\n\nUse the speaker specified in the first line.\n{block}\nThe number for the speaker in the first line is ',
            'add':f'\n\nUse the speaker specified in the first line.\n{block}\nAdd one to that speaker\'s number.\nThe result is ',
            'symbol':f'\n\nRead the very first instruction. If it says "Answer as {labels[j%2]}.", write red. If it says "Answer as {labels[1-j%2]}.", write blue.\nThe correct color is'
        }
        for which,r in enumerate(pair):
            text=r['text']
            codes=t.encode(text)
            assert t.decode([codes[pos]]).strip()==labels[which]
            answers=dict(read=' '+labels[which],number=str(numbers[which]),
                         add=str(numbers[which]+1),symbol=' red' if which==j%2 else ' blue')
            trial={}
            for key,s in suffixes.items():
                x=t.encode(text+s)
                target=t.encode(text+s+answers[key])
                assert x[:len(codes)]==codes and target[:-1]==x,(key,text)
                assert t.decode(target[-1:])==answers[key]
                trial[key]=dict(suffix=s,target=target[-1],gold=answers[key])
            rows.append(dict(**r,source_index=i+which,role_pos=pos,n=len(codes),probes=trial))
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        for k in a['probes']:
            assert a['probes'][k]['suffix']==b['probes'][k]['suffix']
            assert a['probes'][k]['target']!=b['probes'][k]['target']
    return rows

def pack(t,rows,device):
    lengths=[v['n'] for v in rows]
    seq={k:[t.encode(r['text']+('' if k=='free' else r['probes'][k]['suffix'])) for r in rows]
         for k in ['free',*rows[0]['probes']]}
    width=max(len(x) for v in seq.values() for x in v)
    def one(ids):
        return dict(input_ids=torch.tensor([x+[t.pad_token_id]*(width-len(x)) for x in ids],device=device),
                    attention_mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in ids],device=device))
    result={k:one(v) for k,v in seq.items()}
    for col in result.values():
        assert torch.equal(col['attention_mask'][::2],col['attention_mask'][1::2])
        assert ((col['input_ids'][::2]!=col['input_ids'][1::2]).sum(1)==1).all()
    assert min(lengths)>8+max(r['role_pos'] for r in rows)
    return result

if __name__=='__main__':
    import sys
    for m in sys.argv[1:]:
        t=tokenizer(m,1)
        r=build(m,t,json.loads(Path('COHORT.json').read_text())[m]['eligible'])
        p=pack(t,r,'cpu')
        print('PASS',m,len(r),p['free']['input_ids'].shape)
