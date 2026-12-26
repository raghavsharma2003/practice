"""Open greedy recall, identical first token from the original prefill in both copies."""
import json,re,sys,time
from pathlib import Path
from collections import Counter
import torch
from pilot import network,batch,tokenizer
from worlds import episode,episodes,instructions
from loop import cloneit

def parse(item,text):
    name,c,p,d,q,first=item
    mapping={s:kind for s,kind in zip([c,p,d,q],'CPCP')}
    words=re.findall(r"\b\w+\b",text.casefold())
    kept=[s for s in words if s in mapping]
    complete=sorted(kept)==sorted(mapping)
    form=''.join(mapping[w] for w in kept)
    result=dict(attributes=kept,complete=complete,name_count=words.count(name.casefold()),pattern=form)
    relation='unscored'
    if complete and form in ('CPCP','PCPC'):
        a={c,p}
        b={d,q}
        pairs=[set(kept[:2]),set(kept[2:])]
        clean=pairs[0] in (a,b)
        relation='original' if clean else 'crossed'
        result['first_color_in_recipient_order']=([c,d][first] in pairs[0])
        result['first_pet_in_recipient_order']=([p,q][first] in pairs[0])
    return dict(result,relation=relation)

@torch.inference_mode()
def generate(m,out):
    t=tokenizer(m)
    prompts=[x for e in episodes for x in episode(t,m,e,instructions[m])[0]]
    _,b=batch(m,prompts)
    assert b['attention_mask'].all()
    net,head=network(m,True)
    end={t.eos_token_id}
    for s in ['<end_of_turn>','<eos>','<|im_end|>','<|endoftext|>']:
        if s in t.get_vocab():end.add(t.convert_tokens_to_ids(s))
    st=time.monotonic()
    # Equal-length prefixes. Each pair of continuations has recipient V and
    # recurrent state. Odd rows have donor K. There is no edit in the loop.
    result=net(**b,use_cache=True)
    ar=torch.arange(len(prompts))
    cache=cloneit(result.cache,ar-ar%2,{'keys':ar})
    next_id=head(result.last_hidden_state[::2,-1]).argmax(1).repeat_interleave(2)
    del result
    ids=[[] for _ in prompts]
    ended=set()
    for step in range(56):
        for i,j in enumerate(next_id.tolist()):
            if i in ended:continue
            ids[i].append(j)
            if j in end:ended.add(i)
        if len(ended)==len(ids) or step==55:break
        result=net(input_ids=next_id[:,None],cache=cache,use_cache=True)
        cache=result.cache
        next_id=head(result.last_hidden_state[:,0]).argmax(1)
        if step%8==0:print(m,step,len(ended),round(time.monotonic()-st,1),flush=True)
    data={}
    for j,kind in enumerate(['clean','keys']):
        rows=[]
        for i,item in enumerate(episodes):
            k=2*i+j
            text=t.decode(ids[k],skip_special_tokens=True)
            rows.append(dict(ids=ids[k],text=text,stopped=k in ended,**parse(item,text)))
        data[kind]=rows
        print(m,kind,Counter(x['relation'] for x in rows),'complete',sum(x['complete'] for x in rows))
    (Path(out)/f'{m}.free.json').write_text(json.dumps(data,indent=1,ensure_ascii=False)+'\n')

if __name__=='__main__':generate(*sys.argv[1:])
