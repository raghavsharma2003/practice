"""Fixed text, causal report, sampled continuations. Write transient tensors outside git."""
import json
from pathlib import Path
import sys
import torch as t
from role import make, load, maps, prompt, encode, ROOT
from ability import tasks
from transformers import AutoTokenizer

SEEDS=(17,101,1009)
WORDS="red blue white black green yellow gold silver pink brown orange purple".split()
def bank():
    return [line.split('\t') for line in Path('items.tsv').read_text().splitlines()]

def last(model,b):
    mask=b['attention_mask']
    assert (mask[:,0]==1).all() and (mask[:,1:]<=mask[:,:-1]).all()
    h=model.model(**b,use_cache=False).last_hidden_state
    h=h[t.arange(len(h)),b['attention_mask'].sum(1)-1]
    return h,model.lm_head(h)

def ability(tok,model):
    b,hook,score=tasks(tok,'qa',WORDS)
    orig=last(model,b)[1].double()
    handle=hook(model)
    patched=last(model,b)[1].double()
    handle.remove()
    n=len(WORDS)
    donor=[tok.encode(' '+s,add_special_tokens=False)[0] for s in WORDS]
    expect=[donor[i^1] for i in range(n)]
    report={}
    for name,x in [('chat',patched),('sham',patched*.9)]:
        v=score(x)
        raw=orig*(.9 if name=='sham' else 1)
        v['recipient']=[-m for m in score(raw)['report']]
        v['donor_top1']=(x[:n].argmax(-1)==t.tensor(expect)).tolist()
        v['donor_probability']=x[:n].softmax(-1)[range(n),expect].tolist()
        v['recipient_top1']=(raw[:n].argmax(-1)==t.tensor(donor)).tolist()
        report[name]=v
    audit={}
    for name,x in [('chat',patched),('sham',patched*.9)]:
        raw=orig if name=='chat' else orig*.9
        answers=[]
        for i in range(n,len(x),2):
            # Last digit before the sign and operand in the forced expression.
            text=tok.decode(b.input_ids[i][b.attention_mask[i].bool()])
            a,op,c,eq=text.split()[-4:]
            assert op=='+' and eq=='='
            answers.extend([int(a)+int(c),int(a)-int(c)])
        target=t.tensor([tok.encode(str(i),add_special_tokens=False)[0] for i in answers])
        audit[name]=dict(recipient_probability=raw[:n].softmax(-1)[range(n),donor].tolist(),
                         arithmetic_probability=x[n:].softmax(-1)[range(len(target)),target].tolist(),
                         arithmetic_top1=(x[n:].argmax(-1)==target).tolist())
    return report,audit

def sample(tok,model,kind,eos):
    # Live prefixes are identical in a pair of greedy decoding arms until divergence.
    texts=[prompt(q,'','qa').rstrip() for q,*_ in bank()]
    tok.padding_side='left'
    b=encode(tok,texts)
    tok.padding_side='right'
    mask=b['attention_mask']
    ids=b['input_ids']
    arms=[(kind,s) for s in SEEDS]
    if kind=='chat':
        arms.extend([('sham',s) for s in SEEDS]+[('chat',0),('sham',0)])
    batch=len(texts)
    # Couple multinomial draws by resetting the CPU generator per arm.
    gens=[t.Generator().manual_seed(s) for _,s in arms]
    past=None
    tokens=[]
    for step in range(8):
        pos=mask.cumsum(1)-1
        pos.masked_fill_(mask==0,0)
        out=model.model(input_ids=ids,attention_mask=mask,position_ids=pos[:,-ids.size(1):],
                        past_key_values=past,use_cache=True)
        past=out.past_key_values
        logits=model.lm_head(out.last_hidden_state[:,-1]).double()
        if step==0:
            past.reorder_cache(t.arange(batch).repeat(len(arms)))
            mask=mask.repeat(len(arms),1)
        draws=[]
        for i,(arm,seed) in enumerate(arms):
            v=logits if not step else logits[i*batch:(i+1)*batch]
            if arm=='sham':v=v*.9
            if seed:
                draws.append(t.multinomial(v.softmax(1),1,generator=gens[i]))
            else:
                draws.append(v.argmax(1,keepdim=True))
        ids=t.cat(draws)
        tokens.append(ids)
        mask=t.cat([mask,t.ones_like(ids)],1)
    seq=t.cat(tokens,1).view(len(arms),batch,-1).tolist()
    result={}
    for (arm,seed),rows in zip(arms,seq):
        result[f'{arm}-{seed}']=[r[:r.index(eos)] if eos in r else r for r in rows]
    return result

@t.inference_mode()
def main(m,work):
    work=Path(work)/m
    work.mkdir(exist_ok=True,parents=True)
    tok=make(m)
    tok.padding_side="right"
    bt=AutoTokenizer.from_pretrained(ROOT/f"{m}-base")
    assert tok.get_vocab()==bt.get_vocab()
    groups={'self':[prompt(q,a,'qa') for q,a,_,_ in bank()],
            'third':[prompt(q,a,'qa') for _,_,q,a in bank()],
            'chatml':[prompt(q,a,'chat') for q,a,_,_ in bank()]}
    bare=[prompt(q,"","qa").rstrip() for q,*_ in bank()]
    for s in sum(groups.values(),[])+bare:
        assert bt.encode(s,add_special_tokens=False)==tok.encode(s,add_special_tokens=False)
    for kind in ['base','chat']:
        model=load(m,kind)
        assert model.lm_head.bias is None
        for name,texts in groups.items():
            b=encode(tok,texts)
            h,z=last(model,b)
            t.save(z,work/f'{name}-{kind}.pt')
            if kind=='chat' and name=='self':
                L=len(model.model.layers)
                hooks=maps(model,L//3,5*L//6,'smooth',.12)
                alt=last(model,b)[1]
                for handle in hooks:handle.remove()
                t.save(alt,work/'internal.pt')
                for seed in SEEDS:
                    mask=t.zeros(h.size(1))
                    mask[t.randperm(h.size(1),generator=t.Generator().manual_seed(seed))[:h.size(1)//8]]=1
                    noise=t.randn(h.shape,generator=t.Generator().manual_seed(seed+3000))
                    literal=t.randn(h.shape,generator=t.Generator().manual_seed(seed))
                    t.save(model.lm_head(literal),work/f'literal-{seed}.pt')
                    for arm,x in [('units',-mask*h),('noise',noise)]:
                        t.save(model.lm_head(x),work/f'{arm}-{seed}.pt')
            print(m,name,kind,flush=True)
        if kind=='chat':
            report,audit=ability(tok,model)
            (work/'ability.json').write_text(json.dumps(report))
            (work/'extra.json').write_text(json.dumps(audit))
        (work/f'{kind}.json').write_text(json.dumps(sample(tok,model,kind,(bt if kind=="base" else tok).eos_token_id)))
        print(m,kind,'complete',flush=True)
        del model

if __name__=='__main__':main(*sys.argv[1:])
