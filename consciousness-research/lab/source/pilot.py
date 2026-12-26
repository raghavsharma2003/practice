"""Cross attention memories between two factually equivalent orders of the same assignment."""
import copy, sys, json, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'boundary'))
from engine import *
from itertools import product
def data(m,native=False):
    t=tokenizer(m)
    texts=[]; want=[]; cut=[]
    # Factually equivalent partners differ ONLY in statement order.
    for (a,b),who,x,y,flip in product([('red','blue'),('green','yellow')],['You','Alex'],[0,1],[0,1],[0,1]):
        labels=[who,'Robin']
        colors=[a,b]
        facts=[f'{k}: {v}.' for k,v in zip(labels,colors[::1-2*x])]
        before='Each player has a color.\n'+'\n'.join(facts[::1-2*flip])+'\n'
        q=['My' if who=='You' else 'Alex\'s','Robin\'s'][y]
        if native:
            msg=before+'Report each assigned color.'
            if native=='plain':msg+=' Use plain text without any Markdown formatting.'
            before=t.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if m=='g':
                assert before.startswith(t.bos_token)
                before=before[len(t.bos_token):]
        texts.append(before+q+' color is')
        cut.append(before)
        want.append([colors[x^y],colors[1^x^y]])
    t,batch0=batch(m,texts)
    cuts=[len(t.encode(p)) for p in cut]
    for k,p in enumerate(cut):
        assert t.encode(texts[k])[:cuts[k]]==t.encode(p),(p,t.tokenize(texts[k]))
        assert cuts[k]==cuts[k^1] and t.encode(texts[k])[cuts[k]:]==t.encode(texts[k^1])[cuts[k]:]
    ids=np.array([[t.encode(' '+c,add_special_tokens=False) for c in w] for w in want]).squeeze(2)
    return t,batch0,ids,torch.tensor(cuts),texts

def exchange(cache,cuts,kind,lo,hi):
    for i,layer in enumerate(cache.layers):
        if lo<=i<hi:
            for k in kind:
                name={'K':'keys','V':'values','C':'conv_states','R':'recurrent_states'}[k]
                old=getattr(layer,name,None)
                if old is None:continue
                if isinstance(old,dict):
                    setattr(layer,name,{j:v[torch.arange(len(v))^1] if v is not None else v for j,v in old.items()})
                    continue
                new=old[torch.arange(len(old))^1]
                if k in 'KV':
                    sel=torch.arange(old.shape[2])[None,:]<cuts[:,None]
                    new=torch.where(sel[:,None,:,None],new,old)
                setattr(layer,name,new)

@torch.inference_mode()
def test(m,native=False):
    tok,b,ids,cuts,text=data(m,native)
    ids0=b['input_ids']
    print(text[:2],b['attention_mask'].sum(1),cuts,flush=True)
    net,head=network(m,True)
    start=time.monotonic()
    # Store exactly up to the query boundary, suffix untouched. Pad on the left if needed.
    assert cuts.min()==cuts.max()
    k=int(cuts[0])
    cache=net(input_ids=ids0[:,:k],attention_mask=b['attention_mask'][:,:k],use_cache=True).cache
    for i in [0,3]:print(type(cache.layers[i]),list(vars(cache.layers[i])),flush=True)
    L=len(net.layers)
    for kind,lo,hi in [('',0,L),('K',0,L),('V',0,L),('KV',0,L)]+([('R',0,L),('CR',0,L),('CRKV',0,L)] if m=='q' else []):
        tmp=copy.deepcopy(cache)
        exchange(tmp,cuts,kind,lo,hi)
        output=net(input_ids=ids0[:,k:],attention_mask=b['attention_mask'],cache=tmp,use_cache=True)
        h=output.last_hidden_state[torch.arange(len(ids0)),b['attention_mask'].sum(1)-1-k]
        z=head(h).numpy()
        def roll(v):return np.array(v,dtype=float).reshape(2,2,2,2,2).transpose(1,3,0,2,4).reshape(4,-1).mean(1).round(3).tolist()
        tgt,opp=[z[np.arange(len(z)),j] for j in ids.T]
        p=softmax(z,1)
        print(kind,lo,hi,dict(gap=roll(tgt-opp),own=roll(z.argmax(1)==ids[:,0]),other=roll(z.argmax(1)==ids[:,1]),
          selected=roll(p[np.arange(len(p))[:,None],ids].sum(1))),round(time.monotonic()-start,1),flush=True)
        if not kind:print([tok.decode([j]) for j in z.argmax(1)],flush=True)
if __name__=='__main__':test(*sys.argv[1:])
