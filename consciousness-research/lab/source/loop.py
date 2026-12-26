"""Development only. Does a crossed memory correspond to ANY single reassignment?"""
from isolate import *

def cloneit(cache,ix,kv=None):
    # Each suffix forks from the same saved state. Do not alter the original.
    result=copy.deepcopy(cache)
    for orig,dest in zip(cache.layers,result.layers,strict=True):
        for name in ['keys','values','conv_states','recurrent_states']:
            old=getattr(orig,name,None)
            if old is None:continue
            f=(kv or {}).get(name,ix)
            if isinstance(old,dict):
                setattr(dest,name,{j:v[f] if v is not None else v for j,v in old.items()})
            else:setattr(dest,name,old[f])
    return result

def build(m):
    tok=tokenizer(m)
    labels=['Sam','Robin','Alex']
    attrs=['red','blue','green']
    prompts=[]
    for r in range(3):
        entries='\n'.join(f'{labels[i%3]}: {attrs[i%3]}.' for i in range(r,r+3))
        msg=f'You are Sam. Each player has exactly one color.\n{entries}\nGive the requested name or color. Use plain text without any Markdown formatting.'
        x=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if m=='g':
            assert x.startswith(tok.bos_token)
            x=x[len(tok.bos_token):]
        prompts.append(x)
    qu=[]
    for i,name in enumerate(labels):
        qu.extend([('forward',i,name+"'s color is",attrs),('inverse',i,'The player with '+attrs[i]+' is',labels)])
    qu.append(('my',0,'My color is',attrs))
    for i,ord0 in enumerate(['first','second','third']):
        qu.extend([('position-color',i,'The '+ord0+' color listed is',attrs),('position-label',i,'The '+ord0+' name listed is',labels)])
    return prompts,qu

@torch.inference_mode()
def loop(m):
    prompts,qu=build(m)
    tok,b=batch(m,prompts)
    assert b['attention_mask'].all()
    k=b['input_ids'].size(1)
    texts=[p+suffix for p in prompts for _,_,suffix,_ in qu]
    _,f=batch(m,texts)
    ix=torch.arange(3).repeat_interleave(len(qu))
    assert torch.equal(f['input_ids'][:,:k],b['input_ids'][ix])
    print(prompts[0],k,flush=True)
    candidates=[]
    for group,i,suffix,words in qu:
        candidates.append([tok.encode(' '+word,add_special_tokens=False) for word in words])
    ids=np.array(candidates).squeeze(2)
    st=time.monotonic()
    pair=network(m,True)
    cache=pair[0](**b,use_cache=True).cache
    print('ready',time.monotonic()-st,flush=True)
    for offset in [0,1,2]:
        # Take K from the previous order. V and recurrent state from the original.
        # Thus the K position of entity i contains the value of entity i+offset.
        r=cloneit(cache,ix,{'keys':(ix-offset)%3})
        z=read(pair,f,r,k).reshape(3,len(qu),-1)
        small=z[np.arange(3)[:,None,None],np.arange(len(qu))[None,:,None],ids]
        print('turn',offset,'elapsed',time.monotonic()-st)
        for j,(group,i,q,_) in enumerate(qu):
            target=(i+(np.arange(3) if group.startswith('position') else offset))%3
            print(q,[tok.decode([a]) for a in z[:,j].argmax(1)],'relative',((small[:,j].argmax(1)-i)%3).tolist(),
                'hyp',np.round(softmax(small[:,j],1)[np.arange(3),target],2).tolist())
        print(flush=True)
if __name__=='__main__':loop(sys.argv[1])
