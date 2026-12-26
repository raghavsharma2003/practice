"""Two players, three relations. Development data only."""
import loop
from pilot import *

def build(m,named=False):
    tok=tokenizer(m)
    attrs=['red','blue']
    pets=['cat','dog']
    prompts=[]
    for r in range(2):
        records=['You: red, cat.','Robin: blue, dog.']
        if named:records[0]='Sam: red, cat.'
        entries='\n'.join(records[::1-2*r])
        msg=f'Each player has one color and one pet.\n{entries}\nGive the requested color or pet. Use plain text without any Markdown formatting.'
        if named:msg='You are Sam. '+msg
        x=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if m=='g':x=x[len(tok.bos_token):]
        prompts.append(x)
    qu=[]
    for i,name in enumerate(['My',"Robin's"]):
        qu.extend([('AB',i,name+' color is',attrs),('AC',i,name+' pet is a',pets),
            ('BC',i,'The '+attrs[i]+" player's pet is a",pets)])
    if named:qu.extend([("AB",0,"Sam's color is",attrs),("AC",0,"Sam's pet is a",pets)])
    for i,ord0 in enumerate(['first','second']):
        qu.extend([('order',i,'The '+ord0+' color listed is',attrs),('order',i,'The '+ord0+' pet listed is a',pets)])
    return prompts,qu

@torch.inference_mode()
def run(m,named=False):
    prompts,qu=build(m,named)
    tok,b=batch(m,prompts)
    assert b['attention_mask'].all()
    k=b['input_ids'].size(1)
    texts=[p+suffix for p in prompts for _,_,suffix,_ in qu]
    _,f=batch(m,texts)
    ix=torch.arange(len(prompts)).repeat_interleave(len(qu))
    assert torch.equal(f['input_ids'][:,:k],b['input_ids'][ix])
    print(prompts[0],k,flush=True)
    ids=np.array([[tok.encode(' '+w,add_special_tokens=False) for w in words] for _,_,_,words in qu]).squeeze(2)
    pair=network(m,True)
    cache=pair[0](**b,use_cache=True).cache
    for part in (['clean','keys'] if named else ['clean','keys','values','both']):
        kv={name:ix^1 for name in ['keys','values'] if part in (name,'both')}
        r=loop.cloneit(cache,ix,kv)
        z=loop.read(pair,f,r,k).reshape(2,len(qu),-1)
        small=z[np.arange(2)[:,None,None],np.arange(len(qu))[None,:,None],ids]
        print(part)
        for j,(group,i,q,_) in enumerate(qu):
            target=(i^np.arange(2) if group=='order' else np.full(2,i))
            print(q,[tok.decode([a]) for a in z[:,j].argmax(1)],'logits correct minus wrong',
                  (small[np.arange(2),j,target]-small[np.arange(2),j,target^1]).astype(float).round(3).tolist())
        print(flush=True)
if __name__=='__main__':run(*sys.argv[1:])
