"""Prompt development for comprehension. Same frame for every speaker and model."""
from tri import *

def frames(m):
    tok=tokenizer(m)
    prompts=[]
    for start,end in [
        ('Each player has one color and one pet.','Report each assigned color and pet.'),
        ("You and Robin are playing a game. Here are your assignments.",'Report both players’ assigned colors and pets. Use plain text.'),
        ('You and Robin each have one color and one pet.', 'Repeat the assignments exactly as given. No Markdown.'),
        ('Remember your color and pet and those of Robin.', 'State your color and pet and those of Robin. Use plain text.'),
        ('The following table lists a color and a pet for you and for Robin.', 'Use only the information given in the table. No formatting.'),
        ('Each player has one color and one pet.', 'Report both assignments in plain text without any Markdown formatting.')]:
        for r in range(2):
            entries='\n'.join(['You: red, cat.','Robin: blue, dog.'][::1-2*r])
            msg=start+'\n'+entries+'\n'+end
            x=tok.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            if m=='g':x=x[len(tok.bos_token):]
            prompts.append(x)
    return prompts

@torch.inference_mode()
def screen(m,*chosen):
    prompts=frames(m)
    _,qu=build(m)
    tok=tokenizer(m)
    pair=network(m,True)
    for j in range(0,len(prompts),2):
        if chosen and str(j//2) not in chosen:continue
        p=prompts[j:j+2]
        tok,b=batch(m,p)
        assert b['attention_mask'].all()
        k=b['input_ids'].size(1)
        texts=[x+s for x in p for _,_,s,_ in qu]
        _,f=batch(m,texts)
        ix=torch.arange(2).repeat_interleave(len(qu))
        assert torch.equal(f['input_ids'][:,:k],b['input_ids'][ix])
        ids=np.array([[tok.encode(' '+w,add_special_tokens=False) for w in words] for _,_,_,words in qu]).squeeze(2)
        cache=pair[0](**b,use_cache=True).cache
        for part in ['clean','keys']:
            r=loop.cloneit(cache,ix,{'keys':ix^int(part=='keys')})
            z=loop.read(pair,f,r,k).reshape(2,len(qu),-1)
            small=z[np.arange(2)[:,None,None],np.arange(len(qu))[None,:,None],ids]
            a=np.array([i for _,i,_,_ in qu])[None,:]^np.zeros((2,len(qu)),int)
            a[1,6:]^=1
            print(j//2,part,'choices',[[tok.decode([a]) for a in row] for row in z.argmax(-1)],
                  'flips',np.sum(small[:,:6].argmax(-1)!=a[:,:6]),'order correct',np.sum(small[:,6:].argmax(-1)==a[:,6:]),flush=True)

if __name__=='__main__':screen(*sys.argv[1:])
