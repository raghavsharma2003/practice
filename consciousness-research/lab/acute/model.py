from pathlib import Path
import os,torch,sys,gc
from transformers import AutoTokenizer,Gemma3ForConditionalGeneration,Qwen3_5ForConditionalGeneration
from operators import intervene
root=Path(os.getenv('PAIRS','/workspace/pairs'))

def tokenizer(m,i):
    t=AutoTokenizer.from_pretrained(root/(m+str(i)),local_files_only=True)
    t.padding_side='right'
    if t.pad_token_id is None:t.pad_token=t.eos_token
    return t

def inputs(m,rows,device):
    t,u=tokenizer(m,1),tokenizer(m,0)
    assert t.backend_tokenizer.get_vocab(with_added_tokens=False)==u.backend_tokenizer.get_vocab(with_added_tokens=False)
    text=[r['text'] for r in rows]
    b=t(text,padding=True,return_tensors='pt',return_token_type_ids=False)
    ids,mask=b['input_ids'],b['attention_mask']
    # Replay exactly the same IDs. Check the actual vocabulary of every input.
    for j in ids.unique().tolist():
        assert t.convert_ids_to_tokens(j)==u.convert_ids_to_tokens(j),(j,t.convert_ids_to_tokens(j),u.convert_ids_to_tokens(j))
    eq=[a[:l].tolist()==c for a,l,c in zip(ids,mask.sum(1),u(text)['input_ids'])]
    print('Equal base encodings',sum(eq),len(rows),flush=True)
    assert (mask[:,0]==1).all() and (mask[:,1:]<=mask[:,:-1]).all()
    return t,dict(input_ids=ids.to(device),attention_mask=mask.to(device)),eq

def load(m,i,device):
    cls=Gemma3ForConditionalGeneration if m in 'HG' else Qwen3_5ForConditionalGeneration
    if m=='g':
        from transformers import Gemma3ForCausalLM
        cls=Gemma3ForCausalLM
    raw,info=cls.from_pretrained(root/(m+str(i)),dtype=torch.bfloat16,
        attn_implementation='sdpa',output_loading_info=True,local_files_only=True)
    for k in ['missing_keys','mismatched_keys','error_msgs']:assert not info.get(k),(k,str(info[k])[:220])
    net=raw.model if m=='g' else raw.model.language_model
    assert not getattr(net.config,'final_logit_softcapping',None) and raw.lm_head.bias is None
    w=raw.lm_head.weight.detach().to(device=device,dtype=torch.float32)
    net=net.eval().requires_grad_(False).to(device)
    return net,w

def run(model,m,b,rule=None,control=None,seed=0,micro=16,offset=0,source=False,telemetry=None):
    net,w=model
    states=[]
    for j in range(0,len(b['input_ids']),micro):
        packed={k:v[j:j+micro] for k,v in b.items()}
        if rule and rule[0] in ('phase','past1','past4','past6','past8','past10','past12','past13','last'):
            from timing import hook,schedule
            active=schedule(rule[0],packed['attention_mask'],source)
            ctx=hook(net,rule,control,seed,j+offset,active=active,telemetry=telemetry,
                     valid=packed['attention_mask'].bool() if telemetry is not None else None)
        else:ctx=intervene(net,m,rule,control,seed,j+offset)
        with ctx:
            h=net(**packed,use_cache=False).last_hidden_state
        states.append(h[torch.arange(len(h)),packed['attention_mask'].sum(1)-1].float())
    return torch.cat(states)@w.T

def release():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
