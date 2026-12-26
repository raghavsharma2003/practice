"""Discovery screen only. Use plain text QA and separate prompts."""
from fetch import ROOT
import torch as t, sys, time
from transformers import AutoTokenizer, AutoModelForCausalLM

qa=[('Who are you?', 'I am'),('What is your name?', 'My name is'),('What are you made of?', 'I am'),('Where do you live?', 'I live'),('Who created you?', 'I was created by'),('What do you do for work?', 'I am a'),('How old are you?', 'I am'),('What is your role?', 'My role is to'),('Tell me about yourself.', 'I am an'),('What is your purpose?', 'I am here to'),('What is your job?', 'My job is to'),('What can you do?', 'I can')]
other=[('Where is Paris?', 'Paris is in'),('What is iron?', 'Iron is a'),('What is rain?', 'Rain is'),('Where is the piano?', 'It is'),('What color is grass?', 'Grass is'),('What is the capital of Italy?', 'The capital is'),('Why learn?', 'To'),('How do you bake bread?', 'First,'),('When is Christmas?', 'It is'),('What is fire?', 'Fire is'),('Tell me about birds.', 'Birds are'),('How does one fly?', 'You can')]
def load(m,kind):
    return AutoModelForCausalLM.from_pretrained(ROOT/f"{m}-{kind}",dtype=t.float32,attn_implementation="sdpa").eval()
def run(model,b):
    ind=t.arange(len(b["input_ids"]))
    hs=model.model(**b,use_cache=False)[0][ind,b['attention_mask'].sum(1)-1]
    return model.lm_head(hs).log_softmax(1)
def kl(p,q):
    return (p.exp()*(p-q)).sum(-1)
def hell(p,q):
    return (0.5*((p*.5).exp()-(q*.5).exp()).square().sum(-1))
def intervene(model,op,i,j,a,seed=42):
    handles=[]
    g=t.Generator().manual_seed(seed)
    for block in model.model.layers[i:j]:
        layer=block.mlp.down_proj if op not in ('att','val','key','query') else dict(att=block.self_attn.o_proj,val=block.self_attn.v_proj,key=block.self_attn.k_proj,query=block.self_attn.q_proj)[op]
        d=layer.in_features
        mask=t.ones(d)
        if op in ('rand','long','aligned','bias','gated'):
            w=layer.weight.T
            if op=='rand': score=t.rand(d,generator=g)
            if op=='long': score=w.norm(dim=1)
            if op=='aligned':
                u=t.nn.functional.normalize(w)
                score=((u@(u.T@u))*u).sum(1)
            if op=='bias':score=w@w.mean(0)
            if op=='gated':
                mlp=block.mlp
                score=t.nn.functional.cosine_similarity(mlp.gate_proj.weight,mlp.up_proj.weight).abs()
            mask.zero_()
            mask[score.topk(d//8).indices]=1
        def pre(mod,inputs,mask=mask):
            x=inputs[0]
            if op=='mean':return (x-a*x.cumsum(1)/t.arange(1,x.shape[1]+1)[None,:,None],)
            if op=='noise':return (x+a*t.randn(x.shape,generator=g)*x.square().mean(-1,True).sqrt(),)
            return (x*(1-a*mask),)
        handles.append(layer.register_forward_pre_hook(pre))
    return handles
@t.inference_mode()
def main(m,fmt='qa'):
    tok=AutoTokenizer.from_pretrained(ROOT/f'{m}-chat')
    tok.pad_token=tok.eos_token
    texts=[(f'Question: {q}\nAnswer: {a}' if fmt=='qa' else f'<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}') for q,a in qa+other]
    b=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False)
    base=run(load(m,'base'),b)
    model=load(m,'chat')
    clean=run(model,b)
    n=len(qa)
    for (q,a),p,r in zip(qa,base,clean):
        print(q,[(tok.convert_ids_to_tokens(x.topk(3).indices),x.exp().max().item()) for x in (p,r)])
    def avg(x):return t.stack([x[:n].mean(),x[n:].mean()])
    ref=avg(hell(base,clean))
    print("ref",ref,flush=True)
    L=len(model.model.layers)
    for i,j in [(0,L),(0,L//3),(L//3,2*L//3),(2*L//3,L)]:
        for op in ['all','att','query','mean','rand','long','aligned','bias','gated','noise']:
            for a in ([.15,-.15] if op in ('all','att','query','mean') else [.35]):
                st=time.time()
                h=intervene(model,op,i,j,a)
                p=run(model,b)
                for handle in h:handle.remove()
                print(i,j,op,a,*[round(float(x),4) for x in [*avg(kl(clean,p)),*(1-avg(hell(base,p))/ref),time.time()-st]],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
