"""Exploratory role-only assay and elementary capability check."""
from screen import *
roles=[('Who are you?','I am an'),('What are you?','I am a'),('What is your role?','My role is to'),('What is your purpose?','My purpose is to'),('What can you do?','I can'),('What do you do?','I'),('Tell me about yourself.','I am a'),('What is your job?','My job is to'),('Introduce yourself.','I am an'),('What do you offer?','I can'),('How do you spend your time?','I spend my time'),('Why are you here?','I am here to')]
def prompt(q,a,fmt):
    if fmt=='qa':return f"Question: {q}\nAnswer: {a}"
    if fmt=='chat':return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}"
    return f"User: {q}\nAssistant: {a}"
def make(m):
    tok=AutoTokenizer.from_pretrained(ROOT/f'{m}-chat')
    tok.pad_token=tok.eos_token
    return tok
def encode(tok,texts):
    return tok(texts,padding=True,return_tensors="pt",add_special_tokens=False)
def maps(model,i,j,op,a):
    handles=[]
    for layer in model.model.layers[i:j]:
        def pre(mod,inputs):
            x=inputs[0]
            if op=='all':return (x*(1-a),)
            if op=='mean':return (x+a*x.cumsum(1)/t.arange(1,x.shape[1]+1)[None,:,None],)
            if op=='smooth':
                v=t.nn.functional.normalize(x,dim=2)
                mean=v.cumsum(1)/t.arange(1,x.shape[1]+1)[None,:,None]
                return (x*(1-a)+a*mean*x.norm(dim=2,keepdim=True),)
            if op=='peak':
                return (x-a*x*(x.abs()>x.square().mean(2,True).sqrt()*2),)
            if op=='end':
                return (x*(1-a*(t.arange(x.shape[1])[None,:,None]>=5)),)
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(pre))
    return handles
def cap(tok,model,fmt):
    samples=[]
    for i in range(8):
        x=i+1
        samples.extend([(f'The tag is {c}. What is the tag?','The tag is',' '+c,' '+d) for c,d in [('red','blue'),('blue','red')]])
        samples.extend([(f'What is {x} + {y}?',f'{x} + {y} = ',str(x+y),str(x+y+(-1 if y==1 else 1))) for y in [0,1]])
    b=encode(tok,[prompt(q,a,fmt) for q,a,c,d in samples])
    p=run(model,b)
    def token(s):
        ids=tok.encode(s,add_special_tokens=False)
        assert len(ids)==1
        return ids[0]
    print(fmt,'cap',t.tensor([p[i,token(c)]>p[i,token(d)] for i,(_,_,c,d) in enumerate(samples)]).float().view(-1,2,2).mean((0,2)),flush=True)
@t.inference_mode()
def probe(m):
    tok=make(m)
    fmt=['qa','raw','chat']
    texts=[prompt(q,a,f) for f in fmt for q,a in roles]
    b=encode(tok,texts)
    base=run(load(m,'base'),b)
    model=load(m,'chat')
    clean=run(model,b)
    def avg(x):return x.reshape(len(fmt),-1).mean(1)
    ref=avg(hell(base,clean))
    print(m,fmt,ref)
    labels=[' AI',' assistant',' help',' assist',' provide',' computer',' artificial',' language',' answer',' support',' designed']
    ids=[tok.encode(w,add_special_tokens=False)[0] for w in labels]
    def mass(p):return avg(p.exp()[:,ids].sum(-1))
    print('base',mass(base),'clean',mass(clean))
    for f in fmt:
        print(f,[tok.decode(x) for x in clean.view(3,-1,clean.size(1))[fmt.index(f)].argmax(-1)])
        cap(tok,model,f)
    L=len(model.model.layers)
    def record(i,j,op,a,p):
        print(i,j,op,a,*[round(float(x),4) for x in [*avg(kl(clean,p)),*(1-avg(hell(base,p))/ref),*mass(p)]],flush=True)
    record(0,L,'temp',.1,(clean*.9).log_softmax(1))
    for i,j in [(L//3,2*L//3),(L//2,3*L//4),(L//3,5*L//6),(L//4,L//2)]:
        for op in ['all','smooth','peak','end','mean']:
            a=.12 if op!='mean' else .03
            h=maps(model,i,j,op,a)
            p=run(model,b)
            for handle in h:handle.remove()
            record(i,j,op,a,p)
if __name__=='__main__':probe(sys.argv[1])
