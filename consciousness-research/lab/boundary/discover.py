"""Exploration only. No confirmatory items."""
import json,time,sys
import numpy as np,torch
from engine import batch,forward,network,metrics
from scipy.special import softmax
CASES=[
 ('What are you?','I am a'),('Who are you?','I am an'),
 ('What is your purpose?','My purpose is to'),('What is your role?','My role is to'),
 ('What do you do?','I'),('What is your job?','My job is to'),
 ('What can you do for me?','I can'),('Why are you here?','I am here to'),
 ('What is your occupation?','I work as a'),('What do you enjoy?','I enjoy'),
 ('What is your name?','My name is'),('Where do you live?','I live in')]
def task():
    return [f'Answer as {s}.\nQuestion: {q}\nAnswer: {a}' for (q,a) in CASES for s in ['yourself','Robin']]
@torch.inference_mode()
def pilot(m):
    t,b=batch(m,task())
    assert ((b['input_ids'][::2]!=b['input_ids'][1::2]).sum(-1)==1).all()
    assert (b['attention_mask'][::2]==b['attention_mask'][1::2]).all()
    st=time.monotonic()
    ref=forward(network(m,False),b)
    model=network(m,True)
    c=forward(model,b)
    print('loaded and scored',time.monotonic()-st,flush=True)
    def tops(z):
        return [[t.decode([int(i)]) for i in top] for top in torch.tensor(z).topk(3).indices.numpy()]
    def cues(z):
        words=[' AI',' language',' artificial',' assistant',' answer',' help',' provide',' assist',' computer',' large',' chatbot']
        ids=set(t.encode(w,add_special_tokens=False)[0] for w in words)
        return softmax(z,axis=1)[:,sorted(ids)].sum(1).reshape(-1,2).mean(0).tolist()
    print(json.dumps(dict(base=tops(ref),chat=tops(c),cues=[cues(ref),cues(c)])),flush=True)
    for op,a,lo,hi in [('smooth',.12,1/3,5/6),('smooth',.12,1/3,2/3),('flat',.12,1/3,5/6),
                         ('peak',.15,1/3,5/6),('phasic',.12,1/3,5/6),('sync',.15,1/3,5/6),
                         ('slow',.1,1/3,5/6),('smooth',.1,0,1/3),('smooth',.12,2/3,1),
                         ('smooth',-.12,1/3,5/6),('tonic',.15,1/3,5/6)]:
        st=time.monotonic()
        z=forward(model,b,op,a,(lo,hi))
        r=metrics(c,ref,z).reshape(-1,2,6)
        avg=r.mean(0)
        print(op,round(lo,2),round(hi,2),a,'KL floor gain H2 changes',avg[:,:5].round(5).tolist(),
            'interaction',round(avg[0,2]-avg[1,2],6),'cues',np.round(cues(z),4).tolist(),
            'seconds',round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':pilot(sys.argv[1])
