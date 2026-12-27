"""CPU model smoke test for the shorter kernel on both small checkpoints."""
import torch
import control_query as cq
from relay import load,tokenizer,greedy,tokenize
from recurrence import roster

@torch.inference_mode()
def test(m):
    seed=912301
    t=tokenizer(m,1)
    net=load(m,1,'cpu')
    cfg,cells=roster(m,seed,8)
    assert len(cells)==1
    r=cells[0]
    row=dict(arm='C',bank=[r['start'],r['bank'][0]])
    ids=tokenize(t,m,[row,row],1,r['pair'],cfg)
    y=greedy(net,t,dict(cfg,length=24),ids,'cpu')
    frame=dict(model=m,seed=seed,initial=ids,generated=[v[:8] for v in y],triples=[])
    original=cq.schedule
    def short(*a):
        return original(*a,cap=8,chunk=4)
    cq.schedule=short
    def repeat(rev):
        trace=[]
        def call(step,x,owners,spec):
            z=greedy(net,t,spec,x[::-1] if rev else x,'cpu')
            if rev:z.reverse()
            trace.append((step,x,z))
            return z
        return cq.run(m,seed,t,frame,call),trace
    try:
        a=repeat(False)
        assert a==repeat(True)
        print('PASS',m,'waves',len(a[1])-1)
    finally:cq.schedule=original

if __name__=='__main__':
    for m in 'gq':test(m)
