"""Check finite precision, including repeated states that must have zero discrepancy."""
import torch
from timing import proposed,stable

def test():
    torch.manual_seed(371)
    for scale in [1.e-3,1,100.]:
        g,u=(torch.randn(2,16,1,1152)*scale).to(torch.bfloat16).float().expand(-1,-1,3,-1)
        for op in ['gate','branch','apart','gatelag_0.75','relative0.5','product','together']:
            d=proposed(g,u,op)
            assert (d[:,0]==0).all()
            ratio=d.norm(dim=-1)/(g*u).norm(dim=-1)
            print(scale,op,int((ratio>0).sum()),float(ratio.max()))
            assert (ratio<1.e-5).all()
            fixed,tiny=stable(d,(g*u).norm(dim=-1,keepdim=True))
            assert not fixed.any() and tiny.sum()==(ratio>0).sum()

if __name__=='__main__':test()

@torch.inference_mode()
def causal(m):
    from model import load,run
    from timing import summarize_trace
    model=load(m,1,'cpu')
    rule=(['phase','middle','gatelag_0.75',.1] if m=='g' else ['phase','all','branch',.1])
    # Same prefix for eight tokens. Same two suffixes assigned in both orders.
    ids=torch.arange(100,112).repeat(2,1)
    ids[1,8:]+=100
    h=[]
    def see(mod,args,value):h.append(value.last_hidden_state[:,:8].clone())
    handle=model[0].register_forward_hook(see)
    try:
        for kind in [None,'noise','units']:
            for clock in ['phase','past1','past4','last']:
                rule[0]=clock
                t=[]
                for order in [ids,ids.flip(0)]:
                    run(model,m,dict(input_ids=order,attention_mask=torch.ones_like(order)),
                            rule,kind,371,telemetry=t)
                assert torch.equal(h[-1],h[-2])
                summary=summarize_trace(t)
                assert summary['lost']==0 and summary['min_cosine']>.98,summary
                print(m,kind,clock,summary['suppressed'],summary['min_cosine'])
    finally:handle.remove()

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    for model in sys.argv[1:]:causal(model)
