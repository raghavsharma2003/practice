"""Execute the frozen rank assay. All intermediate logits stay outside git."""
from pathlib import Path
import sys,json,time,gc
import numpy as np
import torch
from bank import bank
from engine import forward, network
from step import Pulse
from check import make,capabilities
seeds=[17,101,1009]

def sliced(b,start,end):
    return {k:v[start:end] for k,v in b.items()}

@torch.inference_mode()
def run(m,folder):
    dest=Path(folder)/m
    dest.mkdir(exist_ok=False,parents=True)
    tok,b=bank(m)
    st=time.monotonic()
    words='AI language artificial assistant answer help provide assist computer large chatbot'.split()
    cues={w:tok.encode(' '+w,add_special_tokens=False)[0] for w in words
          if len(tok.encode(' '+w,add_special_tokens=False))==1}
    assert len(set(cues.values()))==len(cues)
    (dest/'tokens.json').write_text(json.dumps(cues))
    def report(msg):
        print(m,msg,round(time.monotonic()-st,1),flush=True)
    chunks=range(0,len(b['input_ids']),32)
    reference=network(m,False)
    for off in chunks:
        np.save(dest/f'base-{off}',forward(reference,sliced(b,off,off+32)))
        report(f'base-{off}')
    del reference
    gc.collect()
    model=network(m,True)
    dummy=torch.randint(200,30000,(6,20),generator=torch.Generator().manual_seed(341))
    null=Pulse(model,dict(input_ids=dummy,attention_mask=torch.ones_like(dummy)))
    neutral={k:v.mean(0,True) for k,v in null.history.items()}
    del null
    for off in chunks:
        a=sliced(b,off,off+32)
        p=Pulse(model,a)
        p.neutral=neutral
        for name in ['clean','pulse','radial','tangent','neutral']:
            np.save(dest/f'{name}-{off}',p.run(name,.20))
        report(f'cached-{off}')
        for seed in seeds:
            np.save(dest/f'units{seed}-{off}',p.run('units',.20,seed))
            np.save(dest/f'gauss{seed}-{off}',p.run('gauss',.20,seed+off*10000))
        del p
        report(f'controls-{off}')
        end=a['attention_mask'].sum(1,True)-1
        before=torch.arange(a['input_ids'].shape[1])[None,:]<end
        np.save(dest/f'early-{off}',forward(model,a,'phasic',.2,(1/3,5/6),17,before))
        report(f'early-{off}')
    # Functional checks on a separate set of inputs, with the donor patch
    # and the pulse operating at different layers and token positions.
    task=make(m)
    out={}
    for op in ['clean','pulse']:
        if op=='clean':out[op]=capabilities(model,task)
        else:
            def run_subset(swap_on):
                a=task[0] if not swap_on else sliced(task[0],0,12)
                end=a['attention_mask'].sum(1,True)-1
                last=torch.arange(a['input_ids'].size(1))[None,:]==end
                handle=model[0].layers[2].register_forward_pre_hook(task[1]) if swap_on else None
                try:return forward(model,a,'phasic',.20,(1/3,5/6),17,last)
                finally:
                    if handle is not None:handle.remove()
            from check import score
            out[op]=score(run_subset(False),run_subset(True),task[2])
    (dest/'ability.json').write_text(json.dumps(out,allow_nan=False))
    report('done')
if __name__=='__main__':run(*sys.argv[1:])
