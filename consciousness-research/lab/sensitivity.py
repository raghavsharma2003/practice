"""Post-audit sensitivity. No changes to primary gate."""
import sys,json
from pathlib import Path
from analyze import analyze
from score import match,kl,softmax,h2
from collect import SEEDS
import torch
import numpy as np

def check(m,work,out):
    path=Path(work)/m
    data=json.loads((Path(out)/f'{m}.json').read_text())
    def read(k):
        return torch.load(path/(k+'.pt'),weights_only=True).numpy().astype(float)
    logits,targets=read('self-chat'),read('self-base')
    for seed in SEEDS:
        for r,l,b,v in zip(data['rows'],logits,targets,read(f'literal-{seed}'),strict=True):
            p=softmax(l)
            a,z=match(l,p,v,r['sham']['dose'],False)
            q=softmax(z)
            r[f'noise-{seed}'].update(dose=kl(p,q),distance=h2(q,softmax(b)))
    # Reuse only the paired contrast and KL diagnostics for substituted noise.
    alt=analyze(data)
    extra=json.loads((path/'extra.json').read_text())
    return dict(literal={k:v for k,v in alt['comparisons'].items() if k.startswith('noise')},
                extra=extra)
if __name__=='__main__':
    out=Path(sys.argv[2])
    (out/'sensitivity.json').write_text(json.dumps({m:check(m,*sys.argv[1:]) for m in ['smol','qwen']},
                  indent=2,sort_keys=True,allow_nan=False)+'\n')
