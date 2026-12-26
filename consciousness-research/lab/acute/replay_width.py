"""Retry the CPU pipeline that motivated abandoning fixed-width recomputation."""
from pathlib import Path
import sys,torch
from old_recompute import Ledger
from branches import build
from model import tokenizer,load
from attribute import templates,trials,cut
from serial import pieces_ids

@torch.inference_mode()
def repeat():
    torch.set_num_threads(3)
    t=tokenizer('g',1)
    rows=build('g',t,[0])
    tmpl=templates(t)
    scripts=pieces_ids(t,rows,'trace')
    torch.manual_seed(772)
    model=load('g',1,'cpu')
    ledger=Ledger(model,'g',rows,t,'cpu',None,80)
    data=ledger.batch(ledger.buffer,0)
    z,h=ledger.evaluate(data)
    ledger.evaluate(data,True)
    chains=[ledger.chain(scripts,s) for s in [False,True]]
    for j in range(2):ledger.force(scripts,chains[j],bool(j))
    story=ledger.story(z.argmax(1),2)
    trials(ledger,tmpl,0)
    trials(ledger,tmpl,0,[cut(t,v,22) for v in story['ids'][::2]])
    print(ledger.report())
    print([[v.item() for v in d] for d in ledger.error])

if __name__=='__main__':repeat()
