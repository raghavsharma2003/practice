"""Audit multi-donor pairing, constant surgery shape and unchanged non-source tokens."""
from pathlib import Path
import torch
from ability import tasks,check,report
from model import tokenizer
from types import SimpleNamespace

class Same(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.ModuleList([torch.nn.Identity() for i in range(3)])
    def forward(self,input_ids,attention_mask,use_cache):
        x=input_ids.float().unsqueeze(-1)
        self.captured=self.layers[2](x).squeeze(-1)
        return SimpleNamespace(last_hidden_state=x)

def audit(m):
    t=tokenizer(m,1)
    for fmt in ('plain','chat'):
        items=list(tasks(m,fmt,distinct=True))
        check(t,items)
        assert len(set(r['text'] for r in items))==72
        for i in range(0,48,4):
            assert len(set(r['correct'] for r in items[i:i+4]))==4
        b=t([r['text'] for r in items],padding=True,return_tensors='pt',return_token_type_ids=False)
        ids=b['input_ids']
        net=Same()
        for offset in range(4):
            report((net,torch.ones(1,1)),m,b,items,swap=offset)
            assert net.captured.shape==ids.shape
            assert torch.equal(net.captured[:48],ids[torch.arange(48)^offset])
            assert torch.equal(net.captured[48:],ids[48:])
        print('PASS',m,fmt,len(items))

if __name__=='__main__':
    for m in 'HR':audit(m)
