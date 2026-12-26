"""Dry run only. Synthetic logits independent of every interview and role."""
import gzip,json,shutil,tempfile,sys
from pathlib import Path
from unittest.mock import patch
import torch
from model import tokenizer
from analyze import analyze
import held

def fake_pair(*args):return None

def fake_run(model,m,b,*args,**kwargs):
    return torch.randn(len(b['input_ids']),256)

def fake_report(model,m,b,items,*args,swap=False,**kwargs):
    return torch.randn(48 if swap else 72,256)

def fake_lex(t):return {' don':100,' do':101,' didn':102,' haven':103,' never':104,' cannot':105}

def test(m,bank=None):
    spec=dict(seeds=[17,41,89],forms=['plain','chat','directory'],dose=.03,rule=['mlp','body','lag',.12])
    if bank:spec['bank']=bank
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        lock=folder/'lock.json'
        lock.write_text(json.dumps({m:spec}))
        from ability import scores
        def fake_scores(z,items,swap=False):
            old=[i['correct'] for i in items]
            try:
                for j,r in enumerate(items):r['correct']=j
                x=scores(z,items,swap)
                x['answer']=[old[j^int(swap)] for j in range(len(z))]
                return x
            finally:
                for k,v in zip(items,old):k['correct']=v
        with patch.multiple(held,load=fake_pair,run=fake_run,report=fake_report,lexical=fake_lex,scores=fake_scores):
            held.collect(m,folder,lock,'cpu')
        tape=folder/(m+'.held.txt')
        with tape.open('rb') as f,gzip.open(str(tape)+'.gz','wb',compresslevel=1) as g:
            shutil.copyfileobj(f,g)
        assert not all(analyze(folder,lock,m).values())
        from analyze import write
        from deletion import yield_stats
        from sensitivity import inspect
        from verify import verify
        write(list(yield_stats(folder,lock,m)),folder/(m+'.deletion.csv'))
        write(list(inspect(folder,m,spec)),folder/(m+'.sensitivity.csv'))
        assert not all(verify(folder,None,lock,m).values())
        if bank=='transfer':
            from attribution import analyze as attribution
            values=list(attribution(folder,lock,m))
            assert len(values)==30 and all(abs(x['floor']-x['ceiling'])<1.e-12 for x in values)
        print('PASS synthetic pipeline. No model predictions.')

if __name__=='__main__':test(*sys.argv[1:])
