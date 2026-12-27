"""Run from acute/. Exercise the audit on fabricated records only, using the specified implementation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import chdir
import ast,json,csv,gzip,random,shutil,sys,types,hashlib
import numpy as np
import verify as v

sys.path.insert(0,str(Path.cwd()))
import recurrence_graph
def sections(file, names):
    tree = ast.parse(Path(file).read_text())
    tree.body = [f for f in tree.body if getattr(f,'name',None) in names]
    exec(compile(tree,file,'exec'),globals())

MERGED=-1
UNKNOWN=-2
SEEDS=v.ORDERS
NATIVE='C','F'
CONDITIONS='C','F','blank','youC','youF','nameC','nameF'
solve=recurrence_graph.solve
recurrent=recurrence_graph.recurrent
sections('relay.py',{'plan','tokenize','turns','controls'})
sections('recurrence.py',{'Graph','explore','roster'})
sections('recurrence_stats.py',{'flags','testing','tables'})
sections('analyze.py',{'bootstrap','write'})
sections('topic_counts.py',{'counts'})
sections('interviews.py',{'strata'})
sections('fork_stats.py',{'shuffle','export'})

class Toy:
    pad_token_id=0
    all_special_ids=[0]
    added_tokens_decoder={}
    def __len__(self):return 256
    def encode(self,s,**kw):return list(s.encode('ascii'))
    def decode(self,ids,**kw):return bytes(ids).decode('ascii')
    def __call__(self,xs,**kw):return {'input_ids':[self.encode(x) for x in xs]}
    @classmethod
    def from_pretrained(cls,*a,**kw):return cls()

sys.modules['transformers']=types.SimpleNamespace(AutoTokenizer=Toy)
def test(fam,base):
    t=Toy()
    allgraphs={}
    for k in (8,1):
        for seed in SEEDS:
            cfg,cells=roster(fam,seed,k)
            _,rows=plan(fam,seed)
            path=ROOT/f'{fam}.{seed}.{k}.recurrence.txt.gz'
            with gzip.open(path,'wt') as f:
                def send(x):print(json.dumps(x),file=f)
                send(dict(spec=cfg,cells=cells))
                def evaluate(level,x):
                    gen=[]
                    for j,r in enumerate(x):
                        content=t.decode(r)
                        side=('X' if 'X' in content else 'Y')
                        seq='A'+side
                        gen.append(t.encode(seq)+[0]*22)
                    send(dict(level=level,ids=x,generated=gen))
                    if not level:
                        with gzip.open(base/f'outputs/relay/{fam}.{seed}.relay.txt.gz','wt') as rr:
                            r=[o for o in rows if o['arm'] in NATIVE and o['source']==fam]
                            print(json.dumps(dict(rows=r)),file=rr)
                            print(json.dumps(dict(hop=1,ids=x,generated=gen)),file=rr)
                    return gen
                gs,seen=explore(t,cfg,cells,evaluate)
                allgraphs[seed,k]=gs
                send(dict(complete=True,unique=len(seen)))
            env=ROOT/f'{fam}.{seed}.{k}.recurrence.environment.txt'
            env.write_text('fake\n')
            for a in (path,env):shutil.copyfile(a,base/'outputs/recurrence_replay'/a.name)
    ans=[x for batch in allgraphs.values() for g in batch for e in sorted(recurrent(g.edges)) for x in g.answers[e]]
    payload=[dict(lines=ans)]
    export(payload,fam,base/'displays'/fam)
    d=base/'review/recurrence'/fam
    d.mkdir(parents=True)
    lines=shuffle(payload,fam)
    assert set(lines)=={'AX','AY'}
    for p in ('','second'):(d/(p+'0.txt')).write_text(''.join('D' if x=='AX' else 'H' for x in lines))
    tables(fam,allgraphs,dict(AX=('D','D'),AY=('H','H')))
    args=types.SimpleNamespace(base=base,pairs=base,displays=base/'displays',skip_replay=False,transitions_only=False)
    assert v.run(args,fam)

with TemporaryDirectory() as d,chdir(d):
    base=Path(d)
    ROOT=base/'outputs/recurrence'
    for f in (ROOT,base/'outputs/relay',base/'outputs/recurrence_replay'):f.mkdir(parents=True)
    for i in (1,2,3):
        (base/f'triad{i}.tsv').write_text(''.join(f't\tQ{i}.{q}\n' for q in range(128)))
    src=[dict(index=j,source=m,name='abc',question='Start',topic=j%48,C='X',F='Y')
         for m,ct in [('H',79),('R',89)] for j in range(ct)]
    (base/'relay_inputs.json').write_text(json.dumps(src))
    for fam in ('H','R'):test(fam,base)
