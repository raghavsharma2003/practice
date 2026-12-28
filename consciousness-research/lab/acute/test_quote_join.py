"""Run every frozen game through both scoring paths with invented replies in a temporary directory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
import sys
from review.quote import independent
import quote_score as q
import numpy as np

def fixture(m):
    t,rows,_,_=q.prepare(m,'sign')
    cases=q.roster(m)
    stops=q.stop_set(t)
    sample=[' I was',' Well, I don’t',' "I moved','', ' "foo',' Well',' was',' I told',' I','...']
    rng=np.random.default_rng(123)
    for group in ('sign','sparse'):
        with np.load(f'outputs/unsaid/{m}.{group}.unsaid.npz') as f:
            ix,z=f['idx'],f['answers']
        hashes=[]
        for i in ix:
            r=cases[i]
            hashes.append(q.digest(list(q.queries(t,rows[r['row']],r['words'],stops))))
        a=np.full((len(ix),2,2,8,12),t.eos_token_id,dtype=np.int64)
        options=[t.encode(v,add_special_tokens=False) for v in sample]
        flat=a.reshape(-1,12)
        for i,v in enumerate(rng.integers(len(sample),size=len(flat))):
            flat[i,:len(options[v])]=options[v]
        for k,j in [(0,24),(-1,25)]:a[:,:,:,k,0]=z[:,:,j,2::5]
        np.savez(q.ROOT/f'{m}.{group}.quote.npz',ids=a,idx=ix,kinds=q.KINDS,hashes=hashes)
    records=list(q.records(m))
    q.write(records,q.ROOT/f'{m}.quote.games.csv')
    list(q.tabulate(m,records))
    with (q.ROOT/'ref.csv').open('w') as f,redirect_stdout(f):
        independent.audit(m)
    q.compare(m,q.ROOT/'ref.csv')

if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for f in Path.cwd().glob('?.*.json'):
            (root/f.name).symlink_to(f)
        (root/'outputs').mkdir()
        (root/'outputs/far').symlink_to(Path.cwd()/'outputs/far')
        independent.ROOT=root
        q.ROOT=root/'outputs/quote'
        q.ROOT.mkdir()
        for m in sys.argv[1:]:fixture(m)
