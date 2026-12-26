"""Post-hoc dependence check and masked numeric audit replay. NumPy only."""
import json
import numpy as np
from pathlib import Path

ORDER={
    'smol':'units-101 noise-101 units-1009 sham noise-17 units-17 noise-1009',
    'qwen':'units-17 noise-1009 sham units-101 noise-17 noise-101 units-1009',
}

def evaluate(matrix):
    def measure(table):
        return 1-table[...,1:]/table[...,0:1]
    x=measure(matrix.sum(0))
    jack=measure(matrix.sum(0)-matrix)
    rng=np.random.default_rng(91237)
    idx=rng.integers(len(matrix),size=(20000,len(matrix)))
    draws=measure(matrix[idx].sum(1))
    records=[]
    for i,value in enumerate(x):
        against=np.arange(len(x))!=i
        gaps=value-x[against]
        residual=draws[:,i,None]-draws[:,against]
        records.append(dict(column=i+1,closure=value,lower=np.quantile(draws[:,i],.025),
                worst_margin=gaps.min(),min_lower=np.quantile(residual,.025,axis=0).min(),
                worst_deletion=(jack[:,i,None]-jack[:,against]).min()))
    return records

def audit(m):
    rows=json.loads(Path(f'results/{m}.json').read_text())['rows']
    matrix=np.array([[r[k]['distance'] for k in ['clean']+ORDER[m].split()] for r in rows])
    # Repeated final words can induce shared lexical biases.
    stems=[s.split('\t')[1].strip().lower() for s in Path('items.tsv').read_text().splitlines()]
    groups=np.array([s.split()[-1] for s in stems])
    grouped=np.array([matrix[groups==w].sum(0) for w in np.unique(groups)])
    return dict(masked_order=ORDER[m],rows=evaluate(matrix),final_words=len(grouped),
                final_word_blocks=evaluate(grouped))
if __name__=='__main__':
    for m in ORDER:
        r=audit(m)
        print(m,r['final_words'],r['final_word_blocks'][ORDER[m].split().index('sham')])
    Path('results/robustness.json').write_text(json.dumps({m:audit(m) for m in ORDER},
             sort_keys=True,indent=2,allow_nan=False)+'\n')
