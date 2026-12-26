"""Audit unrestricted wrong winners, including punctuation and alternative labels."""
from collections import Counter
from pathlib import Path
import sys,gzip,json
from model import tokenizer

for m in sys.argv[1:]:
    t=tokenizer(m,1)
    with gzip.open(Path('outputs/fork')/(m+'.fork.txt.gz'),'rt') as f:
        h,r=map(json.loads,[next(f),next(f)])
    for q in r['probes']:
        ids=q['winner']
        gold=[h['rows'][i^int(q['swap'])]['probes'][q['probe']]['target'] for i in range(len(ids))]
        wrong=Counter(t.decode([a]) for a,b in zip(ids,gold,strict=True) if a!=b)
        print(m,q['probe'],q['swap'],wrong.total(),wrong.most_common(5))
