"""Exercise the actual queries, replacing only the missing completions with constants."""
import sys
from collections import Counter
from recurrence_stats import SEEDS,tokenizer
from control_query import run,prepare,input_path

def test(m):
    t=tokenizer(m,1)
    for seed in SEEDS:
        if not input_path(m,seed).exists():continue
        frame=prepare(m,seed)
        seen=set()
        cost=Counter()
        def call(step,x,owners,cfg):
            if not step:return frame['generated']
            assert step<=64 and len(x)==len(owners) and max(Counter(owners).values())<=128
            cost.update(owners)
            for v in x:
                assert tuple(v) not in seen
                seen.add(tuple(v))
            return [[0]*8 for _ in x]
        full=run(m,seed,t,frame,call)
        assert len(full)-len(frame['triples'])==len(seen)<=24576
        assert max(cost.values(),default=0)<=1024
        print('PASS constant stand-in',m,seed,len(seen))

if __name__=='__main__':
    for m in sys.argv[1:]:test(m)
