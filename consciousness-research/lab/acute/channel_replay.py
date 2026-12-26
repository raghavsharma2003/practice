"""Re-execution must restore all IDs even though censoring is a downstream step."""
from pathlib import Path
import sys
import numpy as np
from trial_replay import compare
from analyze import write
from channel import audit

def test():
    class T:
        all_special_ids=[0]
    spec=dict(samplers=[335],horizon=2,vocab_size=2)
    def outcome(tokens):
        # First decision deterministic. The second log likelihood ratio is log(9).
        trace=[[[0,1,0,0],[0,.5,np.log(.9),np.log(.1)]]]
        from channel import uniforms
        u=uniforms(335,0,1,2)
        if u[0,1]>=.5:trace[0][1][:2]=[.5,1.]
        x=dict(first=[0],report=[1],samples=[dict(seed=335,ids=[tokens],trace=trace)])
        return audit(x,0,2,T(),spec,True)
    for bad in [[.1,1],[1,2],[-1,1]]:
        try:outcome(bad)
        except AssertionError:pass
        else:raise AssertionError(bad)
    normal,changed=outcome([1,1]),outcome([0,1])
    assert np.isclose(normal[335][0,-1],.5310044064)
    assert np.isclose(normal['tv335'][0],.8)
    assert changed[335][0,-1]==changed['tv335'][0]==0
    print('PASS invalid IDs rejected. A different valid ID still requires independent replay.')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        a,b=Path('outputs/channel'),Path('outputs/channel_replay')
        rows=[compare(a/(m+'.'+s),b/(m+'.'+s)) for s in ('rowdose.txt.gz','rowdose.environment.txt')]
        write(rows,b/(m+'.replay.csv'))
        print(m,[(r['file'],r['first_different_line']) for r in rows])
        assert all(r['exact'] for r in rows)
