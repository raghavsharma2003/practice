"""Recompute scope statistics and compare overlapping arms to the primary run."""
import json,sys
from pathlib import Path
from scope import summary

def audit(folder,primary):
    for m in ['G1','Q1','G0','Q0','g1','q1']:
        modes=json.loads((folder/(m+'.scope.json')).read_text())
        print(m,'high-low and pair interval, log-odds high-low and pair interval, switches')
        data=modes['original']
        if m in ('G1','Q1'):
            confirm=json.loads((primary/(m[0]+'.held.sign.json')).read_text())
            for s,k in [('0','clean'),('1','gain+1'),('-1','gain-1')]:
                assert len(data['rows'])==144
                for i,(v,x) in enumerate(zip(data['arms'][s],confirm['arms'][k][:144],strict=True)):
                    assert data['rows'][i]['text']==confirm['rows'][i]['text']
                    assert v['winner']==x['winner'] and abs(v['gap']-x['gap'])<.01
            for q in ('last','report','question'):
                assert modes[q]['rows']==data['rows']
                assert modes[q]['arms']['0']==data['arms']['0']
        for name,vals in modes.items():
            stats=summary(vals)
            assert stats==vals['stats']
            lo,hi=stats['limits']
            print(name,*[f"{x:+.4f} [{l:+.4f}, {h:+.4f}]" for x,l,h in zip(stats['delta'],lo,hi)],stats['switches'])
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))
