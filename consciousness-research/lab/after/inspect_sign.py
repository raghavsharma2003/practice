"""Inspect primary rows without a GPU."""
import json,sys
from pathlib import Path

def show(d,i):
    a=d['arms']
    print(d['m'],'p(other), true-minus-other gap, unrestricted winner (= true, * other, . outside)')
    for j,r in enumerate(d['rows']):
        if r['kind']!='evidence' or r['block']!=i or r['relevant']:continue
        print(r['text'].split('Question:')[0].replace('\n',' '),'target',r['answers'][0])
        for name in ['gain-1','clean','gain+1']:
            x=a[name][j]
            who='=' if x['winner']==r['ids'][0] else '*' if x['winner']==r['ids'][1] else '.'
            print(name,f"{x['raw'][1]:.5f} {x['gap']:+.4f}",who)
if __name__=='__main__':
    show(json.loads(Path(sys.argv[1]).read_text()),int(sys.argv[2]))
