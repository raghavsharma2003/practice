"""A complete control panel with the actual free answer and subsequent causal checks."""
from point_plan import arms
from pathlib import Path
import json

def plan(m,spec):
    _,band,op,_=spec['arms'][0]['rule']
    return dict(indices=spec['indices'],width=80,length=40,dose=.15,
                arms=[dict(rule=['phase',band,op,.38],withdraw=4,window='both',**a)
                      for a in arms()])

if __name__=='__main__':
    data={m:plan(m,v) for m,v in json.loads(Path('FORK.json').read_text()).items()}
    Path('EXACT.json').write_text(json.dumps(data,indent=2)+'\n')
