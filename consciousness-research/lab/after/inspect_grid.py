"""Display the complete set of reference settings and transparent diagnostic rankings."""
import numpy as np,csv,sys
from pathlib import Path

def parse(file):
    with open(file) as f:
        for row in csv.DictReader(f):
            for k,v in row.items():
                if k in ['model','site','band','rule','arm','material','style','schedule','study','policy']:continue
                if v in ('True','False'):row[k]=v=='True'
                else:row[k]=float(v)
            yield row

def inspect(folder):
    rows=list(parse(folder/'means.csv'))
    by={tuple(r[k] for k in ('model','band','site','rule')):r for r in rows}
    for r in rows:
        f=by[r['model'],r['band'],r['site'],'full']
        r['dP']=f['partner']-r['partner']
        r['worst']=min(r['dL']-.10,r['dP'],r['d1']+.05,r['d2']+.05,
                       r['own1']-.15,r['own2']-.15,r['dJ'],r['recall']+.05,r['arithmetic']+.05)
    fields='own1 own2 leak partner new pnew joint near_joint dL dP d1 d2 dJ audit worst'.split()
    print('model band/site rule',' '.join(fields))
    def show(r):
        print(r['model'],r['band'][0]+r['site'][0],r['rule'],' '.join(f"{r[k]:.3f}" for k in fields))
    for model in sorted(set(k[0] for k in by)):
        group=[r for r in rows if r['model']==model and r['eligible']]
        for r in group:
            if r['rule']=='full':show(r)
        print('Best minimum slack, excluding zero-change baseline')
        for r in sorted([r for r in group if r['rule']!='full'],key=lambda r:(r['worst'],r['dL']),reverse=True)[:4]:show(r)
        print('Most joint switches, then least leakage')
        for r in sorted(group,key=lambda r:(r['joint'],-r['leak']),reverse=True)[:2]:show(r)
        print('screen',sum(r['screen'] for r in group),'eligible',len(group))

if __name__=='__main__':inspect(Path(sys.argv[1]))
