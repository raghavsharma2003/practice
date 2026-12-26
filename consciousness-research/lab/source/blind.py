"""Strip intervention IDs, gate labels and auxiliary columns for independent reanalysis."""
import sys,json
from pathlib import Path
import numpy as np

def blind(m,folder,out):
    blocks=json.loads((Path(folder)/f'{m}.triangle.json').read_text())['blocks']
    order=list(np.random.default_rng(381129).permutation(sorted(blocks[0]['rows'][0])))
    rows=[]
    for i,b in enumerate(blocks):
        for j,r in enumerate(b['rows']):
            for col,key in enumerate(order):
                if key not in r:continue
                x=r[key]
                labels=b['ids'][j]
                top=labels.index(x['winner']) if x['winner'] in labels else -1
                rows.append([i,j,col,*x['logp'],top,x['dose']])
    f=Path(out)/f'{m}.csv'
    f.write_text('episode,probe,column,logp_current,logp_opposite,top,dose\n'+
        ''.join(','.join(map(str,r))+'\n' for r in rows))
    print(m,dict(enumerate(order)))
if __name__=='__main__':blind(*sys.argv[1:])
