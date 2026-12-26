"""Anonymize checkpoints and learning rules. Keep one full row per crossover."""
import sys,json,csv,random
from pathlib import Path

def export(root,out):
    rng=random.Random(87193)
    idmap={}
    with open(out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel','seed','lesson','method','player','item','order','p00','p01','p10','p11','top0','top1','kl0','kl1'])
        for model,panel in zip(rng.sample(['G','Q'],2),['A','B']):
            d=json.loads((Path(root)/(model+'.lessons.json')).read_text())
            methods=rng.sample(['ordinary','order','exchange','constant','pairmean'],5)
            idmap[panel]=dict(model=model,methods=methods)
            for batch in d['lessons']:
                details=batch['lesson']
                for j,k in enumerate(methods):
                    a,b=[v[k] for v in batch['worlds']]
                    for r,x,y in zip(batch['test'],a['scores'],b['scores'],strict=True):
                        def ix(v):
                            return r['ids'].index(v['winner']) if v['winner'] in r['ids'] else -1
                        w.writerow([panel,details['seed'],details['index'],j,r['role'],r['block'],r['order'],
                            *x['raw'],*y['raw'],ix(x),ix(y),a['kl'],b['kl']])
    return idmap
if __name__=='__main__':print(json.dumps(export(*sys.argv[1:])))
