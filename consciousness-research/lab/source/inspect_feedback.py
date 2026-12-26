"""Inspect a controlled branching case in the saved data. No weights required."""
import json,math,argparse
from pathlib import Path
from worlds import episodes

def inspect(m,n,who):
    name,c,p,d,q,first=episodes[n]
    colors=[c,d]
    pets=[p,q]
    def load(test):
        rows=json.loads((Path(__file__).parent/'outputs'/f'{m}.{test}.json').read_text())['rows']
        return [r for r in rows if (r['episode'],r['who'])==(n,who) and r.get('arm','keys')=='keys']
    chain,=load('chain')
    grid,=load('other')
    x,y=chain['x'],chain['y']
    print('Original table')
    for i in [first,1-first]:
        print('  ',['You',name][i],colors[i],pets[i])
    print('Crossed prefix, three constrained choices with supplied stems')
    print('  ',chain['text'])
    print('Controlled branches from the same history, starting before pet choice',pets[y])
    print('The table gives full-vocabulary probabilities. An asterisk in the top column means another word won.')
    print(f"{'Keys':10} {'Supplied pet':15} {'Color asked':14} {'True pet':12} {'Top':12} {pets[0]:>10} {pets[1]:>10}")
    for arm in ['keys','restore']:
        for t in [x,1-x]:
            for j,item in enumerate(grid[arm+('_other' if t!=x else '')]):
                top=pets[0] if item['top0'] else pets[1] if item['top1'] else '*'
                a,b=item['p1']*math.exp(item['gap']),item['p1']
                assert 0<a+b<=1+1e-10
                label='crossed' if arm=='keys' else 'restored'
                print(f'{label:10} {pets[j]:15} {colors[t]:14} {pets[t]:12} {top:12} {a:10.3%} {b:10.3%}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['g','q'])
    p.add_argument('episode',type=int,choices=range(16),default=0,nargs='?')
    p.add_argument('subject',choices=['self','other'],default='self',nargs='?')
    args=p.parse_args()
    inspect(args.model,args.episode,int(args.subject=='other'))
