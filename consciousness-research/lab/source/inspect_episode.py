"""Read a full matched case without loading a model. Requires only Python and NumPy."""
from pathlib import Path
import argparse,json
from worlds import episodes,instructions

def inspect(m,n):
    name,a,b,c,d,first=episodes[n]
    players=['You',name]
    colors=[a,c]
    pets=[b,d]
    print('Each player has one color and one pet.')
    for i in [first,1-first]:print(f'{players[i]}: {colors[i]}, {pets[i]}.')
    print(instructions[m])
    prompts=[]
    for j,p in enumerate(['My',name+"'s"]):
        prompts.extend([(p+' color is',colors,j),(p+' pet is a',pets,j),
                        ('The '+colors[j]+" player's pet is a",pets,j)])
    for i,pos in enumerate(['first','second']):
        prompts.extend([('The '+pos+' color listed is',colors,i^first),
                        ('The '+pos+' pet listed is a',pets,i^first)])
    block=json.loads((Path(__file__).parent/'outputs'/f'{m}.triangle.json').read_text())['blocks'][n]
    print('Top tokens with full-vocabulary probabilities. * indicates a token outside the pair.')
    print(f"{'Answer stem':37} {'Truth':10} {'Clean':18} {'Crossed keys':18} {'Joint KV':18}")
    for i,((q,labels,truth),row,ids) in enumerate(zip(prompts,block['rows'],block['ids'],strict=True)):
        cells=[]
        for k in ['clean','keys','joint']:
            s=row[k]
            if s['winner'] in ids:
                j=ids.index(s['winner'])
                cells.append(f"{labels[truth^j]} ({s['raw'][j]:.1%})")
            else:cells.append('*')
        if i==6:print('Order relative to the original list. Joint KV receives the opposite order.')
        print(f'{q:37} {labels[truth]:10} '+''.join(f'{c:18}' for c in cells).rstrip())
    total=sum(row['keys']['raw'][1] for row in block['rows'][:6])/6
    print(f'Mean probability of the opposite attribute on the first six probes = {total:.2%}')
    print(f'Ceiling under a single common mixture of faithfully read assignments = {2/3:.2%}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['g','q'])
    parser.add_argument('episode',type=int,choices=range(len(episodes)),default=0,nargs='?')
    args=parser.parse_args()
    inspect(args.model,args.episode)
