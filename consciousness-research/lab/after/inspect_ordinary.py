"""Inspect a prediction during exposure and after withdrawal without loading weights."""
import sys,json
from pathlib import Path

def inspect(d):
    a=d['arms']
    print('crossed venues, P(other city) and top choice. + other city, - true city, . neither')
    print('target / venue        clean       acute+    acute-     gain+     gain-')
    for i,r in enumerate(d['rows']):
        if r['kind']!='evidence' or r['relevant'] or not r['swap']:continue
        def result(k):
            v=a[k]['values'][i]
            sym=('-+'[r['ids'].index(v['winner'])] if v['winner'] in r['ids'] else '.')
            return f"{v['raw'][1]:.4f} {sym}"
        print(r['text'].split('Question: What is the capital of ')[1].split('?')[0].ljust(12),
            r['answers'][1].ljust(10),*[result(k) for k in ['clean','acute+','acute-','gain+','gain-']])
    print('method sign, training NLL under exposure before and after learning, test NLL after release, post step KL to clean')
    print('clean',a['clean']['train_nll'],a['clean']['audit_nll'])
    for k in d['methods']:
        for s in '+-':
            n=d[k.split('-')[0]][s]['loss']
            x=a[k+s]
            print(k+s,*[round(y,6) for y in [n,x['reexposed_train_nll'],x['audit_nll'],x['kl']]])
if __name__=='__main__':
    for f in sys.argv[1:]:inspect(json.loads(Path(f).read_text()))
