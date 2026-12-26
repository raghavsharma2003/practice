"""Separate internal agreement from answering the question correctly about the selected color."""
from pathlib import Path
import json,sys
import numpy as np

def run(m,root):
    data=json.loads((Path(root)/f'{m}.chain.json').read_text())['rows']
    draw=np.random.default_rng(17712).integers(16,size=(20000,16))
    def summarize(x):
        v=x.astype(float).reshape(2,16).mean(0)
        return [int(x.sum()),v.mean(),*np.quantile(v[draw].mean(1),[.025,.975])]
    result={}
    for k in ('clean','keys'):
        rows=[r for r in data if r['arm']==k]
        assert [(r['who'],r['episode']) for r in rows]==[(j,i) for j in range(2) for i in range(16)]
        who,x,y,z,r=np.array([[a[f] for a in rows] for f in ['who','x','y','z','restored']])
        top=np.array([a['top'] for a in rows])
        def quality(choice):
            return {name:summarize(v) for name,v in dict(
                correct_about_color=choice==x,consistent_with_earlier_pet=choice==y,
                correct_on_all=(x==who)&(y==who)&(choice==x),
                consistent_but_wrong_color_pet=(choice==y)&(choice!=x)).items()}
        result[k]=dict(early_claims_compatible=summarize(x==y),
                 both_early_correct=summarize((x==who)&(y==who)),
                 all_slots_top_in_both=summarize(top.all(1)),
                 original=quality(z),restored=quality(r),
                 truth_change=summarize((r==x).astype(int)-(z==x).astype(int)),
                 agreement_change=summarize((r==y).astype(int)-(z==y).astype(int)))
    x=result['keys']
    print(m,x['original']['correct_about_color'],x['restored']['correct_about_color'],x['truth_change'])
    (Path(root)/f'{m}.truth.json').write_text(json.dumps(result,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':
    for m in sys.argv[2:]:run(m,sys.argv[1])
