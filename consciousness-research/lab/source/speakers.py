"""Post hoc asymmetry. Always report matched control behavior and lexical confounds."""
import numpy as np,json,sys
from pathlib import Path

def inspect(path):
    data=json.loads(path.read_text())['blocks']
    idx=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(values):return [values.mean(),*np.quantile(values[idx].mean(1),[.025,.975])]
    def extract(k,raw):
        r=np.array([[(s[k]['raw'][1] if raw else s[k]['flip_prob']) for s in b['rows'][:6]] for b in data])
        x=r[:,0:2].mean(1)
        y=r[:,3:5].mean(1)
        return dict(self=interval(x),other=interval(y),gap=interval(x-y),
                    relation_by_color=interval(r[:,[2,5]].mean(1)),individual=r.mean(0).tolist())
    result={k:{s:extract(k,s=='raw') for s in ('raw','pair')} for k in data[0]['rows'][0]}
    print(path,'K',result['keys']['raw']['gap'],'V',result['values']['raw']['gap'],
          'matched 101',result['units101']['raw']['gap'])
    path.with_name(path.name.replace('triangle','speakers')).write_text(json.dumps(result,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':
    for m in 'gq':inspect(Path(sys.argv[1])/f'{m}.triangle.json')
