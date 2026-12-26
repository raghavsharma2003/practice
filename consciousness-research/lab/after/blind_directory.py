"""Shuffle alias outcomes and strip the model-specific rule identifiers."""
from pathlib import Path
import gzip,random,json,sys
from files import open_log

def prepare(folder,target):
    target.mkdir(exist_ok=True,parents=True)
    spec=json.loads(Path('SWAP.json').read_text())
    labels=['test'+str(i) for i in range(len(spec['arms'])+1)]
    random.Random(4303821).shuffle(labels)
    key=dict(zip(['explicit']+spec['arms'],labels,strict=True))
    (folder/'directory-key.json').write_text(json.dumps(key,indent=2)+'\n')
    for m in spec['models']:
        with open_log(folder/(m+'.aliases.txt')) as f,gzip.GzipFile(target/(m+'.jsonl.gz'),'wb',mtime=0) as g:
            next(f)
            for seed in spec['seeds']:
                for j in range(spec['count']):
                    data=json.loads(next(f))
                    assert data['lesson']['seed']==seed and data['lesson']['index']==j
                    store={key['explicit']:data.pop('explicit')}
                    for rule in spec['arms']:
                        obj=json.loads(next(f))
                        assert obj['rule']==rule
                        store[key[rule]]={k:obj[k] for k in ['top','p']}
                    data['variants']=dict(sorted(store.items()))
                    g.write((json.dumps(data,allow_nan=False,separators=(',',':'))+'\n').encode())
            assert json.loads(next(f))=={'complete':True}

if __name__=='__main__':prepare(*map(Path,sys.argv[1:]))
