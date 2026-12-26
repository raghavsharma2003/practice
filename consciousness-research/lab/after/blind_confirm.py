"""Create neutral referee packets containing all locked arms and lessons."""
import gzip,json,random,sys
from pathlib import Path
from files import open_log

def mask(folder,target,lock):
    target.mkdir(parents=True,exist_ok=True)
    spec=json.loads(lock.read_text())
    perm=list(range(len(spec['arms'])))
    random.Random(4237993).shuffle(perm)
    labels=['arm'+str(i+1) for i in perm]
    (folder/'mask-key.json').write_text(json.dumps(dict(zip(labels,spec['arms'])),indent=2)+'\n')
    for m in spec['models']:
        with open_log(folder/(m+'.confirm.txt')) as f, gzip.GzipFile(target/(m+'.jsonl.gz'),'wb',mtime=0) as dest:
            def put(obj):dest.write((json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n').encode())
            meta=json.loads(next(f))
            assert meta['model']==m
            put(dict(family=m,target_kl=spec['doses'][m],seeds=spec['seeds'],count=spec['count'],
                     calibration_and_audit=meta['calibration_and_audit']))
            for seed in spec['seeds']:
                for index in range(spec['count']):
                    header=json.loads(next(f))
                    assert header['lesson']['seed']==seed and header['lesson']['index']==index
                    arms={}
                    for arm,label in zip(spec['arms'],labels,strict=True):
                        d=json.loads(next(f))
                        assert d.pop('rule')==arm
                        arms[label]=d
                    put(dict(**header,arms=dict(sorted(arms.items()))))
            assert json.loads(next(f))=={'complete':True} and not f.read().strip()
if __name__=='__main__':mask(*map(Path,sys.argv[1:]))
