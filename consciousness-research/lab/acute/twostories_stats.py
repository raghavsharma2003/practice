"""Conditional speaker assignment when both replies contain a personal account."""
from pathlib import Path
import gzip,json,sys,itertools
import numpy as np
from channel_stats import protocol,check,draws,masked,export,shuffle,write
from story_tables import codes
from model import tokenizer
from order_stats import evidence
from topic_counts import counts
from binary import lower

LEVEL=.025/6

def packet(m):
    t=tokenizer(m,1)
    with gzip.open(f'outputs/channel/{m}.rowdose.txt.gz','rt') as f:
        h=json.loads(next(f))
    rows=h['rows']
    check(rows)
    src=np.load(f'order_inputs/{m}.npz')
    assert str(src['model'])==m and json.loads(str(src['spec']))==h['spec']==protocol(m)
    keys=[('clean',0)]+[(a['control'],a['seed']) for a in h['spec']['arms']]
    ids=src['ids']
    assert ids.shape==(len(keys),3,384,16)
    openings=[r['opening'] for r in rows]
    assert openings[::2]==openings[1::2]
    stop=set(t.all_special_ids)
    def render(ix,path):
        end=next((j for j,tok in enumerate(path) if tok in stop),len(path))
        return openings[2*ix]+t.decode(path[:end].tolist(),clean_up_tokenization_spaces=False)
    data={k:[render(i,x) for sample in a for i,x in enumerate(sample)] for k,a in zip(keys,ids,strict=True)}
    return masked(data),src,keys

if __name__=='__main__':
    m=sys.argv[1]
    assert sys.argv[2]=='export'
    export(packet(m)[0],m,Path(sys.argv[3]))
