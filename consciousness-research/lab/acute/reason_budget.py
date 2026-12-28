"""Size the largest shards using actual request counts, without a model call."""
import math
from reason_inputs import partition,SHARDS
from reporting import inputs
import json

def jobs(m,mode):
    cards=inputs(m)
    stripped=[json.dumps(json.loads(k)[:2],ensure_ascii=False) for k in cards]
    # Preserve the original encoded ordering for sharding, including escaped quotes.
    unique={json.dumps(json.loads(key)[:2],ensure_ascii=False):j for j,key in
            enumerate(z for z in cards if not json.loads(z)[2])}
    n=SHARDS[mode][m]
    for part in range(n):
        s=partition(m,mode,part)
        total=sum(unique[k]%n==part for k in stripped)
        count=sum(i%n==part for i in range(len(unique)))
        notes=4*(count if mode=='shared' else total)
        writes=math.ceil(notes/s['batch'])+1
        calls=(8 if mode=='shared' else 4)*total
        direct=math.ceil(calls/s['batch'])
        extra=math.ceil(3*calls/s['batch'])
        # Deliberately slower than measured small-width throughput.
        seconds=1100+writes*(2+0.14*s['limit'])+direct*2+extra*2*s['final']/256
        yield dict(shard=part,writes=writes,direct=direct,extra=extra,requests=calls*4,
                   tokens=writes*s['limit']*s['batch'],seconds=seconds)
if __name__=='__main__':
    for m,mode in [('R','native'),('R','shared'),('H','shared')]:
        rows=list(jobs(m,mode))
        print(m,mode,len(rows),sum(x['requests'] for x in rows),max(rows,key=lambda x:x['seconds']))
        assert max(x['seconds'] for x in rows)<5100
