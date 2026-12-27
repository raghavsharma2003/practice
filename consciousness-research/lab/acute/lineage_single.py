"""Read one or two replies with stop, and hide a suffix on the last hop only."""
from math import prod,log2,fsum
import numpy as np

def information(x):
    p=(1-x)/2
    return 1+p*log2(p)+(1-p)*log2(1-p) if p>0 else 1.

def views(length):
    return [('pair',length)]+[('one',2**i) for i in range(length.bit_length())]

def statistics(s,t,n,d):
    # |local posterior mean|=s/t. |Earlier parity posterior mean|=n/d.
    assert 0<=s<=t and t>0 and 0<=n<=d and d>0
    local=s/t
    origin=(s*n)/(t*d)
    return (local,origin,(s*(d-n))/(2*t*d),int(s>0 and d>n),
            information(local),information(origin))

def combine(x,y):
    # Average probabilities and information, but use OR for exact sign.
    return [(a+b)/2 if i!=3 else max(a,b) for i,(a,b) in enumerate(zip(x,y,strict=True))]

def observe(tape,visible):
    h,n,_,length,_=tape.shape
    modes=views(length)
    assert modes[-1][1]==length
    stop=~visible[tape[...,0]]
    limit=np.where(stop.any(-1),stop.argmax(-1)+1,length)
    records=tape[...,2:4].tolist()
    out=np.empty((len(modes),h,n,6))
    for j in range(n):
        num=den=1
        for i in range(h):
            def masses(side,k):
                terms=records[i][j][side][:min(k,limit[i,j,side])]
                return prod(v[0] for v in terms),prod(v[1] for v in terms)
            a,b=masses(0,length)
            c,d=masses(1,length)
            # c is probability under the second parent, d under the first.
            s,t=abs(a*c-b*d),a*c+b*d
            out[0,i,j]=statistics(s,t,num,den)
            for z,(_,k) in enumerate(modes[1:],1):
                def single(u,v):return statistics(abs(u-v),u+v,num,den)
                out[z,i,j]=combine(single(*masses(0,k)),single(*masses(1,k)))
            num*=s
            den*=t
    assert np.all(out[0,1:,:,1]<=out[0,:-1,:,1])
    assert np.all(out[1:,1:,:,1]<=out[0,None,:-1,:,1])
    return out,stop.any(-1)

def tables(m,L,x,stops,summarize):
    for (reader,k),data in zip(views(L),x,strict=True):
        for h,part in enumerate(data,1):
            r=summarize(m,L,h,part,None,reader=='one' and k==L)
            r.pop('equal')
            for i,name in enumerate(['local_bits','origin_bits'],4):
                r[name]=fsum(part[...,i].flat)/r['n']
            yield dict(reader=reader,terminal=k,stopped_replies=int(stops[h-1].sum()),**r)

def test():
    from lineage_stats import signal
    tape=np.zeros((3,1,2,8,6),dtype=np.int64)
    tape[...,2:4]=1
    tape[:,0,0,1,0]=1
    tape[:,0,1,3,0]=1
    tape[0,0,0,1,2:4]=[3,1]
    tape[0,0,1,3,2:4]=[2,3]
    tape[1,0,0,1,2:4]=[1,4]
    tape[1,0,1,3,2:4]=[4,1]
    tape[2,0,0,0,2:4]=[2,0]
    obs=np.array([True,False])
    x,s=observe(tape,obs)
    np.testing.assert_array_equal(x[0,...,:4],signal(tape))
    assert s.all() and x[0,0,0,0]==1/3 and x[-1,0,0,0]==.35
    assert x[1,0,0,0]==0 and x[1,1,0,1]==0 and x[1,2,0,0]==.5
    assert x[0,1,0,1]==0 and x[-1,2,0,1]==0
    assert x[0,2,0,4]==1 and x[0,2,0,5]==0
    tape[...,6,2:4]=[2,0]
    np.testing.assert_array_equal(x,observe(tape,obs)[0])
    y,_=observe(tape,np.ones(2,bool))
    np.testing.assert_array_equal(y[0,...,:4],signal(tape))
    assert not np.array_equal(x,y)
    print('PASS terminal selection, stop mass, invisible tail and earlier tie')

if __name__=='__main__':test()
