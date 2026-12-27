"""Sensitivity of the locked joint result to every H versus non-H reading discrepancy."""
from collections import Counter
from story_tables import *

def margins(a,b,labels):
    # a,b are signed-support lists, including repetitions. One variable per *unique* answer.
    c=Counter(a)
    c.subtract(b)
    lo=hi=0
    for t,n in c.items():
        if 0 < labels[t].count('H') < 2:
            lo+=min(0,n)
            hi+=max(0,n)
        elif labels[t]==('H','H'):lo+=n;hi+=n
    return lo,hi

def envelope(l,h,n,k):
    # Each additional possible row contributes a signed value in [-1,1].
    # Ignoring cross-row constraints here can widen the range, never narrow it.
    assert n>0 and -n<=l<=h<=n and k>=0
    return (l-k)/(n+k),(h+k)/(n+k)

def check(a,correct,keep,index,d):
    def match(k,side,values,both):
        return np.array([both(v in values for v in index[s]) for s in a[k][side::2]])
    def eligible(both):
        return match(clean,0,'AD',both)&match(clean,1,'H',both)&match(base,0,'H',both)
    certain=eligible(all)
    possible=eligible(any)
    assert np.array_equal(keep,certain) and np.all(~certain|possible)
    n=int(certain.sum())
    if not n:return
    extra=int((possible&~certain).sum())
    def counted(key,term,mask):
        if term=='joint':mask=mask&correct[key].all(0)[::2]
        return [s for s,b in zip(a[key][::2],mask,strict=True) if b]
    for key in correct:
        if key==pulse:continue
        misses=abs(d[key][::2].mean(1)/d[pulse][::2].mean(1)-1)>.2
        for term in ['history','joint']:
            for adverse in ([False] if key==clean else [False,True]):
                bad=certain&misses&adverse
                u=counted(pulse,term,certain)
                v=counted(key,term,certain&~bad)
                low,high=margins(u,v,index)
                low-=int(bad.sum())
                high-=int(bad.sum())
                observed=sum(index[t]==('H','H') for t in u)-sum(index[t]==('H','H') for t in v)-int(bad.sum())
                assert low<=observed<=high
                l,h=envelope(low,high,n,extra)
                yield dict(group=key[0],seed=key[1],term=term,credit_misses=adverse,n=n,extra_possible=extra,
                   consensus=observed/n,fixed_min=low/n,fixed_max=high/n,expanded_min=l,expanded_max=h)

def test():
    from itertools import product
    u=['x','y','x','s','s']
    v=['x','y','y','s','t']
    labels={'x':('H','U'),'y':('U','H'),'s':('H','H'),'t':('D','A')}
    values=[]
    for x,y in product([0,1],repeat=2):
        vote=dict(x=x,y=y,s=1,t=0)
        values.append(sum(map(vote.get,u))-sum(map(vote.get,v)))
    assert margins(u,v,labels)==(min(values),max(values))==(0,2)
    for n in range(1,6):
        for k in range(4):
            for l in range(-n,n+1):
                for h in range(l,n+1):
                    a,b=envelope(l,h,n,k)
                    for j in range(k+1):
                        assert a<=(l-j)/(n+j)<=(h+j)/(n+j)<=b
    print('PASS repeated text cancellation, disagreement directions and expanding denominators')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        folder=Path('review/transfer')/m
        r,a,c,_,d=load(m,Path('outputs/transfer'))
        keep,index=labels(a,folder,m,'score',None)
        results=list(check(a,c,keep,index,d))
        if results:
            write(results,folder/'disputed.csv')
            print(m,results[0])
