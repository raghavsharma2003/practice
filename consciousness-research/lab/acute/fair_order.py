"""Common fair questions on fixed paired histories, with rational probabilities."""
from collections import defaultdict
from fractions import Fraction as F
from recurrence_graph import MERGED as M, UNKNOWN as U, recurrent, reach

HOPS=(1,4,8,16,64)

def linear(a,b):
    """Gauss-Jordan over rationals. One RHS column per target."""
    n=len(a)
    m=[list(map(F,x+y)) for x,y in zip(a,b,strict=True)]
    for j in range(n):
        k=next(i for i in range(j,n) if m[i][j])
        m[k],m[j]=m[j],m[k]
        pivot=m[j][j]
        m[j]=[v/pivot for v in m[j]]
        for i in range(n):
            if i!=j and m[i][j]:
                scale=m[i][j]
                m[i]=[x-scale*y for x,y in zip(m[i],m[j],strict=True)]
    return [r[n:] for r in m]

def closed_classes(nodes,edges,out):
    paths={i:set(reach(edges,i)) for i in nodes}
    seen=set()
    for i in nodes:
        if i in seen:continue
        cls=sorted(j for j in paths[i] if j>=0 and i in paths[j])
        seen.update(cls)
        if all(edges[e] in cls for j in cls for e in out[j]):yield cls

def stationary(cls,edges,out,weights):
    # A row per destination, a column per source, column sums zero.
    a=[[2*(i==j)-sum(edges[e]==i for e in out[j]) for j in cls] for i in cls]
    n=len(cls)
    sol=linear(a[:-1]+[[1]*n],[[0]]*(n-1)+[[1]])
    p=[v for v, in sol]
    assert min(p)>0 and sum(p)==1 and all(sum(x*y for x,y in zip(row,p,strict=True))==0 for row in a)
    return sum(x*sum(weights[e] for e in out[j])/2 for x,j in zip(p,cls,strict=True))

def separation(start,edges,out):
    # A first visit to U certifies unequal strings through this hop.
    # Old U mass could have merged or stayed apart. M remains merged.
    d={start:1}
    answer={}
    for h in range(1,max(HOPS)+1):
        if h in HOPS:
            n=2**(h-1)
            assert sum(d.values())==n
            high=F(n-d.get(M,0),n)
            answer[str(h)]=[str(high-F(d.get('old',0),n)),str(high)]
        nxt=defaultdict(int)
        for i,count in d.items():
            if i in (M,U,'old'):
                nxt[M if i==M else 'old']+=2*count
            else:
                for e in out[i]:nxt[edges[e]]+=count
        d=nxt
    return answer

def exact(start,edges,weights):
    assert start in (M,0) and set(weights)==recurrent(edges)
    paths=set(reach(edges,start))
    nodes=sorted(i for i in paths if i>=0)
    assert set(nodes)=={i for i,k in edges} and paths<=set(nodes)|{M,U}
    out={i:sorted(e for e in edges if e[0]==i) for i in nodes}
    assert all(len(row)==2 for row in out.values())
    # Merger, frontier, observed closed class, forward, reverse, and
    # mean additional steps to enter any terminal.
    terminal={M:[1,0,0,0,0,0],U:[0,1,0,0,0,0]}
    classes=[]
    for cls in closed_classes(nodes,edges,out):
        mean=stationary(cls,edges,out,weights)
        classes.append(dict(nodes=cls,mean=str(mean)))
        for i in cls:terminal[i]=[0,0,1,int(2*mean>=1),int(2*mean<=-1),0]
    free=[i for i in nodes if i not in terminal]
    a,b=[],[]
    for i in free:
        nxt=[edges[e] for e in out[i]]
        a.append([2*(i==j)-nxt.count(j) for j in free])
        b.append([sum(terminal[v][k] for v in nxt if v in terminal)+2*(k==5) for k in range(6)])
    terminal.update(dict(zip(free,linear(a,b),strict=True)))
    merge,unknown,survive,forward,reverse,time=map(F,terminal[start])
    assert merge+unknown+survive==1 and 0<=forward+reverse<=survive
    assert (merge>0)==(M in paths) and (unknown>0)==(U in paths)
    assert (survive>0)==bool(classes)
    radius=expected=None
    if merge==1:
        expected=str(1+time)
        radius=max([len(reach(edges,i)[M]) for i in nodes],default=0)
    return dict(merge=str(merge),unknown=str(unknown),survive=str(survive),
                forward=str(forward),reverse=str(reverse),net=str(forward-reverse-unknown),
                expected=expected,radius=radius,separation=separation(start,edges,out),classes=classes)

def test():
    assert exact(M,{},{})['expected']=='1'
    edges={(0,1):1,(0,2):M,(1,0):0,(1,2):M}
    w={(0,1):1,(1,0):0}
    x=exact(0,edges,w)
    assert x['expected']=='3' and x['radius']==1 and x['forward']==x['survive']=='0'
    assert x['separation']['4']==['1/8']*2
    edges[1,2]=U
    x=exact(0,edges,w)
    assert x['unknown']=='1/3' and x['net']=='-1/3' and x['expected'] is None
    assert x['separation']['4']==['1/8','3/8']
    # Closed with unequal node frequencies. All questions include zero
    # with probability one half except at zero.
    edges={(0,1):1,(0,2):2,(1,0):0,(1,2):3,(2,0):0,(2,1):4,
           (3,0):0,(3,1):1,(4,0):0,(4,2):2}
    w={e:int(e[0]==0) for e in edges}
    x=exact(0,edges,w)
    assert x['classes']==[dict(nodes=list(range(5)),mean='1/3')]
    assert x['forward']=='0' and x['survive']=='1'
    # Periodic class with exactly half the edges rewarded in the stationary measure.
    edges={(0,0):1,(0,1):1,(1,0):0,(1,1):0}
    for side,sign in [('forward',1),('reverse',-1)]:
        w={e:sign*(e[0]==0) for e in edges}
        assert exact(0,edges,w)[side]=='1'
    print('PASS transient cycle, frontier at third hop, nonuniform occupancy and periodic threshold')

if __name__=='__main__':test()
