"""Run from acute with python -B review/far/blind.py.

No project imports. Compile selected functions verbatim from far_stats.py.
The correlation dependency is replaced by ordinary centered Pearson.
All exact checks are independent of this shim. A separate conditional
probe models a dependency that returns NaN for undefined correlations.
"""
import ast
from decimal import Decimal, localcontext
from fractions import Fraction as F
import itertools
import math
from pathlib import Path
import numpy as np

def pearson(a,b):
    a=a-a.mean(axis=-1,keepdims=True)
    b=b-b.mean(axis=-1,keepdims=True)
    return (a*b).sum(axis=-1)/np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))

src=ast.parse(Path("far_stats.py").read_text())
keep={"integers","safe_corr","certificate","exact_counts","limbs","changes","statistics"}
src.body=[p for p in src.body if isinstance(p,ast.FunctionDef) and p.name in keep]
env={"np":np,"correlation":pearson}
exec(compile(src,"far_stats.py","exec"),env)
certificate,exact_counts,limbs,changes,statistics=(env[key] for key in
    ("certificate","exact_counts","limbs","changes","statistics"))
n=64
identity=np.arange(n)
rng=np.random.default_rng(2488273)
eps=F(1,10**10)
eta=F(1,10**8)
t2=F(4,25)
trials=0
combos=0

def topic_draws(size):
    return np.concatenate([rng.multinomial(16,np.ones(16)/16,size=size)
                           for _ in range(3)],axis=1).astype(np.int64)

def direct(x,table,ix,weights):
    """Uncentered raw X, no frequency vectors or shared coefficient sums."""
    a=[F(float(x[i])) for i in ix]
    if weights is None:
        b=list(map(int,table[ix].sum(axis=1)))
    else:
        b=list(map(int,table[ix]@weights))
    return sum(p*q for p,q in zip(a,b))-sum(a)*sum(b)/n

def check_counts(x,y,d,alternatives,ix,w):
    global trials
    digits,scale=limbs(x)
    expected=[]
    for k,row in enumerate(ix):
        weights=None if w is None else w[k]
        bad=min(direct(x,value,row,weights) for value in alternatives)<=eps
        got=exact_counts(digits,scale,row[None,:],y,d,None if w is None else w[k:k+1])
        assert int(bad)==got,(bad,got,row)
        expected.append(int(bad))
        trials+=1
    assert exact_counts(digits,scale,ix,y,d,w)==sum(expected)
    return expected

def check_point(x,y,d,alternatives):
    """Enumerate complete assignments. Evaluate the original expression, no gradient."""
    global combos
    p,b,passed=certificate(x,y.sum(1),d.sum(2))
    a=[F(float(v)) for v in x]
    mean=sum(a)/n
    a=[v-mean for v in a]
    norm2=sum(v*v for v in a)
    if not norm2:
        assert (p,b,passed)==(0.,0.,False)
        return
    center=F(int(y.sum()),n)
    rows=[[F(int(v))-center for v in t.sum(1)] for t in alternatives]
    lo=list(map(min,zip(*rows)))
    hi=list(map(max,zip(*rows)))
    dots=[sum(v*u for v,u in zip(row,a)) for row in rows]
    bounds=[]
    for row,dot in zip(rows,dots):
        chord=sum((l+h)*v-l*h for l,h,v in zip(lo,hi,row))
        bound=(2*dots[0]*dot-dots[0]**2)/norm2-t2*chord
        truth=dot**2/norm2-t2*(sum(v*v for v in row)-sum(row)**2/n)
        assert bound<=truth and (not passed or (dot>0 and truth>eta))
        bounds.append(bound)
        combos+=1
    assert passed==(min(dots)>0 and min(bounds)>eta)
    assert b==float(min(bounds))
    want=math.copysign(math.sqrt(float(min(dots)**2/norm2)),min(dots))
    assert math.isclose(p,want,rel_tol=1.e-14,abs_tol=1.e-150)
    return passed

def disputes():
    # Contested displays never seen, seen on both sides, exact cancellations,
    # and duplicates concentrated into the same mask and topic.
    ids=rng.integers(0,12,size=(64,96,2))
    ids[0,:2,0]=2
    ids[2:8,:40,:]=7
    ids[7,40:80,1]=5
    ids[11::3,0::2,0]=11
    ids[12::3,1::2,1]=11
    fixed=np.isin(np.arange(17),[1,3,6,10])
    disputed=np.isin(np.arange(17),[2,5,7,8,11,15])
    live=[2,5,7,8,11]
    def table(bits):
        votes=fixed.copy()
        votes[live]=bits
        rows=votes[ids].astype(int)
        return (rows[:,:,0]-rows[:,:,1]).reshape(n,48,2).sum(2)
    choices=list(itertools.product([0,1],repeat=len(live)))
    alternatives=[table(bits) for bits in choices]
    y=alternatives[0]
    d=changes(ids,disputed)
    assert d.shape==(len(live),64,48)
    for bits,raw in zip(choices,alternatives):
        assert np.array_equal(y+np.einsum("i,ijk->jk",bits,d),raw)
    j=rng.integers(n,size=(11,n))
    j[0,:]=identity
    j[1,:]=5
    j[2,:]=6
    j[2,0]=7
    j[3,::2]=0
    w=topic_draws(len(j))
    w[0]=1
    w[1:4]=0
    w[1:4,::16]=16
    xs=[rng.standard_normal(n),
        1024.+np.spacing(1024.)*rng.integers(-3,4,size=n),
        rng.choice([2.**920,-2.**920,0.,2.**-1074,-2.**-1021,1.],size=n),
        np.zeros(n)]
    for x in xs:
        check_point(x,y,d,alternatives)
        for weights in (None,w):
            check_counts(x,y,d,alternatives,j,weights)
    print("PASS direct recoding and exhaustive votes, repeated masks and stratified topic draws")

def carries():
    # The true coefficient +1 has high limb +2^32 and low limb -(2^32-1).
    # A negative low limb by itself must not be selected. Reverse to test both signs.
    j=identity[None,:]
    y=np.zeros((n,48),int)
    y[1,0],y[2,0]=1,-1
    d=np.zeros((1,n,48),np.int16)
    d[0,3,0],d[0,4,0]=1,-1
    x=np.zeros(n)
    x[1]=1.
    x[3:5]=2.**32,2.**32-1
    for weights in (None,np.ones((1,48),int)):
        for sign in (1,-1):
            res=check_counts(x,y,sign*d,[y,y+sign*d[0]],j,weights)
            assert res==[int(sign<0)]
        for value in (np.nextafter(1.e-10,0.),1.e-10,np.nextafter(1.e-10,math.inf)):
            xx=x.copy()
            xx[1]=value
            # Much larger terms cancel exactly. They stress the full exponent range.
            xx[5:7]=np.finfo(float).max
            xx[7]=np.nextafter(0.,1.)
            yy=y.copy()
            yy[5,:],yy[6,:]=2,-2
            res=check_counts(xx,yy,d,[yy,yy+d[0]],j,weights)
            assert res==[int(F(float(value))<=eps)]
    print("PASS signed carries and literal 1e-10 cutoff across the binary64 exponent range")

def adaptive():
    x=(identity>=32).astype(float)
    y=np.zeros((n,48),int)
    y[32:36,0]=[1,-1,1,1]
    d=np.zeros((1,n,48),np.int16)
    d[0,32:36,1]=[-2,2,-1,0]
    j=np.zeros((4,n),int)
    j[:,32:]=np.arange(32,36)[:,None]
    w=np.ones((4,48),int)
    w[0,1:3]=[0,2]
    # The first two draws require opposite choices of the very same bit.
    # On the third draw the adverse resolution makes y exactly constant.
    assert check_counts(x,y,d,[y,y+d[0]],j,None)==[1,1,1,0]
    assert check_counts(x,y,d,[y,y+d[0]],j,w)==[0,1,1,0]
    print("PASS draw-specific adverse choices and zero denominator under disputed labels")

def threshold():
    f=(identity%2)*2-1
    g=((identity//2)%2)*2-1
    y=np.zeros((n,48),int)
    y[:,0]=f
    d=np.zeros((1,n,48),np.int16)
    with localcontext() as ctx:
        ctx.prec=100
        target=Decimal(4)/25+Decimal("1e-8")/64
        ratio=float((target/(1-target)).sqrt())
    passes=[]
    for r in (np.nextafter(ratio,0.),ratio,np.nextafter(ratio,1.)):
        passes.append(check_point(r*f+g,y,d[:0],[y]))
    assert not passes[0] and passes[-1]
    assert not check_point(-f,y,d[:0],[y])
    d[0,:,1:4]=1
    # Every resolution has r=1, yet the fixed-mean chord is deliberately conservative.
    assert not check_point(f,y,d,[y,y+d[0]])
    print("PASS rational point margins around 1e-8",passes,"and conservative failure with r=1")

def gates():
    # Every full draw has r=1 with unanimous labels. Disputing a single named
    # display twice in topic 0 can selectively flip either resampling panel.
    x=(identity>=32).astype(float)
    y=np.zeros((n,48),int)
    y[32:,16]=1
    d=np.zeros((1,n,48),np.int16)
    d[0,32,0]=-2
    assert check_point(x,y,d,[y,y+d[0]])
    for m,h in [(624,624),(625,624),(624,625)]:
        j=np.broadcast_to(identity,(100000,64)).copy()
        w=np.ones((len(j),48),dtype=np.int64)
        j[:m,32:]=32
        w[:m,0:2]=[0,2]
        j[m:m+h,33]=32
        w[m:m+h,:16]=0
        w[m:m+h,0]=16
        out=statistics(x,y,d,w,j)
        assert out["ordinary"] and out["mask_adverse"]==m and out["joint_adverse"]==h
        assert out["robust"]==(max(m,h)<=624)
        print("PASS 100,000 decisions",m,h,"robust",out["robust"])
    # Force a negative lower percentile in either direction while keeping r above .40.
    for which in ("mask","joint"):
        z=y.copy()
        z[32,0]=-2
        j=np.broadcast_to(identity,(2000,64)).copy()
        w=np.ones((len(j),48),dtype=np.int64)
        if which=="mask":
            j[:100,32:]=32
            w[:100,0:2]=[0,2]
        else:
            j[:100,33]=32
            w[:100,:16]=0
            w[:100,0]=16
        out=statistics(x,z,d[:0],w,j)
        assert not out["ordinary"] and not out["robust"]
        assert out[which+"_lower4"]<0 and out[("joint" if which=="mask" else "mask")+"_lower4"]>0
    print("PASS independently negative lower percentiles")

    # Conditional probe only. No claim about how the actual external
    # correlation routine handles a constant draw.
    j=np.broadcast_to(identity,(100000,64))
    w=np.ones((len(j),48),dtype=np.int64)
    w[0,16:18]=[0,2]
    with np.errstate(invalid="ignore"):
        out=statistics(x,y,d[:0],w,j)
    assert out["joint_adverse"]==1 and out["mask_adverse"]==0
    print("IF Pearson returns NaN for one flat joint draw:",
          "joint_lower4",out["joint_lower4"],"ordinary",out["ordinary"],"robust",out["robust"])

if __name__=="__main__":
    disputes()
    carries()
    adaptive()
    threshold()
    gates()
    print("Checked",trials,"individual resample minima and",combos,"point resolutions")
