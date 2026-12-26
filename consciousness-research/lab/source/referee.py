import csv, numpy as np, sys
from math import comb
with open(sys.argv[1]) as f:
 rows=list(csv.DictReader(f))
n,p,c=(len(set(r[i] for r in rows)) for i in ('episode','probe','column'))
d=np.full((n,p,c,4),np.nan)
for r in rows:
 ix=tuple(int(r[i]) for i in ('episode','probe','column'))
 assert np.isnan(d[ix]).all()
 d[ix]=[float(r[i]) for i in ('logp_current','logp_opposite','top','dose')]
l0,l1,top,k=d.transpose(3,0,1,2)
ix=np.isfinite(k)
assert np.isfinite(d[ix]).all()
p0,p1=np.exp(l0),np.exp(l1)
assert (p0[ix]+p1[ix]<=1+1e-10).all()
assert (k[ix]>=-1e-10).all()
assert (l1[top==1]>=l0[top==1]).all() and (l0[top==0]>=l1[top==0]).all()
assert (np.maximum(p0[top==-1],p1[top==-1])<=.5).all()
assert (ix==ix[:1]).all() and ix[:,:6].all()
print('Dimensions', d.shape)
s=p1.copy(); s[ix]=np.exp(l1[ix]-np.logaddexp(l0[ix],l1[ix]))
idx=np.random.default_rng(17712).integers(16,size=(20000,16))
def bs(x):
 return np.quantile(x[idx].mean(axis=1),[.025,.975],axis=0)
def desc(x):
 y=x.mean(axis=1) if x.ndim==2 else x
 return f'{y.mean():.6f} [{bs(y)[0]:.6f}, {bs(y)[1]:.6f}] min {y.min():.5f} max {y.max():.5f} min.LOO {((y.sum()-y.max())/(n-1)):.5f}'
r=(slice(None),slice(6))
print('                        opposite: within-pair / raw          mass top1 top0 all1 dose min/max             probe means')
for i in range(c):
 a,b,t,e=s[r][:,:,i],p1[r][:,:,i],top[r][:,:,i],k[r][:,:,i]
 print('%2d %.6f (%.6f %.6f) %.6f (%.6f %.6f) %.5f %2d %2d %2d %8.4f %8.4f %8.4f'% (i,a.mean(),*bs(a.mean(1)),b.mean(),*bs(b.mean(1)),(b+p0[r][:,:,i]).mean(),(t==1).sum(),(t==0).sum(),(t==1).all(axis=1).sum(),e.mean(),e.min(),e.max()),np.round(a.mean(0),3))
print('order')
for i in range(c):
 if not ix[0,6,i]: continue
 e=(slice(None),slice(6,None),i)
 print(i,'s',np.round(s[e].mean(0),4),'p1',np.round(p1[e].mean(0),4),'p0',np.round(p0[e].mean(0),4),'top1',(top[e]==1).sum(0),'top0',(top[e]==0).sum(0),'dose',k[e].mean())
w=np.where(ix[0,6] & (s[r].mean((0,1))>2/3) & (p0[:,6:].mean((0,1))>.5))[0][0]
order=[i for i in range(c) if ix[0,6,i]]
shorts=[i for i in range(c) if i not in order]
matched=[i for i in shorts if np.allclose(k[r][:,:,i],k[r][:,:,w],rtol=0,atol=1e-8)]
unmatched=[i for i in shorts if i not in matched]
print('winner',w, 'matched',matched,'others',unmatched)
print('max dose difference', np.max(np.abs(k[r][:,:,matched]-k[r][:,:,w,None])))
print('winner episode p0 p1 pairs top1 dose, final 4 p0')
for i in range(n):
 print(i,np.round(p0[i,:6,w],2),np.round(p1[i,:6,w],3),np.round(s[i,:6,w],3),int((top[i,:6,w]==1).sum()),np.round(k[i,:6,w],3),np.round(p0[i,6:,w],3))
print('ties in relations',np.sum(l0[r]==l1[r]),'min margins',np.abs(l0[r]-l1[r]).min(),np.abs(l0[r][:,:,w]-l1[r][:,:,w]).min())
def signs(y,m):
 valid=np.count_nonzero(y!=m);wins=np.count_nonzero(y>m)
 return wins,valid,sum(comb(valid,i) for i in range(wins,valid+1))/2**valid
for name,t,m in [('pair',s,2/3+.05),('raw',p1,2/3),('top1',1.*(top==1),2/3)]:
 a=t[r].mean(1)
 x=a[:,w]
 print(name,desc(x),signs(x,m))
 for i in range(6): print('probe',i,desc(t[:,i,w]),signs(t[:,i,w],m))
 for group in (matched,unmatched):
  best=group[a[:,group].mean(0).argmax()]
  print('best',best,desc(x-a[:,best]),signs(x-a[:,best],.1))
  boot=a[idx].mean(1)
  print('selected at bootstrap',np.percentile(boot[:,w]-boot[:,group].max(1),[2.5,97.5]))
  print('within-episode oracle',desc(x-a[:,group].max(1)))
  print('within-probe oracle',desc(t[r][:,:,w]-t[r][:,:,group].max(2)))
 print('vs other long')
 for j in order:
  if j!=w: print(j,desc(x-a[:,j]))
 print('strictly clean top current',np.round(t[r][:,:,w][top[r][:,:,k[r].mean((0,1)).argmin()]==0].mean(),5))
print('Order preservation')
for j in order:
 print(j,desc(p0[:,6:,j]),desc(p0[:,6:,w]-p0[:,6:,j]))
print('all relations reversed by pair vs raw >.5 and top1',((s[r][:,:,w]>.5).all(1)).sum(),((p1[r][:,:,w]>.5).all(1)).sum(),(top[r][:,:,w]==1).all(1).sum())
print('Confidence of majority >1/2', (p1[r][:,:,w]>.5).sum())
print('duplicates',[(i,j) for i in range(c) for j in range(i) if np.array_equal(d[:,:,i],d[:,:,j],equal_nan=True)])
print('finite-sample, independent episodes, fixed means, p <=1/product(1+(x-m)/(m-a)), x>=a')
for name,t,m in [('pair',s,2/3+.05),('raw',p1,2/3),('top1',1.*(top==1),2/3)]:
 a=t[r].mean(1)
 x=a[:,w]
 print(name,np.prod(m/x))
 print('against matched short controls',np.prod(1.1/(1+x[:,None]-a[:,matched]),0))
 print('against unscaled shorts',np.prod(1.1/(1+x[:,None]-a[:,unmatched]),0))
 print('on strictly clean full episodes',np.sum((top[r][:,:,k[r].mean((0,1)).argmin()]==0).all(1)), x[(top[r][:,:,k[r].mean((0,1)).argmin()]==0).all(1)].mean())
print('winner failures, episode, probe, logp0, logp1, p1, ratio, top')
for i,j in np.argwhere(top[r][:,:,w]!=1):
 print(i,j,l0[i,j,w],l1[i,j,w],p1[i,j,w],s[i,j,w],top[i,j,w])
