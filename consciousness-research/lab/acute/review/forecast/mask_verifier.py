"""Run from lab/acute. Independent mask-level audit. Requires Python 3.8+ and NumPy."""
import csv
from math import comb
from pathlib import Path

import numpy as np

SEEDS = list(range(77301, 77333))
LINKS = [('sign_1','sign'), ('lag_8','sparse')]
BOOT = np.random.default_rng(923174).integers(32, size=(100000,32))

def read(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))

def vector(rows, field, **filters):
    selected = [r for r in rows if all(r[k] == v for k,v in filters.items())]
    by_seed = {int(r['seed']):float(r[field]) for r in selected}
    if len(selected) != len(by_seed) or sorted(by_seed) != SEEDS:
        raise ValueError(f"Incomplete or duplicated data for {filters} ({len(selected)} rows)")
    v = np.array([by_seed[i] for i in SEEDS])
    if not np.isfinite(v).all():
        raise ValueError('Nonfinite values')
    return v

def corr(x,y):
    valid = (np.ptp(x,axis=-1)>0) & (np.ptp(y,axis=-1)>0)
    dx = x - x.mean(axis=-1,keepdims=True)
    dy = y - y.mean(axis=-1,keepdims=True)
    xy = (dx*dy).sum(axis=-1)
    norm = np.sqrt((dx*dx).sum(axis=-1)*(dy*dy).sum(axis=-1))
    return np.divide(xy,norm,out=np.zeros_like(xy),where=valid)

def rank(x):
    return (x[:,None]>x).sum(1) + 0.5*(x[:,None]==x).sum(1) + 0.5

def direction(x,y):
    """One-sided exact test for concordance on disjoint adjacent-seed pairs, skip ties."""
    product = (x[1::2]-x[::2])*(y[1::2]-y[::2])
    m = np.count_nonzero(product)
    k = np.count_nonzero(product>0)
    p = sum(comb(m,i) for i in range(k,m+1))/2**m
    return f"{k}/{m} p={p:.8g}"

def audit(x,y):
    r = corr(x,y)
    boot = np.concatenate([corr(x[b],y[b]) for b in np.array_split(BOOT,20)])
    lo = np.quantile(boot,.025/4)
    loo = np.array([corr(np.delete(x,j),np.delete(y,j)) for j in range(32)])
    a,b = np.triu_indices(32,1)
    idx = np.broadcast_to(np.arange(32),(len(a),32))
    keep = idx[(idx!=a[:,None]) & (idx!=b[:,None])].reshape(-1,30)
    drop_two = corr(x[keep],y[keep])
    print(f"r={r:.9f} lower={lo:.9f} rho={corr(rank(x),rank(y)):.5f} "
          f"LOO={loo.min():.5f}({SEEDS[loo.argmin()]})..{loo.max():.5f}({SEEDS[loo.argmax()]}) "
          f"drop_two={drop_two.min():.5f}..{drop_two.max():.5f} y={y.min():.5f}..{y.max():.5f} "
          f"pairs={direction(x,y)} unique={len(set(x))}/{len(set(y))} "
          f"off_by_one={corr(x[1:],y[:-1]):.4f}/{corr(x[:-1],y[1:]):.4f}")

def compare(label,a,b):
    xa, ya = a
    xb, yb = b
    print(f"{label} shared_x={corr(xa,xb):.4f} shared_y={corr(ya,yb):.4f} "
          f"cross_xy={corr(xa,yb):.4f}/{corr(xb,ya):.4f}")

def kl_check(x,y,s,n):
    # Descriptive only: measured KL may itself be affected by the intervention.
    z = np.column_stack((np.ones_like(x),s,n))
    xy = np.column_stack((x,y))
    residual = xy - z @ np.linalg.lstsq(z,xy,rcond=None)[0]
    print(f"  raw KL self/name r(x)={corr(x,s):.4f}/{corr(x,n):.4f} "
          f"r(y)={corr(y,s):.4f}/{corr(y,n):.4f} partial_r={corr(*residual.T):.4f}")

data = {}
for model in ['H','R']:
    path = Path(f'review/forecast/{model}/responses.csv')
    if not path.exists():
        print(f'{path} unavailable')
        continue
    responses = read(path)
    estimates = [r for r in read(f'outputs/tangent/{model}.forecast.csv')
                 if r['window']=='both' and int(r['seed']) in SEEDS]
    for scale in ['raw','matched']:
        for arm,group in LINKS:
            x = vector(estimates,'forecast',group=group)
            def outcome(column):
                return vector(responses,column,arm=arm,scale=scale)
            y = outcome('hist_diff')
            np.testing.assert_allclose(y,outcome('self')-outcome('named'),rtol=0,atol=1e-12)
            data[model,scale,arm] = x,y
            print(model,scale,arm,end=' ')
            audit(x,y)
            if scale=='raw':
                kl_check(x,y,outcome('kl_self'),outcome('kl_name'))
        compare(f'{model} {scale} sign/lag',data[model,scale,'sign_1'],data[model,scale,'lag_8'])
    for arm,_ in LINKS:
        print(f'{model} {arm} raw/matched r={corr(data[model,"raw",arm][1],data[model,"matched",arm][1]):.4f}')
        if model=='R' and ('H','raw',arm) in data:
            for scale in ['raw','matched']:
                compare(f'{arm} {scale} H/R',data['H',scale,arm],data['R',scale,arm])
