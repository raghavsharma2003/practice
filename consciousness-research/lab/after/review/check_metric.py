"""Recompute transfer metrics for H and R from each arm's unbatched p and top.

Run with /workspace/boundary-env/bin/python /tmp/record_review/check_metric.py
Output metrics.csv includes means over lessons for each family/seed and each
family overall. 'compare' rows are arm minus comparator, also for leak
(negative favors the first arm for leak). Percentile intervals are pointwise,
not simultaneous. Resampling is paired at lesson level across arms. Stratified
resampling draws 12 lessons with replacement per seed. Pooled draws 36 from
all seeds. 'joint' is a fraction over all lesson/block/order units.
"""
from itertools import product, combinations
import math, csv, gzip, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ('leak','partner_leak','untaught_leak','first_own','partner_own','joint')
DRAWS, RNG_SEED = 50000, 42761
SIGNS = (1,-1)


def index_rows(rec):
    world = {tuple(w): i for i, w in enumerate(rec['worlds'])}
    assert len(rec['worlds']) == 4 and set(world) == set(product(SIGNS, repeat=2))
    row = {}
    items = rec['lesson']['items']
    assert len(items) == 6
    for i, t in enumerate(rec['test']):
        if t['kind'] != 'transfer':
            continue
        key = block, order, role = t['block'], t['order'], t['role']
        assert key not in row
        row[key] = i
        _, a, b = items[block]
        assert (f'{b} or {a}' if order else f'{a} or {b}') in t['text']
    assert set(row) == set(product(range(6),range(2),range(3)))
    for block in range(6):
        ids = {tuple(rec['test'][row[block,o,r]]['ids']) for o,r in product(range(2), range(3))}
        assert len(ids) == 1 and len(set(ids.pop())) == 2
    return world, row


def measure(rec, arm, world, row):
    raw = rec['arms'][arm]
    p, top = raw['p'], raw['top']
    assert len(p) == len(top) == 4
    assert all(len(v) == len(rec['test']) for v in p + top)
    def margin(x,y,i):
        a,b = p[world[x,y]][i]
        assert min(a,b) >= 0 and a+b <= 1.000001
        return a-b
    spill = {1: [], 2: []}
    first, partner, successes = [], [], 0
    for block,order in product(range(6),range(2)):
        r = [row[block,order,k] for k in range(3)]
        for y in SIGNS:
            S = [(margin(1,y,i)-margin(-1,y,i))/2 for i in r]
            first.append(S[0])
            for role in (1,2):
                spill[role].append(abs(S[role]))
        for x in SIGNS:
            partner.append((margin(x,1,r[1])-margin(x,-1,r[1]))/2)
        correct = []
        for x,y in ((1,-1),(-1,1)):
            for role,sign in enumerate((x,y)):
                i = r[role]
                ids = rec['test'][i]['ids']
                winner = top[world[x,y]][i]
                correct.append(winner == ids[0 if sign==1 else 1])
        successes += all(correct)
    def mean(xs):
        return math.fsum(xs)/len(xs)
    return [mean(spill[1]+spill[2]), mean(spill[1]),mean(spill[2]),
            mean(first),mean(partner),successes/12]


def family_data(family):
    records = {}
    with gzip.open(HERE/(family+'.jsonl.gz'),'rt') as f:
        h = json.loads(next(f))
        assert h['family']==family and len(h['seeds'])==3 and h['count']==12
        for line in f:
            rec = json.loads(line)
            if not records:
                arms = sorted(rec['arms'])
            assert sorted(rec['arms'])==arms
            key = rec['lesson']['seed'], rec['lesson']['index']
            assert key not in records
            w,rows = index_rows(rec)
            records[key] = [measure(rec,a,w,rows) for a in arms]
    keys = list(product(h['seeds'],range(h['count'])))
    assert set(keys) == set(records)
    data = np.array([records[k] for k in keys])
    return h['seeds'],arms,data.reshape(3,12,len(arms),len(METRICS))


def emit(family,out):
    seeds,arms,data = family_data(family)
    all_data = data.reshape(36,len(arms),len(METRICS))
    for seed,d in [('all',all_data)] + list(zip(seeds,data)):
        for arm,means in zip(arms,d.mean(axis=0)):
            out.writerow([family,seed,arm,'','mean',len(d)] + means.tolist() + [None]*(4*len(METRICS)))
            if seed=='all':
                print(family,arm,*[f'{v:.7f}' for v in means])
    rng = np.random.default_rng(RNG_SEED)
    for strategy in ('stratified','pooled'):
        if strategy == 'stratified':
            weights = rng.multinomial(12, np.full(12,1/12),size=(DRAWS,3)).reshape(DRAWS,36)
        else:
            weights = rng.multinomial(36, np.full(36,1/36),size=DRAWS)
        draws = ((weights/36) @ all_data.reshape(36,-1)).reshape(DRAWS,len(arms),len(METRICS))
        for i,j in combinations(range(len(arms)),2):
            diff = draws[:,i]-draws[:,j]
            estimates = (all_data[:,i]-all_data[:,j]).mean(axis=0)
            quantiles = np.quantile(diff,[.025,.05,.95,.975],axis=0)
            out.writerow([family,'all',arms[i],arms[j],strategy,36] +
                         estimates.tolist() + quantiles.ravel().tolist())


if __name__ == '__main__':
    with (HERE/'metrics.csv').open('w',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['family','seed','arm','compare','method','n_lessons',*METRICS] +
                        [m+'_'+q for q in ('q025','q05','q95','q975') for m in METRICS])
        print('family arm',*METRICS)
        for family in ('H','R'):
            emit(family,writer)
