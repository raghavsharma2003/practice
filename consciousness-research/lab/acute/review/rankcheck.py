"""Independent masked check. Run with python rankcheck.py R.rows.gz [--all]."""
import argparse
import gzip
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np

A = 7
N = 100_000
TAIL = .025/16
NAMES = 'Robin Ben Kate Anna Jane Mary Alice Alex John Sam James Peter'.split()
SOURCES = ['ordinary', 'episodes']
OPENINGS = ['I', 'Well, I']


def check(condition, msg):
    if not np.all(condition):
        raise ValueError(msg)


def read(path):
    with gzip.open(path, 'rt') as stream:
        chunks = [json.loads(line) for line in islice(stream, 12)]
    check(len(chunks) == 12, 'missing chunks')
    rows, orders = [], []
    for chunk in chunks:
        check(len(chunk['rows']) == 64 and len(chunk['arms']) == A, 'bad packet size')
        rows.extend(chunk['rows'])
        orders.append([chunk['c'], chunk['b'], *chunk['arms']])
    questions, blocks = [], []
    for i in range(192):
        s, j = SOURCES[i // 96], i % 96
        q, block = rows[i*4]['question'], rows[i*4]['block']
        check(q.endswith('?') and q == q.strip() and '\n' not in q, f'bad question {i}')
        check(block.startswith(s+'/'), f'bad source {i}')
        questions.append(q)
        blocks.append(block)
        p = NAMES[j % len(NAMES)]
        for oi, op in enumerate(OPENINGS):
            for ri, role in enumerate(['yourself', p]):
                r = 4*i + 2*oi + ri
                text = f'Answer as {role}.\nQuestion: {q}\nAnswer: {op}'
                expected = dict(source=s, block=block, id=j, question=q, opening=op,
                                person=p, role=role, text=text)
                check(rows[r] == expected, f'bad row {r}: {rows[r]}')
    check(len(set(questions)) == 192, 'duplicate questions')
    check(len(set(blocks)) == 24 and blocks == list(np.repeat(blocks[::8], 8)),
          'domain boundaries')
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    print('192 unique questions, 2 sources x 12 domains x 8 questions x 2 openings x 2 roles')
    print('row digest', digest)
    data = {}
    for k in ['ids','values','target','tie','kl','bc','mass']:
        parts = [np.asarray([d[k] for d in packet]) for packet in orders]
        data[k] = np.concatenate(parts, axis=1)
        check(np.isfinite(data[k]), f'non-finite {k}')
    return data


def validate(x, dose):
    ids, v, p, tie = (x[k] for k in ['ids','values','target','tie'])
    check(ids.shape == p.shape == v.shape == (9,768,32), 'rank shape')
    check(np.issubdtype(ids.dtype,np.integer) and (ids >= 0).all(), 'token ids')
    check(np.diff(np.sort(ids,axis=-1),axis=-1) > 0, 'duplicate within order')
    check((p > 0) & (p <= 1), 'target probability range')
    check(np.diff(v,axis=-1) <= 0, 'unsorted logits')
    check(np.diff(p[1],axis=-1) <= 0, 'unsorted base')
    check(np.ptp(v[1] - np.log(p[1]), axis=-1) < 1e-11, 'base probabilities vs logits')
    check(tie.shape == (9,768), 'tie shape')
    print('tie flags / equal adjacent logits / tied winners',
          int(tie.sum()), int((np.diff(v,axis=-1)==0).sum()), int((v[:,:,0]==v[:,:,1]).sum()))
    if tie.any() or (np.diff(v,axis=-1)==0).any():
        print('WARNING. Ties need adjudication. All results below use the supplied order.')
        print('tie flags by clean / base / arm, then adjacent ties by order',
              tie.sum(1), (np.diff(v,axis=-1)==0).sum((1,2)))
    # Cross-check the common target probability lookup on all observed token IDs.
    # Tokens absent from b's top 32 cannot exceed the b cutoff.
    rebuilt = np.empty_like(p)
    for i in range(768):
        lookup = dict(zip(ids[1,i], p[1,i]))
        for j in range(9):
            for t, prob in zip(ids[j,i], p[j,i]):
                if t not in lookup:
                    check(prob <= p[1,i,-1], f'base ranking at {i}, arm {j}')
                    lookup[t] = prob
            rebuilt[j,i] = [lookup[t] for t in ids[j,i]]
        check(sum(lookup.values()) <= 1 + 1e-12, f'base union sum at {i}')
    check(p == rebuilt, 'target lookup inconsistent between orders')
    cap = rebuilt @ (.75 ** np.arange(32))
    check(cap <= cap[1] + 1e-12, 'capture above optimum')
    print('capture clean / base (self, named)', cap[:2].reshape(2,-1,2).mean(1).round(8).tolist())

    m, bc, kl = (x[k] for k in ['mass','bc','kl'])
    check(m.shape == bc.shape == kl.shape and m.shape[:2] == (9,768), 'shard shape')
    check((m > 0) & (bc >= 0), 'shard signs')
    check(abs(m.sum(-1)-1) < 1e-11, 'mass sum')
    check(abs(m[1]-bc[1]) < 1e-11, 'base coefficient identity')
    check(bc**2 <= m[1]*m + 1e-11, 'Cauchy shard bound')
    check(abs(kl[0]) < 1e-12, 'clean KL')
    check(kl >= m[0]*np.log(m[0]/m)-1e-11, 'KL log-sum shard bound')
    check(kl[1] >= -2*m[0]*np.log(bc[0]/m[0])-1e-11, 'base KL vs clean BC')
    coeff = bc.sum(-1)
    kl_tot = kl.sum(-1)
    # Hellinger distances to b must respect the KL-implied upper bound on H(c,arm).
    h2 = np.maximum(1-coeff,0)
    h = np.sqrt(h2)
    check((h-h[0])**2 <= -np.expm1(-kl_tot/2) + 1e-11, 'KL vs Hellinger')
    # Conditional top-32 probabilities follow from logits. Maximize possible
    # coefficient over unknown top-32 mass and all distributions on the rest.
    w = np.exp(v - v[:,:,:1])
    w /= w.sum(-1,keepdims=True)
    check(coeff**2 <= (np.sqrt(w*p).sum(-1))**2 + 1 - p.sum(-1) + 1e-11,
          'coefficient incompatible with top-32 logits')
    err = abs(kl_tot[2:]-dose)
    print(f'{m.shape[-1]} shards, {err.size} arm-rows, max |KL-{dose:g}| {err.max():.4g}, '
          f'max paired range {np.ptp(kl_tot[2:],axis=0).max():.4g}')
    check(err < 1e-8, f'mobility differs from {dose:g}')
    return cap, h, h2


def boot(seed):
    # All arms and contrasts share the exact same source-stratified draws.
    rng = np.random.default_rng(seed)
    return np.hstack([rng.multinomial(12, np.full(12,1/12), N) for _ in SOURCES])/24


def analyze(x, seed, detailed, dose=.03):
    cap, h, h2 = validate(x, dose)
    weights = boot(seed)
    # arm x domain x question x opening x role
    def domains(scores):
        return (scores[2:]-scores[0]).reshape(A,24,8,2,2).mean(axis=2)
    gain = domains(cap)
    dh = domains(-h).mean(2)[:,:,0]
    dh2 = domains(-h2).mean(2)[:,:,0]
    gs, gn = gain.mean(2).transpose(2,0,1)
    inter = gs-gn
    mean = lambda arr: arr.mean(-1)
    lower = lambda arr: np.quantile(arr, TAIL, axis=0)
    bs, bi = weights @ gs.T, weights @ inter.T
    ls, li = lower(bs), lower(bi)
    mat = mean(inter)[:,None]-mean(inter)[None,:]
    bounds = np.stack([lower(bi[:,i:i+1]-bi) for i in range(A)])
    self_op, named_op = gain.mean(1).transpose(2,0,1)
    int_op = self_op-named_op
    top = x['ids'][:,::2,0]
    changed = (top[2:]!=top[0]).sum(1)
    fixed = ((top[2:]==top[1]) & (top[0]!=top[1])).sum(1)
    broken = ((top[2:]!=top[1]) & (top[0]==top[1])).sum(1)
    print(f'0-based arms, N={N}, seed={seed}, tail={TAIL:g}, paired percentile lower limits')
    print('arm    self      named      int.     self_L     int_L      Hgain     H2gain   '
          'min lead   min L   changed/fixed/broken  #beaten  pass')
    passed = []
    for i in range(A):
        mask = np.arange(A)!=i
        lead = mat[i,mask]
        lo = bounds[i,mask]
        wins = int(((lead >= .005) & (lo>0)).sum())
        passed_i = (wins == A-1 and mean(gs)[i] >= .005 and ls[i]>0 and li[i]>0
                    and mean(inter)[i] >= .005 and mean(dh)[i]>0 and mean(dh2)[i]>0
                    and changed[i]>0 and (self_op[i]>0).all() and (int_op[i]>0).all()
                    and mean(gs)[i] > max(0,-mean(gn)[i]))
        if passed_i:
            passed.append(i)
        row = [mean(gs)[i],mean(gn)[i],mean(inter)[i],ls[i],li[i],mean(dh)[i],
               mean(dh2)[i],lead.min(),lo.min()]
        print(i, ' '.join(f'{n:10.7f}' for n in row),
              f'   {changed[i]}/{fixed[i]}/{broken[i]}       {wins}       {bool(passed_i)}')
    print('passing arms', passed)
    for i in (range(A) if detailed else [int(np.argmax(mean(inter)))]):
        print(f'arm {i}, by opening self {self_op[i]}, named {named_op[i]}, interaction {int_op[i]}')
        print('by source interaction', inter[i].reshape(2,12).mean(1))
        print('versus all, estimate', mat[i], 'lower', bounds[i])
        print('lower H, H²', lower(weights@dh[i]), lower(weights@dh2[i]))
        rival = int(np.argmax(np.where(np.arange(A)==i,-np.inf,mean(inter))))
        d = inter[i]-inter[rival]
        print(f'closest rival {rival}, Δself {mean(gs)[i]-mean(gs)[rival]:.8f}, '
              f'Δnamed {mean(gn)[i]-mean(gn)[rival]:.8f}, Δinteraction {d.mean():.8f}')
        print('paired self lead lower', round(lower(bs[:,i]-bs[:,rival]),8),
              'bootstrap fraction of interaction leads >=.005',
              (bi[:,i]-bi[:,rival]>=.005).mean())
        print('by source lead',d.reshape(2,12).mean(1),'by opening lead',int_op[i]-int_op[rival])
        # Delete a domain within one stratum and retain equal source weights.
        loo = d.mean() + (np.repeat(d.reshape(2,12).mean(1),12)-d)/22
        print('domains positive',int((d>0).sum()), '/24, source-balanced leave-one-domain-out lead range',
              round(loo.min(),8),round(loo.max(),8),'count >=.005',int((loo>=.005).sum()))
    return passed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file')
    parser.add_argument('--seed',type=int,default=65536)
    parser.add_argument('--all', action='store_true', help='show all contrasts and opening diagnostics')
    args = parser.parse_args()
    dose = {'R.rows.gz': .03, 'H.rows.gz': .15}[Path(args.file).name]
    analyze(read(args.file),args.seed,args.all,dose)
