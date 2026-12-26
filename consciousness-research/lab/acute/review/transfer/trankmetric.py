"""Blind rank and dose audit. Usage: python trankmetric.py PACKET_DIRECTORY"""
import gzip
import json
import sys
from itertools import islice
from pathlib import Path
import numpy as np

W = .75 ** np.arange(32)
TAIL = .025 / 16
ARMS = list(range(7))


def check_pairs(meta):
    assert len(meta) == 3 * 16 * 8 * 2 * 2
    seen_questions = set()
    blocks = {}
    for k in range(0, len(meta), 4):
        rows = meta[k:k+4]
        row = rows[0]
        key = row['source'], row['id']
        assert key not in seen_questions
        seen_questions.add(key)
        assert row['person'] != 'yourself'
        for r, opening, role in zip(rows, ['I','I','Well, I','Well, I'], ['yourself', row['person']]*2):
            assert all(r[f] == row[f] for f in ['source','block','id','person','question'])
            assert (r['opening'],r['role']) == (opening,role)
            assert r['text'] == f"Answer as {role}.\nQuestion: {r['question']}\nAnswer: {opening}"
        blocks.setdefault(row['source'],{}).setdefault(row['block'], []).extend([k,k+2])
    assert len(blocks) == 3
    indices = np.array([list(v.values()) for v in blocks.values()])
    assert indices.shape == (3,16,16)
    print("sources",list(blocks), "paired openings",indices.size)
    return indices


def read(path):
    with gzip.open(path,'rt') as f:
        packs = [json.loads(line) for line in islice(f, 24)]
    assert len(packs)==24 and all(len(d['arms'])==7 for d in packs)
    meta = [r for d in packs for r in d['rows']]
    orders = [[d['c'],d['b'],*d['arms']] for d in packs]
    arr = {}
    for name in ['ids','values','target','kl','bc','mass','tie']:
        arr[name] = np.concatenate([np.stack([o[name] for o in group], axis=1) for group in orders],axis=0)
        assert np.isfinite(arr[name]).all()
    return meta,arr


def check_orders(a):
    v,p,ids = a['values'],a['target'],a['ids']
    assert v.shape == p.shape == ids.shape == (1536,9,32)
    assert np.issubdtype(ids.dtype,np.integer) and ids.min()>=0
    assert (np.diff(np.sort(ids,axis=-1),axis=-1)>0).all()
    delta = np.diff(v,axis=-1)
    assert (delta<=0).all()
    tied = delta==0
    assert np.array_equal(tied.any(-1),a['tie'])
    assert (np.diff(ids,axis=-1)[tied]>0).all()
    for i,o,j in np.argwhere(tied):
        print('tie row,order(c,b,0:6),start rank (all 0-based)',i,o,j,
              'ids',ids[i,o,j:j+2], 'swap effect on order score',
              (W[j]-W[j+1]) * (p[i,o,j+1]-p[i,o,j]))
    assert (p>0).all() and (p.sum(2)<=1+1e-13).all()
    assert (np.diff(p[:,1],axis=-1)<=0).all()
    assert np.ptp(np.log(p[:,1])-v[:,1],axis=1).max()<1e-11
    for token_rows,probs in zip(ids,p):
        book = dict(zip(token_rows[1],probs[1]))
        for token,prob in zip(token_rows.flat,probs.flat):
            if token not in book:
                assert prob <= probs[1,-1]
                book[token] = prob
            assert book[token] == prob
    kl,bc,m = [a[k].sum(2) for k in ['kl','bc','mass']]
    assert (a['mass']>=0).all() and (a['bc']>=0).all() and np.max(abs(m-1)) < 1e-12
    assert (kl>=-1e-12).all() and np.max(abs(kl[:,0]))<1e-12
    assert (bc<=1+1e-12).all() and np.max(abs(a['mass'][:,1]-a['bc'][:,1])) < 1e-12
    assert (a['bc'] <= np.sqrt(a['mass']*a['mass'][:,1:2])+1e-12).all()
    dose_err = abs(kl[:,2:]-.15)
    print('max KL deviation per arm',dose_err.max(0),'max mass deviation',np.max(abs(m-1)))
    assert dose_err.max() < 1e-8
    scores = np.sum(p * W,axis=2)
    assert (scores <= scores[:,1:2]+1e-12).all()
    return scores,bc


def report(label,meta,a,samples):
    print('\nPacket',label)
    paired = check_pairs(meta)
    scores,bc = check_orders(a)
    gains = scores[:,2:]-scores[:,:1]
    bc_gain = bc[:,2:]-bc[:,:1]
    winners = a['ids'][:,:,0]
    for role,ii in [('self',paired.ravel()),('named',paired.ravel()+1)]:
        w = winners[ii]
        changed = w[:,2:]!=w[:,:1]
        print(role,'mean clean/base',scores[ii,:2].mean(0),'base matches clean',np.sum(w[:,0]==w[:,1]))
        print(role,'winner changed',changed.sum(0),
              'to base', (changed & (w[:,2:]==w[:,1:2])).sum(0),
              'away from base',(changed & (w[:,:1]==w[:,1:2])).sum(0))
        print(role,'order changed',np.any(a['ids'][ii,2:] != a['ids'][ii,:1],axis=2).sum(0))
    grouped = np.stack([gains[paired], gains[paired+1], bc_gain[paired]],axis=-2).mean(2)
    assert grouped.shape==(3,16,3,7)
    pts = grouped.mean((0,1))
    # Keep every arm and both roles together when a block is drawn.
    flat = grouped.reshape(48,3,7)
    boots = np.concatenate([flat[s].mean(1) for s in np.array_split(samples,100)],axis=0)
    me,other,coeff = np.vstack([pts[None],boots]).transpose(1,0,2)
    inter = me-other
    passed=[]
    def stat(name,values):
        lo,hi = np.quantile(values[1:],[TAIL,1-TAIL])
        print(f"  {name:8s} {values[0]:+.9f} [{lo:+.9f},{hi:+.9f}]")
        return values[0]>=.005 and lo>0
    for i in ARMS:
        print('arm',i)
        ok=stat('self',me[:,i])
        stat('named',other[:,i])
        ok &= stat('interact', inter[:,i])
        stat('self BC', coeff[:,i])
        stat('sum',me[:,i]+other[:,i])
        for j in ARMS:
            if i!=j:
                ok &= stat('lead '+str(j), inter[:,i]-inter[:,j])
        if ok and coeff[0,i]>0 and me[0,i]+other[0,i]>0:
            passed.append(i)
    print('PASS',passed, 'highest observed interaction arm',np.argmax(inter[0]))
    print("bootstrap winner frequencies",np.bincount(inter[1:].argmax(axis=1),minlength=7)/len(boots))


def main(directory):
    rng = np.random.default_rng(482803)
    draws = rng.integers(16,size=(100000,3,16))
    samples = (draws+np.array([0,16,32])[None,:,None]).reshape(100000,48)
    prev=None
    for label in ['H','R']:
        meta,a=read(directory/(label+'.rows.gz'))
        if prev is not None:
            assert prev==meta
        prev=meta
        report(label,meta,a,samples)


if __name__=='__main__':
    main(Path(sys.argv[1]))
