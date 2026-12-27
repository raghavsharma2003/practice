"""Blind two-role audit. Usage: python story_audit.py DIR OUTPUT.csv

Each CSV row is one arm. Probabilities and accuracies are on [0,1]. Read
joint_HH as P(HH), joint_HH_same1 as P(HH and equal first IDs). Denominator
is the known number of proposals, not the sum of sampled weights. The two
columns prefixed selfnorm_ give the alternative normalized estimates.
Suffixes lo/hi refer to pointwise percentile bootstrap intervals resampling
whole prompts, including all three draws, in lockstep across arms. They are
sensitivity intervals over prompts, not exact finite-design intervals or
adjustments for comparisons across many arms.

Mixture M=(P0+P1)/2. For a stopped path x, q(x)=(P0-P1)/(P0+P1)
=tanh(log(P0/P1)/2); thus P0/M=1+q and P1/M=1-q.
For an unordered pair of distinct draws x,y at a prompt, put
  A=(1+qx)(1-qy)/2, B=(1-qx)(1+qy)/2.
These are the target densities of the two shuffled assignments relative
to M x M. Their sum w=1-qx*qy integrates to one. Their difference is
v=qx-qy. A symmetric observed event E (such as HH or HH and same first)
does not itself change the posterior assignment of a fixed pair.
Average 1_E*w over prompts and unordered pairs for its probability.
An observer comparing role log odds has signed decision s in {-1,0,1}.
Correct mass is 1_E*(w+s*v)/2, including half-credit ties. The optimal
observer gets 1_E*(w+abs(v))/2. Divide total correct by total event mass,
not by the number of accepted proposals or equally per accepted prompt.
This assumes blinded annotations depend on the visible paths and prompt
only, and given path likelihoods are those of the actual sampling process.
"""
from pathlib import Path
import csv
import sys
import numpy as np


def divide(a, b):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def evaluate(path, bootstrap):
    with np.load(path, allow_pickle=False) as d:
        ids, source, other, special, votes = (
            d[k] for k in ('ids', 'source', 'other', 'special', 'votes'))
    n_draws, n_items, n_steps = ids.shape
    assert ids.shape == (3, 384, 16)
    assert source.shape == other.shape == ids.shape + (2,)
    assert votes.shape == ids.shape[:2] + (2,)
    i, j = np.triu_indices(n_draws, 1)
    stop = np.isin(ids, special)
    keep = (stop.cumsum(axis=-1) - stop) == 0
    no_stop = ~stop.any(axis=-1)
    complete = no_stop[i] & no_stop[j]
    # Prefix likelihoods for the same prompt must agree along equal paths.
    shared = np.logical_and.accumulate(ids[i] == ids[j], axis=-1) & keep[i]
    for model in source, other:
        assert np.isfinite(model[keep]).all() and (model[keep] <= 1e-10).all()
        assert np.array_equal(model[i][shared], model[j][shared])
    def evidence(model):
        s = np.where(keep[..., None], model, 0.)
        return s[..., 0] - s[..., 1]
    q = np.tanh(evidence(source).sum(axis=-1) / 2)
    steps = evidence(other)
    a = (1 + q[i]) * (1 - q[j]) / 2
    b = (1 - q[i]) * (1 + q[j]) / 2
    w, v = a+b, a-b
    def decision(score):
        return np.sign(score[i] - score[j])
    full = decision(steps.sum(axis=-1))
    assert np.allclose(w, 1 - q[i]*q[j])
    assert np.allclose(v, q[i]-q[j])
    assert np.allclose((w + abs(v))/2, np.maximum(a, b))
    assert np.allclose((w + full*v)/2,
                       np.where(full > 0, a, np.where(full < 0, b, w/2)))
    h = (votes == 'H').all(axis=-1)
    hh = h[i] & h[j]
    same = shared[..., 0]
    selected = hh & same
    row = dict(arm=path.stem, joint_HH=(w*hh).mean(),
               other_acc_HH=np.nan, optimal_acc_HH=np.nan,
               joint_HH_same1=(w*selected).mean(),
               other_acc_HH_same1=np.nan, optimal_acc_HH_same1=np.nan)
    def accuracy(event, rule=full):
        return float(divide(((w + v*rule)*event).sum(), 2*(w*event).sum()))
    for label, event in [('HH', hh), ('HH_same1', selected)]:
        pm = (w*event).mean(axis=0)
        om = ((w+v*full)*event).mean(axis=0)/2
        bm = ((w+abs(v))*event).mean(axis=0)/2
        values = np.stack((pm, om, bm), axis=1)
        observed = values.mean(axis=0)
        boot = bootstrap @ values
        for k, name in enumerate(('joint_', 'other_acc_', 'optimal_acc_')):
            key = name + label
            if k == 0:
                point, samples = observed[0], boot[:, 0]
            else:
                point = float(divide(observed[k], observed[0]))
                samples = divide(boot[:, k], boot[:, 0])
            row[key] = point
            row[key+'_lo'], row[key+'_hi'] = np.nanquantile(samples, [.025, .975])
        row['pairs_'+label] = int(event.sum())
        row['prompts_'+label] = int((pm > 0).sum())
        row['tied_pairs_'+label] = int(((full == 0) & event).sum())
        row['selfnorm_joint_'+label] = pm.mean()/w.mean()
        assert accuracy(event) <= row['optimal_acc_'+label]+1e-12
        assert abs(accuracy(event, -full)+accuracy(event)-1) < 1e-12
        assert np.isclose(accuracy(event, decision(q)), row['optimal_acc_'+label])
    row.update(
        H_both_readers=int(h.sum()), H_reader_disagreements=int(((votes[...,0]=='H') != (votes[...,1]=='H')).sum()),
        H_prob_role0=(h*(1+q)).mean(), H_prob_role1=(h*(1-q)).mean(),
        mean_q=q.mean(), mean_pair_weight=w.mean(), joint_same1=(w*same).mean(),
        HH_given_same1=float(divide((w*selected).sum(), (w*same).sum())),
        same1_given_HH=float(divide((w*selected).sum(), (w*hh).sum())),
        total_stopped=int((~no_stop).sum()), HH_pairs_with_stop=int((hh & ~complete).sum()))
    # Adversarial sensitivity checks. Keep true source probabilities intact.
    # Restricting the scorer to early or late steps differs from restricting
    # eligible pairs by a shared prefix. The late scorer still sees context.
    first = decision(steps[..., 0])
    assert accuracy(selected, first) == .5
    for k in (1, 2, 4, 8):
        row[f'other_acc_HH_first{k}'] = accuracy(hh, decision(steps[..., :k].sum(-1)))
    tail = decision(steps[..., 8:].sum(-1))
    trimmed = steps.copy()
    np.put_along_axis(trimmed, np.argmax(abs(trimmed), axis=-1, keepdims=True), 0., axis=-1)
    weak = decision(trimmed.sum(-1))
    for k in (0, 1, 2, 4):
        event = hh & complete
        if k:
            event &= shared[..., k-1]
        label = 'HH_nostop' if not k else f'HH_same{k}_nostop'
        row['pairs_'+label] = int(event.sum())
        row['joint_'+label] = (w*event).mean()
        row['other_acc_'+label] = accuracy(event)
        if k <= 1:
            row['other_acc_'+label+'_last8'] = accuracy(event, tail)
            row['other_acc_'+label+'_drop_strongest_step'] = accuracy(event, weak)
    for r in range(2):
        one = votes[..., r] == 'H'
        event = one[i] & one[j]
        row[f'joint_HH_reader{r}_only'] = (w*event).mean()
        row[f'other_acc_HH_reader{r}_only'] = accuracy(event)
    for u in range(len(i)):
        row[f'joint_HH_draws{i[u]}{j[u]}'] = (w[u]*hh[u]).mean()
        row[f'other_acc_HH_draws{i[u]}{j[u]}'] = accuracy(hh & (np.arange(len(i))[:,None] == u))
    return row


def main(directory, filename):
    files = sorted(Path(directory).glob('arm*.npz'))
    if not files:
        raise ValueError('No arm*.npz files')
    rng = np.random.default_rng(67192)
    bootstrap = rng.multinomial(384, np.full(384, 1/384), size=10000)/384
    rows = [evaluate(f, bootstrap) for f in files]
    with open(filename, 'w', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main(*sys.argv[1:])
