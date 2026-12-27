#!/usr/bin/env python3
"""Audit binary role information on a fixed list of prompts. Requires NumPy.

Assumptions per arm and prompt: one fair role for an entire trajectory,
tokens sampled from the corresponding conditionals recorded in lp (nats).
Both lp columns score the SAME observed prefix. A message ends at the first
special token, inclusive, or at 16 tokens. The tokenizer special-ID set
must apply to both arms. No claim about unobserved prompts.

For observed stopped message y, L_b = sum_t lp[t,b] is log p_b(y).
The posterior q_b = exp(L_b)/(exp(L_0)+exp(L_1)) by Bayes. Averaging
sum_b q_b log2(2 q_b) over mixture messages gives I(role;message | prompt)
under the fair prior. This averages posterior *information*, not posteriors.

For confidence bounds, assume the simulation randomness for distinct prompt
rows is independent conditional on the fixed bank. Allow arbitrary dependence
between arms and between draws in a row. No independence between files needed.
For row i, X_i is the mean over draws of (score_arm0 - score_arm1) in [-1,1].
Under H_d: avg E X_i <= d and 0 < b < 1,
  E[prod_i (1+b X_i)/(1+b d)] = prod_i (1+b E X_i)/(1+b d) <= 1
by independence and arithmetic-geometric mean. The equally weighted mixture
of these products for b = 1/64, ..., 63/64 has expectation <= 1, and decreases
in d. Invert Markov's inequality at level alpha/2 for simultaneous one-sided
lower bounds for the two banks by a union bound. This analysis assumes the
contrast and test are fixed, with no adjustment for other analyses or selection.
"""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path('order_inputs')
DEFAULT_TOKENS = Path('/opt/models')


def special_ids(path):
    with path.open(encoding='utf-8') as tokenizer:
        tokens = json.load(tokenizer)['added_tokens']
    values = sorted({t['id'] for t in tokens if t['special']})
    if not values:
        raise ValueError(f'No special IDs in {path}')
    return values


def score(ids, lp, specials):
    """Return per-message information, posterior for column 0, and stop flags."""
    stop = np.isin(ids, specials)
    # Sum only through the first stop. The token at t is kept if no earlier stop.
    keep = np.ones_like(stop)
    keep[..., 1:] = ~np.logical_or.accumulate(stop[..., :-1], axis=-1)
    if not np.isfinite(lp[keep]).all() or (lp[keep] > 1e-12).any():
        raise ValueError('Expected finite nonpositive log probabilities on kept tokens')
    ll = np.where(keep[..., None], lp, 0.).sum(axis=-2, dtype=float)
    # Posterior odds equal the likelihood ratio because both roles are equiprobable.
    r = ll[..., 0] - ll[..., 1]
    logq0 = -np.logaddexp(0., -r)
    logq1 = -np.logaddexp(0., r)
    info = 1. + (np.exp(logq0)*logq0 + np.exp(logq1)*logq1)/np.log(2.)
    if (info < -1e-12).any() or (info > 1. + 1e-12).any():
        raise ValueError('Invalid information score')
    return np.clip(info, 0., 1.), np.exp(logq0), stop


def check_conditionals(ids, lp, stop):
    """Necessary checks on repeated observed prefixes, separately per prompt/arm."""
    nmatch = 0
    for a in range(ids.shape[0]):
        for i in range(ids.shape[2]):
            seen = {}
            for j in range(ids.shape[1]):
                row = ids[a, j, i]
                for t, token in enumerate(row):
                    options = seen.setdefault(tuple(row[:t]), {})
                    here = lp[a, j, i, t]
                    if token in options:
                        if np.max(np.abs(options[token]-here)) > 1e-10:
                            raise ValueError(f'Inconsistent prefix at {(a,j,i,t)}')
                        nmatch += 1
                    options[token] = here
                    if stop[a, j, i, t]:
                        break
            for options in seen.values():
                if len(options) > 1:
                    if np.max(np.exp(list(options.values())).sum(axis=0)) > 1.+1e-10:
                        raise ValueError(f'Excess conditional probability at {(a,i)}')
    return nmatch


def bound(x, alpha):
    """Lower confidence bound and a conservative p-value for avg E X_i <= 0."""
    if x.ndim != 1 or not np.all(np.abs(x) <= 1.):
        raise ValueError('Need one bounded loss per independent prompt')
    weights = np.arange(1, 64, dtype=float)/64.
    logtop = np.log1p(weights[:, None] * x[None, :]).sum(axis=1)

    def log_e(d):
        log_terms = logtop - x.size * np.log1p(weights * d)
        return np.logaddexp.reduce(log_terms) - np.log(weights.size)

    lo, hi = -1., 1.
    for _ in range(60):
        mid = (lo+hi)/2.
        if log_e(mid) >= -np.log(alpha):
            lo = mid
        else:
            hi = mid
    return lo, np.exp(min(0., -log_e(0.)))


def audit(name, path, tokenizer, alpha):
    specials = special_ids(tokenizer)
    with np.load(path, allow_pickle=False) as f:
        ids = f['ids'][:2]
        lp = f['lp'][:2]
    if ids.shape != (2, 3, 384, 16) or lp.shape != ids.shape + (2,):
        raise ValueError('Unexpected bank dimensions')
    info, q0, stop = score(ids, lp, specials)
    nmatch = check_conditionals(ids, lp, stop)
    loss = info[0] - info[1]
    means = info.mean(axis=-1)
    lower, p = bound(loss.mean(axis=0), alpha/2.)
    print(f'{name}   tokenizer {tokenizer}   special IDs {specials}')
    print(f'  {nmatch} repeated prefix-token pairs passed conditional checks')
    print('  stop counts per draw (by arm)', stop.any(axis=-1).sum(axis=-1).tolist())
    print('  average posterior for first column (by arm)', q0.mean(axis=(1,2)))
    print('  draw        arm 0         arm 1          loss  (bits per message)')
    for j, (a0, a1) in enumerate(means.T):
        print(f'  {j+1:>4}  {a0:12.9f}  {a1:12.9f}  {a0-a1:12.9f}')
    print(f'  mean  {means[0].mean():12.9f}  {means[1].mean():12.9f}  {loss.mean():12.9f}')
    print(f'  SD across the three loss estimates {loss.mean(axis=-1).std(ddof=1):.9f}')
    print(f'  simultaneous {(1-alpha):g} lower bound {lower:.9f} bits')
    print(f'  one-sided p-value bound for zero loss, adjusted for both files {min(1., 2*p):.7g}')


def self_test():
    ids = np.array([[99, 2, 99], [2, 99, 8], [2, 3, 4]])
    lp = np.log(np.array([[[.75,.25], [.1,.9], [.1,.9]],
                          [[.75,.25], [.25,.75], [.1,.9]],
                          [[.5,.5], [.2,.2], [.9,.3]]]))
    info, q, _ = score(ids, lp, [99])
    np.testing.assert_allclose(q, [.75,.5,.75])
    np.testing.assert_allclose(info, [.188721875540867,0.,.188721875540867], atol=1e-14)
    np.testing.assert_allclose(score(ids, lp[..., ::-1], [99])[0], info)
    assert bound(np.zeros(384), .025)[0] < 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--tokens', type=Path, default=DEFAULT_TOKENS)
    parser.add_argument('--alpha', type=float, default=.05, help='family error probability')
    args = parser.parse_args()
    if not 0. < args.alpha < 1.:
        parser.error('alpha must lie between zero and one')
    self_test()
    for name in ('R', 'H'):
        assert special_ids(args.tokens/f"{name}0/tokenizer.json")==special_ids(args.tokens/f"{name}1/tokenizer.json")
        audit(name, args.data/f'{name}.npz', args.tokens/f'{name}0/tokenizer.json', args.alpha)


if __name__ == '__main__':
    main()
