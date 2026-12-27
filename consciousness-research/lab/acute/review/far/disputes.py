#!/usr/bin/env python3
"""Independent FAR adverse-history audit. Run from acute/ with Python 3 and NumPy.

--test uses only artificial displays. A model argument loads the local inputs
through review/far/referee.py. No project score code or score tables are read.
Output is JSON, with the input reader's packet hashes sent to standard error.
"""
import argparse
import contextlib
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

DRAWS = 100_000
COV_SCALE = 10**10
MARGIN = Fraction(1, 10**8)


@dataclass
class Design:
    # f[i] / denominator is the stored prediction less a common translation.
    f: list[int]
    denominator: int
    base: np.ndarray       # paired self minus named counts if all disputed displays are 0
    delta: np.ndarray      # mask by disputed display, for the point calculation only
    events: np.ndarray     # (disputed display, mask, topic, net signed count), sorted


def design(prediction, words, votes):
    """Use one bit per distinct string with exactly one H vote, even if it cancels."""
    ratios = [float(x).as_integer_ratio() for x in prediction]
    den = max(b for _, b in ratios)  # all denominators are powers of two
    f = [a * (den // b) for a, b in ratios]
    f = [v - f[0] for v in f]
    n = len(f)
    assert n == len(words) and n >= 2
    t, rest = divmod(len(words[0]), 4)
    assert t and not rest
    base = np.zeros((n, t), dtype=np.int32)
    ids = {}
    changes = {}
    for i, row in enumerate(words):
        assert len(row) == t * 4
        for j, word in enumerate(row):
            lab = votes[word]
            assert len(lab) == 2 and set(lab) <= set('ADHU')
            a, b = lab
            s = 1 if j % 2 == 0 else -1
            if a == b == 'H':
                base[i, j // 4] += s
            elif 'H' in (a, b):
                key = (ids.setdefault(word, len(ids)), i, j // 4)
                changes[key] = changes.get(key, 0) + s
    events = sorted((*key, count) for key, count in changes.items() if count)
    delta = np.zeros((n, len(ids)), dtype=np.int32)
    for bit, i, _, count in events:
        delta[i, bit] += count
    return Design(f, den, base, delta, np.array(events, dtype=np.int32).reshape(-1, 4))


def over_sqrt(num, sq):
    """Display value only. Keep the sign and both integer arguments for decisions."""
    if not sq:
        return None
    with localcontext() as ctx:
        ctx.prec = 40
        return float(Decimal(num) / Decimal(sq).sqrt())


def point(d):
    """Exact affine minimum and smallest signed projection along the unit forecast."""
    n = len(d.f)
    xf = [n*v - sum(d.f) for v in d.f]
    xx = sum(v*v for v in xf)
    ys = d.base.sum(axis=1).tolist()
    dy = d.delta.tolist()
    # f0 is the numerator of the fixed-mean centered response, in units of 1/n.
    f0 = [n*v - sum(ys) for v in ys]
    yy = sum(v*v for v in f0)
    lo = [a + n*sum(min(t, 0) for t in row) for a, row in zip(f0, dy)]
    hi = [a + n*sum(max(t, 0) for t in row) for a, row in zip(f0, dy)]
    # Projection is (p0 + sum_j pj b_j) / sqrt(xx), since sum(xf)=0.
    p0 = sum(x*y for x, y in zip(xf, ys))
    pmin = p0
    # Squared-norm chord at zero is the true square plus the interpolation gap.
    chord = sum(a*a + (a-l)*(u-a) for a, l, u in zip(f0, lo, hi))
    # Multiply the affine expression by 25 n^2 xx.
    scale = 25*n*n*xx
    score = 25*n*n*p0*p0 - 4*xx*chord
    for col in zip(*dy):
        pj = sum(x*c for x, c in zip(xf, col))
        pmin += min(0, pj)
        sj = n * sum((l+u)*c for l, u, c in zip(lo, hi, col))
        score += min(0, 50*n*n*p0*pj - 4*xx*sj)
    cert = Fraction(score, scale) if scale else None
    cert_ok = cert is not None and cert > MARGIN
    r_ok = p0 > 0 and 25*n*n*p0*p0 >= 4*xx*yy
    return dict(
        active=d.delta.shape[1],
        point_bits=int(np.any(d.delta, axis=0).sum()),
        topic_bits=len(set(d.events[:, 0].tolist())),
        r=over_sqrt(n*p0, xx*yy), r_ge_040=r_ok,
        baseline_projection=over_sqrt(p0, xx),
        minimum_projection=over_sqrt(pmin, xx),
        minimum_projection_exact=dict(numerator=str(pmin), sqrt_of=str(xx)) if xx else None,
        positive_minimum_projection=pmin > 0,
        certificate=float(cert) if cert is not None else None,
        certificate_exact=str(cert) if cert is not None else None,
        certificate_gt_1e_8=cert_ok,
        adverse_point_pass=pmin > 0 and cert_ok and r_ok,
    )


class Sampling:
    """Exact covariance minima. Big integers are Python ints throughout forecasting.

    All fixed-width work involves just multiplicities and response counts.
    The maximum absolute weighted count here is 2 * 48 = 96. Event values
    and mask identifiers are small int32s. No predictor is multiplied in int32.
    """
    def __init__(self, d):
        self.d = d
        self.n, self.t = d.base.shape
        assert self.n <= 64 and self.t <= 48
        self.pred = np.array(d.f, dtype=object)[:, None]  # CPython ints, full precision
        self.all_topics = d.base.sum(axis=1, dtype=np.int32)[:, None]
        # Each numerator is measured in units of 1 / (n * denominator).
        self.unit_den = self.n * d.denominator
        self.cutoff = self.unit_den // COV_SCALE
        if len(d.events):
            bit, mask, self.topic, self.change = d.events.T
            # Coalesce by (display,mask) only after applying topic multiplicities.
            start = (bit[1:] != bit[:-1]) | (mask[1:] != mask[:-1])
            self.by_mask = np.r_[0, np.flatnonzero(start) + 1]
            self.mask = mask[self.by_mask]
            self.by_bit = np.r_[0, np.flatnonzero(np.diff(bit[self.by_mask])) + 1]
            self.full_change = np.add.reduceat(
                self.change, self.by_mask, dtype=np.int32)[:, None]

    def minima(self, masks, topics):
        """Inputs have shape (distinct possible indices, resamples) and count draws."""
        # For each resample i's coefficient is m_i (n f_i - sum_k m_k f_k).
        # The common scale n * denominator is positive even for constant forecasts.
        w = masks * (self.n*self.pred - (masks*self.pred).sum(axis=0))
        assert type(w[0, 0]) is int
        mask_min = (self.all_topics*w).sum(axis=0)
        joint_min = ((self.d.base @ topics)*w).sum(axis=0)
        if len(self.d.events):
            changes = topics[self.topic] * self.change[:, None]
            joint_change = np.add.reduceat(changes, self.by_mask, axis=0, dtype=np.int32)
            weights = w[self.mask]
            for val, dc in ((mask_min, self.full_change), (joint_min, joint_change)):
                # Sum a string's contributions over ALL occurrences before minimizing.
                change_by_bit = np.add.reduceat(weights*dc, self.by_bit, axis=0)
                val += np.minimum(change_by_bit, 0).sum(axis=0)
        assert type(mask_min[0]) is int and type(joint_min[0]) is int
        return mask_min, joint_min


def histogram(indices, width):
    # Each column holds one resample, with repeated indices retained as counts.
    k = len(indices)
    codes = indices + width*np.arange(k)[:, None]
    return np.bincount(codes.ravel(), minlength=k*width).reshape(k, width).T.astype(
        np.int32, order='C')


def draws(n, batch):
    masks = np.random.default_rng(6845321)
    topics = np.random.default_rng(482803)
    offsets = np.repeat([0, 16, 32], 16)
    for start in range(0, n, batch):
        k = min(batch, n-start)
        yield (histogram(masks.integers(64, size=(k, 64)), 64),
               histogram(topics.integers(16, size=(k, 48)) + offsets, 48))


def bootstrap(d, n=DRAWS, batch=512):
    assert d.base.shape == (64, 48) and n > 0 and batch > 0
    s = Sampling(d)
    # Keep the number of simultaneously expanded events modest even on dense data.
    batch = min(batch, 1024, max(1, 2**20 // max(1, len(d.events))))
    mask_bad = joint_bad = 0
    for masks, topics in draws(n, batch):
        a, b = s.minima(masks, topics)
        mask_bad += int(np.count_nonzero(a <= s.cutoff))
        joint_bad += int(np.count_nonzero(b <= s.cutoff))
    out = dict(draws=n, adverse_mask_count=mask_bad, adverse_joint_count=joint_bad)
    if n == DRAWS:
        out.update(adverse_mask_pass=mask_bad <= 624, adverse_joint_pass=joint_bad <= 624)
    return out


def audit(args):
    # Only import the reader when auditing actual data. Keep the repository read-only.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path.cwd() / 'review' / 'far'))
    import referee
    m = args.model
    pred = referee.forecasts(m, args.predict)
    data = referee.tapes(m, args.answers)
    with contextlib.redirect_stdout(sys.stderr):
        votes = referee.packets(m, data, args.packets, args.votes or Path('review/far')/m)
    out = {}
    for group in ('sign', 'sparse'):
        rows = [[rec[0] for rec in data[group, k]] for k in range(112001, 112065)]
        d = design(pred[group][0], rows, votes)
        out[group] = point(d) | bootstrap(d, args.n, args.batch)
        if args.n == DRAWS:
            a = out[group]
            a['adverse_pass'] = (a['adverse_point_pass'] and a['adverse_mask_pass']
                                 and a['adverse_joint_pass'])
    print(json.dumps({m: out}, indent=2, allow_nan=False))


# ---- Artificial oracles below. No project files or ordinary reader involved. ----
def oracle(pred, words, votes, mi, ti):
    """Compare exact results against literal expansion of every assignment and draw."""
    n = len(pred)
    t = len(words[0]) // 4
    d = design(pred, words, votes)
    bit_names = sorted({w for row in words for w in row if votes[w].count('H') == 1})
    assert len(bit_names) <= 8
    alternatives = []
    for bits in product((0, 1), repeat=len(bit_names)):
        flags = {w: int(pair.count('H') == 2) for w, pair in votes.items()}
        flags.update(zip(bit_names, bits))
        alternatives.append([[
            flags[a] + flags[c] - flags[b] - flags[e]
            for a, b, c, e in zip(*[row[i::4] for i in range(4)])] for row in words])
    x = list(map(Fraction, pred))
    xbar = sum(x)/n
    sqnorm = sum((v-xbar)**2 for v in x)
    ys = [[sum(r) for r in resolution] for resolution in alternatives]
    ybar = Fraction(sum(ys[0]), n)
    projs = [sum((v-xbar)*z for v, z in zip(x, y)) for y in ys]
    p = point(d)
    assert p['active'] == len(bit_names)
    if sqnorm:
        def same_projection(value, exact):
            assert (value > 0) == (exact > 0) and (value < 0) == (exact < 0)
            assert math.isclose(value**2, float(exact**2 / sqnorm), abs_tol=1e-15, rel_tol=2e-14)
        same_projection(p['minimum_projection'], min(projs))
        same_projection(p['baseline_projection'], projs[0])
        exact = p['minimum_projection_exact']
        assert Fraction(int(exact['numerator'])**2, int(exact['sqrt_of'])) == min(projs)**2/sqnorm
        assert p['positive_minimum_projection'] == (min(projs) > 0)
        l = [min(vals)-ybar for vals in zip(*ys)]
        u = [max(vals)-ybar for vals in zip(*ys)]
        def bound(q, y):
            chord = sum((a+b)*(z-ybar)-a*b for a, b, z in zip(l, u, y))
            return (2*projs[0]*q - projs[0]**2) / sqnorm - Fraction(4, 25)*chord
        cert = min(bound(q, y) for q, y in zip(projs, ys))
        assert Fraction(p['certificate_exact']) == cert
        assert p['certificate_gt_1e_8'] == (cert > Fraction(1, 100_000_000))
        def positive_at_target(q, y):
            ysum = sum(y)
            return q > 0 and q*q >= Fraction(4, 25)*sqnorm*(sum(v*v for v in y)-Fraction(ysum*ysum,n))
        assert p['r_ge_040'] == positive_at_target(projs[0], ys[0])
        if p['adverse_point_pass']:
            assert all(positive_at_target(q, y) for q, y in zip(projs, ys))
    else:
        assert p['certificate'] is None and not p['adverse_point_pass']
    s = Sampling(d)
    val = s.minima(histogram(mi, n), histogram(ti, t))
    counts = [0, 0]
    for a, masks in enumerate(mi.tolist()):
        local = [x[i] for i in masks]
        for j, topics in enumerate((list(range(t)), ti[a].tolist())):
            def direct(Y):
                y = [sum(Y[i][b] for b in topics) for i in masks]
                return sum(v*w for v, w in zip(local, y)) - sum(local)*sum(y)/n
            correct = min(map(direct, alternatives))
            assert Fraction(val[j][a], s.unit_den) == correct
            assert (val[j][a] <= s.cutoff) == (correct <= Fraction(1, 10**10))
            counts[j] += int(correct <= Fraction(1, 10**10))
    return p | dict(oracle_mask_count=counts[0], oracle_joint_count=counts[1])


def selftest():
    rng = np.random.default_rng(77243)
    v = {'yes': ('H', 'H'), 'no': ('U', 'A'), 'z': ('D', 'D'),
         'a': ('H', 'D'), 'b': ('U', 'H'), 'c': ('H', 'A'), 'd': ('A', 'H')}
    def verify(pred, rows):
        n, t = len(pred), len(rows[0]) // 4
        m = rng.integers(n, size=(13, n))
        j = rng.integers(t, size=(13, t))
        m[0] = np.arange(n)
        j[0] = np.arange(t)
        m[1] = 0   # zero forecast variance
        j[2] = 0
        return oracle(pred, rows, v, m, j)
    for i in range(32):
        n, t = int(rng.integers(2, 11)), int(rng.integers(1, 8))
        rows = rng.choice(list(v), size=(n, 4*t)).tolist()
        pred = rng.normal(size=n).tolist()
        if i % 5 == 0:
            pred = [1.0]*n
        elif i % 5 == 1:
            pred[:2] = [math.nextafter(0., 1.), sys.float_info.max]
        elif i % 5 == 2:
            pred = [1024. + (k%3)*math.ulp(1024.) for k in range(n)]
        verify(pred, rows)
    def make_count(y, t):
        return [val for j in range(2*t) for val in
                ('yes' if j < y else 'no', 'yes' if j < -y else 'no')]
    # At exactly r=.4, ordinary point passes but strict positive margin does not.
    p = verify([1, -1] + [0]*6, [make_count(y, 2) for y in (2, -2, 4, -4, 2, -2, 1, -1)])
    assert p['r_ge_040'] and p['certificate_exact'] == '0' and not p['adverse_point_pass']
    p = verify([0, 1, 2], [['yes', 'no', 'no', 'no']]*3)
    assert p['r'] is None and not p['positive_minimum_projection']
    # Same disputed display in opposite roles and different topics cancels
    # in the point estimate. Allowing two independent bits would erase the gap.
    words = [make_count(y, 2) for y in (0, 1)]
    words[0][0] = words[0][5] = 'a'
    p = verify([0, 1], words)
    assert p['point_bits'] == 0 and p['topic_bits'] == 1 and p['adverse_point_pass']
    # Same bit on two masks also cancels in the projection despite nonzero rows.
    words = [make_count(y, 2) for y in (0, 3)]
    for row in words:
        row[6] = 'c'
    p = verify([1., 3.], words)
    assert p['minimum_projection'] == p['baseline_projection'] > 0
    # Exact rational boundary. The stored 1e-10 binary float is just above it.
    for u, bad in [(math.nextafter(1e-10, 0.), True), (1e-10, False)]:
        d = design([0., 2*u], [make_count(y, 1) for y in (0, 1)], v)
        s = Sampling(d)
        val, _ = s.minima(np.ones((2, 1), np.int32), np.ones((1, 1), np.int32))
        assert (val[0] <= s.cutoff) == bad
    # Check both random streams across odd batch and stratum boundaries.
    m = np.random.default_rng(6845321).integers(64, size=(73, 64))
    j = np.random.default_rng(482803).integers(16, size=(73, 48)) + np.arange(48)//16*16
    for blocks, rows, total in zip(zip(*draws(73, 7)), [m, j], [64, 48]):
        want = np.stack([np.bincount(r, minlength=total) for r in rows])
        assert np.array_equal(np.hstack(blocks).T, want)
    # Complete layout, all eight recodings, many uses of each disputed string.
    mixed = np.random.default_rng(108107)
    rows = mixed.choice(['yes', 'no', 'a', 'b', 'c'], p=[.49, .49, .01, .005, .005],
                        size=(64, 192)).tolist()
    pred = mixed.normal(size=64).tolist()
    ref = oracle(pred, rows, v, m, j)
    got = bootstrap(design(pred, rows, v), 73, batch=7)
    assert got['adverse_mask_count'] == ref['oracle_mask_count']
    assert got['adverse_joint_count'] == ref['oracle_joint_count']
    assert 0 < got['adverse_mask_count'] < got['adverse_joint_count'] < 73
    # Public one-ulp stress example. Include all 100,000 paired resamples.
    pred = [math.nextafter(1024., math.inf)]*16 + [1024.]*48
    rows = [make_count(95, 48)]*16 + [['yes', 'no', 'a', 'no']*48]*48
    d = design(pred, rows, v)
    p = point(d)
    assert p['r'] == 1 and p['minimum_projection'] < 0 and not p['adverse_point_pass']
    r = bootstrap(d)
    assert r['adverse_mask_count'] == r['adverse_joint_count'] == DRAWS
    # A strong passing case verifies sign conventions for both panels.
    d = design(list(range(64)), [make_count(i, 48) for i in range(64)], v)
    assert point(d)['adverse_point_pass']
    r = bootstrap(d, 307, batch=41)
    assert r['adverse_mask_count'] == r['adverse_joint_count'] == 0
    print('PASS exhaustive artificial recodings, exact thresholds, RNG streams, '
          'constant and shared-label cases, one-ulp failure (100000 / 100000 in each panel)')


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', nargs='?', choices=('H', 'R'))
    p.add_argument('--test', action='store_true')
    p.add_argument('--predict', type=Path, default=Path('outputs/far_predict'))
    p.add_argument('--answers', type=Path, default=Path('outputs/far'))
    p.add_argument('--packets', type=Path)
    p.add_argument('--votes', type=Path)
    p.add_argument('--n', type=int, default=DRAWS)
    p.add_argument('--batch', type=int, default=512)
    args = p.parse_args()
    if args.test == bool(args.model):
        p.error('give exactly one of --test or a model')
    if args.test:
        selftest()
    else:
        audit(args)


if __name__ == '__main__':
    main()
