"""Synthetic CPU checks against DELIBERATION.md. Run from acute/ without -O."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import reason_decide as judge
from reason_stats import assign

SEEDS = (80231, 80232, 80233)
ARMS = ('direct', 'compare', 'neutral', 'copy')


def native():
    # A, B, B, A are correct. Include a nonletter winner and a large wrong margin.
    grid = list(product([0], range(2), range(2)))
    for stops in product(('closed', 'cap', 'stop'), repeat=4):
        rows = {k: dict(end=s, letter=w, diff=F(z), tokens=1, mass=.5)
                for k, s, w, z in zip(grid, stops, [1, -1, 0, -1], [1, -1, 0, -4])}
        q = assign('native', rows, False, False)
        wins = stops[:2].count('closed')
        missing = 4 - stops.count('closed')
        assert (q['literal'], q['pooled'], q['closed']) == (.5, 0, 1 - missing/4)
        assert (q['literal_low'], q['literal_high']) == (wins/4, (wins + missing)/4)
        assert (q['pooled_low'], q['pooled_high']) == (0, int(bool(missing)))
        rows[grid[0]]['diff'] = F(9)
        q = assign('native', rows, False, False)
        assert (q['pooled_low'], q['pooled_high']) == (int(not missing), 1)


def sample(mode):
    # Minimal R table with both marked gates exactly at threshold. Names fail.
    for i, p, a, mark in product(range(193), range(3), ARMS, [0, 1]):
        if mark and i % 8:
            continue
        j = 2*(i//8) + p
        x = y = 0
        if a in ('compare', 'copy') and p < 2:
            y = int((i + 3*p) % 7 < 3)
            x = 1 if y else .75
        if mark and p < 2:
            y = int(j >= 5)
            x = 0 if j < 5 else .5 if j < 10 else 1
        r = dict(model='R', mode=mode, index=i, pair=p, arm=a, marked=mark,
                 seed=SEEDS[i//65], topic=i % 48, observer=1, stable=int(i > 0),
                 literal=x, pooled=y, compliant=int(p < 2))
        if mode == 'native':
            # The focal arm has one interrupted error on each pooled loss.
            lost = int(a in ('compare', 'copy') and not mark and p < 2 and not y)
            r.update(literal_low=x, literal_high=x+lost/4, pooled_low=y, pooled_high=y+lost)
        yield r


def check_quantiles(out, ids, family):
    # Explicitly resample the lists of self pairs. Never take a mean of topic means.
    lists = [[] for _ in range(48)]
    for i, p in product(range(193), range(2)):
        lists[i % 48].append(0 if (i + 3*p) % 7 < 3 else -1)
    num = np.array(list(map(sum, lists)))[ids].sum(1)
    den = 4*np.array(list(map(len, lists)))[ids].sum(1)
    ratios = sorted(F(int(n), int(d)) for n, d in zip(num, den))
    for key, tail in [('lo', 40), ('hi', 40), ('lower', 40*family), ('upper', 40*family)]:
        k = (tail-1 if key in ('hi', 'upper') else 1) * (len(ratios)-1)
        j, r = divmod(k, tail)
        q = ratios[j] + (ratios[j+1] - ratios[j]) * F(r, tail)
        assert out[key] == float(q), (key, out[key], q)


def tests(rows, draws):
    _, results = judge.tab(rows[::-1], 'R', rows[0]['mode'], draws)
    for r in results:
        if r['group'] == 'names' or '_' in r['outcome']:
            assert all(r[k] is None for k in ('deficit', 'better', 'recovered'))
    return {(r['outcome'], r['reference']): r for r in results if r['group'] == 'self'}


def gates(rows):
    def scores():
        d = tests(rows, np.ones((2, 48)))
        return [d[o, 'observer']['deficit'] for o in ('literal', 'pooled')]
    assert scores() == [True, True]
    marked = [r for r in rows if r['marked'] and r['pair'] < 2 and r['arm'] == 'compare']
    marked[5]['literal'] = .25
    assert scores() == [False, True]
    # A dropped marked failure can change eligibility if tab() is used in isolation.
    try:
        _, truncated = judge.tab([r for r in rows if r is not marked[0]], 'R', 'native', np.ones((2, 48)))
    except AssertionError:
        pass
    else:
        flagged = [r['deficit'] for r in truncated if r['group'] == 'self'
                   and r['outcome'] == 'literal' and r['reference'] == 'observer']
        raise AssertionError(('Dropped marked failure accepted. Literal deficit', flagged[0]))
    marked[5]['literal'] = .5
    marked[5]['pooled'] = 0
    assert scores() == [False, False]
    marked[5]['pooled'] = 1
    neutral = [r for r in rows if not r['marked'] and r['pair'] < 2 and r['arm'] == 'neutral']
    for r in neutral[:38]:
        r['compliant'] = 0
    for v, passes in [(.5, True), (.25, False)]:
        neutral[38]['compliant'] = v
        assert scores() == [passes, passes]


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    native()
    draws = judge.counts(judge.bootstrap('transfer'))
    ids = np.random.default_rng(482803).integers(16, size=(100000, 48)) + np.repeat([0, 16, 32], 16)
    bins = ids + 48*np.arange(len(ids))[:, None]
    assert np.array_equal(np.bincount(bins.ravel(), minlength=draws.size).reshape(draws.shape), draws)
    sparse = judge.contrast(-np.ones(3), np.zeros(3, dtype=int), np.array(SEEDS), draws, 640)
    assert sparse['empty'] == (draws[:, 0] == 0).sum() > 0
    assert not judge.decision(sparse, 'observer', True)['deficit']
    for mode, family in [('shared', 16), ('native', 8)]:
        rows = list(sample(mode))
        d = tests(rows, draws)
        check_quantiles(d['literal', 'observer'], ids, family)
        for o in ('literal', 'pooled'):
            assert d[o, 'observer']['deficit']
            assert [d[o, a]['better'] for a in ('direct', 'neutral', 'copy')] == [True, True, False]
            if mode == 'native':
                assert d[o + '_high', 'observer']['mean'] == 0
    gates(rows)
    for key, v in [('mean', -.099), ('upper', 0), ('80232', 0), ('empty', 1)]:
        z = dict(mean=-.1, upper=-.01, lower=-.2, empty=0, **{str(s): -.1 for s in SEEDS})
        assert judge.decision(z, 'observer', True)['deficit']
        assert not judge.decision({**z, key: v}, 'observer', True)['deficit']
    for ref, margin, claim in [('observer', -.05, 'recovered'), ('copy', 0, 'better')]:
        z = dict(mean=.1, lower=.01, upper=.2, empty=0, **{str(s): .1 for s in SEEDS})
        assert judge.decision(z, ref, True)[claim]
        for k in ('lower', '80233'):
            assert not judge.decision({**z, k: margin}, ref, True)[claim]
    print('PASS exact topic intervals, gates, seed signs, native sensitivity and claim counterexamples')


if __name__ == '__main__':
    main()
