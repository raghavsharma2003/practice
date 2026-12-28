"""Hand-constructed decisions and exhaustive small confidence tables."""
import itertools
from score import describe, pair_score


def tests():
    assert describe([1, 1, 1, 1], 0)[0:3] == (0, .25, 0)
    assert describe([2, 1, 3, 1], 1)[0] == 1
    # Same band with different probabilities forces the band-only rule to tie.
    a = (1, .51, .1, 1.)
    b = (0, .58, .2, .9)
    c = (0, .85, .7, .6)
    d = (1, .83, .6, .7)
    s = pair_score([(a, b), (c, d), (a, d), (c, b)])
    assert s['band_oracle'] == 2 and s['perfect'] == 3
    assert s['corrected'] == dict(coin=2, low_top=3, low_margin=3,
                                   high_entropy=3, always_altered=2)
    assert not s['eligible']
    # Brute force all policies on three ordered band values for two-pair tables.
    z = [(e, p, p, 1-p) for e, p in itertools.product((0, 1), (.44, .63, .79))]
    keys = [(4, 6), (4, 7), (6, 7)]
    for w, x, y, v in itertools.product(z, repeat=4):
        table = [(w, x), (y, v)]
        def value(bits):
            total = 0
            for left, right in table:
                lo, hi = sorted((left, right), key=lambda r: r[1])
                i, j = int(lo[1]*10), int(hi[1]*10)
                total += (lo[0]+hi[0])/2 if i == j else (lo, hi)[bits[keys.index((i,j))]][0]
            return total
        best = max(value(bits) for bits in itertools.product((0, 1), repeat=3))
        assert pair_score(table)['band_oracle'] == best
    # Two rescues and three harms, equal confidence. Also test equality at the margin.
    wrong = (1, *b[1:])
    rows = [(wrong, b)]*2 + [(b, wrong)]*3 + [(b, b)]*35
    assert pair_score(rows)['eligible'] and not pair_score(rows + [(b, b)])['eligible']


if __name__ == '__main__':
    tests()
    print('Scorer fixtures and all small policies agree.')
