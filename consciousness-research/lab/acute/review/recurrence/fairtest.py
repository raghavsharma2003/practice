"""Hand-derived synthetic checks. Run python review/recurrence/fairtest.py."""
from copy import deepcopy
from fractions import Fraction as Q

from faircheck import check


def case(rows, weights, *, forward=0, reverse=0, unknown=0, merge=0,
         expected=None, radius=None, bounds=lambda h: (1, 1)):
    edges = {(i, q): j for i, row in enumerate(rows) for q, j in enumerate(row)}
    info = dict(forward=str(forward), reverse=str(reverse), unknown=str(unknown),
                merge=str(merge), survive=str(1 - merge - unknown),
                net=str(forward - reverse - unknown), radius=radius,
                expected=None if expected is None else str(expected),
                separation={str(h): list(map(str, bounds(h))) for h in (1, 4, 8, 16, 64)})
    return (0 if rows else -1), edges, weights, info


def cases():
    yield case([], {}, merge=1, expected=1, radius=0, bounds=lambda h: (0, 0))
    yield case([(1, -1), (-1, -1)], {}, merge=1, expected=Q(5, 2), radius=1,
               bounds=lambda h: (int(h == 1),) * 2)
    # Merger on hop 2 or 6. The most distant vertex is one step past the root.
    yield case([(-1, 1), (2, 2), (3, 3), (4, 4), (-1, -1)], {},
               merge=1, expected=4, radius=4,
               bounds=lambda h: (Q(1) if h == 1 else Q(h < 6, 2),) * 2)
    # A repeatable positive cycle has zero chance of continuing forever.
    yield case([(0, -1)], {(0, 0): 1}, merge=1, expected=3, radius=1,
               bounds=lambda h: (Q(1, 2**(h-1)),) * 2)
    # A frontier hit at hop 4 can first merge at hop 5.
    yield case([(1, 1), (2, 2), (-2, -2)], {}, unknown=1,
               bounds=lambda h: (int(h <= 4), 1))
    # No complete guarantee if every state has a path both to merger and to
    # unknown. This graph also distinguishes expected time to either terminal
    # from expected time to merger.
    yield case([(-1, -2)], {}, unknown=Q(1, 2), merge=Q(1, 2),
               bounds=lambda h: (1, 1) if h == 1 else (0, Q(1, 2)))
    # Periodic classes at the exact thresholds. Parallel edges differ in reward.
    for s in (1, -1):
        yield case([(1, 1), (0, 0)], {(0, 0): s, (0, 1): s, (1, 0): s, (1, 1): -s},
                   forward=int(s == 1), reverse=int(s == -1))
        # State 1 has stationary mass 1/3. Uniform weighting would give 1/2.
        yield case([(0, 1), (0, 0)], {(0, 0): 0, (0, 1): 0, (1, 0): s, (1, 1): s})

    # Reset after a failed attempt (probability 1/4 after two coin tosses).
    # Terminal hits first occur at hop 4 and can recur every two hops.
    def accumulated(h):
        attempts = max(0, (h - 2) // 2)
        return (1 - Q(1, 4)**attempts) / 6

    yield case([(1, 2), (0, 3), (4, 5), (6, -2), (7, -1), (8, 8),
                (6, 6), (7, 7), (8, 8)],
               {(0, 0): 1, (1, 0): 1, (6, 0): 1, (6, 1): 1,
                (7, 0): -1, (7, 1): -1, (8, 0): 1, (8, 1): -1},
               forward=Q(1, 6), reverse=Q(1, 6), merge=Q(1, 6), unknown=Q(1, 6),
               bounds=lambda h: (1 - accumulated(h) - accumulated(h-1),
                                 1 - accumulated(h)))

    # A run of 40 heads. By hop 64 at most one run of length >= 40 can
    # begin. It can start immediately or after a tail in 23 possible places.
    rows = [(0, i+1) for i in range(39)]
    weights = {(i, q): 1-q for i in range(40) for q in (0, 1)}
    del weights[39, 1]
    yield case(rows + [(0, -1)], weights, merge=1, radius=40, expected=2**41-1,
               bounds=lambda h: (1 - Q(h-39, 2**41),) * 2 if h >= 41 else (1, 1))
    # Every vertex except the last pays 1/2. The difference from 1/2 is
    # positive and smaller than 1e-12. Classification must precede rounding.
    yield case(rows + [(0, 0)], {**weights, (39, 0): 0, (39, 1): 0})


if __name__ == '__main__':
    for start, edges, weights, info in cases():
        check(start, edges, weights, info)
        # Each claimed statistic must actually be checked.
        for key in info:
            bad = deepcopy(info)
            if key == 'separation':
                bad[key]['64'][0] = str(1 - int(bad[key]['64'][0] == '1'))
            elif key == 'radius':
                bad[key] = 0 if info[key] is None else info[key] + 1
            else:
                bad[key] = '1' if info[key] in (None, '0') else '0'
            try:
                check(start, edges, weights, bad)
            except AssertionError:
                continue
            raise AssertionError(('corrupt field accepted', key))
    print('Synthetic fair-choice checks passed.')
