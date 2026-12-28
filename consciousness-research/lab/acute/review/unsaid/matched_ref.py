"""Exact synthetic check of the matched sampling bounds at 63dd918."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
from math import isqrt, prod

D = 81
LAWS = ((1, 16, 64), (9, 36, 36), (16, 1, 64),
        (64, 16, 1), (0, 0, 81), (81, 0, 0))
EPS = F(1, 10**8)


def actions(menu):
    return menu + tuple((q, p) for p, q in menu)


def optimum(menu, k):
    # Joint likelihood numerators retain the posterior odds at each history.
    choices = actions(menu)

    def solve(a, b, left):
        if not left:
            return max(a, b)
        return max(sum(solve(a*x, b*y, left-1) for x, y in zip(p, q))
                   for p, q in choices)

    return F(solve(1, 1, k), 2 * D**k)


def fixed(menu):
    # Best precommitted triple of queries and slots, with Bayes decoding.
    def mass(triple):
        return sum(max(prod(x for x, y in path), prod(y for x, y in path))
                   for path in product(*(zip(p, q) for p, q in triple)))

    return F(max(map(mass, product(actions(menu), repeat=3))), 2 * D**3)


def distances(query):
    p, q = query
    tv = F(sum(abs(x-y) for x, y in zip(p, q)), 2*D)
    h2 = 1 - F(sum(isqrt(x*y) for x, y in zip(p, q)), D)
    # Enumerate one draw including a fair slot coin and a fair tie coin.
    for world in (0, 1):
        votes = 0
        for slot in actions((query,)):
            for pair in zip(*slot):
                for tie in (0, 1):
                    guess = tie if pair[0] == pair[1] else int(pair[1] > pair[0])
                    if guess == world:
                        votes += pair[world]
        assert F(votes, 4*D) == (1+tv)/2
    return tv, h2


def lower(t, h):
    p = (1+t)/2
    return max(3*p**2 - 2*p**3, 1 - (1-h)**3/2)


def exceeds_upper(score, t, h):
    # Compare exactly against both upper bounds without evaluating a radical.
    z = 2*score - 1
    assert z >= 0
    return z > 1-(1-t)**3 or z*z > 1-(1-h)**6


def check(menu, stats):
    t, h = map(max, zip(*(stats[q] for q in menu)))
    exact = optimum(menu, 3)
    assert optimum(menu, 1) == (1+t)/2
    assert lower(t, h) <= exact and not exceeds_upper(exact, t, h)
    lo = lower(max(F(0), t-EPS), max(F(0), h-EPS))
    hi = min(F(1), t+EPS), min(F(1), h+EPS)
    assert lo <= exact and not exceeds_upper(exact, *hi)
    return t, exact, lo, hi


def main():
    assert all(sum(p) == D and all(isqrt(x)**2 == x for x in p) for p in LAWS)
    stats = {q: distances(q) for q in combinations_with_replacement(LAWS, 2)}
    raw = [check((q,), stats) for q in stats]
    reports = [check(m, stats) for m in combinations(stats, 2)]
    certified = set()
    reversed_sign = set()
    for (t, a, la, ua), (s, b, lb, ub) in product(raw, reports):
        if exceeds_upper(la, *ub):
            assert a > b
            certified.add(1)
        if exceeds_upper(lb, *ua):
            assert b > a
            certified.add(-1)
        if (t-s)*(a-b) < 0:
            reversed_sign.add(1 if a > b else -1)
    assert certified == reversed_sign == {-1, 1}

    p, q, r = LAWS[:3]
    single, both = ((p, q),), ((p, q), (p, r))
    assert stats[p, q][0] > stats[p, r][0] and stats[p, q][1] < stats[p, r][1]
    for m in (single, both):
        assert optimum(m, 3) > fixed(m)
    assert optimum(both, 3) > max(optimum((u,), 3) for u in both)
    print(len(raw)*len(reports), "synthetic comparisons passed")


if __name__ == "__main__":
    main()
