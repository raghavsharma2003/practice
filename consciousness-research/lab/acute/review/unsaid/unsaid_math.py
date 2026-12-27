#!/usr/bin/env python3
"""Independent synthetic checks for UNSAID. Uses only the Python standard library."""
from decimal import Decimal, getcontext
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from random import Random

getcontext().prec = 70
D = Decimal
TOL = D("1e-60")


def actions(menu):
    """Each instruction has two possible source distributions in integer units."""
    return tuple((p, q) for pair in menu for p, q in (pair, pair[::-1]))


def upper(menu, k):
    """Evaluate the proposed bound from the original instruction distributions."""
    tv, affinity = [], []
    for p, q in menu:
        total = D(sum(p))
        assert total == sum(q) and total > 0
        tv.append(sum(abs(x - y) for x, y in zip(p, q)) / (2 * total))
        affinity.append(sum(D(x * y).sqrt() for x, y in zip(p, q)) / total)
    overlap = (1 - max(tv)) ** k
    root = max(D(0), 1 - min(affinity) ** (2 * k)).sqrt()
    return (1 + min(1 - overlap, root)) / 2


def exact(menu, k, prior=(1, 1), adaptive=True):
    """Maximize correct mass over all finite reply histories using integers."""
    queries = actions(menu)
    n = sum(queries[0][0])
    for p, q in queries:
        assert len(p) == len(q) and min(*p, *q) >= 0
        assert sum(p) == sum(q) == n and n > 0

    @lru_cache(None)
    def best(left, a, b):
        if not left:
            return max(a, b)
        return max(sum(best(left - 1, a * x, b * y) for x, y in zip(p, q))
                   for p, q in queries)

    def fixed(seq, a, b):
        if not seq:
            return max(a, b)
        p, q = seq[0]
        return sum(fixed(seq[1:], a * x, b * y) for x, y in zip(p, q))

    wins = (best(k, *prior) if adaptive else
            max(fixed(seq, *prior) for seq in product(queries, repeat=k)))
    return Fraction(wins, sum(prior) * n**k)


def verify(menu):
    previous = Fraction(1, 2)
    for k in (1, 2, 3):
        opt = exact(menu, k)
        u = upper(menu, k)
        value = D(opt.numerator) / opt.denominator
        assert previous <= opt and value <= u + TOL and u <= 1
        if k == 1:
            assert abs(value - u) < TOL
        previous = opt


def selection():
    # Three sources of word 0 and one of word 1. The smaller index always
    # gives word 0 for a selected pair. The independent swap restores fairness.
    winners = (0, 0, 0, 1)
    counts = {}
    for order in permutations(combinations(range(len(winners)), 2)):
        i, j = next((i, j) for i, j in order if winners[i] != winners[j])
        assert winners[i] == 0
        for first in (i, j):
            counts.setdefault((i, j), [0, 0])[winners[first]] += 1
    assert len(counts) == 3 and all(c == [240, 240] for c in counts.values())


def limits():
    # Even a single instruction benefits from choosing the next slot adaptively.
    binary = [((81, 19), (64, 36))]
    assert exact(binary, 3) == Fraction("0.6462765")
    assert exact(binary, 3, adaptive=False) == Fraction("0.634878")
    assert D(".66263") < upper(binary, 3) < D(".66264")

    # Reusing the TV-maximizing action for affinity can yield a false pass.
    split = [((5800, 4199, 1), (4200, 5799, 1)),
             ((8499, 1500, 1), (8499, 1, 1500))]
    assert upper(split[:1], 1) > upper(split[1:], 1)
    assert upper(split[:1], 3) < D(".65")
    assert exact(split, 3) == Fraction("0.69643923505")
    assert upper(split, 3) == D(".703648")

    # A rare letter event. Conditioning on either letter changes the experiment.
    rare = [((9900, 99, 1), (9900, 1, 99))]
    assert upper(rare, 3) < D(".515")
    assert exact([(rare[0][0][1:], rare[0][1][1:])], 1) == Fraction(99, 100)

    # Known pair identity matters. Swapped effects cancel in averaged laws.
    contrary = [((99, 1), (1, 99))]
    pooled = [(tuple(x + y for x, y in zip(p, q)),) * 2 for p, q in contrary]
    assert exact(contrary, 1) == exact([contrary[0][::-1]], 1) == Fraction(99, 100)
    assert upper(pooled, 3) == D(".5")

    # Identical unmarked responses have no power. A visible slot-linked
    # control fingerprint or a biased prior gives information for free.
    null = [((1, 1), (1, 1))]
    assert upper(null, 3) == D(".5") and exact(null, 3) == Fraction(1, 2)
    assert exact(null, 3, (9, 1)) == Fraction(9, 10)
    signatures = ((1,) * 20, (1,) * 19 + (0,))
    assert sum(map(sum, signatures)) / 40 == .975
    for first in (0, 1):
        visible = signatures[first]
        assert signatures.index(visible) == first

    # Fresh marginal draws alone are insufficient if the randomness is reused.
    # Each reply is fair given only the hidden assignment, yet the parity reveals it.
    for hidden in (0, 1):
        transcripts = [(r, r ^ hidden) for r in (0, 1)]
        assert all(sorted(column) == [0, 1] for column in zip(*transcripts))
        assert all((x ^ y) == hidden for x, y in transcripts)


if __name__ == "__main__":
    selection()
    limits()
    # Exhaust all two-instruction binary menus on the grid 0, 1/4, ..., 1.
    grid = [(i, 4 - i) for i in range(5)]
    for choices in product(grid, repeat=4):
        verify([choices[:2], choices[2:]])
    rng = Random(880211)
    for _ in range(128):
        def law():
            a, b = sorted((rng.randrange(101), rng.randrange(101)))
            return a, b - a, 100 - b
        verify([(law(), law()) for _ in range(3)])
    print("Passed 625 binary and 128 ternary menus, selection and boundary cases.")
