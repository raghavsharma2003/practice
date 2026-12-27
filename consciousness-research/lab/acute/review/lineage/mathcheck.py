"""Exact small-state oracle for LINEAGE.md. Run with python3 mathcheck.py.

A kernel row gives integer masses of full replies. Reply 3 is a different
post-stop suffix of reply 0, so both give visible memory 0. The two seeds
start at 0 and 1. A sign of +1 puts the first seed's descendant in slot one.
No randomness, external files, or production scoring code.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod


def visible(reply):
    return 0 if reply == 3 else reply


def paths(seed, kernels):
    weights = {(seed,): 1}
    for kernel in kernels:
        weights = {
            history + (reply,): weight * mass
            for history, weight in weights.items()
            for reply, mass in enumerate(kernel[visible(history[-1])])
            if mass
        }
    return {path[1:]: weight for path, weight in weights.items()}


def check(*kernels):
    """Return Bayes accuracies for memory, one reply, final pair, history, local."""
    for kernel in kernels:
        assert all(min(row) >= 0 and sum(row) == sum(kernel[0]) > 0 for row in kernel)
    scale = prod(sum(kernel[0]) for kernel in kernels)
    left, right = paths(0, kernels), paths(1, kernels)
    assert sum(left.values()) == sum(right.values()) == scale

    # Direct joint law. Draw two entire labeled paths before shuffling.
    # Even equal replies still correspond to two distinct coin outcomes.
    coins = list(product((1, -1), repeat=len(kernels)))
    total = scale * scale * len(coins)
    law = defaultdict(Counter)
    for (xs, wx), (ys, wy) in product(left.items(), right.items()):
        for signs in coins:
            shown = tuple((x, y) if s == 1 else (y, x) for x, y, s in zip(xs, ys, signs))
            law[shown][signs] += wx * wy
    assert sum(sum(row.values()) for row in law.values()) == total

    memory, one, pair = (defaultdict(Counter) for _ in range(3))
    ancestry_hits = local_hits = 0
    for shown, row in law.items():
        # Independently maximize correct mass within each observable cell.
        final = Counter()
        oracle = defaultdict(Counter)
        for signs, weight in row.items():
            label = signs[-1]
            prev = signs[-2] if len(signs) > 1 else 1
            final[label] += weight
            oracle[prev][label] += weight
            pair[shown[-1]][label] += weight
            one[shown[-1][0]][label] += weight
            memory[visible(shown[-1][0])][label] += weight
        ancestry_hits += max(final.values())
        local_hits += sum(max(cell.values()) for cell in oracle.values())

        # Only now evaluate the proposed factorization. With the common
        # denominator canceled, each equality is an exact integer identity.
        factors = []
        u, v = 0, 1
        for kernel, (x, y) in zip(kernels, shown):
            p, q = kernel[visible(u)], kernel[visible(v)]
            factors.append((p[x] * q[y], p[y] * q[x]))
            u, v = x, y
        mass = sum(row.values())
        assert mass == prod(a + b for a, b in factors)
        for signs, weight in row.items():
            assert weight == prod(
                a if prev == cur else b
                for (a, b), prev, cur in zip(factors, (1,) + signs, signs)
            )
        assert final[1] - final[-1] == prod(a - b for a, b in factors)
        a, b = factors[-1]
        for prev, cell in oracle.items():
            assert (cell[1] - cell[-1]) * (a + b) == prev * (a - b) * sum(cell.values())

    def accuracy(cells):
        return Fraction(sum(max(cell.values()) for cell in cells.values()), total)

    # Compute single-reply TV directly from labeled path marginals too.
    diff = Counter()
    for path, weight in left.items():
        diff[path[-1]] += weight
    for path, weight in right.items():
        diff[path[-1]] -= weight
    tv = Fraction(sum(map(abs, diff.values())), 2 * scale)
    ancestry, local = Fraction(ancestry_hits, total), Fraction(local_hits, total)
    assert 2 * accuracy(one) - 1 == tv
    assert accuracy(memory) <= accuracy(one) <= accuracy(pair) <= ancestry <= local
    return accuracy(memory), accuracy(one), accuracy(pair), ancestry, local


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    # All time-varying two-state kernels on the half-probability grid.
    rows = [(i, 2 - i) for i in range(3)]
    binary = list(product(rows, repeat=2))
    count = 0
    for depth in range(1, 4):
        for chain in product(binary, repeat=depth):
            memory, one, pair, history, _ = check(*chain)
            assert memory == one == pair == history
            count += 1
    print(f"Passed {count} binary chains, including deterministic and zero-mass assignments")

    half, three_quarters = Fraction(1, 2), Fraction(3, 4)
    copy = ((1, 0), (0, 1))
    swap = copy[::-1]
    suffix = ((1, 0, 0, 0), (0, 0, 0, 1))
    split = ((1, 1), (2, 0))
    assert check(suffix) == (half, 1, 1, 1, 1)
    # Coalesced visible inputs can diverge and give a legible last link.
    result = check(swap, copy, copy, suffix, split, copy, copy, copy)
    assert result == (half, half, half, half, three_quarters)
    print("Passed eight-hop visible coalescence and divergence")

    # Different paths remerge in distribution. The two endpoints are iid
    # fair coins, yet seeing the previous unordered pair can identify a slot.
    fork = ((1, 1, 0), (0, 0, 2))
    rejoin = ((2, 0), (0, 2), (1, 1))
    assert check(fork, rejoin) == (half, half, half, three_quarters, three_quarters)
    # Distinct observed IDs 0 and 1 also tie under these unequal rows.
    assert check(((2, 2, 0), (1, 1, 2))) == (three_quarters,) * 5
    print("Passed equal endpoint laws with informative paths and distinct-ID ties")

    dense = ((3, 2, 1), (1, 3, 2), (2, 1, 3))
    _, one, pair, history, local = check(dense, dense, dense)
    assert half < one < pair < history < local < 1
    print("Passed dense chain (one, pair, history, local)", *map(str, (one, pair, history, local)))


if __name__ == "__main__":
    main()
