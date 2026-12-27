"""Exact maximum of a three-dimensional signed score. Uses the standard library."""
from math import gcd
from operator import index


def maximum(rows):
    """Return twice the largest score over real directions, including half ties.

    Each entry of rows is a triple of integers. Computation uses only Python
    integers. See hindsight_ref.md for the affine line arrangement argument.
    """
    n = 0
    weights = {}
    for row in rows:
        x, y, z = map(index, row)
        n += 1
        g = gcd(x, y, z)
        if not g:
            continue
        # Normalize both directions of a line to the same primitive vector.
        sign = 1 if (x or y or z) > 0 else -1
        g *= sign
        key = (x // g, y // g, z // g)
        weights[key] = weights.get(key, 0) + sign

    active = [(x, y, z, c) for (x, y, z), c in weights.items() if c]
    if not active:
        return n

    # Make every wall the graph of r as a function of t. Each nonzero
    # vector forbids at most two choices of k.
    k = 0
    while any(x + k * (y + k * z) == 0 for x, y, z, _ in active):
        k += 1
    lines = []
    for x, y, z, c in active:
        a = x + k * (y + k * z)
        # v.w = a*r + y*t + z in the chart w = (r, t+k*r, 1+k*k*r).
        lines.append((a, y, z, c) if a > 0 else (-a, -y, -z, -c))

    # The absolute denominator of any crossing parameter is bounded by D.
    # Distinct parameters are separated by >= 1/D**2 if D > 0, so their
    # floors after this shift are distinct. This also works for negatives.
    D = 2 * max(a for a, _, _, _ in lines) * max(abs(b) for _, b, _, _ in lines)
    shift = 2 * D.bit_length()
    bound = sum(abs(weight) for _, _, _, weight in lines)
    best = 0
    for i, (a, b, c, weight) in enumerate(lines):
        total = 0
        events = []
        for j, (u, v, h, other) in enumerate(lines):
            if i == j:
                continue
            # On wall i the sign of line j is sign(slope*t + intercept).
            slope = a * v - u * b
            intercept = a * h - u * c
            if slope:
                after = other if slope > 0 else -other
                total -= after      # contribution as t tends to -infinity
                key = ((-intercept) << shift) // slope
                events.append((key, 2 * after))
            else:
                # Distinct primitive directions cannot have coincident walls.
                assert intercept
                total += other if intercept > 0 else -other

        events.sort()
        # Only evaluate open intervals. At a concurrent crossing all the
        # changes must take effect before sampling another interval.
        previous = None
        peak = 0
        for key, change in events:
            if key != previous:
                peak = max(peak, abs(total))
                previous = key
            total += change
        best = max(best, abs(weight) + max(peak, abs(total)))
        if best == bound:
            break
    return n + best


def _feasible(inequalities):
    """Fourier-Motzkin feasibility check for triples ax+by+cz >= d."""
    for _ in range(2):
        positive, negative, neutral = [], [], []
        for row in inequalities:
            if row[0] > 0:
                positive.append(row)
            elif row[0] < 0:
                negative.append(row)
            else:
                neutral.append(row[1:])
        for p in positive:
            for q in negative:
                neutral.append(tuple(p[0]*b - q[0]*a for a, b in zip(p[1:], q[1:])))
        inequalities = neutral
    # Compare all lower bounds to all upper bounds, with exact signs.
    if any(a == 0 and d > 0 for a, d in inequalities):
        return False
    return all(d*b >= e*a for a, d in inequalities if a > 0
               for b, e in inequalities if b < 0)


def _oracle(rows):
    """Small-case oracle. Enumerate positive, negative AND tied observations."""
    from itertools import product
    best = 0  # all ties
    for signs in product((1, 0, -1), repeat=len(rows)):
        score = sum(signs)
        if score <= best:
            continue
        inequalities = []
        for (x, y, z), s in zip(rows, signs):
            if s:
                # Scale the witness until all strict margins are at least 1.
                inequalities.append((s*x, s*y, s*z, 1))
            else:
                inequalities.extend([(x, y, z, 0), (-x, -y, -z, 0)])
        if _feasible(inequalities):
            best = score
    return len(rows) + best


def _test():
    import random
    rng = random.Random(20250301)
    a, b, c = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    zero = (0, 0, 0)
    cases = [
        [], [zero], [zero]*4, [a], [a, a, (-2, 0, 0), zero],
        [a, b, c, (-1, -1, -1)], [a, b, (-1, -1, 0)],
        [a, b, c, (-1, 0, 0), (0, -7, 0), (0, 0, -4)],
        [a, a, (1, 0, 1), (-1, 0, 1), (-1, 0, -3), (1, 0, -9)],
        [(0, 1, 0), (-1, 1, 0), (-2, 1, 0), (3, -1, 0), (4, -1, 0)],
        [(1, 0, 0), (0, 1, 0), (-1, -1, 0), (1, 2, 0), (-3, -2, 0)],
    ]
    for _ in range(50):
        cases.append([tuple(rng.randint(-2, 2) for _ in range(3)) for _ in range(7)])
        cases.append([(x, y, 3*x - 4*y) for x, y in
                      ((rng.randint(-4, 4), rng.randint(-4, 4)) for _ in range(7))])
    big = 10**96 + 1
    for rows in cases:
        expected = _oracle(rows)
        # An invertible integer change of coordinates, often putting distinct
        # slopes extremely close together, and reversal of the input order.
        stretched = [(x + y*big, y + z*big, z) for x, y, z in reversed(rows)]
        for test in (rows, stretched):
            observed = maximum(test)
            if observed != expected:
                raise AssertionError((test, observed, expected))
    print(f'Passed {2 * len(cases)} synthetic checks against exact sign feasibility.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='run synthetic checks')
    if parser.parse_args().test:
        _test()
    else:
        parser.print_help()
