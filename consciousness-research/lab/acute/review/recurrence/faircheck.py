"""Blind check of the fair-choice probabilities on a reconstructed graph.

Only the two choices per state and the rewards of edges on cycles are inputs.
No project solver, records, topic resampling or floating point are used here.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from re import fullmatch

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

MERGE, OPEN = -1, -2
HOPS = (1, 4, 8, 16, 64)


def _measure(rows):
    """Unnormalized stationary measure for an irreducible two-choice chain.

    Censor one vertex at a time by routing all its incoming traffic to its
    other neighbors in proportion to outgoing traffic (GTH algorithm). Keep
    rates in units of half a transition. A self-loop contributes to neither
    inflow nor outflow in the balance equation used for reconstruction.
    """
    rate = {i: {j: Q(k) for j, k in Counter(row).items() if i != j}
            for i, row in rows.items()}
    stack = []
    while len(rate) > 1:
        v, out = rate.popitem()
        total = sum(out.values())
        assert total > 0
        factors = {}
        for i, row in rate.items():
            if v in row:
                factors[i] = row.pop(v) / total
                for j, weight in out.items():
                    if j != i:
                        row[j] = row.get(j, 0) + factors[i] * weight
        stack.append((v, factors))
    mass = {next(iter(rate)): Q(1)}
    for v, factors in reversed(stack):
        mass[v] = sum(mass[i] * value for i, value in factors.items())
    # Certify the result on the original graph including loops and duplicates.
    incoming = Counter()
    for i, row in rows.items():
        for j in row:
            incoming[j] += mass[i]
    assert all(incoming[i] == 2 * mass[i] > 0 for i in rows)
    return mass


def _classes(start, rows, edges, weights):
    def reachable(i):
        seen, todo = {i}, [i]
        while todo:
            for j in rows.get(todo.pop(), ()):
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        return seen

    reach = {i: reachable(i) for i in rows}
    assert set(rows) <= reachable(start)
    assert set(weights) == {e for e, j in edges.items() if e[0] in reach.get(j, ())}
    assert all(type(w) is int and -1 <= w <= 1 for w in weights.values())
    labels = {MERGE: 'merge', OPEN: 'unknown'}
    for i, group in reach.items():
        # A closed class consists of all descendants of any of its members,
        # with every descendant able to return. Terminals cannot return.
        if i in labels or not all(i in reach.get(j, ()) for j in group):
            continue
        mass = _measure({j: rows[j] for j in group})
        score = sum(mass[j] * w for (j, _), w in weights.items() if j in group)
        mean = score / (2 * sum(mass.values()))
        label = ('forward' if 2 * mean >= 1 else
                 'reverse' if 2 * mean <= -1 else 'neutral')
        labels.update(dict.fromkeys(group, label))
    return labels


def _outcomes(start, rows, labels):
    if start in labels:
        return Counter({labels[start]: Q(1)}), Q(1)
    # Redirect every entry into a final class or terminal to the initial
    # state. All transient vertices are reachable from it and can reach an
    # exit. Thus the reset chain is irreducible. Every excursion ends in a
    # single exit, so ratios of stationary exit flows are hitting probabilities.
    reset = {i: [start if j in labels else j for j in row]
             for i, row in rows.items() if i not in labels}
    mass = _measure(reset)
    flow = Counter()
    for i in reset:
        for j in rows[i]:
            if j in labels:
                flow[labels[j]] += mass[i]
    exits = sum(flow.values())
    assert exits > 0
    # Reciprocal reset frequency gives the mean excursion length. Only
    # transitions after the initial response are included in the excursion.
    time = 1 + 2 * sum(mass.values()) / exits
    return Counter({k: x / exits for k, x in flow.items()}), time


def _radius(rows):
    known = {MERGE}
    steps = 0
    while len(known) <= len(rows):
        more = {i for i, row in rows.items() if i not in known and known.intersection(row)}
        assert more
        known.update(more)
        steps += 1
    return steps


def _separation(start, rows):
    # Count coin strings. A new frontier hit is definitely unequal now.
    # Only strings that reached it on a previous hop might already have merged.
    counts = Counter({start: 1})
    earlier = 0
    bounds = {}
    for hop in range(1, max(HOPS) + 1):
        if hop in HOPS:
            possible = (1 << (hop - 1)) - counts[MERGE]
            bounds[str(hop)] = (Q(possible - earlier, 1 << (hop - 1)),
                                Q(possible, 1 << (hop - 1)))
        earlier = 2 * (earlier + counts[OPEN])
        nxt = Counter({MERGE: 2 * counts[MERGE]})
        for i, row in rows.items():
            for j in row:
                nxt[j] += counts[i]
        counts = nxt
        assert earlier + sum(counts.values()) == 1 << hop
    return bounds


def check(start, edges, weights, output):
    """Raise on a mismatch. Accept other fields in a larger record."""
    assert type(start) is int and start in (MERGE, 0)
    rows = defaultdict(list)
    for (i, _), j in edges.items():
        assert type(i) is int and i >= 0 and type(j) is int
        rows[i].append(j)
    assert (start == MERGE) == (not rows)
    assert all(len(row) == 2 for row in rows.values())
    assert set(edges.values()) <= set(rows) | {MERGE, OPEN}
    labels = _classes(start, rows, edges, weights)
    p, duration = _outcomes(start, rows, labels)
    assert sum(p.values()) == 1

    def equal(name, value, expected):
        assert type(value) is str and fullmatch(r'-?[0-9]+(?:/[1-9][0-9]*)?', value), (
            name, 'expected fraction string', value)
        assert Q(value) == expected, (name, value, expected)

    for key in ('forward', 'reverse', 'merge', 'unknown'):
        equal(key, output[key], p[key])
    equal('net', output['net'], p['forward'] - p['reverse'] - p['unknown'])
    equal('survive', output['survive'], p['forward'] + p['reverse'] + p['neutral'])
    if p['merge'] == 1:
        equal('expected', output['expected'], duration)
        radius = _radius(rows)
        assert type(output['radius']) is int and output['radius'] == radius, (
            'radius', output['radius'], radius)
    else:
        assert output['expected'] is None and output['radius'] is None

    bounds = _separation(start, rows)
    recorded = output['separation']
    assert type(recorded) is dict and recorded.keys() == bounds.keys()
    for hop, pair in bounds.items():
        assert type(recorded[hop]) is list and len(recorded[hop]) == 2
        for side in (0, 1):
            equal(('separation', hop, side), recorded[hop][side], pair[side])
