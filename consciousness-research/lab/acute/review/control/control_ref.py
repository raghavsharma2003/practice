"""Independent CONTROL check by counting the least losing ticket sequences."""
from random import Random

MERGED, FRONTIER = -1, -2
HORIZONS = (8, 16, 32, 64, 128)
DENOMS = (1, 2, 4, 8, 16)  # 1 denotes a fully controlled question


def _losses(forks, d, frontier_erases):
    # Each turn offers d equiprobable tickets. Give one to each question
    # (none compulsory for d=1), then give the rest to the safer question.
    # The last two cells hold FRONTIER and MERGED, indexed as -2 and -1.
    a = [0] * (len(forks) + 1) + [1]
    mass = 1
    for n in range(1, HORIZONS[-1] + 1):
        if d == 1:
            nxt = [a[i] if a[i] < a[j] else a[j] for i, j in forks]
        elif d == 2:
            nxt = [a[i] + a[j] for i, j in forks]
        else:
            extra = d - 2
            nxt = [a[i] + a[j] + extra * (a[i] if a[i] < a[j] else a[j])
                   for i, j in forks]
        mass *= d
        # Arrival on the last question is safe, even in the adverse case.
        nxt.extend((mass if frontier_erases else 0, mass))
        a = nxt
        if n in HORIZONS:
            yield a[0]


def audit(begin, edges):
    """Return inclusive bounds on maximum survival, in units of 1/d**n."""
    if begin == MERGED and not edges:
        return {(d, n): (0, 0) for d in DENOMS for n in HORIZONS}
    if begin != 0:
        raise ValueError("begin must be 0, or -1 with no edges")
    adj = {}
    for (s, _), t in edges.items():
        if s < 0 or t < FRONTIER:
            raise ValueError("invalid vertex or sentinel")
        adj.setdefault(s, []).append(t)
    ids = {0: 0}
    queue = [0]
    forks = []
    for s in queue:
        pair = adj.get(s, ())
        if len(pair) != 2:
            raise ValueError("expected exactly two actions at each state")
        for t in pair:
            if t >= 0 and t not in ids:
                ids[t] = len(ids)
                queue.append(t)
        forks.append(tuple(ids.get(t, t) for t in pair))
    if len(ids) != len(adj):
        raise ValueError("unreachable source")
    result = {}
    partial = FRONTIER in edges.values()
    for d in DENOMS:
        best = tuple(_losses(forks, d, False))
        worst = tuple(_losses(forks, d, True)) if partial else best
        for n, x, y in zip(HORIZONS, worst, best):
            scale = d ** n
            result[d, n] = scale - x, scale - y
    return result


def _graph(*rows):
    return {(i, k): v for i, row in enumerate(rows) for k, v in enumerate(row)}


def _tree_test():
    # Exhaust every extreme history-dependent policy on a three-turn tree.
    # A certain five-step prefix moves that comparison to audit's n=8.
    rng = Random(80913)
    for _ in range(100):
        size = rng.randrange(1, 6)
        rows = [(i+1, i+1) for i in range(5)]
        choices = [-1, -2] + list(range(5, 5+size))
        for i in range(5, 5+size):
            rows.append((i+1 if i+1 < 5+size else rng.choice(choices),
                         rng.choice(choices)))
        result = audit(0, _graph(*rows))
        for d in DENOMS:
            p = int(d > 1)
            def scores(s, left, optimistic):
                if s == MERGED:
                    return {0}
                if not left:
                    return {1}
                if s == FRONTIER:
                    return {d**left if optimistic else 0}
                a, b = (scores(t, left-1, optimistic) for t in rows[s])
                return {u*x + (d-u)*y for u in (p, d-p) for x in a for y in b}
            assert result[d, 8] == tuple(
                d**5 * max(scores(5, 3, opt)) for opt in (False, True))
            for h, k in zip(HORIZONS, HORIZONS[1:]):
                for bound in (0, 1):
                    assert result[d, h][bound] * d**(k-h) >= result[d, k][bound]


def test():
    assert audit(-1, {}) == {(d, n): (0, 0) for d in DENOMS for n in HORIZONS}
    for d, n in audit(-1, {}):
        assert type(d) is type(n) is int
    loop = audit(0, {(0,1): 7, (0,2): -1, (7,0): 0, (7,2): -1})
    for (d,n), (lo,hi) in loop.items():
        assert lo == hi == max(1, d-1)**n
    assert 100 * loop[4, 16][1] > 4**16 and 100 * loop[4, 32][1] < 4**32
    assert loop[4, 64][1] == 3**64  # exclude compulsory opening
    assert all(lo == 0 and hi == d**n
               for (d,n), (lo,hi) in audit(0, _graph((-2,-2))).items())

    # Arrival at frontier on choice eight still counts in the lower bound.
    path = [(i+1,i+1) for i in range(7)]
    entry = audit(0, _graph(*path, (-2,-2)))
    for d in DENOMS:
        assert entry[d, 8] == (d**8, d**8)
        assert entry[d,16] == (0, d**16)
    # Arrival one turn earlier really is unresolved.
    assert audit(0, _graph(*path[:-1], (-2,-2)))[4,8] == (0,4**8)

    # Favor the observed cycle pessimistically and the exit optimistically.
    mixed = audit(0, _graph((-2,1), (2,-1), (1,-1)))
    for n in HORIZONS:
        assert mixed[4,n] == (3**n, 3 * 4**(n-1) + 3**(n-1))
    l, u = mixed[4,64]
    assert 100*l < 4**64 < 100*u

    # A fair initial private bit can choose either constant action index
    # forever. Both scripts survive, but after turn one they violate the floor.
    scripts = _graph((1,3), (2,-1), (1,-1), (-1,4), (-1,3))
    for k in (0,1):
        s = 0
        for _ in range(64):
            s = scripts[s,k]
            assert s >= 0
    assert 100 * audit(0, scripts)[4,64][1] == 100 * 4 * 3**63 < 4**64

    # One route lasts two steps, the other can return to the start.
    # A stationary policy favors the return at every visit, including
    # the last. The optimum switches to the short route with two turns left.
    switch = audit(0, _graph((1,2), (3,4), (0,-1), (-1,-1), (-1,-1)))
    assert switch[4,8][0] == switch[4,8][1] == 9**3 * 15 > 9**3 * 13
    for bad in [{(0,1): 0}, _graph((1,-2)), _graph((0,0),(0,0))]:
        try:
            audit(0, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted malformed graph")
    _tree_test()
    print("PASS boundary cases, policy counterexamples and 100 exhaustive tree tests")


if __name__ == "__main__":
    test()
