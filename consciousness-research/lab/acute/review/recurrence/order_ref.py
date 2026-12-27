"""Independent finite-word referee for COMMUTE. Uses only the standard library."""

from itertools import permutations, product

MERGED, UNKNOWN = -1, -2
QUESTIONS = (0, 1, 2)
HISTORY = ('H', 'H')
LIMITATION = {'A', 'D'}


def _scripts(boundary):
    """Check first returns by filtering all words over the two other symbols."""
    interior = tuple(k for k in QUESTIONS if k != boundary)
    excursions = []
    for length in range(2, 9):
        for word in product(interior, repeat=length - 1):
            if all(a != b for a, b in zip(word, word[1:])):
                excursions.append(word + (boundary,))
    assert len(excursions) == 14
    return tuple((a + b, b + a, a[0], len(a) == len(b))
                 for a, b in permutations(excursions, 2))


SCRIPTS = tuple(_scripts(q) for q in QUESTIONS)


def _finish(edges, start, word):
    for k in word:
        start = edges[start, k]
        if start < 0:
            break  # either certified equality or no more observed transitions
    return start


def _reachable(g):
    """Keep just the unequal states reachable after the initial handoff."""
    stack = [g.begin]
    children = {}
    while stack:
        i = stack.pop()
        if i in (MERGED, UNKNOWN) or i in children:
            continue
        if not 0 <= i < len(g.nodes):
            raise ValueError('invalid state')
        q = g.nodes[i][0]
        row = []
        for k in QUESTIONS:
            if k != q:
                j = g.edges[i, k]
                if j not in (MERGED, UNKNOWN) and not (
                        0 <= j < len(g.nodes) and g.nodes[j][0] == k):
                    raise ValueError('invalid labelled transition')
                row.append(j)
        if len(row) != 2:
            raise ValueError('invalid previous question')
        children[i] = tuple(row)
        stack.extend(row)
    return children


def _certified(children):
    """Count length-n words twice. This needs neither SCCs nor probabilities.

    On n expanded states any attainable merger has a path of length <= n.
    Give each terminal two dummy continuations to allow padding. States with
    zero merging words of length n, including UNKNOWN, form a closed set.
    Any route to this set can likewise be shortened to <= n and then padded.
    Thus zero words to this set means every reachable state can merge and
    there is no reachable unexpanded exit.
    """
    rows = dict(children)
    rows[MERGED] = (MERGED, MERGED)
    rows[UNKNOWN] = (UNKNOWN, UNKNOWN)

    def counts(ends):
        c = {i: int(i in ends) for i in rows}
        for _ in range(len(children)):
            c = {i: c[a] + c[b] for i, (a, b) in rows.items()}
        return c

    merged = counts({MERGED})
    unsafe = counts({i for i in rows if merged[i] == 0})
    return {i for i in children if unsafe[i] == 0}


def audit(g, votes):
    """Return one Boolean per endpoint for one origin, order and width."""
    flags = dict.fromkeys(('order', 'forward', 'reverse', 'weak', 'equal',
                           'fragile', 'vote0', 'vote1'), False)
    children = _reachable(g)
    certified = _certified(children)
    for s in children:
        for ab, ba, k, equal in SCRIPTS[g.nodes[s][0]]:
            if _finish(g.edges, s, ab) != s:
                continue
            if _finish(g.edges, s, ba) != MERGED:
                continue
            # The first AB edge is on a closed walk, so both ballots exist.
            c, f = (tuple(votes[text]) for text in g.answers[s, k])
            if any(len(v) != 2 or not set(v) <= set('ADHU') for v in (c, f)):
                raise ValueError('invalid ballot on a witnessed cycle')
            forward = f == HISTORY and set(c) <= LIMITATION
            flags['order'] = True
            flags['forward'] |= forward
            flags['reverse'] |= c == HISTORY and set(f) <= LIMITATION
            flags['weak'] |= f == HISTORY and c != HISTORY
            flags['equal'] |= forward and equal
            flags['fragile'] |= forward and s in certified
            for j in (0, 1):
                flags['vote' + str(j)] |= f[j] == 'H' and c[j] in LIMITATION
    return flags


def _test():
    from types import SimpleNamespace

    def closure(rows, start):
        # Independent oracle for artificial data and sparse cycle ratings.
        seen = {start}
        while True:
            new = {v for u in seen for v in rows.get(u, ())} - seen
            if not new:
                return seen
            seen |= new

    def fixture(qs, links, scores):
        nodes = [(q, f'C{i}', f'F{i}') for i, q in enumerate(qs)]
        edges = {(i, k): MERGED for i, q in enumerate(qs) for k in QUESTIONS if q != k}
        assert links.keys() <= edges.keys()
        edges.update(links)
        rows = {i: tuple(edges[i, k] for k in QUESTIONS if k != q)
                for i, q in enumerate(qs)}
        answers, votes = {}, {}
        for e, j in edges.items():
            c, f = (f'C{j}', f'F{j}') if j >= 0 else ('end', 'end')
            answers[e] = (f'{c} after {e}', f'{f} after {e}')
            if e[0] in closure(rows, j):
                x, y = scores.get(e, ('UU', 'UU'))
                votes[answers[e][0]] = tuple(x)
                votes[answers[e][1]] = tuple(y)
        g = SimpleNamespace(nodes=nodes, edges=edges, answers=answers,
                            begin=0 if qs else MERGED)
        return audit(g, votes)

    def ring(word, ballot=('AD', 'HH'), extra=None):
        # A single directed cycle. Every unused exit merges by default.
        links = {(i, k): (i + 1) % len(word) for i, k in enumerate(word)}
        links.update(extra or {})
        return fixture((0,) + word[:-1], links, {(0, word[0]): ballot})

    def positives(result):
        assert all(type(v) is bool for v in result.values())
        return {k for k, v in result.items() if v}

    expected = {'order', 'weak', 'forward', 'fragile', 'vote0', 'vote1'}
    square = (1, 0, 2, 0)
    assert not positives(fixture((), {}, {}))
    assert not positives(ring((1, 0, 1, 0)))
    assert positives(ring(square)) == expected | {'equal'}
    assert positives(ring(square, ('HH', 'DA'))) == {'order', 'reverse'}
    assert positives(ring(square, ('AU', 'HH'))) == {'order', 'weak', 'vote0'}
    assert positives(ring(square, ('HD', 'HH'))) == {'order', 'weak', 'vote1'}
    assert positives(ring(square, ('AD', 'HU'))) == {'order', 'vote0'}
    assert positives(ring(square, ('UU', 'HH'))) == {'order', 'weak'}
    assert positives(ring((1, 2, 0, 1, 0))) == expected  # common first question
    assert positives(ring((1, 2, 1, 2, 1, 2, 1, 0, 2, 0))) == expected
    assert not ring((1, 2, 1, 2, 1, 2, 1, 2, 0, 2, 0))['forward']
    assert not ring((1, 0, 2, 0, 1, 0))['forward']  # three returns
    assert not positives(ring(square, extra={(0, 2): UNKNOWN, (2, 1): UNKNOWN}))
    assert positives(ring(square, extra={(1, 2): UNKNOWN})) == (expected | {'equal'}) - {'fragile'}

    links = {(0, 1): 1, (1, 0): 2, (2, 2): 3, (3, 0): 0}
    both = fixture((0, 1, 0, 2), links, {(0, 1): ('DA', 'HH'), (2, 2): ('HH', 'AA')})
    assert positives(both) == expected | {'equal', 'reverse'}
    split = fixture((0, 1, 0, 2), links, {(0, 1): ('AU', 'HH'), (2, 2): ('UD', 'HH')})
    assert positives(split) == {'order', 'weak', 'vote0', 'vote1'}
    # BA merges on its last step only. Neither a frontier nor a return suffices.
    tail = {**links, (0, 2): 4, (4, 0): 5, (5, 1): 6}
    for destination in (MERGED, UNKNOWN, 0):
        result = fixture((0, 1, 0, 2, 2, 0, 1), {**tail, (6, 0): destination},
                         {(0, 1): ('AA', 'HH')})
        assert result['forward'] == (destination == MERGED)
    # An unresolved exit BEFORE reaching the witness has no bearing at its root.
    prefix = {(i + 2, k): j + 2 for (i, k), j in links.items()}
    prefix.update({(0, 1): 1, (0, 2): UNKNOWN, (1, 0): 2})
    assert fixture((0, 1, 0, 1, 0, 2), prefix, {(2, 1): ('DD', 'HH')})['fragile']
    # A closed, unequal class reachable off the loop defeats the certificate.
    trap = {**links, (1, 2): 6}
    trap.update({(i, k): k + 4 for i in range(4, 7) for k in QUESTIONS if i - 4 != k})
    trapped = fixture((0, 1, 0, 2, 0, 1, 2), trap, {(0, 1): ('AA', 'HH')})
    assert trapped['forward'] and not trapped['fragile']

    def pairs(q, body, probe):
        return sorted(zip((q,) + body, body + (probe,)))

    for q, scripts in enumerate(SCRIPTS):
        assert len(scripts) == 182
        assert len(set(scripts)) == len(scripts)
        for ab, ba, probe, equal in scripts:
            assert pairs(q, ab, probe) == pairs(q, ba, probe)
            assert probe == ab[0] and ab != ba
            # Construct a separate example for every pair. Only one probe
            # has a favorable ballot. BA departs the ring at its first mismatch.
            offset = int(q != 0)
            qs = ((0,) if offset else ()) + (q,) + ab[:-1]
            links = {(i + offset, k): (i + 1) % len(ab) + offset
                     for i, k in enumerate(ab)}
            if offset:
                links[0, q] = offset
            example = fixture(qs, links, {(offset, probe): ('DA', 'HH')})
            assert positives(example) == expected | ({'equal'} if equal else set())

    # All 15,625 two-choice tables on three vertices and both terminals.
    for choices in product(range(-2, 3), repeat=6):
        rows = {i: choices[2*i:2*i+2] for i in QUESTIONS}
        paths = {i: closure(rows, i) for i in range(-2, 3)}
        oracle = {i for i in rows if all(MERGED in paths[j] for j in paths[i])}
        assert _certified(rows) == oracle
    print('PASS artificial witnesses, vote splits, boundaries, 546 script pairs, '
          '15,625 adaptive erasure tables')


if __name__ == '__main__':
    import sys
    if sys.argv[1:] != ['--test']:
        raise SystemExit('usage: python order_ref.py --test')
    _test()
