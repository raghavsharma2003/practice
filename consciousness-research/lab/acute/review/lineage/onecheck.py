#!/usr/bin/env python3
"""Independent single-answer checks. With --data, run the secondary decision
on replay records from acute/ with PAIRS set. Otherwise use only toy inputs.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from decimal import Decimal as D, localcontext
from pathlib import Path

VIEWS = ("full", "pair", 3, 2, 1)  # nested, richest first


def stop(word):
    """Toy special and unassigned IDs ! and ? terminate the observation."""
    for i, token in enumerate(word):
        if token in "!?":
            return word[:i+1]
    return word


def memory(word):
    return stop(word).rstrip("!?")


def exhaustive(rows, horizon):
    """Rows give integer weights of complete three-ID paths. Enumerate labeled
    worlds from two starts a,b and compare their posteriors to the formulas.
    """
    mass = sum(rows["a"].values())
    trie = Counter()
    for state, row in rows.items():
        assert sum(row.values()) == mass
        for word, w in row.items():
            assert len(word) == 3 and w > 0
            for i in range(4):
                trie[state, word[:i]] += w

    @lru_cache(None)
    def likelihood(state, word):
        # Score observed tokens one at a time, including any terminal ID.
        prob = F(1)
        for i in range(len(word)):
            if not prob:
                break
            prob *= F(trie[state, word[:i+1]], trie[state, word[:i]])
        return prob

    @lru_cache(None)
    def contrast(parents, obs):
        x, y = parents
        a, b = likelihood(x, obs[0]), likelihood(y, obs[0])
        if len(obs) == 2:
            a *= likelihood(y, obs[1])
            b *= likelihood(x, obs[1])
        assert a+b > 0
        return (a-b)/(a+b)

    @lru_cache(None)
    def prior(history):
        if not history:
            return F(1), ("a", "b")
        sign, states = prior(history[:-1])
        return sign * contrast(states, history[-1]), tuple(map(memory, history[-1]))

    def formula(history, obs):
        prev, states = prior(history)
        local = contrast(states, obs)
        return prev, local, prev*local

    def observations(raw, stopped, pair):
        short = tuple(map(stop, pair))
        yield "full", raw, pair
        yield "pair", stopped, short
        for k in (3, 2, 1):
            yield k, stopped, (short[0][:k],)
        yield "raw alone", (), pair[:1]
        yield "stopped alone", (), short[:1]
        yield "text alone", (), (memory(pair[0]),)

    def worlds(states, raw, stopped, bits, weight, ordered):
        if len(raw) == horizon:
            yield raw[:-1], stopped[:-1], raw[-1], bits, weight, ordered
            return
        left, right = (rows[s].items() for s in states)
        for (x, wx), (y, wy), swap in product(left, right, (0, 1)):
            pair = (y, x) if swap else (x, y)
            # Recur in true branch order even when display order is reversed.
            # Track the last two hidden shuffles as bits.
            yield from worlds((memory(x), memory(y)), raw+(pair,),
                              stopped+(tuple(map(stop, pair)),),
                              (2*bits + swap) % 4, weight*wx*wy, ordered and not swap)

    # In single-answer views the last shuffle selects a uniform first child.
    # Integrate over its hidden sibling, including identical twins.
    counts = defaultdict(lambda: defaultdict(lambda: [0]*4))
    estimator = {v: Counter() for v in VIEWS}
    for raw, stopped, pair, bits, w, ordered in worlds(("a", "b"), (), (), 0, 1, True):
        for view, hist, obs in observations(raw, stopped, pair):
            counts[view][hist, obs][bits] += w
        if ordered:
            # Separate calculation on unshuffled trajectories, averaging both
            # choices and accounting for all preceding hidden shuffles.
            for choice in (pair, pair[::-1]):
                for view, hist, obs in observations(raw, stopped, choice):
                    if view in estimator:
                        _, parent, origin = formula(hist, obs)
                        estimator[view][abs(parent), abs(origin)] += w * 2**(horizon-1)

    total = (2*mass**2)**horizon
    answers = {}
    for view, records in counts.items():
        correct = [0, 0]
        histogram = Counter()
        for (history, obs), (aa, ab, ba, bb) in records.items():
            n = aa+ab+ba+bb
            parent = aa+bb  # first child came from first displayed parent
            origin = aa+ba  # first child came from branch a
            correct[0] += max(parent, n-parent)
            correct[1] += max(origin, n-origin)
            if view in VIEWS:
                truth = (F(aa+ab-ba-bb, n), F(2*parent-n, n), F(2*origin-n, n))
                assert truth == formula(history, obs), (view, history, obs, truth)
                histogram[abs(truth[1]), abs(truth[2])] += n
        assert sum(map(sum, records.values())) == total
        if view in VIEWS:
            # Equality of confidence distributions checks both accuracy and
            # expected 1 - binary entropy without rounding logarithms.
            assert estimator[view] == histogram and sum(histogram.values()) == total
        answers[view] = tuple(F(c, total) for c in correct)

    for v, u in zip(VIEWS, VIEWS[1:]):
        assert all(a >= b for a, b in zip(answers[v], answers[u]))
    assert answers[3][1] >= answers["stopped alone"][1] >= answers["text alone"][1]
    assert answers["full"][1] >= answers["raw alone"][1] >= answers["stopped alone"][1]
    return answers


def toys():
    mixed = {
        "a": {"a!0": 3, "a!1": 1, "b?0": 1, "ab!": 3},
        "b": {"a!0": 1, "a!1": 2, "b?0": 3, "ab?": 2},
        "ab": {"!01": 2, "?01": 2, "a!1": 1, "b?0": 3},
        "": {"!10": 1, "?10": 1, "ab!": 3, "bbb": 3},
        "bbb": {"bbb": 8},
    }
    print("Expected (parent, origin) accuracies by view")
    for t in (1, 2, 3):
        a = exhaustive(mixed, t)
        print("hop", t, " ".join(f"{v}=({a[v][0]}, {a[v][1]})" for v in VIEWS),
              "stopped origin alone =", a["stopped alone"][1])

    # A prefix excludes later length, which would raise its accuracy to 3/4.
    a = exhaustive({"a": {"a!0": 3, "ab!": 1}, "b": {"a!1": 1, "ab!": 3}}, 1)
    assert a[1][1] == F(1, 2) and a[2][1] == a[3][1] == F(3, 4)

    # An untruncated final ID stream can violate the stopped upper bound.
    a = exhaustive({"a": {"a!0": 1}, "b": {"a!1": 1}}, 1)
    assert a["raw alone"][1] == 1 and a[3][1] == F(1, 2)

    # Distinct stop IDs need not distinguish text. Same memory destroys
    # assignment on the next hop, even if sampled children can differ.
    rows = {"a": {"b!0": 2}, "b": {"b?0": 1, "b?1": 1}}
    a = exhaustive(rows, 1)
    assert a[3][1] == 1 and a["text alone"][1] == F(1, 2)
    assert exhaustive(rows, 2)["full"] == (F(1, 2), F(1, 2))

    # Unordered history helps even with identically distributed endpoints.
    a = exhaustive({"a": {"x!0": 2}, "b": {"y!0": 1, "z!0": 1},
                    "x": {"u!0": 1, "v!0": 1}, "y": {"u!0": 2}, "z": {"v!0": 2}}, 2)
    assert a[3][1] == F(3, 4) and a["stopped alone"][1] == F(1, 2)

    # Out of model. Shared draws give a directed cycle, then each branch
    # copies. Both first-hop marginals are uniform, predicting d=0 under
    # independence. Yet here each display and final answer identifies origin.
    cases = defaultdict(Counter)
    for (a, b), swap, choice in product(("ab", "bc", "ca"), (0, 1), (0, 1)):
        display = (b, a) if swap else (a, b)
        cases[display, (a, b)[choice]][choice] += 1
    assert sum(max(c.values()) for c in cases.values()) == 12

    # Marginally fair answer selection is insufficient. From two independent
    # fair bits, show the left bit if it is 1, otherwise show the right bit.
    shown = defaultdict(Counter)
    for x, y in product((0, 1), repeat=2):
        choice = 1-x
        shown[(x, y)[choice]][choice] += 1
    assert sum(c[0] for c in shown.values()) == 2
    assert sum(max(c.values()) for c in shown.values()) == 3  # 3/4 vs 1/2


ORDERS = (912301, 912302, 912303)


def marginalize(path, ordinary):
    """Compute two integer numerators over a shared denominator.

    Left and right refer to displayed slots. Carry the unnormalized weights
    for the two possible assignments of the previous pair to the two starts.
    The common factors 1/2 and token-law denominators cancel in each update.
    """
    def weights(side):
        own = other = 1
        for token, _, p, q, _, _ in side:
            own *= int(p)
            other *= int(q)
            if token not in ordinary:
                break
        return own, other

    left, right = 1, 0
    for x, y in path[:-1]:
        xx, yx = weights(x)
        yy, xy = weights(y)
        same, flip = xx*yy, yx*xy
        left, right = left*same + right*flip, left*flip + right*same

    # Sum over parent assignments for each possible originating branch,
    # then take the optimal decision for each single observation separately.
    xx, yx = weights(path[-1][0])
    yy, xy = weights(path[-1][1])

    def best_origin(p, q):
        return max(left*p + right*q, right*p + left*q)

    dx, dy = xx+yx, yy+xy
    local = (left+right)*(max(xx, yx)*dy + max(xy, yy)*dx)
    origin = best_origin(xx, yx)*dy + best_origin(xy, yy)*dx
    denom = 2*(left+right)*dx*dy
    assert 0 < denom <= 2*origin and origin <= local <= denom
    return local, origin, denom


def endpoint(acc, n, lower):
    """Invert n D_Ber(2 acc - 1 || 2 bound - 1) = log(4/.025)."""
    x = 2*acc-1
    a, b = (D(0), x) if lower else (x, D(1))
    critical = D(160).ln()
    for _ in range(120):
        if a == b:
            break
        z = (a+b)/2
        if z == a or z == b:
            break
        exponent = n*sum(p*(p/q).ln() for p, q in ((x, z), (1-x, 1-z)) if p)
        if (exponent > critical) == lower:
            a = z
        else:
            b = z
    return (1+(a+b)/2)/2


def decide(scores, label=None):
    """Each score is (order, stream, local numerator, origin numerator, denominator)."""
    def decimal_ratio(a, b):
        # Keep guard digits before the 60-digit decimal summation. Per-path
        # integers can have over ten thousand digits in a 64-ID replay.
        return D((a*10**70)//b).scaleb(-70)

    local, origin = D(0), D(0)
    gaps = defaultdict(list)
    strict = set()
    for order, stream, l, o, d in scores:
        local += decimal_ratio(l, d)
        origin += decimal_ratio(o, d)
        diff = decimal_ratio(l-o, d)
        for key in (order, stream):
            gaps[key].append(diff)
            if l > o:
                strict.add(key)  # exact, including extremely small advantages
    n = len(scores)
    local, origin = local/n, origin/n
    gap = local-origin
    keys = (*ORDERS, *range(4))
    assert set(keys) == gaps.keys()
    lo, hi = endpoint(local, n, True), endpoint(origin, n, False)
    checks = dict(local=local >= D(".75"), origin=origin <= D(".55"),
                  gap=gap >= D(".20"), lower=lo > D(".70"), upper=hi < D(".60"),
                  orders=all(k in strict for k in ORDERS),
                  streams=all(k in strict for k in range(4)))
    if label:
        print(f"{label} n={n} local={local:.12f} origin={origin:.12f} gap={gap:.12f}"
              f" lower={lo:.12f} upper={hi:.12f}")
        print("gaps", " ".join(f"{k}={sum(gaps[k])/len(gaps[k]):.12f}" for k in keys))
        print("passed" if all(checks.values()) else "failed", checks)
    return all(checks.values())


def synthetic():
    # Ordinary IDs are 1..3, ID 0 is special, ID 9 unassigned. A post-stop
    # tail with zero counterfactual mass must not change either posterior.
    def side(*entries):
        return [(t, 0, p, q, 0, 0) for t, p, q in entries] + [(1, 0, 1, 0, 0, 0)]*(64-len(entries))

    # Two ambiguous links (contrasts -1/2, 3/5), then five certain ones.
    first = (side((0, 1, 3)), side((2, 2, 1), (0, 1, 2)))
    second = (side((9, 4, 1)), side((2, 2, 2), (0, 1, 1)))
    certain = (side((1, 1, 0)), side((3, 1, 0)))
    final = (side((0, 3, 1)), side((2, 1, 1), (9, 1, 7)))
    tape = [first, second] + [certain]*5 + [final]
    l, o, d = marginalize(tape, {1, 2, 3})
    assert (F(l, d), F(o, d)) == (F(13, 16), F(19, 32))
    tape[0] = (side((0, 1, 1)), side((2, 1, 1), (0, 1, 1)))
    l, o, d = marginalize(tape, {1, 2, 3})
    assert F(l, d) == F(13, 16) and o*2 == d

    cells = list(product(ORDERS, range(4)))
    boundary = [(i, j, 15, 11, 20) for i, j in cells]
    assert decide(boundary*79) and not decide(boundary)
    for missing in (ORDERS[0], 0):
        assert not decide([(i, j, 1 if missing in (i, j) else 2, 1, 2)
                           for i, j in cells]*89)
    assert endpoint(D(".5"), 20, True) == D(".5")
    assert endpoint(D(1), 20, False) == 1


def replay_scores(family, n, ordinary, root):
    import json
    import numpy as np

    scores = []
    B = 1 << 50
    for order, streams in product(ORDERS, ("01", "23")):
        with np.load(root / f"{family}.{order}.64.{streams}.lineage.npz",
                     allow_pickle=False) as archive:
            spec = json.loads(str(archive["spec"]))
            records = archive["records"]
        assert spec["length"] == 64 and spec["streams"] == list(map(int, streams))
        assert spec["fields"] == ["id", "start", "own", "other", "own_check", "other_check"]
        assert records.shape == (8, 2*n, 2, 64, 6) and records.dtype == np.int64
        for stream, block in zip(map(int, streams), np.split(records, 2, axis=1), strict=True):
            # Use draws only to verify order and stream alignment.
            generator = np.random.Generator(np.random.PCG64([541701, ord(family), order, 64, stream]))
            u = generator.integers(0, B, size=block.shape[:-1], dtype=np.int64)
            ids, start, own, other = np.moveaxis(block[..., :4], -1, 0)
            assert ids.min() >= 0 and ids.max() < spec["vocab"]
            assert 0 < own.min() and own.max() <= B and 0 <= other.min() and other.max() <= B
            assert start.min() >= 0 and np.all(start <= u) and np.all(u < start+own)
            assert np.all(start+own <= B)
            for path in block.swapaxes(0, 1):
                scores.append((order, stream, *marginalize(path.tolist(), ordinary)))
    assert len(scores) == 12*n
    return scores


def verify():
    import os
    from transformers import AutoTokenizer

    root = Path("outputs/lineage_replay")
    decisions = []
    for family, n in (("H", 79), ("R", 89)):
        tokenizer = AutoTokenizer.from_pretrained(Path(os.environ["PAIRS"]) / (family+"1"),
                                                   local_files_only=True)
        special = set(tokenizer.all_special_ids)
        special.update(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
        ordinary = set(tokenizer.get_vocab().values()) - special
        decisions.append(decide(replay_scores(family, n, ordinary, root), family))
    print("Secondary joint decision", "PASS" if all(decisions) else "MISS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="store_true", help="also evaluate the 64-ID replay files")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Checks require assertions. Run without -O.")
    with localcontext() as context:
        context.prec = 60
        toys()
        synthetic()
        print("All exact posterior and synthetic threshold checks passed.")
        if args.data:
            verify()
