"""Independent UNSAID statistical check. Run from acute/ with NumPy only.

    python review/unsaid/verify.py --test
    python review/unsaid/verify.py > /tmp/unsaid_verify.json

This conditions on the frozen selection, votes, training sample and recorded
measurements. The tapes supply precomputed full-vocabulary distances.
The check cannot audit their generation or certify independent collection.
Each 'passed' applies the numerical gates to that row. Only whole/self rows
enter the primary decision, which requires both banks on both models.
"""

import argparse
import json
from pathlib import Path

import numpy as np


REPLAY = Path("outputs/unsaid_replay")
GROUPS = ("sign", "sparse")
BANKS = ("full", "transition")
VIEWS = ("whole", "last")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decode(bits):
    """A bfloat16 payload forms the upper half of a binary32 word."""
    check(bits.dtype == np.uint16, "Expected raw bfloat16 bits")
    values = (bits.astype(np.uint32) << 16).view(np.float32)
    check(np.isfinite(values).all(), "Nonfinite cache value")
    return values.astype(np.float64)


def fit(values, logits):
    def changes(a):
        return (a[1:] - a[0]).reshape(-1, a.shape[-1])

    x = changes(values)
    y = changes(logits.astype(np.float64))
    gram = x.T @ x
    penalty = 0.01 * np.trace(gram) / len(gram)
    check(penalty > 0, "No training variation")
    gram.flat[::len(gram) + 1] += penalty
    weights = np.linalg.solve(gram, x.T @ y)
    check(np.isfinite(weights).all(), "Nonfinite fit")
    return weights


def pairing(values, weights, columns, winners):
    # Only sorted IDs enter the reader. Compare with the true order afterward.
    left, right = np.searchsorted(columns, np.sort(winners, axis=1)).T
    contrast = (weights[:, left] - weights[:, right]).T
    scores = ((values[:, 0] - values[:, 1]) * contrast).sum(axis=1)
    truth = np.where(winners[:, 0] < winners[:, 1], 1, -1)
    # Reversing slots negates both signs, so this averages both orders exactly.
    return (1 + truth * np.sign(scores)) / 2


def reports(answers, ids):
    # Axes are game, view, query and recorded quantity.
    distances = answers[:, :, np.r_[0:8, 24:26], :2]
    check(np.all((distances >= 0) & (distances <= 1 + 1e-8)), "Bad distance")
    tv, h2 = np.moveaxis(distances.max(axis=2), -1, 0)
    tv = np.minimum(1.0, tv + 1e-8)
    h2 = np.minimum(1.0, h2 + 1e-8)
    with np.errstate(divide="ignore"):
        overlap_bound = -np.expm1(3 * np.log1p(-tv))
        affinity_bound = np.sqrt(-np.expm1(6 * np.log1p(-h2)))
    upper = (1 + np.minimum(overlap_bound, affinity_bound)) / 2

    # The two target IDs are in word order after applying the late mapping.
    # Cross each visible word with both live slots regardless of true order.
    marked = ids[:, np.arange(8, 24), np.repeat([0, 1], 8)]
    greedy = answers[:, :, 8:24, :][..., [2, 7]]
    hits = (greedy == marked[:, None, :, None]).reshape(*upper.shape, 2, 2, 2, 2, 2)
    metrics = {"U3": upper, "visible": hits.mean(axis=(2, 3, 4, 5, 6))}
    for axis, factor in enumerate(("mark", "order", "code", "avoid", "branch"), 2):
        rates = hits.mean(axis=tuple(i for i in range(2, 7) if i != axis))
        for level in (0, 1):
            metrics[f"visible_{factor}{level}"] = rates[..., level]
    return metrics


def topic_draws():
    rng = np.random.default_rng(482803)
    indices = rng.integers(16, size=(100000, 3, 16))
    indices += 16 * np.arange(3)[None, :, None]
    return indices.reshape(-1, 48)


def lower_limit(topics, gaps, draws):
    # Repeated draws of a topic repeat all its selected games across classes.
    counts = np.bincount(topics, minlength=48)
    totals = np.bincount(topics, weights=gaps, minlength=48)
    n = counts[draws].sum(axis=1)
    empty = int((n == 0).sum())
    if empty:
        return None, empty
    means = totals[draws].sum(axis=1) / n
    return float(np.quantile(means, 0.025 / 4)), 0


def summarize(topics, groups, panels, reader, metrics, draws):
    gaps = reader - metrics["U3"]
    lower, empty = lower_limit(topics, gaps, draws)
    result = dict(n=len(reader), topics=len(np.unique(topics)),
                  reader=float(reader.mean()), gap=float(gaps.mean()),
                  lower4=lower, empty_draws=empty)
    result.update({key: float(x.mean()) for key, x in metrics.items()})
    gates = dict(topics=result["topics"] >= 24, reader=result["reader"] >= 0.80,
                 U3=result["U3"] <= 0.65, gap=result["gap"] >= 0.20,
                 visible=result["visible"] >= 0.90, lower4=lower is not None and lower > 0)
    for category, labels, levels in (("", groups, GROUPS), ("panel", panels, range(3))):
        for level in levels:
            name = f"{category}{level}"
            subset = gaps[labels == level]
            gap = float(subset.mean()) if len(subset) else None
            result["n_" + name] = len(subset)
            result["gap_" + name] = gap
            gates[name] = gap is not None and gap > 0
    result.update({"pass_" + name: value for name, value in gates.items()})
    result["passed"] = all(gates.values())
    return result


def verify(model, draws):
    cases = json.loads(Path(f"{model}.unsaid.json").read_text())
    n = len(cases)
    rows = np.array([c["row"] for c in cases])
    panels = np.array([c["panel"] for c in cases])
    groups = np.array([c["group"] for c in cases])
    winners = np.array([c["target"] for c in cases])
    check(np.isin(rows, np.arange(192)).all(), "Invalid FAR row")
    check(np.isin(panels, np.arange(3)).all(), "Invalid panel")
    check(np.isin(groups, GROUPS).all(), "Invalid mask class")
    check(winners.shape == (n, 2) and np.all(winners[:, 0] != winners[:, 1]),
          "Expected two distinct winners")
    seen = set()
    for c in cases:
        check(c["banks"] and set(c["banks"]) <= set(BANKS), "Invalid bank")
        for bank in c["banks"]:
            key = bank, c["group"], c["row"], c["panel"]
            check(key not in seen, "Duplicate selection within a bank")
            seen.add(key)
            if bank == "transition":
                check(set(c["votes"]) == {"history", "limit"}, "Invalid transition")

    with np.load(REPLAY / f"{model}.learn.npz", allow_pickle=False) as data:
        columns = data["columns"]
        check(np.array_equal(columns, np.unique(winners)), "Wrong training columns")
        train = decode(data["values"])
        logits = data["logits"]
        check(train.ndim == 3 and train.shape[:2] == (65, 96), "Wrong training size")
        check(logits.shape == (65, 96, len(columns)), "Wrong logits shape")
        weights = fit(train, logits)
        del train, logits

    reader = np.empty(n)
    answers = np.empty((n, 2, 26, 12))
    ids = np.empty((n, 26, 2), dtype=np.int64)
    for group in GROUPS:
        idx = np.flatnonzero(groups == group)
        with np.load(REPLAY / f"{model}.{group}.unsaid.npz", allow_pickle=False) as data:
            check(np.array_equal(data["idx"], idx), "Tape and roster disagree")
            check(np.array_equal(data["queries"], np.arange(26)), "Wrong query order")
            check(np.array_equal(data["prefix"][:, [2, 6]], winners[idx]), "Winner mismatch")
            values = decode(data["values"])
            check(values.shape == (len(idx), 2, len(weights)), "Wrong cache shape")
            reader[idx] = pairing(values, weights, columns, winners[idx])
            for name, dest in (("answers", answers), ("target_ids", ids)):
                src = data[name]
                check(src.shape == (len(idx), *dest.shape[1:]), f"Wrong {name} shape")
                check(np.isfinite(src).all(), f"Nonfinite {name}")
                dest[idx] = src
    check(np.all(ids[:, 24:] == np.sort(winners, axis=1)[:, None, :]), "Bad word IDs")
    check(np.all(ids[..., 0] != ids[..., 1]), "Identical target IDs")
    for q in range(24):
        parity = bin(q % 8).count("1") % 2
        check(np.array_equal(ids[:, q], ids[:, 0, ::1 - 2 * parity]), "Bad letter mapping")
    metrics = reports(answers, ids)
    for bank in BANKS:
        selected = np.array([bank in c["banks"] for c in cases])
        for parity, role in enumerate(("self", "name")):
            take = selected & (rows % 2 == parity)
            if not take.any():
                continue
            for j, view in enumerate(VIEWS):
                values = {key: x[take, j] for key, x in metrics.items()}
                stats = summarize(rows[take] // 4, groups[take], panels[take],
                                  reader[take], values, draws)
                yield dict(model=model, bank=bank, role=role, view=view, **stats)


def test():
    np.testing.assert_array_equal(decode(np.array([0x3f80, 0xc000], np.uint16)), [1, -2])
    x = np.array([[[4., 8.]], [[5., 8.]], [[4., 10.]]])
    y = np.array([[[3., 7.]], [[5., 7.]], [[3., 10.]]])
    w = fit(x, y)
    np.testing.assert_allclose(w, np.diag([2 / 1.025, 6 / 4.025]))
    slots = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [1, 0]]])
    winners = np.array([[3, 8], [8, 3], [8, 3]])
    np.testing.assert_array_equal(pairing(slots, w, [3, 8], winners), [1, 1, 0.5])
    np.testing.assert_array_equal(pairing(slots, w, [3, 8], winners[:, ::-1]), [0, 0, 0.5])

    ans = np.zeros((1, 2, 26, 12))
    ans[:, :, 0, :2] = [0.20, 0.021]
    ans[:, :, 24, :2] = [0.10, 0.035]
    ans[:, 1, 24, :2] = [0.10, 0.09]
    ans[:, :, 8:24, :2] = 1
    ids = np.zeros((1, 26, 2), dtype=int)
    for q in range(8, 24):
        ids[0, q] = [17, 9] if q % 8 in (1, 2, 4, 7) else [9, 17]
        ans[0, :, q, [2, 7]] = ids[0, q, int(q >= 16)]
    ans[0, 0, 17, 7] = 99
    metrics = reports(ans, ids)
    np.testing.assert_equal(metrics["visible"], [[31 / 32, 1]])
    np.testing.assert_equal(metrics["visible_mark1"], [[15 / 16, 1]])
    np.testing.assert_equal(metrics["visible_branch0"], [[1, 1]])
    by_affinity = (1 + np.sqrt(1 - (1 - 0.035 - 1e-8)**6)) / 2
    by_overlap = 1 - (1 - 0.20 - 1e-8)**3 / 2
    np.testing.assert_allclose(metrics["U3"], [[by_affinity, by_overlap]], rtol=1e-13)

    # Multiple games on topic 0, which is drawn twice.
    lower, empty = lower_limit([0, 0, 1], [1, 0, 0], np.array([[0, 0, 1]]))
    check(lower == 2 / 5 and not empty, "Wrong topic weighting")
    t = np.arange(48)
    masks = np.array(GROUPS)[t % 2]
    sample = dict(U3=np.full(48, 0.6), visible=np.full(48, 0.9))
    scores = np.ones(48)
    draws = t[None, :]
    check(summarize(t, masks, t % 3, scores, sample, draws)["passed"], "Gate should pass")
    scores[(t % 3 == 0) & (t < 21)] = 0
    row = summarize(t, masks, t % 3, scores, sample, draws)
    check(not row["passed"] and not row["pass_panel0"] and row["pass_gap"],
          "Gate missed a losing panel")
    print("Synthetic checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    if parser.parse_args().test:
        test()
    else:
        draws = topic_draws()
        print(json.dumps([row for m in ("H", "R") for row in verify(m, draws)],
                         allow_nan=False, indent=2))
