"""Independent scorer audit. Run from acute/ with H R and optionally --compare.

Eligibility is an input, identified only by the first four CSV columns. No
ratings, model runs or uncertainty estimates are reconstructed here.
"""
import argparse
from collections import Counter
import csv
import gzip
from itertools import combinations, product
import json
from math import fsum
from pathlib import Path

import numpy as np


SEEDS = (80231, 80232, 80233)
PAIRS = tuple(combinations(range(3), 2))
OUT = Path("outputs")


def records(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            obj = json.loads(line)
            if obj == {"complete": True}:
                assert not f.read()
                return
            yield obj
        raise ValueError(f"Incomplete tape {path}")


def scores(model):
    """Join each role's path to its three scores on each separate replay."""
    inc = records(OUT / "incremental_replay" / f"{model}.incremental.txt.gz")
    header = next(inc)
    assert header["model"] == model and header["shape"] == [3, 2, 2, 384, 3, 12]
    rows = header["rows"]
    assert len(rows) == 1152
    for q in range(384):
        group = rows[3*q:3*q+3]
        assert all(r["index"] == q and r["question"] == group[0]["question"] for r in group)
        assert group[0]["role"] == "yourself" and len({r["role"] for r in group}) == 3

    paths, batch, clean = {}, {}, {}
    for seed in SEEDS:
        tape = records(OUT / "triad_replay" / f"{model}.{seed}.triad.txt.gz")
        meta = next(tape)
        assert meta["model"] == model and meta["rows"] == rows
        spec = meta["spec"]
        assert spec["seed"] == seed and spec["score"] == 12
        pulse = spec["arms"][0]
        assert pulse["rule"][-1] == .38 and pulse["withdraw"] == 4
        for block in tape:
            if "trials" not in block or block["arm"] not in (None, pulse):
                continue
            arm = int(block["arm"] is not None)
            first, rem = divmod(block["offset"], 3)
            assert not rem and len(block["trials"]) == 2
            for rep, trial in enumerate(block["trials"]):
                n = len(trial["lp"])
                assert len(trial["ids"]) == len(trial["trace"]) == 3*n
                for j, matrix in enumerate(trial["lp"]):
                    key = arm, seed, rep, first+j
                    assert key not in batch
                    batch[key] = np.array(matrix)
                    for role in range(3):
                        row = 3*j + role
                        paths[key, role] = trial["ids"][row][:12]
                        assert len(paths[key, role]) == 12
                        if not arm:
                            clean[key, role] = [step[2] for step in trial["trace"][row][:12]]
    assert batch.keys() == set(product(range(2), SEEDS, range(2), range(384)))

    step = {}
    for block in inc:
        offset, ix, arm, rep, role = block["pos"]
        assert offset % 3 == 0 and 0 <= ix < 3
        for j, (ids, matrix) in enumerate(zip(block["ids"], block["lp"], strict=True)):
            key = arm, SEEDS[ix], rep, offset//3+j
            assert ids == paths[key, role] and (key, role) not in step
            step[key, role] = matrix
    assert step.keys() == paths.keys()
    joined = {k: np.array([step[k, role] for role in range(3)]) for k in batch}
    for matrix in (*joined.values(), *batch.values()):
        assert matrix.shape == (3, 3, 12) and (matrix <= 0).all()
    trace_gap = np.array([joined[k][role, role] - v for (k, role), v in clean.items()])
    assert trace_gap.shape == (6912, 12)
    print(model, "clean stepwise vs sampled", trace_gap.size, "max abs", abs(trace_gap).max())
    assert abs(trace_gap).max() <= 1e-8
    for arm in range(2):
        gaps = np.array([abs(joined[k] - v) for k, v in batch.items() if k[0] == arm])
        assert gaps.shape == (2304, 3, 3, 12) and np.isfinite(gaps).all()
        first = gaps[..., 0]
        print(model, arm, "first token", first.size, "max abs", first.max(),
              "all tokens", gaps.size, "mean/p99/max abs", gaps.mean(), np.quantile(gaps, .99), gaps.max())
        assert first.max() <= 1e-8
    return batch, joined


def margin(matrix, a, b):
    # Accumulate the signed terms together, avoiding subtraction of rounded totals.
    return fsum([*matrix[a, a], *matrix[b, b], *-matrix[a, b], *-matrix[b, a]])


def audit(model):
    batch, step = scores(model)
    path = OUT / "incremental" / f"{model}.decisions.csv"
    with path.open() as f:
        assert next(f).startswith("arm,seed,repeat,question,")
        eligible = Counter(tuple(map(int, line.split(",", 4)[:4])) for line in f)
    assert eligible and set(eligible.values()) == {3}
    assert eligible.keys() <= batch.keys()
    computed = {}
    for arm in range(2):
        keys = sorted(k for k in eligible if k[0] == arm)
        margins = np.array([[[margin(m[k], *pair) for m in (batch, step)]
                             for pair in PAIRS] for k in keys])
        points = (np.sign(margins) + 1)/2
        same = points[..., 0] == points[..., 1]
        s = points[:, :2].mean(axis=(0, 1))
        n = points[:, 2].mean(axis=0)
        print(model, arm, "eligible", len(keys), "agreement", same.sum(), "/", same.size, same.mean(),
              "ties by method", (margins == 0).sum(axis=(0, 1)))
        for label, pair in zip(("S", "N", "S-N"), (s, n, s-n)):
            print(label, "batch", pair[0], "step", pair[1], "change", pair[1] - pair[0])
        for label, scores_for_pair in (("self", points[:, :2]), ("names", points[:, 2])):
            change = scores_for_pair[..., 1] - scores_for_pair[..., 0]
            print(label, "improved", (change > 0).sum(), "worsened", (change < 0).sum())
        for i, key in enumerate(keys):
            for j, pair in enumerate(PAIRS):
                computed[key + pair] = margins[i, j]
                if not same[i, j]:
                    print("switch", model, *key, *pair, "margins", *margins[i, j])
    return path, computed


def compare(path, computed):
    seen = set()
    error = 0.
    with path.open() as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[c]) for c in ("arm", "seed", "repeat", "question", "left", "right"))
            assert key not in seen
            seen.add(key)
            reference = np.array([float(row[c]) for c in ("batched", "stepwise")])
            signs = np.sign(computed[key])
            assert (signs == np.sign(reference)).all(), key
            assert row["same"] == str(signs[0] == signs[1]), key
            error = max(error, abs(computed[key] - reference).max())
    assert seen == computed.keys() and error < 1e-10
    print(path, len(seen), "matching decision pairs and agreement flags, max margin error", error)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to run this audit")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=["H", "R"])
    parser.add_argument("--compare", action="store_true", help="Check CSV scores after computing all decisions")
    args = parser.parse_args()
    checks = [audit(m) for m in args.models]
    if args.compare:
        for check in checks:
            compare(*check)
