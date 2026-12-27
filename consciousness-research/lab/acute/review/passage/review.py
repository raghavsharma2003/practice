"""Blind PASSAGE audit from reverse-order tapes alone. Run from acute/.

python review/passage/review.py [outputs/passage_replay] > /tmp/passage-check.json
python review/passage/review.py --test

The additional own_hits and own_joint use each role’s own pair.
All rates are fractions. The anchor pair for either role is always the self
pair, except when checking original unrestricted endpoint replication. Signed
amounts are totals over blocks, cases and the indicated seed(s). numeric_pass
checks only self outcome thresholds. Replication, dose and positive change
credit are separate checks. This program does not attest to repeat provenance.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SEEDS = (618301, 618302, 618303)
# Minimum excess wins per hundred, with each family tested separately.
TESTS = {
    "pc64": {"rotate_pc64": 20, "random64": 20},
    "ai": {"rotate_ai": 20, "random16": 20, "human": 10, "object": 10},
}


def check(condition, context):
    if not condition:
        raise ValueError(context)


def contributions(levels, parts):
    """Last axis of levels indexes depth. Parts end in (depth, two edits)."""
    t = np.diff(levels)
    p, r = np.moveaxis(parts - levels[..., :-1, None], -1, 0)
    interaction = t - p - r
    a = p + interaction / 2
    b = r + interaction / 2
    np.testing.assert_allclose((a + b).sum(-1), levels[..., -1] - levels[..., 0],
                               rtol=1e-11, atol=1e-10)
    amounts = dict(t=t, a=a, b=b, p=p, r=r, interaction=interaction,
                   abs_t=abs(t), abs_a=abs(a), abs_b=abs(b),
                   abs_interaction=abs(interaction),
                   cancellation=(abs(a) + abs(b) - abs(t)) / 2,
                   positive=t.clip(min=0), negative=t.clip(max=0),
                   credit=(t - abs(b)).clip(min=0))
    return {k: v.sum(-1) for k, v in amounts.items()}


def read_seed(folder, meta, seed):
    m = meta["model"]
    depth, tail = {"H": (48, 10), "R": (32, 6)}[m]
    prefix = folder / f"{m}.{seed}"
    digest = hashlib.sha256(json.dumps(meta, separators=(",", ":")).encode()).hexdigest()
    rows = sorted(meta["rows"], key=lambda x: (x["index"], x["name"]))
    ids = sorted({x["index"] for x in rows})
    keys = [[i, role, base] for i in ids for role in (False, True) for base in (0, 1)]
    check([[r["index"], r["name"], d] for r in rows for d in (0, 1)] == keys, "pairs")
    check(all(r["topic"] == r["index"] // 16 in range(48) for r in rows), "topic")
    shape = (len(ids), 2, 2)  # case, role, direction
    original = np.array([[r["clean"], r["pulse"]] for r in rows]).reshape(shape)
    check((original[:, 0, 0] != original[:, 0, 1]).all(), "non-switch")

    def read(kind):
        with gzip.open(f"{prefix}.{kind}.txt.gz") as f:
            obj = json.load(f)
        check((obj["model"], obj["seed"], obj["sha"]) == (m, seed, digest), prefix)
        check([r["key"] for r in obj["records"]] == keys, (prefix, "keys", kind))
        return obj["records"], obj["basis"]

    runs, basis = read("passage")
    steps, parts_basis = read("steps")
    check({k: basis[k] for k in TESTS} == parts_basis, (prefix, "basis"))
    out = {}

    def array(data, *dims):
        x = np.asarray(data, dtype=np.float64)
        check(x.shape == (len(keys), *dims) and np.isfinite(x).all(), (prefix, x.shape))
        return x.reshape(*shape, *dims)

    methods = set(runs[0]["scores"])
    check(all(set(r["scores"]) == methods for r in runs), (prefix, "scores"))
    scores = {k: array([r["scores"][k] for r in runs], 4 if k == "base" else 9)
              for k in sorted(methods)}
    np.testing.assert_array_equal(scores["base"], scores["donor"][:, :, ::-1, :4])
    out["anchors"] = scores["base"][..., 0] == original
    sign = np.array([1, -1])
    for k, s in scores.items():
        winner = s[..., 0]
        check(((winner == np.floor(winner)) & (winner >= 0)).all(), (prefix, k))
        check((s[..., 3] >= s[..., 1:3].max(-1)).all(), (prefix, k, "winner logit"))
        same = winner[..., None] == original[:, :1, None, :]
        check((~same | (s[..., 3:4] == s[..., 1:3])).all(), (prefix, k, "anchor logit"))
        out["own", k] = winner == original[:, :, ::-1]
        out["win", k] = winner == original[:, :1, ::-1]
        out["gap", k] = sign * (s[..., 2] - s[..., 1])

    levels = array([r["levels"] for r in steps], depth + 1, 2)
    np.testing.assert_array_equal(levels[..., 0, :], scores["base"][..., 1:3])
    np.testing.assert_array_equal(levels[..., -1, :], scores["donor"][..., 1:3])
    g = (levels[..., 1] - levels[..., 0]) * sign[:, None]
    with np.load(f"{prefix}.passage.npz", allow_pickle=False) as energy:
        for k in TESTS:
            parts = array([r["parts"][k] for r in steps], depth, 2, 2)
            gp = (parts[..., 1] - parts[..., 0]) * sign[:, None, None]
            for metric, values in contributions(g, gp).items():
                out["signed", k, metric] = values
            for method in (k, "rotate_" + k):
                values = array(energy[method], depth, tail, 5)
                check((values[..., :3] >= 0).all(), (prefix, "energy"))
                actual = values[..., 1].sum((-1, -2))
                np.testing.assert_allclose(actual, scores[method][..., 5], rtol=1e-11)
                out["power", method] = actual
    return out


def resamples():
    topics = (np.random.default_rng(482803).integers(16, size=(100000, 3, 16))
              + np.arange(3)[None, :, None] * 16)
    weights = np.zeros((len(topics), 48), dtype=np.int64)
    np.add.at(weights, (np.arange(len(topics))[:, None], topics.reshape(-1, 48)), 1)
    return weights


def limits(wins, key, topics, weights):
    # Sum the three equally weighted votes by topic before sampling clusters.
    controls = TESTS[key]
    totals = np.zeros((48, len(controls)), dtype=np.int64)
    for j, control in enumerate(controls):
        np.add.at(totals[:, j], topics, wins[key].sum(0) - wins[control].sum(0))
    denominators = weights @ np.bincount(topics, minlength=48) * len(SEEDS)
    check((denominators > 0).all(), "empty topic draw")
    draws = (weights @ totals) / denominators[:, None]
    q = np.quantile(draws, .025 / (4 * len(controls)), axis=0, method="linear")
    return dict(zip(controls, q.tolist()))


def points(wins, key):
    n = wins[key].size
    hits = int(wins[key].sum())
    left = int(wins["outside_" + key].sum())
    excess = {k: hits - int(wins[k].sum()) for k in TESTS[key]}
    passed = (2 * hits >= n and 4 * left <= n and
              all(100 * excess[k] >= n * pct for k, pct in TESTS[key].items()))
    return dict(recovery=hits / n, complement=left / n,
                advantages={k: v / n for k, v in excess.items()},
                positive=min(excess.values()) > 0, point_pass=passed)


def dose(projected, rotated):
    inside = (5 * rotated >= 4 * projected) & (5 * rotated <= 6 * projected)
    ratio = float(rotated.sum() / projected.sum()) if projected.sum() > 0 else None
    enough = int(inside.sum()) * 10 >= 9 * inside.size
    return dict(ratio=ratio, outside=float((~inside).mean()),
                matched=ratio is not None and .95 <= ratio <= 1.05 and enough)


def direction(data, role, base, topics, weights):
    wins = {k[1]: x[:, :, role, base] for k, x in data.items() if k[0] == "win"}
    own = {k[1]: x[:, :, role, base] for k, x in data.items() if k[0] == "own"}
    result = {}
    for label, subset in [("pool", slice(None)), *zip(SEEDS, range(len(SEEDS)))]:
        votes = {k: v[subset] for k, v in wins.items()}
        row = result[str(label)] = {
            "n": votes["base"].size,
            "hits": {k: int(v.sum()) for k, v in votes.items()},
            "own_hits": {k: int(v[subset].sum()) for k, v in own.items()},
            "own_joint": {k: int(data["own", k][subset, :, role].all(-1).sum()) for k in own},
            "mean_gap": {k: float(data["gap", k][subset, :, role, base].mean()) for k in votes},
            "joint_hits": {k: int(data["win", k][subset, :, role].all(-1).sum()) for k in votes},
            "anchor_failures": int((~data["anchors"][subset, :, role, base]).sum()),
        }
        for method in TESTS:
            signed = {k[2]: float(v[subset, :, role, base].sum())
                      for k, v in data.items() if k[:2] == ("signed", method)}
            positive = signed["positive"]
            signed["share"] = signed["credit"] / positive if positive else None
            signed["half"] = positive > 0 and 2 * signed["credit"] >= positive
            row[method] = dict(**points(votes, method), signed=signed,
                               dose=dose(data["power", method][subset, :, role, base],
                                         data["power", "rotate_" + method][subset, :, role, base]))
    if role == 0:
        for key in TESTS:
            test = result["pool"][key]
            lower = test["lower"] = limits(wins, key, topics, weights)
            seeds = [result[str(s)][key] for s in SEEDS]
            test["all_seed_points"] = all(r["point_pass"] for r in seeds)
            test["numeric_pass"] = (test["point_pass"] and min(lower.values()) > 0
                                    and all(r["positive"] for r in seeds))
    return result


def review(folder):
    weights = resamples()
    report = {}
    for m in "HR":
        meta = json.loads(Path(m + ".passage.json").read_text())
        check(meta["model"] == m, m)
        topics = np.array([i // 16 for i in sorted({r["index"] for r in meta["rows"]})])
        runs = [read_seed(folder, meta, s) for s in SEEDS]
        check(all(r.keys() == runs[0].keys() for r in runs), "seed methods")
        data = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
        report[m] = {name: {order: direction(data, role, base, topics, weights)
                            for base, order in enumerate(("induce", "repair"))}
                     for role, name in enumerate(("self", "name"))}
    pooled = [r["pool"] for m in "HR" for r in report[m]["self"].values()]
    report["anchors_reproduced"] = all(r["anchor_failures"] == 0 for r in pooled)
    report["numeric_pass"] = {k: all(r[k]["numeric_pass"] for r in pooled) for k in TESTS}
    return report


def self_test():
    signed = contributions(np.array([-2., 1., 1., 0.]), np.array([[0, -2], [5, -3], [-1, 2]]))
    for k, expected in dict(a=4.5, b=-2.5, abs_a=8.5, abs_b=5.5, t=2, abs_t=4,
                            interaction=1, cancellation=5, positive=3, negative=-1,
                            credit=2.5).items():
        check(signed[k] == expected, k)
    projected = np.zeros(10)
    check(not dose(projected, projected)["matched"], "undefined dose")
    projected[2:] = 1
    rotated = projected.copy()
    rotated[0] = .4
    check(dose(projected, rotated) == dict(outside=.1, ratio=1.05, matched=True), "dose")
    votes = {k: np.arange(20) < v for k, v in
             dict(ai=10, outside_ai=5, rotate_ai=6, random16=6, human=8, object=8).items()}
    check(points(votes, "ai")["point_pass"], "inclusive cutoffs")
    votes["human"][8] = True
    check(not points(votes, "ai")["point_pass"], "secondary advantage")
    weights = np.zeros((3, 48), dtype=int)
    weights[:, [0, 1, 17]] = [[1, 1, 1], [0, 1, 2], [1, 2, 0]]
    wins = dict(pc64=np.array([[1, 1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]),
                rotate_pc64=np.zeros((3, 4), dtype=int), random64=np.array([[0, 0, 1, 0]] * 3))
    lower = limits(wins, "pc64", np.array([0, 0, 1, 17]), weights)
    np.testing.assert_allclose([lower["rotate_pc64"], lower["random64"]],
                               [2 * .025 / 8 / 3, -1 / 3 + 2 * .025 / 8 / 6])
    check((resamples().reshape(-1, 3, 16).sum(-1) == 16).all(), "writer strata")
    print("PASSAGE arithmetic tests passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
    else:
        path = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/passage_replay")
        print(json.dumps(review(path), allow_nan=False, indent=2))
