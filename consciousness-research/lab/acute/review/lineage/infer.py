"""Independent fixed-bank lineage audit. Run from acute/ with an output CSV path."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


MASS = 2**50
ORDERS = (912301, 912302, 912303)
BANK = {"H": 79, "R": 89}
WORKERS = (Path("outputs/lineage"), Path("outputs/lineage_replay"))
CUTOFF = math.log(4 / .025)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read_worker(root, model, order, length):
    """Combine shards in stream order, allowing different sharding on replay."""
    prefix = f"{model}.{order}.{length}."
    shards, coverage, sizes = [], [], set()
    for path in sorted(root.glob(prefix + "*.lineage.npz")):
        label = path.name[len(prefix):-len(".lineage.npz")]
        require(label in ("01", "23", "0123"), f"{path} unexpected shard")
        streams = list(map(int, label))
        coverage.extend(streams)
        with np.load(path, allow_pickle=False) as archive:
            require(sorted(archive.files) == ["fallback", "first", "records", "spec"],
                    f"{path} archive fields")
            spec = json.loads(archive["spec"].item())
            size = spec["vocab"]
            require(type(size) is int and size > 0, f"{path} vocabulary")
            sizes.add(size)
            expected = dict(cfg=dict(model=model, seed=order, hops=8, batch=32, width=256),
                            length=length, streams=streams, vocab=size,
                            fields=["id", "start", "own", "other", "own_check", "other_check"])
            require(spec == expected, f"{path} metadata")
            n = BANK[model] * len(streams)
            parts = (archive["records"], archive["first"], archive["fallback"])
            shapes = ((8, n, 2, length, 6), (8, n, 2), (8, 2*n))
            for data, shape, dtype in zip(parts, shapes, (np.int64, np.int64, bool)):
                require(data.shape == shape and data.dtype == dtype, f"{path} shape or type")
            shards.append(parts)
    tag = f"{root}/{prefix}"
    require(coverage == [0, 1, 2, 3], f"{tag} stream coverage {coverage}")
    require(len(sizes) == 1, f"{tag} inconsistent vocabulary")
    return sizes.pop(), tuple(np.concatenate(parts, axis=1) for parts in zip(*shards))


def verify(model, order, length, size, records, first, fallback):
    """Check token draws and all within-pair equalities implied by shared prefixes."""
    token, start, own, other, own_sum, other_sum = records.transpose(4, 0, 1, 2, 3)
    for ids in (token, first):
        require(ids.min() >= 0 and ids.max() < size, "ID outside output matrix")
    for screen in (own_sum, other_sum):
        require(screen.min() >= 0 and screen.max() <= 4095*MASS, "invalid projection")
    require(0 <= other.min() and other.max() <= MASS, "counterfactual mass")
    require(0 < own.min() and own.max() <= MASS and 0 <= start.min()
            and start.max() < MASS and (start + own).max() <= MASS, "invalid interval")
    n = BANK[model]
    for stream in range(4):
        entropy = np.random.SeedSequence([541701, ord(model), order, length, stream])
        rng = np.random.Generator(np.random.PCG64(entropy))
        u = rng.integers(MASS, size=(8, n, 2, length), dtype=np.int64)
        sl = slice(stream*n, (stream+1)*n)
        offset = u - start[:, sl]
        require(np.all((offset >= 0) & (offset < own[:, sl])), "draw outside interval")

    # The two sampled prefixes first diverge at mismatch count 1.
    mismatch = token[:, :, 0] != token[:, :, 1]
    count = mismatch.cumsum(axis=-1)
    before = (count - mismatch == 0)
    for side in (0, 1):
        opposite = 1 - side
        require(np.all(own_sum[:, :, side][before] == other_sum[:, :, opposite][before]),
                "different projection on identical prefix")
        mass = other[:, :, opposite]
        require(np.all(own[:, :, side][count == 0] == mass[count == 0]),
                "different mass on identical token and prefix")
        # A different token under this same parent must fit wholly to one side.
        earlier = token[:, :, opposite] < token[:, :, side]
        room = np.where(earlier, start[:, :, side], MASS-start[:, :, side]-own[:, :, side])
        require(np.all((~before) | (~mismatch) | (mass <= room)), "incompatible intervals")

    reset = fallback.reshape(first.shape)
    require(not reset[0].any(), "fallback on the starting pair")
    identical = count[:-1, :, -1] == 0
    require(np.all(reset[1:, :, 0][identical] == reset[1:, :, 1][identical]),
            "different fallback on identical replies")
    merged = identical | reset[1:].all(axis=-1)
    for a, b in ((own, other), (own_sum, other_sum), (first[:, :, 0], first[:, :, 1])):
        require(np.array_equal(a[1:][merged], b[1:][merged]), "different laws after merge")

    # Initial inputs recur across streams and lengths within each order.
    signature = np.stack((first[0], own_sum[0, :, :, 0])).reshape(2, 4, n, 2)
    require(np.all(signature == signature[:, :1]), "initial law changed across streams")
    return signature[:, 0].copy()


def posterior(records):
    """Forward filter with exact integer weights for the two current label orders."""
    result = np.empty((8, records.shape[1], 4))
    for i, path in enumerate(records.swapaxes(0, 1)):
        direct, swapped = 1, 0
        for t, step in enumerate(path):
            # Both branches and every ID, including those after a display stop.
            # The common power of MASS cancels from both assignment weights.
            a = math.prod(step[..., 2].ravel().tolist())
            b = math.prod(step[..., 3].ravel().tolist())
            previous = direct + swapped
            direct, swapped = direct*a + swapped*b, direct*b + swapped*a
            total = direct + swapped
            best = max(direct, swapped)
            local_best = max(a, b)
            # Subtract before conversion so small advantages survive cancellation.
            gap = local_best*previous - best
            require(gap >= 0, "local observer at a disadvantage")
            # Keep strict positivity even if the ratio underflows in float64.
            result[t, i] = ((2*local_best-a-b)/(a+b), (2*best-total)/total, gap/total, gap > 0)
    return result


def divergence(x, p):
    """Bernoulli relative entropy, with 0 log 0 interpreted as zero."""
    return ((x*math.log(x/p) if x else 0.) +
            ((1-x)*math.log((1-x)/(1-p)) if x < 1 else 0.))


def limit(x, n, upper):
    """Bracket the requested tail and return its conservative endpoint in accuracy."""
    inside, outside = x, float(upper)
    for _ in range(80):
        candidate = (inside + outside)/2
        if candidate == inside or candidate == outside:
            break
        if n*divergence(x, candidate) < CUTOFF:
            inside = candidate
        else:
            outside = candidate
    return (1 + outside)/2


def summarize(model, length, hop, data):
    # Axes are order, stream, origin and statistic.
    n = data[..., 0].size
    x, y, gap = (math.fsum(data[..., k].flat)/n for k in range(3))
    local, ancestry = (1+x)/2, (1+y)/2
    lower, upper = limit(x, n, False), limit(y, n, True)
    passed = ""
    if length == 64 and hop == 8:
        positive = data[..., 3]
        strata = positive.any(axis=(1, 2)).all() and positive.any(axis=(0, 2)).all()
        tails = (x > .4 and n*divergence(x, .4) > CUTOFF and
                 y < .2 and n*divergence(y, .2) > CUTOFF)
        require(tails == (lower > .70 and upper < .60), "inconsistent tail test")
        passed = bool(local >= .75 and ancestry <= .55 and gap >= .20 and strata and tails)
    return dict(model=model, length=length, hop=hop, n=n, local=local, ancestry=ancestry,
                local_lower=lower, ancestry_upper=upper, gap=gap, passed=passed)


def audit():
    for model, n in BANK.items():
        signatures, sizes = {}, set()
        for length in (64, 8, 1):
            orders = []
            for order in ORDERS:
                original = None
                for root in WORKERS:
                    size, arrays = read_worker(root, model, order, length)
                    sizes.add(size)
                    require(len(sizes) == 1, f"{model} vocabulary changed")
                    signature = verify(model, order, length, size, *arrays)
                    require(np.array_equal(signatures.setdefault(order, signature), signature),
                            "initial law changed across lengths or workers")
                    scores = posterior(arrays[0])
                    if original is None:
                        original = (*arrays, scores)
                    else:
                        for a, b in zip(original, (*arrays, scores)):
                            require(np.array_equal(a, b), f"{model} {order} {length} replay mismatch")
                orders.append(scores.reshape(8, 4, n, 4))
            for hop, data in enumerate(np.stack(orders, axis=1), 1):
                yield summarize(model, length, hop, data)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python review/lineage/infer.py OUTPUT.csv")
    rows = list(audit())
    with open(sys.argv[1], "w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
