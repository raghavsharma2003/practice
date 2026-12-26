"""Usage: python anonymous_check.py venue_anon.csv

All intervals are unadjusted two-sided 95% percentile intervals. One draw
selects entire pairs, keeping arms, conditions, targets and orders together.
"""
import csv
import sys

import numpy as np


def read_panels(filename):
    with open(filename, newline="") as data:
        rows = list(csv.DictReader(data))
    if not rows:
        raise ValueError("Empty file")
    arms = sorted({int(r["arm"]) for r in rows})
    if len(arms) != 7:
        raise ValueError("Expected seven arms")
    # Axes: arm, pair, target, order, high, swapped.
    shape = (len(arms), 18, 2, 2, 2, 2)
    for panel in sorted({r["panel"] for r in rows}):
        values = np.full((3,) + shape, np.nan)
        winner = np.full(shape, "", dtype="U1")
        for row in rows:
            if row["panel"] != panel:
                continue
            key = (arms.index(int(row["arm"])),) + tuple(
                int(row[field]) for field in ("pair", "target", "order", "high", "swapped")
            )
            if any(i < 0 or i >= n for i, n in zip(key, shape)) or winner[key]:
                raise ValueError(f"Invalid or duplicate key {panel} {key}")
            p, q, kl = (float(row[field]) for field in ("other_p", "true_p", "kl"))
            w = row["winner"]
            if not (p > 0 and q > 0 and p + q <= 1 + 1e-8 and kl >= 0):
                raise ValueError(f"Invalid probability or KL at {panel} {key}")
            if w not in ("o", "t", "x") or (w == "o" and p < q) or (w == "t" and q < p):
                raise ValueError(f"Inconsistent winner at {panel} {key}")
            values[(slice(None),) + key] = p, q, kl
            winner[key] = w
        if not np.isfinite(values).all():
            raise ValueError(f"Incomplete or nonfinite data for panel {panel}")
        yield panel, arms, *values, winner


def ci(samples):
    return np.percentile(samples, [2.5, 97.5])


def interval(samples):
    lo, hi = ci(samples)
    return f"[{lo:+.7f}, {hi:+.7f}]"


def effects(values, draws):
    swap = values[..., 1] - values[..., 0]
    cells = swap[..., 1] - swap[..., 0]
    by_pair = cells.mean(axis=(2, 3))
    d = swap.mean(axis=(1, 2, 3))
    return d, cells, by_pair, by_pair[:, draws].mean(axis=-1)


def analyze(panel, arms, p, q, kl, winner, draws):
    print(f"\nPanel {panel}, 18 pairs, 72 swapped items per arm at each level")
    d, cells, pairs, boots = effects(p, draws)
    ld, lcells, lpairs, lboots = effects(np.log(p / q), draws)
    print("arm     D_low    D_high      effect     95% interval"
          "                 log D_low log D_high  log effect   95% interval"
          "                 t->o o->t x-involved (low to high, swapped)")
    for i, arm in enumerate(arms):
        low, high = winner[i, ..., 0, 1], winner[i, ..., 1, 1]
        to = np.sum((low == "t") & (high == "o"))
        ot = np.sum((low == "o") & (high == "t"))
        x = np.sum((low == "x") | (high == "x"))
        print(f"{arm:3} {d[i,0]:9.6f} {d[i,1]:9.6f} {pairs[i].mean():+11.7f} "
              f"{interval(boots[i])} {ld[i,0]:10.6f} {ld[i,1]:10.6f} "
              f"{lpairs[i].mean():+11.7f} {interval(lboots[i])} {to:4} {ot:4} {x:4}")

    passed = []
    points = pairs.mean(axis=1)
    for i, arm in enumerate(arms):
        sign = np.sign(points[i])
        keep = np.arange(len(arms)) != i
        gaps = sign * (points[i] - points[keep])
        gap_boot = sign * (boots[i] - boots[keep])
        lower = np.percentile(gap_boot, 2.5, axis=1)
        if (abs(points[i]) >= .08 and ci(sign * boots[i])[0] > 0
                and np.all(gaps >= .03) and np.all(lower > 0)):
            passed.append(arm)

        # The reference KL is the row-matched divergence of the proposed arm.
        # The binary CSV "target" is an item index, not the reference KL.
        err = abs(kl[keep] - kl[i])
        tolerance = .0001 + .005 * kl[i]
        misses = np.sum(err > tolerance)
        print(f"arm {arm}: sign {sign:+.0f}, min gap {gaps.min():+.7f}, "
              f"min lower {lower.min():+.7f}, KL misses {misses}/{err.size}")
        if misses == 0 or abs(points[i]) >= .08:
            print(f"  max KL discrepancy {err.max():.8g}, "
                  f"max fraction of tolerance {(err / tolerance).max():.6f}")
            for other, gap, samples in zip(np.array(arms)[keep], gaps, gap_boot):
                print(f"  signed advantage over {other}: {gap:+.7f} {interval(samples)}")
            print("  effect by target (row) and order (column)")
            print("  probability\n", cells[i].mean(axis=0))
            print("  natural log ratio\n", lcells[i].mean(axis=0))
            print("  means of other, true and residual probabilities "
                  "(low/high by aligned/swapped)")
            print(np.stack([m[i].mean(axis=(0, 1, 2)) for m in (p, q, 1 - p - q)], axis=-1))
            ref_gaps = sign * (pairs[i] - pairs[keep])
            loo = (ref_gaps.sum(axis=1, keepdims=True) - ref_gaps) / 17
            print("  omissions reducing min gap below .03 (pair, gap)",
                  [(j, round(float(gap), 7)) for j, gap in enumerate(loo.min(axis=0))
                   if gap < .03])
    print(f"Arms passing effect and all advantages in panel {panel}: {passed}")


if __name__ == "__main__":
    indices = np.random.default_rng(97931).integers(18, size=(50_000, 18))
    for data in read_panels(sys.argv[1]):
        analyze(*data, indices)
