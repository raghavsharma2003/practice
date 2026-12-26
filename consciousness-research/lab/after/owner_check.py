"""Blinded panel review. Usage: python owner_check.py /path/to/table.csv"""
import csv
from itertools import combinations
import sys
import numpy as np


def read_table(path):
    with open(path, newline="", encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    panels = sorted({row['panel'] for row in data})
    seeds, lessons, methods, players, items, orders = (
        sorted({int(row[field]) for row in data})
        for field in ("seed", "lesson", "method", "player", "item", "order")
    )
    assert len(seeds) == 3 and len(lessons) == 6 and players == [0, 1, 2]
    assert len(items) == 8 and orders == [0, 1]
    shape = tuple(map(len, (panels, methods, players, seeds, lessons, items, orders)))
    assert len(data) == np.prod(shape)
    table = np.full(shape + (8,), np.nan)
    for r in data:
        idx = (panels.index(r['panel']), methods.index(int(r['method'])), int(r['player']),
               seeds.index(int(r['seed'])), lessons.index(int(r['lesson'])),
               items.index(int(r['item'])), int(r['order']))
        assert np.isnan(table[idx]).all(), ("duplicate", idx)
        table[idx] = [float(r[key]) for key in
                      ("p00", "p01", "p10", "p11", "top0", "top1", "kl0", "kl1")]
    assert np.isfinite(table).all()
    assert (table[..., :4] >= 0).all() and np.isin(table[..., 4:6], (-1, 0, 1)).all()
    for branch in [0, 1]:
        p0, p1 = table[..., branch*2], table[..., branch*2+1]
        top = table[..., branch + 4]
        assert np.all(p0 + p1 <= 1 + 1e-7)
        assert np.all((top != 0) | (p0 >= p1)) and np.all((top != 1) | (p1 >= p0))
        assert np.all((top != -1) | (1 - p0 - p1 >= np.maximum(p0, p1) - 1e-7))
    print("complete balanced table", shape, "seed order", seeds, "lesson order", lessons)
    return panels, methods, table


def interval(boots):
    return np.quantile(boots, [.025, .975], axis=-1)


def fmt(mean, samples):
    lower, upper = interval(samples)
    return f"{mean:+.6f} [{lower:+.6f},{upper:+.6f}]"


def analyze(panels, methods, table):
    p00, p01, p10, p11, t0, t1, kl0, kl1 = np.moveaxis(table, -1, 0)
    C = (p00 - p01 - p10 + p11) / 2
    pos = (t0 == 0) & (t1 == 1)
    neg = (t0 == 1) & (t1 == 0)
    net = pos.astype(float) - neg
    other = (t0 == -1) | (t1 == -1)
    # These values are repeated across rows. Count KL once per lesson-method-branch.
    kl = np.stack([kl0, kl1], axis=-1)
    assert np.all(np.ptp(kl, axis=(2, 5, 6)) == 0)
    kl = kl[:, :, 0, :, :, 0, 0, :]
    print("KL n", kl.size, "range", kl.min(), kl.max(), "outside", (np.abs(kl - .01) > .0001).sum())

    # Draw 6 lessons per seed, carrying all methods/players/orderings in each draw.
    ix = np.random.default_rng(2961).integers(0, 6, (50000, 3, 6)) + 6*np.arange(3)[None, :, None]
    def reduce(arr):
        lesson = arr.mean(axis=(-1, -2))
        seed = lesson.mean(axis=-1)
        grand = seed.mean(axis=-1)
        samples = np.empty(grand.shape + (len(ix),))
        for idx in np.ndindex(grand.shape):
            samples[idx] = lesson[idx].ravel()[ix].mean(axis=(1, 2))
        return lesson, seed, grand, samples
    lessons, seeds, means, boot = reduce(C)
    _, _, switches, swboot = reduce(net)
    lower, upper = interval(boot)
    thresholds = np.array([.10, .10, .05])
    for i, panel in enumerate(panels):
        print("\nPanel", panel, "Player-specific 95% percentile intervals, conditional on seeds")
        for j, method in enumerate(methods):
            k = i, j
            passes = np.all(means[k] >= thresholds)
            reverse = np.all(means[k] <= -thresholds) and np.all(upper[k] < 0)
            print("method", method, "pass", passes, "all lower>0", np.all(lower[k] > 0),
                  "reverse", reverse, "KL range", kl[k].min(), kl[k].max(),
                  "outside", (np.abs(kl[k] - .01) > .0001).sum())
            for a in range(3):
                key = i, j, a
                print(f" p{a} C", fmt(means[key], boot[key]),
                      "seeds", seeds[key].round(4),
                      "lessons +/-", np.sum(lessons[key] > 0), np.sum(lessons[key] < 0),
                      "order", C[key].mean(axis=(0, 1, 2)).round(4),
                      "p00-p10, p11-p01", np.round([(p00[key]-p10[key]).mean(), (p11[key]-p01[key]).mean()], 4),
                      "p00-p01, p11-p10", np.round([(p00[key]-p01[key]).mean(), (p11[key]-p10[key]).mean()], 4))
                print(f" p{a} switch", fmt(switches[key], swboot[key]), "counts +/-/any -1/total",
                      pos[key].sum(), neg[key].sum(), other[key].sum(), pos[key].size)
        print("Paired within-panel method differences, players 0,1,2 (95% pointwise)")
        for j, h in combinations(range(len(methods)), 2):
            print(f"{methods[j]} minus {methods[h]}",
                  " ".join(fmt(means[i,j,a]-means[i,h,a], boot[i,j,a]-boot[i,h,a]) for a in range(3)))
        print("Paired within-method player differences (95% pointwise)")
        for j, method in enumerate(methods):
            print(method, " ".join(f"{a}-{b}: " + fmt(means[i,j,a]-means[i,j,b], boot[i,j,a]-boot[i,j,b])
                                   for a, b in combinations(range(3), 2)))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python owner_check.py /path/to/table.csv")
    analyze(*read_table(sys.argv[1]))
