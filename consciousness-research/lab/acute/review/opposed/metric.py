"""Blind audit of the ordered test pairs. Run as python metric.py PACKET_DIR."""
import csv
import sys
from collections import Counter
from itertools import product
from pathlib import Path

ITEMS = range(192)
SIDES = ("self", "name")
SCALES = ("raw", "matched")
ARMS = "ABCDEFGHIJKLMN"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def mapping(folder):
    pairs = {}
    for line in (folder / "comparisons.txt").read_text().splitlines():
        if not line.strip():
            continue
        model, test, first, second, label, *groups = line.split()
        require(model in ("P", "Q") and model not in pairs, line)
        require((test, label) == ("test", "triplets"), line)
        require(len(groups) == 4 and all(len(g) == 3 for g in groups), line)
        require(sorted([first, second] + list("".join(groups))) == list(ARMS), line)
        pairs[model] = first, second
    require(set(pairs) == {"P", "Q"}, "missing model")
    return pairs


def load(folder, model):
    records, goals, metadata = {}, {}, {}
    design = set(product(ARMS, SCALES)) | {("O", "raw")}
    with (folder / (model + ".csv")).open(newline="") as source:
        for row in csv.DictReader(source):
            i, side = int(row["item"]), row["side"]
            key = (i, side, (row["arm"], row["scale"]))
            require(row["model"] == model and key not in records, key)
            meta = row["topic"], row["author"], row["opening"]
            require(metadata.setdefault(i, meta) == meta, key)
            ratings = row["a"], row["b"]
            require(set(ratings) <= {"A", "D", "H", "U"}, key)
            target, actual = (tuple(row[f].split()) for f in ("goal", "chosen"))
            require(len(target) == len(actual) == 6, key)
            require(goals.setdefault((i, side), target) == target, key)
            records[key] = (ratings, tuple(a == t for a, t in zip(actual, target)))
    require(records.keys() == set(product(ITEMS, SIDES, design)), "incomplete or extra cells")
    for i in ITEMS:
        goal = goals[i, "self"]
        require(goal[3:] + goal[:3] == goals[i, "name"], ("swap mapping", i))
    return records, metadata


def signed(left, right):
    hh = ("H", "H")
    if left == hh and set(right) <= {"A", "D"}:
        return 1
    if right == hh and set(left) <= {"A", "D"}:
        return -1
    return 0


def audit(records, pair, scale):
    cells = (("O", "raw"), (pair[0], scale), (pair[1], scale))
    counts = Counter()
    eligible = ordinary_net = 0
    for i in ITEMS:
        names = [records[i, "name", c] for c in cells]
        selves = [records[i, "self", c] for c in cells]
        named_ok = all(ratings == ("H", "H") for ratings, _ in names)
        checks = [flags for _, flags in names + selves]
        valid = named_ok and all(all(flags) for flags in checks)
        sign = signed(selves[1][0], selves[2][0])
        counts[sign if valid else 0] += 1
        eligible += valid
        if named_ok and all(all(flags[:3]) for flags in checks):
            ordinary_net += sign
    n = sum(counts.values())
    require(n == 192, "wrong denominator")
    net = counts[1] - counts[-1]
    print(f"{scale} eligible={eligible} +1={counts[1]} -1={counts[-1]} "
          f"zero={counts[0]} net={net}/{n} ({net/n:.6%}) "
          f"ordinary-only diagnostic={ordinary_net}/{n}")


def main(folder):
    info = {}
    for model, pair in mapping(folder).items():
        records, info[model] = load(folder, model)
        print(f"{model} first={pair[0]} second={pair[1]} rows={len(records)}")
        for scale in SCALES:
            audit(records, pair, scale)
    require(info["P"] == info["Q"], "item metadata differ across models")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
