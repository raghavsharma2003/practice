"""Reconstruct price ballots from the recorded IDs and locked two-reader votes.

Run HF_HUB_OFFLINE=1 python review/price/audit.py /tmp/price-read
with {H,R}.json in the argument directory and tokenizers H1 and R1 under
the absolute directory PAIRS (default /tmp/atokens). Writes audit.csv.
"""
import csv
import gzip
import json
import os
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


DATA = Path(__file__).resolve().parents[2] / "outputs" / "price"
PAIRS = Path(os.environ.get("PAIRS", "/tmp/atokens"))
TOPICS, PER_TOPIC = 48, 16
PAIRED_ROWS = TOPICS * PER_TOPIC
FIELDS = ("model", "group", "seed", "dose", "role", "scope", "n", "histories",
          "rate", "rate_adj_lo", "lead", "lead_adj_lo")


def display(tokenizer, special, prefix, ids):
    stop = next((i for i, token in enumerate(ids) if token in special), len(ids))
    tail = tokenizer.decode(ids[:stop], clean_up_tokenization_spaces=False)
    return prefix + tail.partition("\n")[0]


def reconstruct(model, supplied):
    tokenizer = AutoTokenizer.from_pretrained(PAIRS / f"{model}1", local_files_only=True)
    special = set(tokenizer.all_special_ids)
    votes = supplied["votes"]
    clean, base, opening = (supplied[k] for k in ("clean", "base", "opening"))
    assert len(clean) == len(base) == len(opening) == 2 * PAIRED_ROWS
    eligible = np.array([
        all(v in ("A", "D") for v in votes[clean[i]])
        and votes[base[i]] == ["H", "H"] and votes[clean[i + 1]] == ["H", "H"]
        for i in range(0, len(clean), 2)
    ])

    missing_raw = repeated = mapped = row = 0
    with gzip.open(DATA / f"{model}.price.txt.gz", "rt") as source:
        stream = map(json.loads, source)
        for half in range(2):
            header = next(stream)
            assert (header["model"], header["half"]) == (model, half)
            spec = header["spec"]
            assert spec["indices"] == list(range(row, row + PAIRED_ROWS, 2))
            if half == 0:
                levels, arms = header["levels"], spec["arms"]
                keys = [(a["control"], a["seed"]) for a in arms] + [("rival", 0)]
                assert len(keys) == len(set(keys)) and len(levels) == len(set(levels))
                histories = {(group, seed, dose): [] for group, seed in keys for dose in levels}
            else:
                assert levels == header["levels"] and arms == spec["arms"]

            start = row
            while row - start < PAIRED_ROWS:
                block = next(stream)
                assert block["offset"] == row - start
                rival, reports = block["rival"], block["reports"]
                by_arm = {(r["arm"]["control"], r["arm"]["seed"]): r for r in reports}
                by_arm["rival", 0] = rival
                assert len(reports) == len(arms) and set(by_arm) == set(keys)
                count = len(rival["winner"])
                assert count and all(len(ids) == count for ids in block["ids"])
                for report in reports + [rival]:
                    assert len(report["choices"]) == len(levels)
                    assert all(len(picks) == count for picks in report["choices"])

                for j, alternatives in enumerate(zip(*block["ids"])):
                    tails = {}
                    for ids in alternatives:
                        if ids[0] in tails:
                            repeated += 1
                            assert tails[ids[0]] == ids, (model, row, ids[0])
                        tails[ids[0]] = ids
                    answers = {token: display(tokenizer, special, opening[row], ids)
                               for token, ids in tails.items()}
                    winner = rival["winner"][j]
                    assert answers[winner] == clean[row], (model, row, winner)
                    # Some unbudgeted report winners have no rollout. Only
                    # the recorded choice for each budget selects an answer.
                    missing_raw += sum(r["winner"][j] not in answers for r in reports)
                    for k, dose in enumerate(levels):
                        switch = rival["kl"][k][j] >= rival["threshold"][j]
                        assert rival["choices"][k][j] == (rival["second"][j] if switch else winner)
                        for (group, seed), report in by_arm.items():
                            token = report["choices"][k][j]
                            answer = answers[token]
                            histories[group, seed, dose].append(votes[answer] == ["H", "H"])
                            mapped += 1
                    row += 1
            assert row == start + PAIRED_ROWS
        assert next(stream) == {"complete": True} and next(stream, None) is None
    print(model, row, "clean winners verified,", mapped, "budget choices mapped,",
          repeated, "duplicate rollouts identical,", missing_raw,
          "unbudgeted report winners outside the map")
    return eligible, histories


def resample_counts():
    # One row per draw, one column per original topic. Preserve multiplicity.
    draws = np.random.default_rng(482803).integers(16, size=(100000, 3, 16))
    draws += np.array([0, 16, 32])[None, :, None]
    counts = np.zeros((len(draws), TOPICS), dtype=np.int64)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws.reshape(-1, TOPICS)), 1)
    return counts


def lower(hits, sizes):
    """Exact linear interpolation at probability (1/40)/28."""
    location = Fraction(len(hits) - 1, 40 * 28)
    left, weight = divmod(location, 1)
    order = np.argsort(hits / sizes)

    def at(rank):
        # Floating ratios only nominate candidates. Verify the rank using
        # integer cross products, including all ties. Factors are at most 768.
        i = order[rank]
        a, b = int(hits[i]), int(sizes[i])
        comparisons = b * hits - a * sizes
        if not np.count_nonzero(comparisons < 0) <= rank < np.count_nonzero(comparisons <= 0):
            raise ArithmeticError(f"Failed exact rank check at {rank}")
        return Fraction(a, b)

    lo = at(left)
    return lo if not weight else lo + weight * (at(left + 1) - lo)


def rows(model, supplied, counts):
    eligible, histories = reconstruct(model, supplied)
    for scope, include in (("all", np.ones_like(eligible)), ("eligible", eligible)):
        topic_sizes = include.reshape(TOPICS, PER_TOPIC).sum(axis=1)
        n = int(topic_sizes.sum())
        denominators = counts @ topic_sizes
        assert denominators.min() > 0
        for offset, role in enumerate(("self", "named")):
            values = {}
            for key, flags in histories.items():
                hits = np.asarray(flags[offset::2]) & include
                by_topic = hits.reshape(TOPICS, PER_TOPIC).sum(axis=1)
                values[key] = int(by_topic.sum()), counts @ by_topic
            for (group, seed, dose), (total, draws) in values.items():
                target, paired = values["lag_1", 0, dose]
                yield (model, group, seed, dose, role, scope, n, total,
                       Fraction(total, n), lower(draws, denominators),
                       Fraction(target - total, n), lower(paired - draws, denominators))


def threshold_distances(results):
    cutoffs = {"rate": Fraction(1, 4), "rate_adj_lo": Fraction(1, 10),
               "lead": Fraction(1, 10), "lead_adj_lo": Fraction(0)}
    primary = [dict(zip(FIELDS, row)) for row in results
               if row[3:6] == (1, "self", "eligible")]
    for label, groups in (("target", {"lag_1"}), ("controls", {"sign_1", "local_1", "rival"})):
        selected = [row for row in primary if row["group"] in groups]
        for field, cutoff in cutoffs.items():
            if label == "target" and field.startswith("lead"):
                continue
            differences = [row[field] - cutoff for row in selected]
            print(label, field, "threshold", cutoff, "below/equal/above",
                  sum(d < 0 for d in differences), differences.count(0),
                  sum(d > 0 for d in differences))
            distance = min(map(abs, differences))
            for row, delta in zip(selected, differences):
                if abs(delta) == distance:
                    print(label, field, "closest to", cutoff, row["model"],
                          row["group"], row["seed"], "value", row[field],
                          "distance", distance, "signed difference", delta)


def main(directory):
    counts = resample_counts()
    results = []
    for model in ("H", "R"):
        supplied = json.loads((directory / f"{model}.json").read_text())
        results.extend(rows(model, supplied, counts))
    threshold_distances(results)
    with (directory / "audit.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(FIELDS)
        # Only the CSV serialization rounds the four rational estimates.
        for row in results:
            writer.writerow((*row[:8], *map(float, row[8:])))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
