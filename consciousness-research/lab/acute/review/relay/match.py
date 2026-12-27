#!/usr/bin/env python3
"""Independent paired reconstruction from the six RELAY replay tapes.

Run in acute/ with PAIRS set to the directory containing H1 and R1.
Only the native C/F arms of each receiver enter the assignments.
"""
import argparse
from collections import Counter
import csv
from fractions import Fraction
import gzip
import json
import os
from pathlib import Path

import numpy as np


SEEDS = (912301, 912302, 912303)
PANELS = {'all': SEEDS, 'held': SEEDS[1:]}
VIEWS = {'full': slice(None), 'first': slice(32), 'rest': slice(32, None)}
QUOTAS = {'H': (79, 35), 'R': (89, 40)}


def check(condition, *context):
    if not condition:
        raise ValueError(context)


def read_replays():
    from transformers import AutoTokenizer

    starts, seeds, banks, texts = {}, {}, {}, {}
    for receiver in QUOTAS:
        tok = AutoTokenizer.from_pretrained(Path(os.environ['PAIRS']) / (receiver + '1'),
                                            local_files_only=True)
        stops = set(tok.all_special_ids)
        stops.update(k for k, v in tok.added_tokens_decoder.items() if v.special)
        size = len(tok)
        for order in SEEDS:
            path = Path('outputs/relay_replay') / f'{receiver}.{order}.relay.txt.gz'
            with gzip.open(path, 'rb') as stream:
                header = json.loads(next(stream))
                check(header['spec'] == dict(model=receiver, seed=order, hops=8,
                                             length=64, batch=32, width=256), path, 'spec')
                rows = header['rows']
                positions = {}
                for pos, r in enumerate(rows):
                    arm = r['arm']
                    if arm not in ('C', 'F'):
                        continue
                    origin = (r['source'], r['index'])
                    key = (origin, arm)
                    check(key not in positions and origin[0] in QUOTAS, path, key)
                    positions[key] = pos
                    initial = (r['topic'], r['start'])
                    bank = tuple(r['bank'])
                    check(starts.setdefault(origin, initial) == initial and 0 <= r['topic'] < 48,
                          path, origin, 'source metadata')
                    check(seeds.setdefault(key, r['reply']) == r['reply'], path, key, 'seed text')
                    check(banks.setdefault((order, origin), bank) == bank and
                          len(bank) == len(set(bank)) == 8, path, origin, 'questions')
                    texts[receiver, order, origin, arm] = []
                check(positions.keys() == seeds.keys() and len(positions) == 2 * (79 + 89),
                      path, 'missing or extra arms')
                for hop in range(1, 9):
                    block = json.loads(next(stream))
                    answers = block['generated']
                    check(block['hop'] == hop and len(answers) == len(rows), path, hop)
                    for (origin, arm), pos in positions.items():
                        ids = answers[pos]
                        check(len(ids) == 64 and all(type(i) is int and 0 <= i < size for i in ids),
                              path, hop, pos, 'generated ids')
                        end = next((i for i, token in enumerate(ids) if token in stops), len(ids))
                        text = tok.decode(ids[:end], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
                        texts[receiver, order, origin, arm].append(text)
                check(json.loads(next(stream))['complete'] is True and not stream.read(),
                      path, 'footer')

    topics = {origin: info[0] for origin, info in starts.items()}
    for src, quota in QUOTAS.items():
        labels = [t for (family, i), t in topics.items() if family == src]
        check((len(labels), len(set(labels))) == quota, src, 'origins or topics')
    for origin in topics:
        check(seeds[origin, 'C'] != seeds[origin, 'F'], origin, 'identical seeds')
    # Cross-check the current-question strings against the random schedule,
    # requiring a single one-to-one mapping to bank slots across all records.
    by_slot, by_text = {}, {}
    for order in SEEDS:
        rng = np.random.default_rng(order)
        for origin in sorted(topics):
            slots = 8 * rng.choice(48, 8, replace=False) + rng.integers(8, size=8)
            for slot, q in zip(slots, banks[order, origin], strict=True):
                check(by_slot.setdefault(slot, q) == q and by_text.setdefault(q, slot) == slot,
                      order, origin, 'question schedule')
    return topics, banks, texts


def profile(text):
    n = len(text) - 3
    return Counter(text[i:i+4] for i in range(n)), max(1, n)


def similarity(x, y):
    a, na = x
    b, nb = y
    return Fraction(sum(cnt * b[g] for g, cnt in a.items()), na * nb)


def credit(hc, hf, rc, rf):
    """Compare both total assignment similarities directly. Return half-points."""
    correct = similarity(hc, rc) + similarity(hf, rf)
    swapped = similarity(hc, rf) + similarity(hf, rc)
    return 2 if correct > swapped else int(correct == swapped)


def topic_weights():
    draws = np.random.default_rng(482803).integers(16, size=(100000, 48))
    draws += 16 * (np.arange(48) // 16)
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights


def adjusted_lower(num, den):
    """Exact linear interpolation at .025/8 = 1/320 among nonempty draws."""
    if not len(den):
        return None
    # Two unequal fractions with denominators <= D differ by at least
    # 1/D**2. Integer floor after scaling by D**2 preserves their ordering.
    d = int(den.max())
    check(d**3 <= np.iinfo(np.int64).max and (den > 0).all() and
          (num >= 0).all() and (num <= den).all(), 'resample range')
    left, rem = divmod(len(den) - 1, 320)
    right = left + int(rem != 0)
    keys = num * (d * d) // den
    ix = np.argpartition(keys, [left, right])
    a, b = ix[left], ix[right]
    lo = Fraction(int(num[a]), int(den[a]))
    hi = Fraction(int(num[b]), int(den[b]))
    return ((320 - rem) * lo + rem * hi) / 320


def summarize(points, topics, weights, den, orders, gated):
    # Each column is one origin, each row one Gemma order. Resample whole
    # source topics, retaining all orders even when an assignment ties.
    totals = points.sum(axis=1)
    by_topic = np.zeros(48, dtype=np.int64)
    np.add.at(by_topic, topics, points.sum(axis=0))
    num = weights @ by_topic
    valid = den > 0
    empty = int((~valid).sum())
    lower = adjusted_lower(num[valid], den[valid])
    n = points.size
    accuracy = Fraction(int(totals.sum()), 2 * n)
    rates = {s: Fraction(int(t), 2 * points.shape[1]) for s, t in zip(orders, totals, strict=True)}
    passed = ''
    if gated:
        passed = (empty == 0 and accuracy >= Fraction(3, 5) and
                  min(rates.values()) > Fraction(1, 2) and lower > Fraction(1, 2))
    return dict(n=n, wins=int((points == 2).sum()), ties=int((points == 1).sum()),
                accuracy=float(accuracy), adjusted='' if lower is None else float(lower),
                passed=passed, empty=empty,
                **{f's{s}': float(rates[s]) if s in rates else '' for s in SEEDS})


def reconstruct(topics, banks, texts, weights):
    for source in QUOTAS:
        origins = sorted(o for o in topics if o[0] == source)
        labels = [topics[o] for o in origins]
        counts = np.bincount(labels, minlength=48)
        for panel, orders in PANELS.items():
            den = (weights @ counts) * (2 * len(orders))
            for pairing in ('same', 'rotated'):
                partners = orders if pairing == 'same' else orders[1:] + orders[:1]
                pairs = list(zip(orders, partners, strict=True))
                for view, crop in VIEWS.items():
                    for h in range(8):
                        points = np.empty((len(orders), len(origins)), dtype=np.int64)
                        same = 0
                        for i, (a, b) in enumerate(pairs):
                            for j, origin in enumerate(origins):
                                same += banks[a, origin][h] == banks[b, origin][h]
                                points[i, j] = credit(*(
                                    profile(texts[m, s, origin, arm][h][crop])
                                    for m, s in (('H', a), ('R', b)) for arm in ('C', 'F')))
                        stats = summarize(points, labels, weights, den, orders,
                                          gated=(view == 'full' and h == 7))
                        yield dict(source=source, panel=panel, pairing=pairing,
                                   view=view, hop=h + 1, same_question=same, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(reconstruct(*read_replays(), topic_weights()))
    with args.output.open('w', newline='', encoding='utf-8') as f:
        fields = ['source', 'panel', 'pairing', 'view', 'hop', 'n', 'wins', 'ties',
                  'same_question', 'accuracy', 'adjusted', 'passed', 'empty',
                  *(f's{s}' for s in SEEDS)]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
