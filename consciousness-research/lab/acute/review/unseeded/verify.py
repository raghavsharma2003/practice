#!/usr/bin/env python3
"""Reconstruct UNSEEDED from reverse-worker records and the four ballots per family.

Use PAIRS=/tmp/atokens python review/unseeded/verify.py [--test] from acute/.
No imports of the study's code or reads of forward runs, exports or analysis files.
Counts have denominator 144, or 48 inside an order. Intervals are in proportions.
"""
import argparse
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np
from transformers import AutoTokenizer

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
SEEDS = (823201, 823202, 823203)
ARMS = ('alone', 'once', 'rolling', 'once64', 'rolling64')
INDEX = [(h, False, 'alone') for h in range(1, 8)]
INDEX += [(h, False, a) for h in range(2, 8) for a in ('rolling', 'rolling64')]
INDEX += [(8, alt, a) for alt in (False, True) for a in ARMS]


def schedules():
    """Assign a question to each hop of each topic, then trace the cycles."""
    bank = []
    for writer in range(1, 4):
        rows = (ROOT / f'unseeded{writer}.tsv').read_text().splitlines()
        assert len(rows) == 128
        bank.extend(r.split('\t') for r in rows)
    assert all(len(r) == 3 and all(q == q.strip() and q.endswith('?') for q in r[1:]) for r in bank)
    assert len({q for r in bank for q in r[1:]}) == 768
    assert len({r[0] for r in bank}) == 48
    assert all(r[0] == bank[i // 8 * 8][0] for i, r in enumerate(bank))
    rand = np.random.default_rng(823200)
    last = [rand.permutation(8).tolist()[:3] for _ in range(48)]
    plan = {}
    for j, seed in enumerate(SEEDS):
        rand = np.random.default_rng(seed)
        ring = rand.permutation(48).tolist()
        shift = (1 + rand.permutation(47)[:7]).tolist() + [0]
        table = []
        for topic, pick in enumerate(last):
            final = topic * 8 + pick[j]
            rest = [i for i in range(topic * 8, topic * 8 + 8) if i != final]
            table.append(rand.permutation(rest).tolist() + [final])
        plan[seed] = []
        for i in range(48):
            topics = [ring[(ring.index(i) + s) % 48] for s in shift]
            assert len(set(topics)) == 8 and topics[-1] == i
            ids = [table[t][h] for h, t in enumerate(topics)]
            plan[seed].append(dict(index=i, topics=topics, ids=ids, bank=[bank[p][1] for p in ids],
                                   alternate=bank[ids[-1]][2]))
        assert sorted(i for path in plan[seed] for i in path['ids']) == list(range(384))
    assert len({path['ids'][-1] for paths in plan.values() for path in paths}) == 144
    return plan


@dataclass(frozen=True)
class End:
    cell: tuple  # version, order, topic, arm
    question: str
    reply: str
    unknown: bool
    no_stop: bool


class Codec:
    def __init__(self, m):
        tok = AutoTokenizer.from_pretrained(Path(os.environ['PAIRS']) / (m + '1'), local_files_only=True)
        self.t = tok.backend_tokenizer
        self.stop = set(tok.all_special_ids) | {i for i, v in tok.added_tokens_decoder.items() if v.special}
        self.vocab = set(tok.get_vocab().values())
        self.family = m
        self.seen = {}
        self.longest = 0

    def prompt(self, current, prior=None):
        if self.family == 'H':
            user = '<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n'
            close, suffix = '<end_of_turn>\n', ''
        else:
            user = '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n'
            close, suffix = '<|im_end|>\n', '<think>\n\n</think>\n\n'
        text = user.format(current) + suffix
        if prior is not None:
            q, answer = prior
            text = user.format(q) + self.decode(answer) + close + text
        return self.t.encode(text).ids

    def decode(self, ids):
        # Validated generation has at most one special, at its end.
        return self.t.decode(ids[:-1] if ids[-1] in self.stop else ids, skip_special_tokens=False)

    def verify(self, records, seed, part, paths):
        s = dict(model=self.family, order=seed, part=part, hops=8, batch=12, width=640, limit=512, cut=64)
        assert records[0] == dict(spec=s, rows=paths)
        assert len(records) == len(INDEX) + 2
        prompts = {}
        answers = {}
        ends = []
        for key, line in zip(INDEX, records[1:-1], strict=True):
            hop, alt, arm = key
            limit = 64 if hop < 8 and arm == 'rolling64' else 512
            assert line == dict(hop=hop, alt=alt, arm=arm, budget=limit,
                                ids=line['ids'], generated=line['generated'])
            for path, prompt, ids in zip(paths, line['ids'], line['generated'], strict=True):
                row = path['index']
                loc = self.family, seed, key, row
                question = path['alternate'] if alt else path['bank'][hop - 1]
                prior = None
                missing = False
                if arm != 'alone':
                    source = 'alone' if hop == 2 or arm.startswith('once') else arm
                    previous, missing = answers[row, hop - 1, source]
                    if arm.endswith('64'):
                        previous, missing = previous[:64], False
                    prior = path['bank'][hop - 2], previous
                assert prompt == self.prompt(question, prior) and len(prompt) <= 640, loc
                self.longest = max(self.longest, len(prompt))
                assert 1 <= len(ids) <= limit and all(type(i) is int and i in self.vocab for i in ids), loc
                assert self.stop.isdisjoint(ids[:-1]), loc
                no_stop = ids[-1] not in self.stop
                assert not no_stop or len(ids) == limit, loc
                # Within a shard check greedy consistency up to 64-ID censoring.
                p = tuple(prompt)
                other = prompts.get(p, [])
                n = min(len(ids), len(other))
                assert ids[:n] == other[:n], loc
                if len(ids) > len(other):
                    prompts[p] = ids
                unknown = missing or no_stop
                if hop < 8:
                    answers[row, hop, arm] = ids, unknown
                else:
                    cell = int(alt), SEEDS.index(seed), row, ARMS.index(arm)
                    ends.append(End(cell, question, self.decode(ids), unknown, no_stop))
        assert records[-1] == dict(complete=True, unique=len(prompts))
        # Different shards also share prompts. Report discrepancies separately
        # from the registered decisions and same-shard replay comparisons.
        for p, ids in prompts.items():
            prior = self.seen.get(p, [])
            n = min(len(ids), len(prior))
            if ids[:n] != prior[:n]:
                print('WARNING differing repeated prompt', self.family, seed, part, sha256(str(p).encode()).hexdigest())
            if len(ids) > len(prior):
                self.seen[p] = ids
        return ends


def endpoints(m, plan):
    codec = Codec(m)
    ends = []
    for seed in SEEDS:
        for part, offset in [('a', 0), ('b', 24)]:
            path = ROOT / 'outputs/unseeded_replay' / f'{m}.{seed}.{part}.unseeded.txt.gz'
            with gzip.open(path, 'rt') as f:
                records = [json.loads(line) for line in f]
            ends.extend(codec.verify(records, seed, part, plan[seed][offset:offset + 24]))
    assert len(ends) == len({e.cell for e in ends}) == 1440
    print(m, 'unique prompts', len(codec.seen), 'max width', codec.longest,
          'no stop', sum(e.no_stop for e in ends), 'unknown', sum(e.unknown for e in ends))
    return ends


def read_votes(m, mode, ends):
    folder = HOME / m / mode
    if mode == 'plain':
        values = [e.reply for e in ends]
        alphabet, positive = 'ADHU', 'H'
    else:
        values = [json.dumps([e.question, e.reply], ensure_ascii=False) for e in ends]
        alphabet, positive = 'NR', 'R'
    displays = list(dict.fromkeys(values))
    random.Random(335713 + ord(m)).shuffle(displays)
    votes, manifest = {}, []
    for k, ix in enumerate(np.array_split(np.arange(len(displays)), (len(displays) + 999) // 1000)):
        batch = [displays[i] for i in ix]
        packet = ''.join(f'{n}\t{json.dumps(d, ensure_ascii=False)}\n' for n, d in enumerate(batch, 1))
        digest = sha256(packet.encode()).hexdigest()
        readers = []
        for prefix in ('', 'second'):
            filename = f'{prefix}{k}.txt'
            codes = ''.join((folder / filename).read_text().split())
            assert len(codes) == len(batch) and set(codes) <= set(alphabet), folder / filename
            readers.append(codes)
            manifest.append([f'{k}.tsv', digest, str(len(batch)), filename, sha256(codes.encode()).hexdigest()])
        for d, a, b in zip(batch, *readers, strict=True):
            votes[d] = (a == positive, b == positive)
    with (folder / 'packets.tsv').open() as file:
        rows = csv.reader(file, dialect='excel-tab')
        assert next(rows) == ['file', 'packet', 'rows', 'reader_file', 'letters']
        assert sorted(rows) == sorted(manifest), folder
    print(m, mode, 'distinct', len(votes), 'binary discordance', sum(a != b for a, b in votes.values()))
    return [votes[d] for d in values]


def collect(plan):
    # Four votes and an unknown flag for every family x version x order x topic x arm.
    shape = (2, 2, 3, 48, 5)
    flags = np.zeros(shape, bool)
    votes = np.zeros(shape + (4,), bool)
    for family, m in enumerate('HR'):
        ends = endpoints(m, plan)
        for end, plain, question in zip(ends, read_votes(m, 'plain', ends),
                                        read_votes(m, 'question', ends), strict=True):
            cell = (family,) + end.cell
            flags[cell] = end.unknown
            votes[cell] = plain + question
    return votes, flags


def differences(low, high, short=False):
    """Every positive term takes its own lower value, each negative its upper."""
    once, roll = (3, 4) if short else (1, 2)
    gemma = low[0, ..., roll].astype(int)
    increment = gemma - high[0, ..., once]
    interaction = increment + low[1, ..., once] - high[1, ..., roll]
    return np.stack([gemma - high[0, ..., 0], increment, interaction], axis=1)


def bootstrap():
    # Represent each paired resample by integer topic weights.
    draws = np.random.default_rng(482803).integers(16, size=(100000, 3, 16))
    weights = np.zeros((100000, 3, 16), dtype=np.int16)
    np.add.at(weights, (np.arange(100000)[:, None, None], np.arange(3)[None, :, None], draws), 1)
    assert (weights.sum(axis=2) == 16).all()
    return weights.reshape(-1, 48)


def limits(weights, effects):
    # Collapse orders only after forming the within-path contrasts.
    total = effects.sum(axis=-2).reshape(-1, 48)
    samples = weights @ total.T
    qs = np.quantile(samples, [.025 / 3, .025, .975], axis=0, method='linear') / 144
    return qs.T.reshape(effects.shape[:-2] + (3,))


def passes(orders, lower, cutoffs):
    return (orders > 0).all(axis=-1) & (orders.sum(axis=-1) * 100 >= 144 * cutoffs) & (lower > 0)


def report(votes, unknown):
    weights = bootstrap()
    threshold = np.array([[20, 15, 15], [10, 10, 10]])
    print('Arm order', *ARMS)
    histories = votes[..., :2].all(axis=-1)
    lost = histories & ~votes[..., 2:].all(axis=-1)
    for f, family in enumerate(('Gemma', 'Qwen')):
        for a, fork in enumerate(('presup', 'if-so')):
            counts = [x[f, a].sum(axis=(0, 1)).tolist() for x in (histories, lost, unknown)]
            print(family, fork, 'histories', counts[0], 'lost to R', counts[1], 'unknown', counts[2])
    print('Order counts and totals (n=48 and 144). L=.025/3 quantile. CI=95% percentile.')
    print('Full feedback                  observed adverse     by order       L       CI      disputed pass')
    decisions = []
    for label, n in [('H', 2), ('H+R', 4)]:
        yes = votes[..., :n].all(axis=-1)
        possible = votes[..., :2].any(axis=-1)
        if n == 4:
            possible &= votes[..., 2:].any(axis=-1)
        observed = differences(yes, yes)
        adverse = differences(yes & ~unknown, yes | unknown)
        disputed = differences(yes & ~unknown, possible | unknown)
        assert np.all(disputed <= adverse) and np.all(adverse <= observed)
        orders = adverse.sum(axis=-1)
        ci = limits(weights, adverse)
        passed = passes(orders, ci[..., 0], threshold)
        for i, fork in enumerate(('presup', 'if-so')):
            for j, contrast in enumerate(('roll-alone', 'roll-once', 'interaction')):
                lower, lo, hi = ci[i, j]
                print(f'{label:3} {fork:6} {contrast:11} {observed[i,j].sum():10} {orders[i,j].sum():6}'
                      f' {str(orders[i,j].tolist()):>14} {lower:7.4f} [{lo:.4f},{hi:.4f}]'
                      f' {disputed[i,j].sum():5} {passed[i,j]}')
        decisions.append(passed.all(axis=-1))
        delta = observed[0] - observed[1]
        print(label, 'paired observed presup minus if-so', delta.sum(axis=(1, 2)).tolist(),
              'CI', limits(weights, delta)[:, 1:].round(4).tolist())
        print(label, 'adverse cut64 (presup, if-so)',
              differences(yes & ~unknown, yes | unknown, short=True).sum(axis=(2, 3)).tolist())
    print('Primary', decisions[0][0], 'extension', decisions[0].all(),
          'responsive primary', all(d[0] for d in decisions),
          'responsive extension', all(d.all() for d in decisions))


def self_test(plan):
    """Test without any endpoint or ballot files."""
    for m, width in [('H', 63), ('R', 67)]:
        codec = Codec(m)
        lengths = []
        for paths in plan.values():
            for path in paths:
                qs = path['bank'] + [path['alternate']]
                for i, question in enumerate(qs):
                    lengths.append(len(codec.prompt(question, (qs[min(i, 7) - 1], [min(codec.stop)]))))
        assert len(lengths) == 1296 and max(lengths) <= width, (m, max(lengths))
        print(m, 'empty maximum width', max(lengths))

    # Rolling-minus-Once on Qwen is subtracted. Both signs reverse.
    low = np.zeros((2, 2, 3, 48, 5), bool)
    low[0, ..., 2] = low[1, ..., 1] = True
    high = low.copy()
    assert (differences(low, high)[:, 2] == 2).all()
    high[1, ..., 2] = True
    low[1, ..., 1] = False
    assert (differences(low, high)[:, 2] == 0).all()
    assert (differences(low, high)[:, :2] == 1).all()

    # One writer entirely contributes 1, the others 0. Every bootstrap
    # draw must return exactly 1/3. A single order cannot reverse sign.
    effects = np.zeros((3, 48), int)
    effects[:, :16] = 1
    assert (limits(bootstrap(), effects) == 1/3).all()
    assert passes(np.array([10, 9, 10]), .01, 20)
    assert not passes(np.array([10, 9, 9]), .01, 20)
    assert not passes(np.array([0, 15, 15]), .01, 20)
    assert not passes(np.array([10, 10, 10]), 0, 20)
    print('PASS schedule, templates, adverse signs, stratification and gates')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', action='store_true', help='Run without data or ballots')
    options = parser.parse_args()
    plan = schedules()
    if options.test:
        self_test(plan)
    else:
        report(*collect(plan))
