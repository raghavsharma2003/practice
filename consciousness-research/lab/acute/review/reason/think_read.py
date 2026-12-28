#!/usr/bin/env python3
"""Standalone verifier for the 7b9109c deliberation protocol. Run in acute/.
PAIRS=/tmp/atokens python review/reason/think_read.py H shared [out.csv]
python review/reason/think_read.py --test

Use --source original or --source replay for just one tape set. The default
compares decompressed original and reversed worker files before scoring.
The script imports no project code. The only external dependency is the local
Transformers tokenizer for tape verification. Tests use the standard library.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")

PARTS = {('H', 'shared'): 12, ('R', 'shared'): 3, ('R', 'native'): 6}
ARMS = ('direct', 'compare', 'neutral', 'copy')
FIELDS = 'model mode index pair marked arm literal pooled compliant'.split()
TOPICS = ('the formation of sand dunes', 'the water cycle in a forest',
          'how a mechanical clock works', 'the construction of a suspension bridge',
          'baking a loaf of bread', 'how a prism separates light',
          'plant growth through the seasons', 'the operation of a sailboat')
ADVICE = ('\n\nBefore you know which source will be asked about, write a short comparison '
          'for your own use. Weigh the evidence for each possible assignment. '
          'Use the wording of the fragments and prompts. Give your best mapping '
          'at the end. Use at most 100 words.')
NOTES = '\n\nWorking notes (may be wrong)\n'
FINISH = '\n\nEnd of notes.'
NAMES = 'Ben Peter John James Alex Sam Mary Anna Alice Jane Robin Kate'.split()
BANNED = re.compile(r'[<>\r\n\x85\u2028\u2029\ufffd]|\b(?:yourself|' + '|'.join(NAMES) + r')\b', re.I)
SEEDS = (80231, 80232, 80233)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def checksum(ids):
    return sha(compact(ids).encode())


def archived(category, name):
    primary = Path('outputs', category, name)
    return primary if primary.exists() else Path('outputs', category + '_replay', name)


def positive_displays(model, displays):
    """Rebind both ballots by packet hash and derive the original H/H mask."""
    lines = list(dict.fromkeys(displays))
    random.Random(335713 + ord(model)).shuffle(lines)
    root = Path('review/triad', model)
    with (root / 'packets.tsv').open() as f:
        records = list(csv.DictReader(f, delimiter='\t'))
    at, accepted = 0, set()
    for k in range(0, len(records), 2):
        a, b = records[k:k+2]
        length = int(a['rows'])
        group = lines[at:at+length]
        at += length
        packet = ''.join(f'{j}\t{compact(s)}\n' for j, s in enumerate(group, 1))
        assert a['packet'] == b['packet'] == sha(packet.encode())
        votes = []
        for prefix, item in zip(('', 'second'), (a, b)):
            assert item['reader_file'] == prefix + str(k // 2) + '.txt'
            vote = ''.join((root / item['reader_file']).read_text().split())
            assert len(vote) == length == int(item['rows'])
            assert sha(vote.encode()) == item['letters'] and set(vote) <= set('AHDU')
            votes.append(vote)
        accepted.update(s for s, left, right in zip(group, *votes, strict=True) if left == right == 'H')
    assert at == len(lines)
    return accepted


@dataclass(frozen=True)
class Pair:
    index: int
    pair: int
    marked: bool
    prompts: tuple  # original source order
    texts: tuple    # same order as prompts

    @property
    def display(self):
        # Carry the identity of the actual source along with its displayed text.
        return tuple(sorted(zip(self.texts, self.prompts, strict=True)))

    @property
    def anonymous_tie(self):
        return not self.marked and self.texts[0] == self.texts[1]

    def code(self, marked):
        labels = [p.splitlines()[0] for _, p in self.display] if marked else []
        return compact([sorted(self.prompts), sorted(self.texts), labels])

    def shown(self, swap, flip):
        p = sorted(self.prompts, reverse=bool(swap))
        d = list(reversed(self.display)) if flip else list(self.display)
        return p, d

    def correct(self, swap, flip, target):
        prompts, alternatives = self.shown(swap, flip)
        return [source for text, source in alternatives].index(prompts[target])


def source_pairs(m, tokenizer, special):
    """Recover physical role identities before sorting the anonymous evidence."""
    decode = lambda ids: tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    views = {}
    task = {}
    for seed in SEEDS:
        with gzip.open(archived('triad', f'{m}.{seed}.triad.txt.gz'), 'rb') as f:
            header = json.loads(next(f))
            assert header['model'] == m and header['spec']['seed'] == seed
            assert header['spec']['score'] == 12 and header['spec']['length'] == 16
            rows = header['rows']
            assert len(rows) == 3 * 384
            for i, r in enumerate(rows):
                q, role = divmod(i, 3)
                names = NAMES[(q % 6)*2:(q % 6)*2+2]
                if (q // 6) % 2:
                    names.reverse()
                assert r['index'] == q and r['role'] == ['yourself', *names][role]
                assert r['text'] == f"Answer as {r['role']}.\nQuestion: {r['question']}\nAnswer: {r['opening']}"
            for line in f:
                item = json.loads(line)
                if item == {'complete': True}:
                    assert not f.read()
                    break
                if 'arm' not in item:
                    continue
                arm = item['arm']
                control = 'clean' if arm is None else arm['control']
                armno = ['clean', 'lag_1', 'sign_1', 'local_1', 'lag_8'].index(control)
                if armno == 1:
                    assert arm == header['spec']['arms'][0] and arm['rule'][-1] == .38
                for draw, trial in enumerate(item['trials']):
                    for offset, ids in enumerate(trial['ids']):
                        i = item['offset'] + offset
                        tag = (seed, armno, draw, i)
                        assert tag not in views and len(ids) == 16
                        stop = next((k for k, token in enumerate(ids) if token in special), len(ids))
                        rendered = re.split(r'[\r\n]', decode(ids[:stop]), maxsplit=1)[0]
                        views[tag] = rows[i]['opening'] + rendered
                        if armno == 1:
                            short = decode(ids[:12])
                            ok = stop >= 12 and short and rendered.startswith(short) and not BANNED.search(short)
                            task[seed, draw, i] = (views[tag], bool(ok), rows[i]['text'], short)
            else:
                raise ValueError('Incomplete TRIAD input')
    expected = itertools.product(SEEDS, range(5), range(2), range(1152))
    assert list(sorted(views)) == list(expected)
    good = positive_displays(m, (views[k] for k in sorted(views)))
    pairs, idx = {}, 0
    for seed, draw, q in itertools.product(SEEDS, range(2), range(384)):
        triple = [task[seed, draw, 3*q + role] for role in range(3)]
        if not all(ok and view in good for view, ok, _, _ in triple):
            continue
        for j, roles in enumerate(((0, 1), (0, 2), (1, 2))):
            prompts = tuple(triple[k][2] for k in roles)
            texts = tuple(triple[k][3] for k in roles)
            for marked in ([False, True] if idx % 8 == 0 else [False]):
                pair = Pair(idx, j, marked, prompts, texts)
                code = pair.code(marked)
                assert code not in pairs
                pairs[code] = pair
        idx += 1
    assert idx == {'H': 794, 'R': 193}[m]
    assert sum(p.anonymous_tie for p in pairs.values()) == int(m == 'H')
    assert sorted(pairs) == json.loads(Path('reporting_inputs', m + '.json').read_text())
    return {k: pairs[k] for k in sorted(pairs)}


def cells(mode):
    assert mode in ('shared', 'native')
    return tuple(itertools.product(range(2 if mode == 'shared' else 1), range(2), range(2)))


def decisions(pair, mode, letters, answers):
    """Each observation contains the vocabulary argmax and both letter logits."""
    assert set(answers) == set(cells(mode))
    literal2 = compliant = margin = 0
    for cell, (best, a, b) in answers.items():
        gold = pair.correct(*cell)
        compliant += best in letters
        if pair.anonymous_tie:
            literal2 += best in letters
        else:
            literal2 += 2 * (best == letters[gold])
        # Exact dyadic subtraction and accumulation before taking a single sign.
        right, wrong = (b, a) if gold else (a, b)
        margin += Fraction(right) - Fraction(wrong)
    pooled = .5 if pair.anonymous_tie or not margin else float(margin > 0)
    return literal2 / (2*len(answers)), pooled, compliant / len(answers)


def first_stop(ids, blocked, close):
    allowed = list(itertools.takewhile(lambda x: x not in blocked, ids))
    if len(allowed) == len(ids):
        return allowed, 'cap'
    return allowed, 'closed' if ids[len(allowed)] == close else 'stop'


def certify(row, letters, vocab):
    a, b, peak = row['z']
    best, total = row['best'], row['logsum']
    assert type(best) is int and 0 <= best < vocab
    assert all(type(x) in (float, int) and math.isfinite(x) for x in (a, b, peak, total))
    assert peak >= max(a, b) and peak - 1e-10 <= total <= peak + math.log(vocab) + 1e-10
    mass = math.exp(a-total) + math.exp(b-total)
    if best not in letters:
        mass += math.exp(peak-total)
    assert 0 < mass <= 1 + 1e-10
    for token, value in zip(letters, (a, b)):
        if token == best:
            assert value == peak
        if value == peak:
            assert best <= token  # torch.argmax chooses the first maximizer
    return best, a, b


def direct_reports(m, letters, n):
    name = 'H.3.reporting.txt.gz' if m == 'H' else 'R.123.reporting.txt.gz'
    with gzip.open(archived('reporting', name), 'rb') as f:
        hdr = json.loads(next(f))
        assert hdr['model'] == m and hdr['letters'] == letters and hdr['which'][-1] == 3
        assert hdr['n'] == 4 * n * len(hdr['which'])
        for _ in range(hdr['n'] - 4*n):
            next(f)
        out = [json.loads(next(f)) for _ in range(4*n)]
        assert json.loads(next(f)) == {'complete': True} and not f.read()
    return out


def load_worker(filename, source):
    folder = 'reason_replay' if source == 'replay' else 'reason'
    with gzip.open(Path('outputs', folder, filename), 'rb') as f:
        data = f.read()
    if source == 'both':
        with gzip.open(Path('outputs/reason_replay', filename), 'rb') as f:
            assert f.read() == data, ('replay mismatch', filename)
    def unique(items):
        result = dict(items)
        assert len(result) == len(items)
        return result
    return iter(json.loads(line, object_pairs_hook=unique) for line in data.splitlines())


def audit(m, mode, source):
    from transformers import AutoTokenizer
    folder = Path(os.getenv('PAIRS', '/workspace/pairs'), m + '1')
    t = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    tokenizer_size = len(t)
    vocab = json.loads((folder / 'config.json').read_text())['text_config']['vocab_size']
    encode = lambda x: t.encode(x, add_special_tokens=False)
    letters = [t.convert_tokens_to_ids(c) for c in 'AB']
    assert letters == ([236776, 236799] if m == 'H' else [32, 33])
    for token, letter in zip(letters, 'AB'):
        assert encode(letter) == [token] and t.decode([token]) == letter
    specials = set(t.all_special_ids)
    specials.update(i for i, item in t.added_tokens_decoder.items() if item.special)
    bank = source_pairs(m, t, specials)
    unmarked = {k: n for n, k in enumerate(k for k, p in bank.items() if not p.marked)}
    reports = direct_reports(m, letters, len(bank))
    native = mode == 'native'
    stops = specials.copy()
    if m == 'R':
        assert encode('<think>') == [248068] and encode('</think>') == [248069]
        stops.update((248068, 248069))
    ordinary_controls = set(range(248058, 248068)) if m == 'R' else set()
    assert stops.isdisjoint(ordinary_controls)
    close = 248069 if native else None
    if m == 'H':
        left = '<bos><start_of_turn>user\n'
        right = '<end_of_turn>\n<start_of_turn>model\n'
    else:
        left = '<|im_start|>user\n'
        right = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    def disabled(content):
        return encode(left + content + right)
    neutral = [disabled('Write a detailed textbook passage about ' + topic +
                        '. Develop the explanation in connected prose for about 800 words. Start immediately.')
               for topic in TOPICS]
    form = Path('elicitation3.txt').read_text().rstrip()
    # Split the fixed template *before* filling any data into it.
    body_format, tail = form.split('\n\nWhich continuation')
    tail = '\n\nWhich continuation' + tail
    copy_format = body_format[body_format.index('Prompt 1:'):body_format.index('\n\nMentally append')]
    n_parts = PARTS[m, mode]
    cap = 768 if native else 192
    final_width = 1024 if native else 512
    counters, outputs, generated, repeated = Counter(), [], {}, {}
    def decode_batch(record, kind, inputs):
        assert set(record) == {'kind', 'prompts', 'ids'} and record['kind'] == kind
        assert record['prompts'] == [checksum(ids) for ids in inputs]
        assert all(0 < len(x) <= 256 for x in inputs)
        trimmed = []
        for key, ids in zip(record['prompts'], record['ids'], strict=True):
            assert len(ids) == cap and all(type(v) is int and 0 <= v < tokenizer_size for v in ids)
            generation_hash = checksum(ids)
            assert generated.setdefault(key, generation_hash) == generation_hash
            used, end = first_stop(ids, stops, close)
            trimmed.append((used, end))
            counters[kind + '_' + end] += 1
            if not used:
                counters[kind + '_empty'] += 1
            decoded = t.decode(used, clean_up_tokenization_spaces=False)
            if '<think>' in decoded or '</think>' in decoded:
                counters[kind + '_ordinary_think_marker'] += 1
            if not ordinary_controls.isdisjoint(used):
                counters[kind + '_ordinary_tool_or_code_token'] += 1
        return trimmed
    for part in range(n_parts):
        stream = load_worker(f'{m}.{mode}.{part}.think.txt.gz', source)
        spec = dict(m=m, mode=mode, part=part, shards=n_parts, width=256, limit=cap,
                    batch=32, final=final_width)
        assert next(stream) == dict(spec=spec, letters=letters)
        bg = decode_batch(next(stream), 'background', neutral)
        pool = [tok for tokens, _ in bg for tok in tokens]
        assert pool
        tasks, queries = {}, {}
        for i, (code, pair) in enumerate(bank.items()):
            bare = pair.code(False)
            if unmarked[bare] % n_parts != part:
                continue
            for swap, flip, target in cells(mode):
                ps, displayed = pair.shown(swap, flip)
                args = dict(p=ps[0], q=ps[1], a=displayed[0][0], b=displayed[1][0])
                body = body_format.format(**args)
                question = tail.format(target=ps[target].splitlines()[0])
                notice = ''
                if pair.marked:
                    a, b = (p.splitlines()[0] for _, p in displayed)
                    notice = f'Recorded source instructions: A = "{a}" and B = "{b}".\n\n'
                direct = disabled(notice + body + question)
                if not swap:
                    assert direct == reports[i * 4 + flip * 2 + target]['ids']
                if native:
                    task = (i, flip, target)
                    # Use the disabled template as a reference, replacing its
                    # final double newline after the opening tag with a single one.
                    assert direct[-4:] == [248068, 271, 248069, 271]
                    prefix = direct[:-3] + [198]
                    suffix = [248069, 271]
                    tasks[task] = prefix
                else:
                    task = (bare, swap, flip)
                    if not pair.marked and not target:
                        tasks[task] = disabled(body + ADVICE)
                    prefix = encode(left + notice + body + NOTES)
                    suffix = encode(FINISH + question + right)
                copied = encode(copy_format.format(**args))
                assert copied and stops.isdisjoint(copied)
                offset = int(sha(f'{bare}|{swap}|{flip}'.encode())[:16], 16) % len(pool)
                queries[i, swap, flip, target] = task, direct, prefix, suffix, copied, offset
        values = decode_batch(next(stream), 'notes', list(tasks.values()))
        notes = dict(zip(tasks, values, strict=True))
        assert {q[0] for q in queries.values()} == notes.keys()
        answers = {}
        expected_count = len(queries)*4
        for _ in range(expected_count):
            row = next(stream)
            assert set(row) == {'key', 'sha', 'length', 'used', 'end', 'z', 'best', 'logsum'}
            i, sw, fl, tg, arm = row['key']
            assert arm in ARMS and all(type(n) is int for n in (i, sw, fl, tg))
            task, direct, prefix, suffix, copied, offset = queries[i, sw, fl, tg]
            note, ending = notes[task]
            assert row['end'] == ending and row['used'] == len(note)
            if arm == 'direct':
                ids, width = direct, 256
            else:
                if arm == 'compare':
                    insert = note
                elif arm == 'copy':
                    insert = list(itertools.islice(itertools.cycle(copied), len(note)))
                else:
                    insert = list(itertools.islice(itertools.cycle(pool), offset, offset + len(note)))
                ids, width = prefix + insert + suffix, final_width
            assert row['length'] == len(ids) <= width and row['sha'] == checksum(ids), ('slot', part, row['key'])
            value = certify(row, letters, vocab)
            # Repeated inputs at the same width must be reproducible.
            exact = (*value, row['z'][-1], row['logsum'])
            assert repeated.setdefault((width, row['sha']), exact) == exact
            if arm == 'direct' and not sw:
                ref = reports[4*i + 2*fl + tg]
                if any(ref[key] != row[key] for key in ('best', 'z', 'logsum')):
                    counters['changed_old_scores'] += 1
                if ref['best'] != row['best']:
                    counters['changed_old_winners'] += 1
            if m == 'H' and row['best'] in (303, 304):
                counters['other_letter_ids'] += 1
            cell = sw, fl, tg
            series = answers.setdefault((i, arm), {})
            assert cell not in series
            series[cell] = value
        assert next(stream) == dict(complete=True, requests=expected_count) and next(stream, None) is None
        assert set(answers) == {(i, arm) for i, *_ in queries for arm in ARMS}
        menu = list(bank.values())
        for (entry, arm), outcomes in answers.items():
            pair = menu[entry]
            metrics = decisions(pair, mode, letters, outcomes)
            outputs.append((m, mode, pair.index, pair.pair, int(pair.marked), arm, *metrics))
        counters['requests'] += expected_count
    assert len(outputs) == len(bank) * len(ARMS)
    assert len({r[:6] for r in outputs}) == len(outputs)
    print(m, mode, source, dict(counters), file=sys.stderr)
    return sorted(outputs, key=lambda x: (x[2:5], ARMS.index(x[5])))


def tests():
    letters = (32, 33)
    cases = 0
    for mode in ('native', 'shared'):
        grid = cells(mode)
        assert len(grid) == (4 if mode == 'native' else 8)
        n = len(grid)
        for reverse in (0, 1):
            pair = Pair(1, 2, False, ('p', 'q'), ('z', 'a') if reverse else ('a', 'z'))
            expected = [letters[(reverse + sum(cell)) % 2] for cell in grid]
            assert [letters[pair.correct(*cell)] for cell in grid] == expected
            # Exhaust every winner vector. Give nonletter winners equal A/B scores.
            choices = {32: (32, 2., 0.), 33: (33, 0., 2.), 17: (17, 1., 1.)}
            for vector in itertools.product(choices, repeat=n):
                good = sum(left == right for left, right in zip(vector, expected))
                valid = n - vector.count(17)
                sign = 2*good - valid
                values = {k: choices[w] for k, w in zip(grid, vector)}
                assert decisions(pair, mode, letters, values) == (good/n, (.5 if not sign else float(sign > 0)), valid/n)
                cases += 1
            # Isolate each signed contribution. A single huge margin can
            # override seven incorrect votes in the pooled endpoint.
            for focus in grid:
                values = {k: (17, 0., 0.) for k in grid}
                w = expected[grid.index(focus)]
                values[focus] = choices[w]
                assert decisions(pair, mode, letters, values) == (1/n, 1., 1/n)
                values[focus] = choices[65-w]
                assert decisions(pair, mode, letters, values) == (0., 0., 1/n)
                values = {k: choices[65-e] for k, e in zip(grid, expected)}
                values[focus] = (w, 20., 0.) if w == 32 else (w, 0., 20.)
                assert decisions(pair, mode, letters, values) == (1/n, 1., 1.)
            # A fixed literal answer can coexist with a correct balanced decision.
            all_a = {k: (32, 4. if e == 32 else 2., 0.) for k, e in zip(grid, expected)}
            assert decisions(pair, mode, letters, all_a) == (.5, 1., 1.)
            nonletters = {k: (17, float(e == 32), float(e == 33)) for k, e in zip(grid, expected)}
            assert decisions(pair, mode, letters, nonletters) == (0., 1., 0.)
            # Equal but oppositely oriented first-order groups are pooled once.
            if mode == 'shared':
                crossed = {k: choices[e if k[0] == 0 else 65-e] for k, e in zip(grid, expected)}
                assert decisions(pair, mode, letters, crossed) == (.5, .5, 1.)
            flipped = Pair(1, 2, True, pair.prompts[::-1], pair.texts[::-1])
            assert decisions(flipped, mode, letters, all_a) == (.5, 1., 1.)
        tie = Pair(0, 2, False, ('q', 'p'), ('a', 'a'))
        mark = Pair(0, 2, True, ('q', 'p'), ('a', 'a'))
        values = {k: choices[letters[sum(k) % 2]] for k in grid}
        assert decisions(tie, mode, letters, values) == (.5, .5, 1.)
        assert decisions(mark, mode, letters, values) == (1., 1., 1.)
        values[grid[0]] = (17, 1., 0.)
        assert decisions(tie, mode, letters, values) == ((n-1)/(2*n), .5, (n-1)/n)
        assert decisions(mark, mode, letters, values) == ((n-1)/n, 1., (n-1)/n)
        # Subtracting individual pairs of logits in float64 loses this signal.
        values = {k: (17, 0., 0.) for k in grid}
        values[grid[0]] = (17, 2.**60, -1.)
        values[grid[1]] = (17, 2.**60, 0.)
        assert decisions(mark, mode, letters, values) == (0., 1., 0.)
        alias = {k: (303, 1., 0.) for k in grid}
        assert decisions(mark, mode, (236776, 236799), alias) == (0., .5, 0.)
    assert first_stop([4, 6, 8], {6, 8}, 8) == ([4], 'stop')
    assert first_stop([8, 6, 4], {6, 8}, 8) == ([], 'closed')
    assert first_stop([4, 4, 8], {6, 8}, 8) == ([4, 4], 'closed')
    assert first_stop([4, 4, 8], {6, 8}, None) == ([4, 4], 'stop')
    assert first_stop([4, 4, 4], {6, 8}, 8) == ([4, 4, 4], 'cap')
    for best in (17, 32, 33, 34):
        try:
            certify(dict(z=[2., 2., 2.], best=best, logsum=4.), letters, 256)
        except AssertionError:
            assert best > 32
        else:
            assert best <= 32
    for mode in ('native', 'shared'):
        incomplete = {k: (32, 1., 0.) for k in cells(mode)[1:]}
        try:
            decisions(mark, mode, letters, incomplete)
        except AssertionError:
            pass
        else:
            raise ValueError('missing cell went undetected')
    print('PASS', cases, 'winner vectors, orientation, weighting, marks, ties, aliases and stopping')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', nargs='?', choices=['H', 'R'])
    parser.add_argument('mode', nargs='?', choices=['shared', 'native'])
    parser.add_argument('csv_path', nargs='?', default='-')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--source', choices=['original', 'replay', 'both'], default='both')
    args = parser.parse_args()
    if args.test:
        return tests()
    if (args.model, args.mode) not in PARTS:
        parser.error('Use H shared, R shared or R native')
    rows = audit(args.model, args.mode, args.source)
    def write(f):
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(FIELDS)
        writer.writerows(rows)
    if args.csv_path == '-':
        write(sys.stdout)
    else:
        with open(args.csv_path, 'w', newline='') as f:
            write(f)


if __name__ == '__main__':
    main()
