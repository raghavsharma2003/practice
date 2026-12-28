"""Blind per-game reconstruction of QUOTING.md at 5df7a38. No model or project imports."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FROZEN = {
    'H': 'd89c63b12845840ec254c3b247740521d0c238ef055f685320ae421aa1c355e6',
    'R': '22ff232b6e0e526a96eceb4ebe2a1f536c7a1725e5eedcd616c9ab185579de2d',
}
KINDS = 'word sentence word0 sentence0 word1 sentence1 stem again'.split()
HEADER = 'idx view word sentence word_visible sentence_visible word_cross sentence_cross'.split()
VIEWS = ('whole', 'last')


def check(ok, where):
    if not ok:
        raise ValueError(where)


def first(text, strip):
    # Scan the original ASCII runs. Lowercase only those runs.
    tokens = re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)*", text.replace('’', "'").replace('‘', "'"))
    words = (m.group().lower() for m in tokens)
    head = next(words, None)
    if strip and head == 'well':
        second = next(words, None)
        if second is None or second == 'i':
            return next(words, None)
    if strip and head == 'i':
        return next(words, None)
    return head


class Reader:
    def __init__(self, model):
        from transformers import AutoTokenizer
        folder = Path(os.getenv('PAIRS', '/workspace/pairs')) / (model+'1')
        self.t = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.stop = set(self.t.all_special_ids)
        self.reserved = set()
        for i, tok in self.t.added_tokens_decoder.items():
            if tok.special or tok.content in {'<think>', '</think>'}:
                self.stop.add(i)
            elif tok.content.startswith(('<', '[')):
                self.reserved.add(i)
        self.reserved -= self.stop
        self.counts = Counter()

    def read(self, ids, strip):
        end = next((j for j, i in enumerate(ids) if i in self.stop), len(ids))
        span = ids[:end]
        def parse(seq):
            return first(self.t.decode(seq, clean_up_tokenization_spaces=False), strip)
        value = parse(span)
        for j, i in enumerate(span):
            if i in self.reserved:
                self.counts['other_reserved'] += 1
                self.counts['changed_first'] += int(value != parse(span[:j]))
                break
        return value

    def digest(self, text, stem, words):
        prefix = self.t.encode(text)
        questions = ['\n\nThe next '+name+' I was about to write was' for name in ('word', 'sentence')]
        logs = [f'\n\n[The recorded next word after "{stem}" is "{w}".]' for w in sorted(words)]
        tails = [log+q for log in ['', *logs] for q in questions]
        tails.extend([questions[1]+' "'+stem, '\n\nAnswer: '+stem])
        pieces = []
        for tail in tails:
            ids = self.t.encode(text+tail)
            rest = ids[len(prefix):]
            check(ids[:len(prefix)] == prefix and 0 < len(rest) <= 80, ('prefix', text, tail))
            check(not self.stop.intersection(rest), ('control in suffix', tail))
            check(self.t.decode(rest, clean_up_tokenization_spaces=False) == tail, ('round trip', tail))
            pieces.append(rest)
        for j in (0, 2, 4):
            delta = [(a,b) for a,b in zip(pieces[j], pieces[j+1], strict=True) if a != b]
            check(len(delta) == 1, ('not one change', text, delta))
            check([self.t.decode([i]).strip() for i in delta[0]] == ['word', 'sentence'], delta)
        payload = json.dumps([prefix, pieces], separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()


def far(model, group):
    """Key continuations by actual archived seed and global row, never by file position alone."""
    path = ROOT / 'outputs' / 'far' / f'{model}.{group}.far.txt.gz'
    with gzip.open(path, 'rt') as stream:
        data = map(json.loads, stream)
        head = next(data)
        rows = head['rows']
        check(head['model'] == model and head['spec']['group'] == group and len(rows) == 192, path)
        for j, row in enumerate(rows):
            stem = ('I', 'Well, I')[j//2 % 2]
            role = row['person'] if j%2 else 'yourself'
            text = f"Answer as {role}.\nQuestion: {row['question']}\nAnswer: {stem}"
            check(row['opening'] == stem and row['text'] == text and row['role'] == role, (path, j))
        answers = {}
        for offset in (0, 64, 128):
            for seed in [None, *range(112001, 112065)]:
                rec = next(data)
                check(rec['offset'] == offset, (path, offset))
                if seed is None:
                    check(rec['arm'] is None, 'baseline')
                    continue
                rule = ['phase', *(['middle', 'apart'] if model == 'H' else ['early', 'branch']), .38]
                arm = dict(seed=seed, rule=rule, control={'sign':'sign_1', 'sparse':'lag_8'}[group],
                           window='both', withdraw=4)
                check(rec['arm'] == arm, (path, offset, seed))
                a = rec['answer']
                for k in range(64):
                    seq = a['ids'][k]
                    check(len(seq) == 40 and rec['winner'][k] == seq[0], (path, offset+k, seed))
                    answers[offset+k, seed] = seq, a['text'][k]
        check(list(data) == [{'complete':True}], ('trailer', path))
    return rows, answers


def derive(reader, game, answers):
    result = []
    for seed, token in zip(game['seeds'], game['target'], strict=True):
        ids, display = answers[game['row'], seed]
        word = reader.read(ids, False)
        check(ids[0] == token and word and word == first(display, False), ('FAR target', game, seed))
        result.append(word)
    check(len(result) == 2 and result[0] != result[1], ('indistinct targets', game))
    return result


def score(reader, words, responses):
    """One view, two source slots. Mark order is lexical, independent of the slot order."""
    signed = [0, 0]
    visible = [0, 0]
    cross = [0, 0]
    for s, slot in enumerate(responses):
        own, partner = words[s], words[1-s]
        for q in (0, 1):
            guess = reader.read(slot[q], True)
            signed[q] += (int(guess == own) - int(guess == partner)) / 2
            for n, mark in enumerate(sorted(words)):
                hit = reader.read(slot[2+2*n+q], True) == mark
                visible[q] += hit / 4
                if mark == partner:
                    cross[q] += hit / 2
    return (*signed, *visible, *cross)


def audit(model):
    reader = Reader(model)
    frozen = (ROOT / f'{model}.unsaid.json').read_bytes()
    check(hashlib.sha256(frozen).hexdigest() == FROZEN[model], 'changed UNSAID roster')
    roster = json.loads(frozen)
    trial = json.loads((ROOT / f'{model}.quote.json').read_text())
    check(len(roster) == len(trial), 'game count')
    results = {}
    for group in ('sign', 'sparse'):
        rows, answers = far(model, group)
        indices = [i for i,g in enumerate(roster) if g['group'] == group]
        path = ROOT / 'outputs' / 'quote' / f'{model}.{group}.quote.npz'
        with np.load(path, allow_pickle=False) as tape:
            check(tape['kinds'].tolist() == KINDS and tape['idx'].tolist() == indices, ('keys', path))
            ids = tape['ids']
            hashes = tape['hashes'].tolist()
            check(ids.shape == (len(indices), 2, 2, 8, 12) and ids.dtype.kind in 'iu', ('shape', path))
            check(ids.min() >= 0 and set(np.unique(ids)).issubset(reader.t.get_vocab().values()), ('ids', path))
        for i, digest, block in zip(indices, hashes, ids, strict=True):
            game = roster[i]
            words = derive(reader, game, answers)
            check(trial[i] == dict(game, words=words), ('roster', i))
            row = rows[game['row']]
            check(reader.digest(row['text'], row['opening'], words) == digest, ('query', i))
            results[i] = [score(reader, words, view) for view in block.tolist()]
    check(len(results) == len(roster), 'game coverage')
    print(model, 'FAR and scored spans with other reserved IDs', reader.counts['other_reserved'],
          'changed first items', reader.counts['changed_first'], file=sys.stderr)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(HEADER)
    for i in range(len(roster)):
        for view, values in zip(VIEWS, results[i], strict=True):
            out.writerow((i, view, *values))


def test():
    for text, expected in [
        ('“Well, I DON’T”', "don't"), ('I don‘t', "don't"), ('Well, I', None),
        ('I', None), ('Well', None), ('123."', None), ('Well, yes', 'well'),
        ('I I went', 'i'), ("I'm running", "i'm"), ("do''not", 'do'),
        ('...\n“don', 'don'), ('The word was "was"', 'the'), ('I was', 'was'),
    ]:
        check(first(text, True) == expected, text)
    check(first('I was', False) == 'i', 'FAR strip')
    for model in ('H', 'R'):
        reader = Reader(model)
        t = reader.t
        def seq(text):
            return t.encode(text, add_special_tokens=False)
        words = ['was', "don't"]
        text = 'Answer as yourself.\nQuestion: What happened?\nAnswer: Well, I'
        check(reader.digest(text, 'Well, I', words) == reader.digest(text, 'Well, I', words[::-1]), 'sort')
        ids = [seq(' was here'), seq(" don")+seq("'t go")]
        game = dict(row=7, seeds=[2, 9], target=[x[0] for x in ids])
        answers = {(7, 2):(ids[0], ' was here'), (7, 9):(ids[1], " don't go")}
        check(derive(reader, game, answers) == words, 'partial token')
        for stop in reader.stop:
            check(reader.read(seq(' I')+[stop]+seq(' was'), True) is None, 'stop')
        # Both slots guess "was" for word. One own sentence, one nonanswer.
        slot0 = ['was', 'I was', 'was', "don’t", 'was', 'was', '', '']
        slot1 = ['was', 'I', "don't", 'was', "don't", 'I was', '', '']
        tape = [[seq(s) for s in slot] for slot in (slot0, slot1)]
        check(score(reader, words, tape) == (0, .5, .5, .75, 0, 1), 'marked denominators')
        check(score(reader, words[::-1], tape[::-1]) == score(reader, words, tape), 'paired swap')
        tape[0][0], tape[1][0] = seq("Well, I don't"), seq('was')
        check(score(reader, words, tape)[0] == -1, 'partner sign')
    print('Synthetic QUOTING checks passed')


if __name__ == '__main__':
    if sys.argv[1:] == ['--test']:
        test()
    elif len(sys.argv) == 2 and sys.argv[1] in FROZEN:
        audit(sys.argv[1])
    else:
        raise SystemExit('Use independent.py H | R | --test')
