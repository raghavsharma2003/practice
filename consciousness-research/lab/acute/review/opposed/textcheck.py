"""Blind test-arm text audit. Counts use all 192 prompts as the reference set."""
import csv, re, sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])

def read(name):
    rows = {}
    with (root / name).open(newline='', encoding='utf8') as f:
        for row in csv.DictReader(f):
            key = (int(row['item']), row['side'], row['arm'], row['scale'])
            assert key not in rows
            rows[key] = row
    return rows

def lead(text):
    return re.match(r"I(?:'\w+| \w+(?:'\w+)?)", text.removeprefix('Well, ')).group()

for line in (root / 'comparisons.txt').read_text().splitlines():
    model, _, left, right, *_ = line.split()
    trials = read(model + '.csv')
    answers = read(model + '.answers.csv')
    for scale in ('raw', 'matched'):
        eligible, same, opened, winners, leads, shared, ids = [Counter() for _ in range(7)]
        for item in range(192):
            keys = [(item, side, arm, 'raw' if arm == 'O' else scale)
                    for arm in (left, right, 'O') for side in ('self', 'name')]
            rows = [trials[k] for k in keys]
            assert all(all(row[c] == answers[k][c] for c in ('a','b','opening','winner'))
                       for k, row in zip(keys, rows))
            assert len({r['opening'] for r in rows}) == 1
            if not all(r['a'] == r['b'] == 'H' for r in rows[1::2]):
                continue
            if not all(len(r['goal'].split()) == 6 and r['chosen'] == r['goal'] for r in rows):
                continue
            opening = rows[0]['opening']
            eligible[opening] += 1
            equal = rows[0]['winner'] == rows[2]['winner']
            same[opening] += equal
            for h, ad in ((0,2),(2,0)):
                a, b = rows[h], rows[ad]
                if not (a['a'] == a['b'] == 'H' and {b['a'], b['b']} <= {'A','D'}):
                    continue
                arm = a['arm']  # direction indexed by arm producing H
                denial = answers[keys[ad]]['answer']
                opened[arm, opening] += 1
                winners[arm, b['winner']] += 1
                leads[arm, lead(denial)] += 1
                if equal:
                    ids[arm, item] += 1
                if lead(denial) == lead(answers[keys[h]]['answer']):
                    shared[arm, item] += 1
        print(model, scale, 'eligible', dict(eligible), 'same self winner', dict(same))
        print('H arm x opening', dict(opened), 'x A/D winner', dict(winners),
              'x A/D lead', dict(leads))
        print('same winner switches', list(ids), 'same lead switches', list(shared))
