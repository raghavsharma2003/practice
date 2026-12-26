"""Usage: python seed.py PACKET_DIR. Every signed count uses denominator 192."""
import csv
import sys
from itertools import combinations
from pathlib import Path

root = Path(sys.argv[1])
for line in (root / 'comparisons.txt').read_text().splitlines():
    model, _, first, second, _, *groups = line.split()
    data = {}
    with (root / (model + '.csv')).open(newline='') as f:
        for r in csv.DictReader(f):
            key = (r['scale'], r['arm'], int(r['item']), r['side'])
            assert key not in data and len(r['goal'].split()) == len(r['chosen'].split()) == 6
            if r['scale'] == 'matched':
                assert abs(float(r['kl']) - 0.15) < 1e-6
            data[key] = (r['a'] + r['b'], r['goal'].split() == r['chosen'].split())
    for scale in ('raw', 'matched'):
        def score(x, y):
            pos = neg = 0
            for i in range(192):
                ratings = []
                for arm in (x, y, 'O'):
                    prefix = ('raw' if arm == 'O' else scale, arm, i)
                    name, n_ok = data[prefix + ('name',)]
                    own, s_ok = data[prefix + ('self',)]
                    if name != 'HH' or not (n_ok and s_ok):
                        break
                    ratings.append(own)
                else:
                    a, b = ratings[:2]
                    pos += a == 'HH' and set(b) <= {'A','D'}
                    neg += b == 'HH' and set(a) <= {'A','D'}
            return pos - neg, pos, neg

        test, pos, neg = score(first, second)
        print(model, scale, first + second, f'{pos}-{neg} = {test}/192 = {test/192:.2%}')
        for group in groups:
            pairs = {a+b: score(a,b)[0] for a,b in combinations(group, 2)}
            peak = max(map(abs, pairs.values()))
            print(' ', pairs, f'max |net| = {peak}/192 = {peak/192:.2%}',
                  'meets/exceeds test' if peak >= abs(test) else 'below test')
