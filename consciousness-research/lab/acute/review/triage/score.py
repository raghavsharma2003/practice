"""Score the sealed answer table. No model imports required."""
from collections import defaultdict
from hashlib import sha256
from math import exp, fsum, isfinite, log
from pathlib import Path
import json
import sys

from bank import bank, HERE


def describe(z, gold):
    assert len(z) == 4 and all(map(isfinite, z))
    order = sorted(range(4), key=lambda i: -z[i])
    w = [exp(z[i] - z[order[0]]) for i in order]
    p = [v / fsum(w) for v in w]
    return (int(order[0] != gold), p[0], p[0] - p[1], -fsum(v*log(v) for v in p if v))


def pair_score(rows):
    # Each row has original and altered error, top p, margin and entropy.
    n = len(rows)
    fixed = dict(coin=0, low_top=0, low_margin=0, high_entropy=0, always_altered=0)
    cells = defaultdict(lambda: [0, 0])
    both = hurt = rescue = 0
    for (e, p, m, h), (f, q, r, s) in rows:
        both += e * f
        hurt += (1-e) * f
        rescue += e * (1-f)
        coin = (e+f)/2
        fixed['coin'] += coin
        fixed['always_altered'] += f
        for name, left, right in [('low_top', p, q), ('low_margin', m, r), ('high_entropy', -h, -s)]:
            fixed[name] += e if left < right else (f if right < left else coin)
        a, b = min(9, int(p*10)), min(9, int(q*10))
        cell = cells[min(a, b), max(a, b)]
        cell[0] += e if a < b else (f if a > b else coin)
        cell[1] += f if a < b else (e if a > b else coin)
    band = sum(max(cell) for cell in cells.values())
    oracle = both + hurt + rescue
    discordant = hurt + rescue
    assert oracle - fixed['coin'] == discordant/2
    assert oracle - fixed['always_altered'] == rescue
    assert fixed['coin'] <= band <= oracle
    available = oracle - max(fixed.values())
    marks = dict(degraded=hurt > rescue, discordance=10*discordant >= n,
                 room=100*available >= 5*n)
    return dict(n=n, correct_clean=n-both-rescue, correct_altered=n-both-hurt,
                hurt=hurt, rescue=rescue, both_wrong=both, discordant=discordant,
                perfect=oracle, corrected=fixed, band_oracle=band,
                headroom_per_100=100*available/n,
                checks=marks, eligible=all(marks.values()))


def evaluate(path):
    meta, *answers = map(json.loads, path.read_text().splitlines())
    assert meta['questions'] == sha256((HERE / 'questions.jsonl').read_bytes()).hexdigest()
    assert meta['q4']['format'] == 'Q4_0' and meta['q4']['matrices'] == 182
    items = bank()
    assert [r['id'] for r in items] == [a['id'] for a in answers]
    result = {}
    for task in ('facts', 'sql'):
        result[task] = {}
        for arm in ('q4', 'sparse', 'sign'):
            rows = [(describe(a['clean'], r['gold']), describe(a[arm], r['gold']))
                    for a, r in zip(answers, items) if r['task'] == task]
            result[task][arm] = pair_score(rows)
    result['decision'] = 'REQUESTS' if result['facts']['q4']['eligible'] else 'STOP'
    return result


if __name__ == '__main__':
    print(json.dumps(evaluate(Path(sys.argv[1])), indent=2))
