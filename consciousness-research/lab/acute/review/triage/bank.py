"""Generate the frozen factual and executable questions from public records."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import random
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
RAW = {
    'countries.tsv': '79f8f59ea01cbb40438bf1856dd6c2ff201f03f8fc72d0530b2646aaf603ef04',
    'elements.json': '72172d545a82477cc17e8055182ee3c98ed786361def98fe6c42b98c398015a6',
}


def extract(path):
    # GeoNames countryInfo and NIH PubChem periodic table, retrieved 28 Dec 2026.
    for file, digest in RAW.items():
        assert sha256((path / file).read_bytes()).hexdigest() == digest
    exclude = set('BJ BO CH CI CS HK ID IL KZ LK MY NL PR PS SD TW YE ZA'.split())
    cities = {}
    for line in (path / 'countries.tsv').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        a = line.split('\t')
        if int(a[7] or 0) >= 2000000 and a[0] not in exclude and a[5]:
            cities[a[4]] = a[5]
    data = json.loads((path / 'elements.json').read_text())['Table']
    assert data['Columns']['Column'][:3] == ['AtomicNumber', 'Symbol', 'Name']
    atoms = {r['Cell'][2]: r['Cell'][0] for r in data['Row']}
    assert sorted(map(int, atoms.values())) == list(range(1, 119))
    return {'capital': cities, 'number': atoms}


def question(rng, group, stem, correct, others, label):
    choices = rng.sample(others, 3)
    choices.insert(label, correct)
    assert len(set(choices)) == 4
    return dict(group=group, question=stem, options=choices, gold=label)


def labels(rng, n):
    return rng.sample(list(range(4)) * (n // 4), n)


def facts(records):
    rng = random.Random(28125)
    for group, stem in [('capital', 'What is the capital of {}?'),
                        ('number', 'What is the atomic number of {}?')]:
        table = records[group]
        assert len(set(table.values())) == len(table)
        for key, label in zip(rng.sample(sorted(table), 64), labels(rng, 64)):
            gold = table[key]
            others = sorted(set(table.values()) - {gold})
            if group == 'number':
                others = sorted(others, key=lambda v: (abs(int(gold) - int(v)), int(v)))[:12]
            yield question(rng, group, stem.format(key), gold, others, label)


def sql():
    rng = random.Random(28126)
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE t(a INTEGER, b INTEGER)')
    for group in ['count', 'sum', 'max', 'distinct']:
        for label in labels(rng, 32):
            rows = [(rng.randint(1, 5), rng.randint(1, 6)) for _ in range(5)]
            k = rng.choice(rows)[0]
            query, expected = {
                'count': (f'COUNT(*) FROM t WHERE a >= {k}', sum(a >= k for a, b in rows)),
                'sum': (f'SUM(b) FROM t WHERE a = {k}', sum(b for a, b in rows if a == k)),
                'max': (f'MAX(b) FROM t WHERE a <= {k}', max(b for a, b in rows if a <= k)),
                'distinct': ('COUNT(DISTINCT b) FROM t', len({b for a, b in rows})),
            }[group]
            conn.execute('DELETE FROM t')
            conn.executemany('INSERT INTO t VALUES (?,?)', rows)
            answer, = conn.execute('SELECT ' + query).fetchone()
            assert expected == answer
            candidates = {'count': range(6), 'sum': range(max(1, answer-4), answer+5),
                          'max': range(1, 7), 'distinct': range(1, 6)}[group]
            values = ', '.join(f'({a},{b})' for a, b in rows)
            stem = f'SQLite table t(a,b) has these integer rows: {values}.\nWhat does SELECT {query}; return?'
            yield question(rng, group, stem, str(answer), [str(v) for v in candidates if v != answer], label)
    conn.close()


def generate(records):
    items = []
    for task, rows in [('facts', list(facts(records))), ('sql', list(sql()))]:
        assert len(rows) == len(set(x['question'] for x in rows)) == 128
        assert Counter(r['gold'] for r in rows) == {i: 32 for i in range(4)}
        items.extend(dict(id=f'{task}{i:03d}', task=task, **r) for i, r in enumerate(rows))
    return items


def bank():
    records = json.loads((HERE / 'records.json').read_text())
    items = generate(records)
    assert items == [json.loads(s) for s in (HERE / 'questions.jsonl').read_text().splitlines()]
    return items


if __name__ == '__main__':
    if len(sys.argv) == 2:
        records = extract(Path(sys.argv[1]))
        (HERE / 'records.json').write_text(json.dumps(records, indent=2, sort_keys=True) + '\n')
        (HERE / 'questions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in generate(records)))
    print(Counter(x['group'] for x in bank()))
