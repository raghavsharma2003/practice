"""Blind paired checks of six prompt decisions and held-out carrier behavior."""
import csv
import sys
from pathlib import Path

packet = Path(sys.argv[1])


def load(name):
    with (packet / name).open(newline='') as f:
        yield from csv.DictReader(f)


def counts(pairs):
    pairs = list(pairs)
    n = len(pairs)
    clean = sum(a for a, b in pairs)
    test = sum(b for a, b in pairs)
    # Use integer arithmetic to include equality at both thresholds.
    return clean, test, n, (5 * clean >= 4 * n and 20 * (clean - test) <= n)


def main_table(model, tests):
    data = {}
    for r in load(model + '.csv'):
        if r['arm'] not in tests + ['O']:
            continue
        key = (r['item'], r['side'], r['opening'])
        arm = data.setdefault((r['arm'], r['scale']), {})
        goal, chosen = r['goal'].split(), r['chosen'].split()
        assert key not in arm and len(goal) == len(chosen) == 6
        arm[key] = (goal, [a == b for a, b in zip(goal, chosen)])
    baseline = data['O', 'raw']
    assert len(baseline) == 384
    for t in tests:
        for scale in ('raw', 'matched'):
            arm = data[t, scale]
            assert baseline.keys() == arm.keys()
            assert all(baseline[k][0] == arm[k][0] for k in baseline)
            scores = [counts((baseline[k][1][i], arm[k][1][i]) for k in baseline)
                      for i in range(6)]
            print(model, t, scale, 'correct counts /384, clean->test',
                  ' '.join(f'{a}->{b}' for a, b, _, ok in scores),
                  'PASS' if all(s[3] for s in scores) else 'FAIL')


def ability_table(model, tests):
    data = {}
    for r in load(model + '.ability.csv'):
        arm = data.setdefault(r['arm'], {})
        key = (r['panel'], int(r['assignment']), int(r['row']))
        assert key not in arm
        arm[key] = (r['goal'], r['goal'] == r['chosen'])
    t, = data.keys() - {'O'}
    assert t in tests
    clean = data['O']
    test = data[t]
    assert clean.keys() == test.keys() and len(clean) == 936
    assert all(clean[k][0] == test[k][0] for k in clean)
    matched = {k: (clean[k][1], test[k][1]) for k in clean}

    def report(label, groups, sizes, show_all=False):
        scores = [counts(g) for g in groups]
        assert [s[2] for s in scores] == sizes
        shown = [f'{i}={a}->{b}/{n}' for i, (a,b,n,ok) in enumerate(scores)
                 if show_all or not ok]
        passed = all(s[3] for s in scores)
        print(label, 'PASS' if passed else 'FAIL', *shown)
        return passed

    print(model, t, 'held-out ordinary rows 0-47 and 48-71')
    ordinary = report('ordinary', [[matched['ordinary', a, i] for a in range(4)
                                    for i in range(48)],
                                   [matched['ordinary', 0, i] for i in range(48,72)]],
                      [192, 24], True)
    panel_status = []
    for panel in ('carrier_None', 'carrier_self', 'carrier_other'):
        recipients = [[] for _ in range(16)]
        donors = [[] for _ in range(16)]
        cells = [[] for _ in range(15)]
        for a in range(5):
            for i in range(48):
                pair = matched[panel, a, i]
                recipient = i % 16
                donor = recipient ^ max(0, a - 1)
                assert clean[panel, a, i][0] == clean[panel, 0, 16*(i//16)+donor][0]
                recipients[recipient].append(pair)
                donors[donor].append(pair)
                cells[5*(i//16) + a].append(pair)
        print(panel)
        pooled = [sum(cells[i:i+5], []) for i in (0,5,10)]
        panel_status.extend([
            report('components', pooled, [80]*3, True),
            report('failed cells (5*component+assignment)', cells, [16]*15),
            report('failed donor IDs', donors, [15]*16),
            report('failed recipient IDs', recipients, [15]*16)])
    print(model, t, 'broader preservation', 'PASS' if ordinary and all(panel_status) else 'FAIL')


for line in (packet / 'comparisons.txt').read_text().splitlines():
    model, _, t1, t2, *_ = line.split()
    main_table(model, [t1,t2])
    ability_table(model, [t1,t2])
