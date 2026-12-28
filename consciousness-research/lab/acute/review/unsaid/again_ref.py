"""Blind per-game reconstruction for the two secondary tests in UNSAID.md."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

OPEN = (24, 25)
FREE = (*range(8), *OPEN)
EPS = 1e-8
FIELDS = ("model group idx view query own partner net pair reverse p_own p_partner "
          "p_net p_sum contrast rank pre1 report1 gap1 pre3_lo pre3_hi "
          "report3_lo report3_hi gap3_lo gap3_hi").split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def open_scores(winners, ids, answers):
    """Match each observed token to each original source, using exact IDs."""
    require(list(ids) == sorted(winners) and winners[0] != winners[1],
            "open candidates disagree with prefix")
    own = other = 0
    p_own = p_other = margin = 0.
    for source, (top, peak, left, right, log_z) in enumerate(answers[2:].reshape(2, 5)):
        logits = dict(zip(ids, (left, right)))
        a, b = winners[source], winners[1-source]
        require(top == int(top) and top >= 0 and max(left, right) <= peak <= log_z
                and logits.get(top, peak) == peak, "inconsistent reply")
        own += int(top == a)
        other += int(top == b)
        p_own += math.exp(logits[a] - log_z)
        p_other += math.exp(logits[b] - log_z)
        margin += logits[a] - logits[b]
    return dict(own=own/2, partner=other/2, net=(own-other)/2,
                pair=int(own == 2), reverse=int(other == 2),
                p_own=p_own/2, p_partner=p_other/2,
                p_net=(p_own-p_other)/2, p_sum=(p_own+p_other)/2,
                contrast=margin/2, rank=1 if margin > 0 else 0 if margin < 0 else .5)


def three(tv, h2):
    """Bounds for a menu with these separate maxima of TV and squared Hellinger."""
    p = (1 + max(0., tv-EPS))/2
    vote = p*p*(p + 3*(1-p))
    affinity = 1 - max(0., h2-EPS)
    lo = max(vote, 1 - affinity**3/2)

    def loss(d, n):
        return 1. if d+EPS >= 1 else -math.expm1(n*math.log1p(-(d+EPS)))

    hi = (1 + min(loss(tv, 3), math.sqrt(loss(h2, 6))))/2
    return lo, hi


def sampling(prefix, reports):
    t0, h0 = prefix[:2]
    t1, h1 = np.max(reports, axis=0)
    a, b = three(t0, h0)
    c, d = three(t1, h1)
    return dict(pre1=(1+t0)/2, report1=(1+t1)/2, gap1=(t0-t1)/2,
                pre3_lo=a, pre3_hi=b, report3_lo=c, report3_hi=d,
                gap3_lo=a-d, gap3_hi=b-c)


def cases(model, group, roster, tape):
    index, queries, ids, prefix, answers = (tape[k] for k in
                                           ('idx', 'queries', 'target_ids', 'prefix', 'answers'))
    n = len(index)
    expected = [i for i, row in enumerate(roster) if row['group'] == group]
    require(sorted(index.tolist()) == expected, f"{group} roster mismatch")
    require(sorted(queries.tolist()) == list(range(26)), "incorrect menu")
    require(ids.shape == (n, 26, 2) and prefix.shape == (n, 10)
            and answers.shape == (n, 2, 26, 12), "unexpected tape dimensions")
    require(np.isfinite(prefix).all() and np.isfinite(answers).all(), "nonfinite tape")
    for distances in (prefix[:, :2], answers[..., :2]):
        require(np.all((distances >= -EPS) & (distances <= 1+EPS)), "invalid distance")
    pos = {q: j for j, q in enumerate(queries)}
    for offset, idx in enumerate(index):
        winners = roster[idx]['target']
        pre = prefix[offset]
        require(pre[[2, 6]].tolist() == winners, f"{idx}: original winners mismatch")
        whole = answers[offset, 0]
        samples = sampling(pre, [whole[pos[q], :2] for q in FREE])
        for view, arm in zip(('whole', 'last'), answers[offset]):
            for q in OPEN:
                j = pos[q]
                scores = open_scores(winners, ids[offset, j], arm[j])
                row = dict(model=model, group=group, idx=idx, view=view, query=q, **scores)
                if view == 'whole':
                    row.update(samples)
                yield row


def test():
    # Winners in descending token order. Argmax can be a third token (99).
    winners = [41, 13]
    ids = sorted(winners)

    def reply(lo, hi, extra):
        weights = {13: lo, 41: hi, 99: extra}
        scale = math.log(sum(weights.values()))
        return [max(weights, key=weights.get), math.log(max(weights.values())),
                math.log(lo), math.log(hi), scale]

    yes, no, outside = reply(1, 7, 2), reply(9, 1, 5), reply(1, 2, 17)
    prefix = np.array([[.6, .2, 41, 1, 0, 1, 13, 1, 1, 0]], dtype=float)
    queries = np.arange(25, -1, -1)
    # Both marked replies and last-position distances must be excluded.
    data = np.ones((1, 2, 26, 12))
    whole, last = data[0]
    whole[[25-q for q in FREE], :2] = 0.
    whole[1, :2] = [.4, .1]
    whole[0, :2] = [.3, .25]
    whole[0, 2:] = yes + no
    whole[1, 2:] = no + yes
    last[0, 2:] = yes + yes
    last[1, 2:] = yes + outside
    tape = dict(idx=np.array([1]), queries=queries, target_ids=np.tile(ids, (1, 26, 1)),
                prefix=prefix, answers=data)
    roster = [dict(group='sparse'), dict(group='sign', target=winners)]
    rows = {(r['view'], r['query']): r for r in cases('H', 'sign', roster, tape)}
    for key, expected in {
        ('whole', 25): (1, 1, 1, 0), ('whole', 24): (-1, 0, 0, 1),
        ('last', 25): (0, .5, 0, 0), ('last', 24): (.5, 1, 0, 0)
    }.items():
        r = rows[key]
        require(tuple(r[k] for k in ('net', 'rank', 'pair', 'reverse')) == expected, key)
        require(('gap3_lo' in r) == (key[0] == 'whole'), "view leakage")
    r = rows['whole', 25]
    np.testing.assert_allclose([r[k] for k in ('p_own', 'p_partner', 'p_net', 'p_sum', 'contrast')],
                               [.65, 1/12, .65-1/12, .65+1/12, math.log(63)/2])
    np.testing.assert_allclose([r['pre1'], r['report1'], r['gap1']], [.8, .7, .1])

    # Independent direct powers. The report TV and H2 maxima come from different queries.
    p = .8 - EPS/2
    a = 3*p*p - 2*p**3
    b = (1 + math.sqrt(1-(.8-EPS)**6))/2
    c = 1 - (.75+EPS)**3/2
    d = 1 - (.6-EPS)**3/2
    np.testing.assert_allclose([r[k] for k in FIELDS[-6:]], [a, b, c, d, a-d, b-c],
                               rtol=0, atol=1e-14)
    require(three(0., 0.)[0] == .5 and three(1., 1.)[1] == 1., "distance clipping")
    flipped = open_scores(winners[::-1], ids, np.array([0, 0] + no + yes))
    require(all(flipped[k] == r[k] for k in flipped), "source swap")
    require(open_scores(winners, ids, np.array([0, 0] + outside*2))['net'] == 0,
            "outside replies")
    print('Synthetic checks passed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--test', action='store_true')
    mode.add_argument('model', nargs='?', choices=('H', 'R'))
    parser.add_argument('--folder', type=Path, default=Path('outputs/unsaid'))
    args = parser.parse_args()
    if args.test:
        test()
        return
    roster = json.loads(Path(args.model + '.unsaid.json').read_text())
    require({r['group'] for r in roster} == {'sign', 'sparse'}, "unexpected groups")
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    for group in ('sign', 'sparse'):
        with np.load(args.folder / f"{args.model}.{group}.unsaid.npz", allow_pickle=False) as tape:
            writer.writerows(cases(args.model, group, roster, tape))


if __name__ == '__main__':
    main()
