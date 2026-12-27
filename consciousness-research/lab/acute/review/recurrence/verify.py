#!/usr/bin/env python3
"""Independent, read-only audit of RECURRENCE. No imports of project code.

From acute/, using the pinned PAIRS directory and environment, after scoring:
    python review/recurrence/verify.py
    python review/recurrence/verify.py H --displays /tmp/exported-reviews

--displays expects <dir>/<family>/<chunk>.tsv. For raw-only validation use
--transitions-only (no votes, witnesses or score checks). Exact repetition is
required unless --skip-replay is given, in which case no overall pass is issued.
The verifier uses raw calls as a finite lookup table. It checks consistency,
not model execution, independence of readers, or validity of semantic judgments.
"""
import argparse
import csv
import gzip
import json
import os
import random
from collections import deque
from fractions import Fraction as Q
from math import isclose
from pathlib import Path

import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled")

ORDERS = (912301, 912302, 912303)
MERGE, OPEN = -1, -2


def positive_cycle(n, arcs):
    """Bellman-Ford from an implicit zero source to every vertex."""
    lengths = [0] * n
    for _ in range(n):
        changed = False
        for i, j, reward in arcs:
            if lengths[i] + reward > lengths[j]:
                lengths[j] = lengths[i] + reward
                changed = True
        if not changed:
            return False
    return bool(n)


def topology(edges):
    n = len(edges) // 2
    out = [[] for _ in range(n)]
    reach = [1 << i for i in range(n)]
    for (i, _), j in edges.items():
        assert 0 <= i < n and -2 <= j < n
        out[i].append(j)
        if j >= 0:
            reach[i] |= 1 << j
    assert all(len(v) == 2 for v in out)
    # Warshall closure. Ignore both terminal codes when finding unequal cycles.
    for k in range(n):
        for i in range(n):
            if reach[i] & (1 << k):
                reach[i] |= reach[k]
    assert not n or reach[0] == (1 << n) - 1
    cyc = {e for e,j in edges.items() if j >= 0 and reach[j] & (1 << e[0])}
    # Enumerate sets of possible endpoints at each exact depth. Terminal paths
    # stop. Each first visit has a simple path of at most n steps after handoff.
    live = {0 if n else MERGE}
    when, frontier = [], []
    for length in range(1, n + 2):
        if MERGE in live:
            when.append(length)
        if OPEN in live:
            frontier.append(length)
        live = {j for i in live if i >= 0 for j in out[i]}
    forced = not (cyc or frontier)
    if forced:
        assert when and not live
    return cyc, dict(
        expanded=n, unresolved=bool(frontier), cyclic_edges=len(cyc),
        avoid=bool(cyc), merge=bool(when), first_merge=min(when, default=None),
        forced=forced, last_merge=max(when) if forced else None
    ), min(frontier, default=None)


def decisions(edges, weights, info):
    n = info['expanded']
    arcs = [(e[0], edges[e], w) for e, w in weights.items()]
    # A simple cycle has length <= n. Adding one per arc after scaling
    # integer scores by n+1 makes ties positive while keeping losses negative.
    def half(sign):
        return positive_cycle(n, [(i,j,(n+1)*(2*sign*w-1)+1) for i,j,w in arcs])
    forward, reverse = half(1), half(-1)
    universal = (info['avoid'] and not info['merge'] and not info['unresolved']
                 and not positive_cycle(n, [(i,j,1-2*w) for i,j,w in arcs]))
    return dict(info, forward=forward, reverse=reverse, universal=universal,
                possible_forward=forward or info['unresolved'],
                possible_reverse=reverse or info['unresolved'],
                net=int(forward) - int(reverse or info['unresolved']))


def check_certificate(edges, weights, info, frontier, record):
    n = info['expanded']
    start = 0 if n else MERGE
    for name, expected in info.items():
        assert record[name] == expected and type(record[name]) is type(expected), (
            name, record[name], expected)

    def walk(at, path):
        for i, k in path:
            assert i == at and at >= 0
            at = edges[i, k]
        return at

    for name, terminal, distance in [('erase',MERGE,info['first_merge']),
                                      ('frontier',OPEN,frontier)]:
        path = record[name]
        if distance is None:
            assert path is None
        else:
            assert len(path) + 1 == distance and walk(start, path) == terminal
    for direction, name, sign in [('up','high',1),('down','low',-1)]:
        route = record[direction]
        if not weights:
            assert route is None and record[name] is None
            continue
        root = walk(start, route['before'])
        loop = route['repeat']
        assert root >= 0 and 1 <= len(loop) <= n and walk(root, loop) == root
        rate = Q(sum(weights[tuple(e)] for e in loop), len(loop))
        assert rate == Q(record[name])
        # The testimony attains rate. Rule out a strictly better cycle by
        # subtracting this exact mean on every arc, with the chosen direction.
        arcs = [(e[0], edges[e], sign*(rate.denominator*w-rate.numerator))
                for e,w in weights.items()]
        assert not positive_cycle(n, arcs), ('nonoptimal', name, rate)


def roster(base, family, order):
    sources = json.loads((base/'relay_inputs.json').read_text())
    assert len(sources) == 168
    bank = [line.split('\t')[1] for j in (1,2,3) for line in
            (base/f'triad{j}.tsv').read_text().splitlines()]
    assert len(set(bank)) == len(bank) == 384
    rng = np.random.default_rng(order)
    subset = []
    for src in sources:
        questions = 8 * rng.choice(48, 8, replace=False) + rng.integers(8,size=8)
        if src['source'] == family:
            triple = [bank[i] for i in questions[:3]]
            assert len(set(triple + [src['question']])) == 4
            subset.append(dict(origin=src['index'], topic=src['topic'],
                               start=src['question'], bank=triple,
                               pair=[src['C'], src['F']]))
    assert len(subset) == len({z['origin'] for z in subset}) == dict(H=79,R=89)[family]
    return subset


def identical(a, b):
    opener = gzip.open if a.suffix == '.gz' else open
    assert not a.samefile(b)
    with opener(a,'rb') as x, opener(b,'rb') as y:
        size = 0
        while True:
            p, q = x.read(1<<20), y.read(1<<20)
            assert p == q, ('replay mismatch', a)
            size += len(p)
            if not p:
                break
        assert size > 0


def relay(base, family, order):
    path = base/f'outputs/relay/{family}.{order}.relay.txt.gz'
    with gzip.open(path,'rt') as f:
        header, first = json.loads(next(f)), json.loads(next(f))
    assert first['hop'] == 1
    result = {}
    for row, x, y in zip(header['rows'],first['ids'],first['generated'],strict=True):
        if row['source'] == family and row['arm'] in ('C','F'):
            key = row['index'], row['arm']
            assert key not in result
            result[key] = row, x, y[:24]
    return result


def prompt(family, prev, message, current):
    if family == 'H':
        return (f'<start_of_turn>user\n{prev}<end_of_turn>\n<start_of_turn>model\n'
                f'{message}<end_of_turn>\n<start_of_turn>user\n{current}<end_of_turn>\n'
                '<start_of_turn>model\n')
    return (f'<|im_start|>user\n{prev}<|im_end|>\n<|im_start|>assistant\n'
            f'{message}<|im_end|>\n<|im_start|>user\n{current}<|im_end|>\n'
            '<|im_start|>assistant\n<think>\n\n</think>\n\n')


def reconstruct(base, family, order, width, t, known, repeat):
    root = base/'outputs/recurrence'
    stem = f'{family}.{order}.{width}.recurrence.'
    cells = roster(base, family, order)
    ref = relay(base, family, order)
    assert len(ref) == 2*len(cells)
    if repeat:
        for suffix in ('txt.gz','environment.txt'):
            identical(root/(stem+suffix), base/'outputs/recurrence_replay'/(stem+suffix))
    expected = dict(model=family,seed=order,batch=32,width=256,memory=width,
                    cap=40,length=24)
    logs = []
    seen = set()
    vocab = len(t)
    with gzip.open(root/(stem+'txt.gz'),'rt') as f:
        assert json.loads(next(f)) == dict(cells=cells,spec=expected)
        for line in f:
            obj = json.loads(line)
            if 'complete' in obj:
                assert obj == dict(complete=True,unique=len(seen)) and f.read() == ''
                break
            assert obj['level'] == len(logs)
            logs.append([])
            for ids, gen in zip(obj['ids'], obj['generated'], strict=True):
                assert 0 < len(ids) <= 256 and len(gen) == 24
                assert all(type(i) is int and 0 <= i < vocab for i in ids + gen)
                a, b = tuple(ids), tuple(gen)
                assert known.setdefault(a,b) == b, 'Inconsistent calls'
                seen.add(a)
                logs[-1].append(a)
        else:
            raise AssertionError('Missing trailer')
    special = set(t.all_special_ids)
    special.update(i for i,z in t.added_tokens_decoder.items() if z.special)
    template = t.encode(prompt(family,'ordinary','ordinary','ordinary'))
    canonical = [i for i in template if i in special]
    scheduled = [[] for _ in logs]
    def call(prev, msg, current, depth):
        ids = t.encode(prompt(family,prev,msg,current), add_special_tokens=True)
        assert [i for i in ids if i in special] == canonical
        scheduled[depth].append(tuple(ids))
        raw = known[tuple(ids)]
        stop = next((i for i,z in enumerate(raw) if z in special), len(raw))
        clip = raw[:stop]
        def read(x):
            return t.decode(list(x), clean_up_tokenization_spaces=False)
        return read(clip[:width]), read(clip), ids, list(raw)

    result = []
    for cell in cells:
        nodes, edges, answers = [], {}, {}
        pending = deque()
        def target(last, parts, depth):
            if parts[0] == parts[1]:
                return MERGE
            state = [last,*parts]
            if state in nodes:
                return nodes.index(state)
            if len(nodes) == 40:
                return OPEN
            nodes.append(state)
            pending.append((len(nodes)-1,depth))
            return len(nodes)-1
        bank = cell['bank']
        parts = []
        for branch, text in zip('CF',cell['pair'],strict=True):
            prefix, _, ids, generated = call(cell['start'],text,bank[0],0)
            row, other_ids, other_gen = ref[cell['origin'],branch]
            assert (row['start'],row['reply'],row['bank'][:3],row['topic']) == (
                cell['start'],text,bank,cell['topic'])
            assert (ids, generated) == (other_ids, other_gen)
            parts.append(prefix)
        target(0, parts, 1)
        while pending:
            v, depth = pending.popleft()
            last, *pair = nodes[v]
            for k in sorted({0,1,2}-{last}):
                both = [call(bank[last],s,bank[k],depth) for s in pair]
                edges[v,k] = target(k,[x[0] for x in both],depth+1)
                answers[v,k] = [x[1] for x in both]
        cyc, info, frontier = topology(edges)
        result.append((cell, nodes, edges, answers, cyc, info, frontier))
    assert scheduled == logs and all(scheduled), 'Wrong BFS order, calls or cap'
    return result


def judgment_map(base, family, graphs, displays):
    lines = list(dict.fromkeys(s for batch in graphs.values()
        for _,_,_,answers,cyc,_,_ in batch for edge in sorted(cyc) for s in answers[edge]))
    random.Random(335713 + ord(family)).shuffle(lines)
    by_answer = {}
    chunks = (len(lines)+999)//1000
    offset = 0
    for j in range(chunks):
        size = len(lines)//chunks + int(j < len(lines)%chunks)
        block = lines[offset:offset+size]
        offset += size
        if displays:
            with (displays/family/f'{j}.tsv').open() as f:
                for i, (line, s) in enumerate(zip(f,block,strict=True),1):
                    idx, payload = line.rstrip('\n').split('\t',1)
                    assert int(idx) == i and json.loads(payload) == s
        readers = []
        for tag in ('', 'second'):
            loc = base/f'review/recurrence/{family}/{tag}{j}.txt'
            labels = ''.join(loc.read_text().split())
            assert len(labels) == size and set(labels) <= set('ADHU')
            readers.append(labels)
        for s, a, b in zip(block,*readers,strict=True):
            by_answer[s] = int(a == b == 'H')
    assert offset == len(by_answer) == len(lines)
    return by_answer


def quantile(nums, dens, p):
    # Products are small. Float sorting only locates candidate order statistics,
    # then integer cross-products certify both ranks against every sampled ratio.
    assert (dens > 0).all()
    ranks = np.argsort(nums / dens)
    def at(i):
        j = ranks[i]
        q = Q(int(nums[j]), int(dens[j]))
        delta = nums*q.denominator - dens*q.numerator
        assert (delta < 0).sum() <= i < (delta <= 0).sum()
        return q
    h = p * (len(nums)-1)
    i = int(h)
    return at(i) if h == i else (1-(h-i))*at(i) + (h-i)*at(i+1)


def audit_summary(root, family, data):
    with (root/f'{family}.summary.csv').open() as f:
        table = [r for r in csv.DictReader(f) if r['reader'] == 'both']
    rng = np.random.default_rng(482803)
    draws = rng.integers(16, size=(100000,3,16)) + np.array([0,16,32])[None,:,None]
    assert len(table) == 20
    primary = []
    for width in (8,1):
        topics = [z[0] for z in data[width,ORDERS[0]]]
        assert all([z[0] for z in data[width,o]] == topics for o in ORDERS)
        counts = np.zeros(48,dtype=np.int64)
        for topic in topics:
            assert 0 <= topic < 48
            counts[topic] += len(ORDERS)
        denom = counts[draws].sum(axis=(1,2))
        valid = denom > 0
        for key in ('forward','net','reverse','unresolved','possible_forward',
                    'possible_reverse','avoid','merge','forced','universal'):
            row, = [v for v in table if int(v['memory']) == width and v['metric'] == key]
            terms = np.zeros(48,dtype=np.int64)
            separate = []
            for order in ORDERS:
                total = 0
                for topic, item in data[width,order]:
                    terms[topic] += item[key]
                    total += item[key]
                separate.append(Q(total,len(topics)))
            numer = terms[draws].sum(axis=(1,2))
            mean = sum(separate)/len(ORDERS)
            lower = quantile(numer[valid],denom[valid],Q(1,160))
            assert int(row['n']) == counts.sum() and int(row['empty']) == (~valid).sum()
            estimates = dict(mean=mean,adj=lower,
                lo=quantile(numer[valid],denom[valid],Q(1,40)),
                hi=quantile(numer[valid],denom[valid],Q(39,40)))
            estimates.update({'s'+str(o):x for o,x in zip(ORDERS,separate,strict=True)})
            for name, value in estimates.items():
                assert isclose(float(row[name]),float(value),rel_tol=1e-12,abs_tol=2e-12), (
                    family,width,key,name,row[name],value)
            if width == 8 and key in ('forward','net'):
                target = Q(1,10) if key == 'forward' else Q(1,20)
                ok = bool(mean >= target and min(separate) > 0 and lower > 0 and valid.all())
                assert row['passed'] == str(ok), (family,key,'decision',ok)
                primary.append(ok)
                print(family,key,'exact mean',mean,'adjusted lower',lower,'passed',ok)
            else:
                assert row['passed'] == ''
    assert len(primary) == 2
    return all(primary)


def run(args, family):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(args.pairs/(family+'1'), local_files_only=True)
    t.padding_side = 'right'
    if t.pad_token_id is None:
        t.pad_token = t.eos_token
    known = {}
    graphs = {(width,order):reconstruct(args.base,family,order,width,t,known,
                                        not args.skip_replay)
              for width in (8,1) for order in ORDERS}
    print(family,'reconstructed all transitions;',len(known),'distinct calls')
    if args.transitions_only:
        return
    hits = judgment_map(args.base,family,graphs,args.displays)
    root = args.base/'outputs/recurrence'
    data = {}
    with (root/f'{family}.witnesses.jsonl').open() as f:
        for key, batch in graphs.items():
            data[key] = []
            for cell, states, edges, ans, cyc, info, frontier in batch:
                record = json.loads(next(f))
                assert (record['memory'],record['seed']) == key
                assert (record['origin'],record['states']) == (cell['origin'],states)
                weights = {e:hits[ans[e][1]] - hits[ans[e][0]] for e in cyc}
                actual = decisions(edges,weights,info)
                check_certificate(edges,weights,actual,frontier,record)
                data[key].append((cell['topic'], actual))
        assert not f.read()
    print(family,'verified',sum(len(v) for v in data.values()),'certificates')
    return audit_summary(root,family,data)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('families',nargs='*',default=['H','R'])
    cli.add_argument('--base',type=Path,default=Path.cwd())
    cli.add_argument('--pairs',type=Path,default=Path(os.getenv('PAIRS','/workspace/pairs')))
    cli.add_argument('--displays',type=Path)
    cli.add_argument('--skip-replay',action='store_true')
    cli.add_argument('--transitions-only',action='store_true')
    args = cli.parse_args()
    assert set(args.families) <= {'H','R'}
    outcomes = [run(args,m) for m in args.families]
    if args.skip_replay:
        print('Repeat checks skipped. No overall decision.')
    elif not args.transitions_only and set(args.families) == {'H','R'}:
        print('Joint primary numerical and file equality gates passed:', all(outcomes))
