"""CPU-only blind check. Run PYTHONPATH=. python review/lineage/kernel.py from acute/."""
import sys
from contextlib import nullcontext, redirect_stdout
from decimal import Decimal, localcontext
from functools import lru_cache
from io import BytesIO, StringIO
from math import prod
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.dont_write_bytecode = True
# Never load a tokenizer, model, or input bank.
with patch.dict(sys.modules, model=SimpleNamespace(load=None, tokenizer=None)):
    import lineage as worker

B = 2**50
BASE = (0, 2, 2, 3, 3, 3, 3, 4)
V = len(BASE)
CFG = dict(batch=32, width=256, hops=4)
CHECK = np.random.Generator(np.random.PCG64(824011)).integers(4096, size=V).tolist()


@lru_cache(None)
def law(z):
    # The nonzero masses in these fixtures are safely away from floor boundaries.
    with localcontext() as c:
        c.prec = 80
        weights = [Decimal(x).exp() for x in z]
        mass = [int(B * x / sum(weights)) for x in weights]
    winner = z.index(max(z))
    mass[winner] += B - sum(mass)
    return mass, winner


def edge_cases():
    # Tied maxima, a unit residual and empty intervals before, between and after.
    z = (-1000, 0, -1000, 0, 0, -1000, -1000, -1000)
    t = B // 3
    expected = [0, t+1, 0, t, t, 0, 0, 0]
    rows = torch.tensor([z, BASE, BASE, z], dtype=torch.float32)
    other = law(BASE)[0]
    mass, winners, ok = worker.quantize(rows)
    assert ok and mass.tolist() == [expected, other, other, expected]
    assert winners.flatten().tolist() == [1, 7, 7, 1]
    for u, k, low in [(0, 1, 0), (t, 1, 0), (t+1, 3, t+1), (2*t, 3, t+1),
                      (2*t+1, 4, 2*t+1), (B-1, 4, 2*t+1)]:
        tokens, record, _, ok = worker.choose(rows, torch.tensor([[u, B-1]]), torch.tensor(CHECK))
        assert ok and tokens.flatten().tolist() == [k, k, 7, 7]
        assert record[0, :, :4].tolist() == [[k, low, expected[k], other[k]],
                                            [7, B-other[7], other[7], 0]]
    rows[0, 0] = float('nan')
    assert not worker.quantize(rows)[2]


def logits(history):
    # Every previous ID contributes, including the prompt and IDs after a stop.
    state = 0
    for k in history:
        state = (131 * state + k + 1) % 65521
    j = state % V
    return BASE[j:] + BASE[:j]


class Net:
    def __init__(self, leak=False):
        self.leak = leak
        self.trace = []

    def __call__(self, *, input_ids, position_ids, attention_mask, use_cache, cache=None):
        n, width = input_ids.shape
        assert n == 32 and use_cache
        if cache is None:
            assert width == 256
            self.cache = cache = SimpleNamespace(rows=[() for _ in range(n)])
        else:
            assert width == 1 and cache is self.cache
        for i, (x, p, mask) in enumerate(zip(input_ids.tolist(), position_ids.tolist(),
                                             attention_mask.tolist(), strict=True)):
            row = cache.rows[i] + tuple(k for k, active in zip(x, mask[-width:]) if active)
            pad = len(mask) - len(row)
            assert mask == [0]*pad + [1]*len(row)
            assert p == ([0]*pad + list(range(len(row))))[-width:]
            cache.rows[i] = row
        self.trace.append(tuple(cache.rows))
        z = [logits(row) for row in cache.rows]
        if self.leak:
            # Artificial violation of row independence, invariant to physical reversal.
            for i in range(n):
                if i % 4 in (1, 2):
                    z[i] = z[i][1:] + z[i][:1]
        y = torch.tensor(z, dtype=torch.float32)[:, None, :]
        return SimpleNamespace(last_hidden_state=y, cache=cache)


class Tokenizer:
    pad_token_id = 0
    all_special_ids = [5]
    added_tokens_decoder = {i: SimpleNamespace(special=True) for i in (6, 8)}

    def __init__(self, m):
        self.start, self.stop = (('<start_of_turn>', '<end_of_turn>') if m == 'g'
                                 else ('<|im_start|>', '<|im_end|>'))

    def get_vocab(self):
        return dict(zip(['a', 'b', 'c', '\n', '#', self.start, self.stop, '##'],
                        [0, 1, 2, 3, 4, 5, 6, 8]))

    def __len__(self):
        return 9

    def encode(self, s):
        s = s.replace(self.start, '\x05').replace(self.stop, '\x06').replace('##', '\x08')
        return [ord(k) if ord(k) in (5, 6, 8) else ord(k) % 5 for k in s]

    def __call__(self, texts, add_special_tokens):
        assert add_special_tokens
        return dict(input_ids=list(map(self.encode, texts)))

    def decode(self, ids, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return ''.join('abc\n#'[k] for k in ids)


def expected(pair, coins):
    # No batching or cache. Evaluate a complete prefix twice from scratch.
    out = []
    for arm in range(2):
        prefix, records = [], []
        for u in coins[arm]:
            a, _ = law(logits(pair[arm] + prefix))
            b, _ = law(logits(pair[1-arm] + prefix))
            low = 0
            for k, count in enumerate(a):
                if low + count > int(u):
                    break
                low += count
            records.append([k, low, a[k], b[k], sum(x*y for x, y in zip(a, CHECK)),
                            sum(x*y for x, y in zip(b, CHECK))])
            prefix.append(k)
        out.append(records)
    return out


class Archive(BytesIO):
    def __truediv__(self, name):
        return self

    def open(self, mode):
        assert mode == 'xb'
        return nullcontext(self)


def collect_test(m):
    t = Tokenizer(m)
    seed, length, streams, n = 912302, 8, [3, 0], 5
    rows = [dict(source=m, index=i, start=f'Z{i}', bank=[f'Q{i}{h}' for h in range(4)],
                 arm=k, reply=k*(i+1))
            for i in range(n) for k in 'CF']
    # Ten pairs cross an eight-pair slab boundary. The tail requires six replicas.
    batches = []
    for reverse in (False, True):
        net, archive = Net(), Archive()
        with patch.multiple(worker, roster=lambda *_: (CFG, rows, n), tokenizer=lambda *_: t,
                            load=lambda *_: (net, torch.eye(V))), redirect_stdout(StringIO()):
            worker.collect(m, seed, length, streams, archive, reverse)
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as data:
            batches.append((net.trace[0], data['records'], data['first'], data['fallback']))
    assert sorted(batches[0][0]) != sorted(batches[1][0])
    for x, y in zip(batches[0][1:], batches[1][1:]):
        np.testing.assert_array_equal(x, y)
    _, records, first, flags = batches[0]
    repeated = rows * len(streams)
    previous = [r['reply'] for r in repeated]
    draws = []
    for d in streams:
        ss = np.random.SeedSequence([541701, ord(m), seed, length, d])
        rng = np.random.Generator(np.random.PCG64(ss))
        draws.append(rng.integers(B, size=8*n*2*length, dtype=np.int64).reshape(8, n, 2, length))
    coins = np.concatenate(draws, axis=1)
    tail = '' if m == 'g' else '<think>\n\n</think>\n\n'
    role = 'model' if m == 'g' else 'assistant'
    def ask(q):
        return f'{t.start}user\n{q}{t.stop}\n{t.start}{role}\n'
    for h in range(4):
        lines = []
        for j, (r, s) in enumerate(zip(repeated, previous, strict=True)):
            old = r['bank'][h-1] if h else r['start']
            assert flags[h, j] == ('##' in s)
            text = ask(old) + ('' if '##' in s else s) + t.stop + '\n' + ask(r['bank'][h]) + tail
            lines.append(t.encode(text))
        np.testing.assert_array_equal(first[h].ravel(), [law(logits(x))[1] for x in lines])
        want = [expected(lines[2*i:2*i+2], u) for i, u in enumerate(coins[h])]
        np.testing.assert_array_equal(records[h], want)
        previous = []
        for seq in records[h, ..., 0].reshape(-1, length):
            stop = next((i for i, k in enumerate(seq) if k >= 5), length)
            previous.append(''.join('abc\n#'[k] for k in seq[:stop]))
    assert flags.any() and set(records[..., 0].flat) == set(range(V))
    _, fallback = worker.inputs(t, m, rows[:4], 1, [t.stop, '##', 'a'*256, 'a\nb'], CFG)
    assert fallback == [True, True, True, False]


def reversal_test():
    t = Tokenizer('g')
    x = [[1], [2, 3], [0, 3, 0], [4, 1]]
    u = worker.uniforms('H', 912301, 64, 2, 2)[0]
    def run(reverse, leak=False):
        net = Net(leak)
        a, _ = worker.sample((net, torch.eye(V)), t, CFG, x, u, torch.tensor(CHECK), reverse)
        worker.validate(a, u, V)
        return a, net.trace
    a, trace = run(False)
    b, rev = run(True)
    assert all(p == q[::-1] for p, q in zip(trace, rev, strict=True))
    np.testing.assert_array_equal(a, b)
    reference = [expected(x[:2], u[0]), expected(x[2:], u[1])]
    np.testing.assert_array_equal(a, reference)

    # Sensitivity checks. Hold logits at prefill, then independently try feeding
    # each counterfactual its parent's own reply instead of the observed prefix.
    choose = worker.choose
    for stale in (True, False):
        initial = None
        def fault(z, coins, check):
            nonlocal initial
            if initial is None:
                initial = z
            if stale:
                return choose(initial, coins, check)
            tokens, *rest = choose(z, coins, check)
            tokens = tokens.clone()
            tokens[1::2] = tokens[1::2].reshape(-1, 2).flip(1).reshape(-1, 1)
            return tokens, *rest
        with patch.object(worker, 'choose', fault):
            corrupted, _ = run(False)
        assert not np.array_equal(corrupted, reference)

    # Negative control. A hidden dependence on the physical row class can pass
    # both worker checks even when two identical histories give different laws.
    x[1] = x[0]
    clean, _ = run(False)
    assert (clean[0, ..., 2] == clean[0, ..., 3]).all()
    leaked, _ = run(False, True)
    flipped, _ = run(True, True)
    np.testing.assert_array_equal(leaked, flipped)
    own, other = (prod(map(int, leaked[0, ..., i].flat)) for i in (2, 3))
    assert own != other
    print('Reversal and validate accept artificial row dependence with identical prompts.')
    print('Likelihood ratio for the two assignments', own/other)


if __name__ == '__main__':
    torch.set_num_threads(1)
    edge_cases()
    collect_test('g')
    collect_test('q')
    reversal_test()
    print('Kernel checks passed on synthetic CPU fixtures.')
