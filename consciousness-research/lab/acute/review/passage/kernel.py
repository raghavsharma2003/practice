"""Run python review/passage/kernel.py from acute/. Add --stress for the cancellation case."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from passage import Receiver, measure
from passage_steps import trace


DEPTH, R, D = 5, 2, 12
IDS = [[1, 2, 3, 4, 5], [1, 6, 3, 4, 5], [7, 8, 9, 10, 11, 12, 13], [7, 8, 14, 10, 11, 12, 13]]
TABLE = torch.randint(-8, 9, (16, D), generator=torch.Generator().manual_seed(152)).bfloat16() / 8
# Gather the self anchors from even rows, including when scoring each odd partner.
WORDS = [[1, 2], [8, 4], [5, 3], [9, 7]]
RULE = dict(rule=['toy', 'all', 'damp', 0.5], withdraw=R, seed=1, control=None)


class Product(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Identity(), nn.Identity(), nn.Identity()
        self.act_fn = nn.Identity()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(torch.ones_like(x))) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k, self.mlp = k, Product()

    def forward(self, x):
        # The effect of changing the prefix depends on the incoming receiver.
        prefix = x.float().cumsum(1).roll(1, -1)
        h = (x.float() + prefix * (1 + x.float().roll(-1, -1)) / 16).bfloat16()
        return h - self.mlp(h).roll(self.k + 1, -1) / 4


class Toy(nn.Module):
    pad_token_id = 0

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block(k) for k in range(DEPTH))

    def forward(self, input_ids, attention_mask, position_ids, use_cache):
        assert torch.equal(input_ids.ne(0), attention_mask.bool())
        assert torch.equal(position_ids, (attention_mask.cumsum(1) - 1).clamp_min(0))
        h = TABLE[input_ids] * attention_mask[..., None]
        for block in self.layers:
            h = block(h)
        return type('Result', (), dict(last_hidden_state=h))


def step(x, k, pulse):
    """Independent computation for one unpadded sequence without hooks."""
    y = torch.empty_like(x)
    total = torch.zeros(D)
    for i, row in enumerate(x.float()):
        total += row
        mixed = (row + total.roll(1) * (row.roll(-1) + 1) / 16).bfloat16().float()
        gain = 1 / 8 if pulse and 0 < i < len(x) - R else 1 / 4
        y[i] = mixed - gain * mixed.roll(k + 1)
    return y


def close(x, y):
    torch.testing.assert_close(torch.as_tensor(x), torch.as_tensor(y), rtol=0, atol=0)


def summary(z, a):
    return [float(z.argmax()), *z[a].tolist(), float(z.max())]


def project(delta):
    return delta[..., :4].mean(-1, keepdim=True) * (torch.arange(D) < 4)


def check(machine, base):
    d, raw, z0, z1 = machine.endpoint(base)
    assert d[0].count_nonzero() == 0 and d[1].count_nonzero() > 0
    # The toy uses a one-dimensional projector and an identity readout.
    q = torch.zeros(DEPTH, D, 1)
    q[:, :4] = .5
    rows = [dict(index=i // 2, name=bool(i % 2), clean=a, pulse=b) for i, (a, b) in enumerate(WORDS)]
    scores, energy, controls = measure(machine, rows, 101, base, {'ai': q}, torch.zeros(2, DEPTH, R, D))
    anchors = torch.tensor(WORDS[::2]).repeat_interleave(2, 0)
    traces = trace(machine, base, d, {'toy': project(d)}, anchors)
    for j, ids in enumerate(IDS):
        paths = [[TABLE[ids]], [TABLE[ids]]]
        for pulse, path in enumerate(paths):
            for k in range(DEPTH):
                path.append(step(path[-1], k, pulse))
        rec, src = paths[base], paths[1 - base]
        close(z0[j], rec[-1][-1].float())
        close(z1[j], src[-1][-1].float())

        def conditional(k, sender, tail):
            return step(torch.cat((sender[k][:-R], tail)), k, base)[-R:]

        control = torch.stack([conditional(k, rec, src[k][-R:]) for k in range(DEPTH)])
        tape = torch.stack([x[-R:].double() for x in src[1:]]) - control.double()
        close(raw[:, j], control)
        close(d[:, j].double(), tape)
        assert not torch.equal(control, torch.stack([x[-R:] for x in rec[1:]]))

        def replay(edits, live=False):
            h = rec[0][-R:]
            realized = []
            for k, edit in enumerate(edits):
                a = conditional(k, rec, h).float()
                if live:
                    edit = project(conditional(k, src, h).float() - a)
                h = (a + edit).bfloat16()
                realized.append(h.float() - a)
            return h[-1].float(), torch.stack(realized)

        p = project(tape)
        z, actual = replay(p)
        assert not torch.equal(z, replay(p, live=True)[0])
        assert not torch.equal(actual, p)
        close(scores[j]['ai'][:4], summary(z, anchors[j]))
        close(scores[j]['outside_ai'][:4], summary(replay(tape - p)[0], anchors[j]))
        expected = torch.stack([(x.double() * y.double()).sum(-1)
                                for x, y in [(p, p), (actual, actual), (tape, tape),
                                             (p, tape), (actual, tape)]], -1)
        close(energy[j]['ai'], expected)
        close(torch.tensor(scores[j]['ai'][4:], dtype=torch.float64), expected.sum((0, 1)))

        # A control built on the unconditioned recipient history would fix a different span.
        fixed, _ = controls[j]['ai']
        for k, u in enumerate(p.double()):
            basis = torch.cat((control[k], src[k + 1][-R:])).double()
            kept = u @ torch.linalg.pinv(basis) @ basis
            fraction = (kept.norm() / u.norm()).square().item() if u.norm() else 1.
            assert abs(fraction - fixed[k]) < 1e-9
        rotated = torch.as_tensor(energy[j]['rotate_ai'])
        torch.testing.assert_close(rotated[..., [0, 3]], expected[..., [0, 3]], rtol=1e-5, atol=1e-10)

        # Vary just the current message with earlier ones whole and later ones zero.
        record = traces[j]
        prefix = torch.zeros_like(tape)
        close(record['levels'][0], z0[j, anchors[j]])
        for k in range(DEPTH):
            for i, edit in enumerate((p[k], tape[k] - p[k])):
                prefix[k] = edit
                close(record['parts']['toy'][k][i], replay(prefix)[0][anchors[j]])
            prefix[k] = tape[k]
            close(record['levels'][k + 1], replay(prefix)[0][anchors[j]])


def cancellation():
    """Stress the exact endpoint with a tiny but representable BF16 donor."""
    class First(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = Product()

        def forward(self, h):
            return self.mlp(torch.ones_like(h))

    class Second(nn.Module):
        def forward(self, h):
            previous = nn.functional.pad(h[:, :-1], (0, 0, 1, 0))
            return (2 * previous.float() - 1 + 2**-26).bfloat16()

    net = Toy()
    net.layers = nn.ModuleList((First(), Second()))
    rule = dict(RULE, rule=['toy', 'middle', 'damp', .5], withdraw=1)
    machine = Receiver((net, torch.eye(D)), net, rule, [[1, 2, 3]], 3, 1, False)
    tape, raw = machine.record(0)
    print('raw', raw[-1, 0, 0, 0].item(), 'donor', machine.paths[1][2][0, 0].item(),
          'replayed', machine.replay(0, tape)[0][0, 0].item())
    machine.endpoint(0)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    if '--stress' in sys.argv:
        return cancellation()
    for reverse in (False, True):
        net = Toy()
        machine = Receiver((net, torch.eye(D)), net, RULE, IDS, 8, 7, reverse)
        for base in (0, 1):
            check(machine, base)
    print('Both directions and batch orders agree with independent fixed-history BF16 replay.')


if __name__ == '__main__':
    main()
