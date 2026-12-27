"""Run directly for PASSAGE geometry checks and a four-thread CPU benchmark."""
import time

import numpy as np
import torch

from passage_rotate import rotate


def check(a, b, x, seed=17):
    y, fraction, error = rotate(a, b, x, seed)
    assert y.shape == x.shape and y.dtype == torch.float32
    assert isinstance(fraction, float) and 0 <= fraction <= 1
    assert isinstance(error, float) and 0 <= error < 1e-11
    # Independently check the entire Gram matrix *after* float32 rounding.
    before = np.vstack((a, b, x)).astype(np.float64)
    after = np.vstack((a, b, y)).astype(np.float64)
    norms = np.linalg.norm(before, axis=1)
    assert not after[norms == 0].any()
    norms[norms == 0] = 1
    defect = (after @ after.T - before @ before.T) / np.outer(norms, norms)
    assert np.abs(defect).max() < 1.3e-7
    return y, fraction


def model_case(n, width):
    gen = torch.Generator().manual_seed(width)
    a, d = torch.randn(2, n, width, generator=gen)
    a = a.bfloat16().float()
    b = (a + .015 * d).bfloat16().float()
    basis = torch.linalg.qr(torch.randn(width, 64, generator=gen)).Q
    return a, b, ((b - a) @ basis) @ basis.T


def test_model_shapes():
    for shape in [(6, 4096), (10, 3840)]:
        a, b, x = model_case(*shape)
        y, fraction = check(a, b, x)
        anchors = np.vstack((a, b)).astype(np.float64).T
        fixed = anchors @ np.linalg.lstsq(anchors, x.numpy().T, rcond=None)[0]
        expected = np.square(fixed).sum() / x.double().square().sum().item()
        assert abs(fraction - expected) < 1e-12
        assert (x - y).norm() > x.norm()


def test_degenerate():
    e = torch.eye(32)
    z = torch.zeros(6, 32)
    a = z.clone()
    a[:4] = torch.stack([e[0], e[0], e[0] + 1e-8 * e[1], 1e-20 * e[2]])
    b = a.clone()
    b[4] = 1e20 * e[3]
    x = torch.stack([e[0] + e[4], e[1], e[2], e[3], e[0] + e[4], z[0]])
    y, fraction = check(a, b, x)
    assert abs(fraction - 5/7) < 1e-12
    torch.testing.assert_close(y[:, :4], x[:, :4])
    torch.testing.assert_close(y[0], y[4])
    assert check(a, b, z)[1] == 1
    assert check(z, z, x)[1] == 0
    assert check(a, b, a)[1] > 1 - 1e-12
    # The complement can also be smaller than the token count or empty.
    for width in range(1, 20):
        inputs = torch.randn(3, 6, width, generator=torch.Generator().manual_seed(width))
        y, fraction = check(*inputs)
        if width <= 12:
            assert fraction == 1 and torch.equal(y, inputs[2])


def test_randomness():
    e = torch.eye(6)
    a, b, x = e[4:], e[4:].flip(0), e[:2]
    state = torch.get_rng_state()
    np_state = np.random.get_state()
    draws = torch.stack([rotate(a, b, x, seed)[0] for seed in range(512)])
    assert torch.equal(draws[7], rotate(a, b, x, 7)[0])
    assert not torch.equal(draws[7], rotate(a, b, x, 7 + 2**32)[0])
    assert torch.equal(state, torch.get_rng_state())
    np.testing.assert_equal(np_state, np.random.get_state())
    # Each free vector should be isotropic, including the signs that a
    # bare QR convention can bias. The two rows must remain orthogonal.
    free = draws[:, :, :4]
    assert free.mean(0).abs().max() < .08
    cov = torch.einsum('sti,stj->tij', free, free) / len(draws)
    assert (cov - torch.eye(4) / 4).abs().max() < .05
    assert (free[:, 0] * free[:, 1]).sum(1).abs().max() < 1e-7


if __name__ == '__main__':
    torch.set_num_threads(4)
    test_model_shapes()
    test_degenerate()
    test_randomness()
    print('PASS Gram preservation, fixed energy, rank, repeatability and isotropy')
    for shape in [(6, 4096), (10, 3840)]:
        args = model_case(*shape)
        rotate(*args, 0)
        start = time.perf_counter()
        errors = [rotate(*args, seed)[2] for seed in range(100)]
        print(shape, f'{(time.perf_counter()-start)*10:.2f} ms/call',
              f'max pre-rounding error {max(errors):.2g}')
