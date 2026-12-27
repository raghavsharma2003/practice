"""PASSAGE orientation control for one case and one block."""
import numpy as np
import torch


@torch.no_grad()
def rotate(recipient, donor, edit, seed):
    """Return the rotated edit, fixed energy fraction and pre-rounding Gram error.

    Each input has rows indexed by receiver position. Error is the largest
    absolute change in any pairwise dot product in the three stacked arrays,
    divided by that pair's original row norms. Zero rows stay zero.
    """
    if edit.ndim != 2 or recipient.shape != edit.shape or donor.shape != edit.shape:
        raise ValueError("expected three equal [tokens, width] arrays")
    n, width = edit.shape
    x = edit.double()
    norms = x.norm(dim=1, keepdim=True)
    energy = norms.square().sum()
    if energy == 0:
        return edit.clone(), 1., 0.

    # Row scaling makes the rank test insensitive to different output norms.
    # Work on the tall transpose, never the width-by-width projector.
    info = torch.finfo(torch.float64)
    anchors = torch.cat((recipient, donor)).double()
    anchors /= anchors.norm(dim=1, keepdim=True).clamp_min(info.tiny)
    u, s, _ = torch.linalg.svd(anchors.T, full_matrices=False)
    rank = int((s > s[0] * max(anchors.shape) * info.eps).sum())
    k = min(n, width - rank)
    if k == 0:
        return edit.clone(), 1., 0.
    q = u[:, :rank]
    fixed = (x @ q) @ q.T
    fraction = min(1., float(fixed.square().sum() / energy))

    # Factor the free rows into coefficients and an orthonormal frame.
    # At most k singular directions can be nonzero, even for narrow toys.
    scale = norms.clamp_min(info.tiny)
    _, s, vh = torch.linalg.svd(((x - fixed) / scale).T, full_matrices=False)
    coeff = (vh[:k].T * s[:k]) * norms

    # Replace the frame jointly for ALL positions. Projected isotropic
    # Gaussian columns give a Haar frame after QR with positive R diagonal.
    rng = np.random.default_rng(seed)
    g = torch.from_numpy(rng.standard_normal((k, width)))
    frame, r = torch.linalg.qr((g - (g @ q) @ q.T).T, mode="reduced")
    y = torch.addmm(fixed, coeff * r.diagonal().sign(), frame.T)

    cross = ((y - x) @ anchors.T) / scale
    gram = (y @ y.T - x @ x.T) / scale / scale.T
    error = max(float(cross.abs().max()), float(gram.abs().max()))
    return y.float(), fraction, error
