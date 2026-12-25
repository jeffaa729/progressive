"""Optional accuracy paths. Apply rotations on both sides, or correct omitted inputs."""

import torch
import torch.nn.functional as F


def fit_rotation(calibration, group=64):
    x = calibration.float().unflatten(1, (-1, group)).transpose(0, 1)
    moment = x.transpose(1, 2) @ x
    return torch.linalg.eigh(moment).eigenvectors.flip(-1).contiguous()


def rotate(x, basis):
    # Right multiplication by an orthogonal basis per channel group.
    group = basis.size(-1)
    return (
        (x.float().unflatten(1, (-1, group)).transpose(0, 1) @ basis)
        .transpose(0, 1)
        .flatten(1)
        .half()
    )


def low_rank(w, rank=32):
    left, s, right = torch.svd_lowrank(w.float(), q=rank + 16, niter=4)
    return (left[:, :rank] * s[:rank]).half().contiguous(), right[
        :, :rank
    ].T.half().contiguous()


def compensate(x, order, k, pair):
    left, right = pair
    tail = x.scatter(1, order[:, :k].long(), 0.0)
    return F.linear(F.linear(tail, right), left).float()
