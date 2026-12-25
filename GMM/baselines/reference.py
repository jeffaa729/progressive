"""Dense vendor linear, exact score order and a reference for selected columns."""

import torch
import torch.nn.functional as F


def dense(x, w):
    return F.linear(x, w)


def exact_order(x, selector):
    return selector.scores(x).argsort(dim=1, descending=True, stable=True)


def reference(x, w, order, k):
    masked = torch.zeros_like(x).scatter_(
        1, order[:, :k].long(), x.gather(1, order[:, :k].long())
    )
    return F.linear(masked.float(), w.float())
