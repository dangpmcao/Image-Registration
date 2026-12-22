"""Differentiable normalized mutual information for multimodal DLIR training."""

import torch
from torch import Tensor


def _entropy(probability: Tensor) -> Tensor:
    return -(probability * probability.clamp_min(1e-12).log()).sum()


def nmi(fixed: Tensor, warped: Tensor, bins: int = 32) -> Tensor:
    """Mean (H(F)+H(M))/H(F,M) over a batch, from a triangular Parzen histogram.

    Intensities are expected in [0, 1]. The bin indices are constants and the
    linear interpolation weights carry the gradient, as in b-spline/rueckert.py.
    """
    if fixed.shape != warped.shape or fixed.ndim < 2 or bins < 4:
        raise ValueError("fixed and warped must match and bins must be >= 4")
    values = []
    for a, b in zip(fixed, warped):
        a = a.reshape(-1).clamp(0, 1) * (bins - 1)
        b = b.reshape(-1).clamp(0, 1) * (bins - 1)
        weights = []
        for x in (a, b):
            low = x.detach().floor().clamp(0, bins - 2)
            high_weight = x - low
            weights.append(((low.long(), 1 - high_weight), (low.long() + 1, high_weight)))
        joint = a.new_zeros(bins * bins)
        for fi, fw in weights[0]:
            for mi, mw in weights[1]:
                joint = joint.index_add(0, fi * bins + mi, fw * mw)
        joint = (joint / joint.sum().clamp_min(1e-12)).reshape(bins, bins)
        values.append((_entropy(joint.sum(0)) + _entropy(joint.sum(1)))
                      / _entropy(joint).clamp_min(1e-12))
    return torch.stack(values).mean()
