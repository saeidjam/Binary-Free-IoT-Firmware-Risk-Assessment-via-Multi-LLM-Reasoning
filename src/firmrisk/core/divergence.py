from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from firmrisk.types import FloatArray

_TINY = np.finfo(np.float64).tiny


def softmax(h: ArrayLike, axis: int = -1) -> FloatArray:
    z = np.asarray(h, dtype=np.float64)
    shifted = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def kl_divergence(p: ArrayLike, q: ArrayLike, axis: int = -1) -> FloatArray:
    p_ = np.clip(np.asarray(p, dtype=np.float64), _TINY, None)
    q_ = np.clip(np.asarray(q, dtype=np.float64), _TINY, None)
    return np.sum(p_ * (np.log(p_) - np.log(q_)), axis=axis)


def jensen_shannon(p: ArrayLike, q: ArrayLike, axis: int = -1) -> FloatArray:
    p_ = np.asarray(p, dtype=np.float64)
    q_ = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p_ + q_)
    return 0.5 * kl_divergence(p_, m, axis) + 0.5 * kl_divergence(q_, m, axis)


def shannon_entropy(p: ArrayLike, axis: int = -1) -> FloatArray:
    p_ = np.clip(np.asarray(p, dtype=np.float64), _TINY, None)
    return -np.sum(p_ * np.log(p_), axis=axis)


def _split(H: ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    arr = np.asarray(H, dtype=np.float64)
    if arr.shape[-2] != 3:
        raise ValueError(f"expected stage axis of size 3 at position -2, got shape {arr.shape}")
    return arr[..., 0, :], arr[..., 1, :], arr[..., 2, :]


def cross_layer_divergence(H: ArrayLike) -> FloatArray:
    h1, h2, h3 = _split(H)
    p1, p2, p3 = softmax(h1), softmax(h2), softmax(h3)
    return kl_divergence(p1, p3) + kl_divergence(p2, p3)


def geometric_disagreement(H: ArrayLike) -> FloatArray:
    h1, h2, h3 = _split(H)
    return np.sum((h3 - h1) ** 2, axis=-1) + np.sum((h3 - h2) ** 2, axis=-1)


def fusion_entropy(H: ArrayLike) -> FloatArray:
    _, _, h3 = _split(H)
    return shannon_entropy(softmax(h3))


def stage_dispersion(H: ArrayLike) -> FloatArray:
    h1, h2, h3 = _split(H)
    stacked = np.stack([softmax(h1), softmax(h2), softmax(h3)], axis=-2)
    mixture = stacked.mean(axis=-2)
    d = stacked.shape[-1]
    return shannon_entropy(mixture) / np.log(d)
