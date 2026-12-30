"""Experimental 910 resident-device cost features. No device work during planning."""

import math
from functools import lru_cache

from ._fusion_weights import WEIGHTS


def _ceil(n, d):
    return (n + d - 1) // d


def candidates(r, c):
    """Prune only UB/merge limits and equivalent last tiles."""
    if not (2 <= r <= 65536 and 1 <= c <= 4096):
        return
    for h in (128, 256, 512):
        if (h > 128 and r <= h // 2) or _ceil(r, h) > 256:
            continue
        for w in (8, 16, 32, 64):
            if h * w <= 16384 and (w == 8 or c > w // 2):
                yield h, w


def norm_features(r, c, h, w):
    parts = _ceil(r, h)
    jobs = parts * _ceil(c, w)
    waves = _ceil(jobs, 32)
    split = int(parts > 1)
    active = min(h, r)
    rows = waves * active
    elements = rows * min(w, _ceil(c, 8) * 8)
    # Launch/setup, traffic, work per AIV, padded DMA and partial statistics.
    return (
        1,
        split,
        r * c,
        waves,
        waves * split,
        rows,
        elements,
        math.log2(active) * waves,
        rows * (c % 8 != 0),
        rows * (c % 8 != 0 and c < 8),
        parts * _ceil(c, 1024) * split,
        parts * c * split,
    )


def vector_features(shape, broadcast, arity, ops, reduce, fused):
    n = math.prod(shape)
    cols = shape[-1] if broadcast else n
    jobs = (n // cols) * _ceil(cols, 2048)
    waves = _ceil(jobs, 32)
    if not fused:
        return (
            1,
            len(ops),
            int(bool(reduce)),
            n,
            n * len(ops),
            n * ops.count("exp"),
            int(broadcast),
        )
    return (
        1,
        int(bool(reduce)),
        len(ops),
        n * (arity + 1),
        n * len(ops),
        waves,
        waves * (cols % 8 != 0),
        waves * int(broadcast),
        waves * arity,
    )


def predict(key, features):
    return sum(a * b for a, b in zip(WEIGHTS[key], features, strict=True))


@lru_cache(maxsize=128)
def select_tile(r, c):
    ranked = [(predict("norm", norm_features(r, c, h, w)), h, w) for h, w in candidates(r, c)]
    return min(ranked) if ranked else None


def vector_choice(shape, broadcast, arity, ops, reduce):
    costs = [
        predict(key, vector_features(shape, broadcast, arity, ops, reduce, fused))
        for key, fused in (("eager", False), ("vector", True))
    ]
    # Keep established fusion unless a measurable win is predicted for eager.
    return "eager" if costs[0] * 1.1 < costs[1] else "fused"
