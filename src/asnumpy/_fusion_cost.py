"""Experimental 910 resident-device cost features. No device work during planning."""

import math
from functools import lru_cache

from ._broadcast_weights import BROADCAST_WEIGHTS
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


def broadcast_features(shape, arity, ops, constants, fused):
    """Row broadcast timing terms for the 910 vector program."""
    rows, cols = shape
    n = rows * cols
    if not fused:
        return (
            len(ops),
            ops.count("multiply") + ops.count("add"),
            ops.count("divide"),
            constants,
            ops.count("exp"),
            n * ops.count("exp"),
            n * len(ops),
            int(cols % 8 != 0),
        )
    # Every 2048-element job is assigned to one of 32 vector blocks.
    # The residual row width matters beyond the 8-element DMA alignment.
    # Fit separate penalties for partial halves of the 128-float period
    # observed on 910. Apply them only to the calibrated one-job row layout.
    waves = _ceil(rows * _ceil(cols, 2048), 32)
    tail = cols % 128
    last = waves if cols < 2048 else 0
    return (
        1,
        len(ops),
        arity,
        constants,
        waves,
        last * (tail > 32 and tail != 64),
        last * (tail > 96),
        n * ops.count("exp"),
    )


def vector_costs(shape, broadcast, arity, ops, reduce, constants=0):
    """Estimate resident eager and fused times in microseconds for one group."""
    if broadcast and not reduce and len(shape) == 2:
        costs = []
        for fused, weights in enumerate(BROADCAST_WEIGHTS):
            features = broadcast_features(shape, arity, ops, constants, fused)
            costs.append(sum(a * b for a, b in zip(weights, features, strict=True)))
        return tuple(costs)
    return tuple(
        predict(key, vector_features(shape, broadcast, arity, ops, reduce, fused))
        for key, fused in (("eager", False), ("vector", True))
    )


def vector_choice(shape, broadcast, arity, ops, reduce, constants=0):
    eager, fused = vector_costs(shape, broadcast, arity, ops, reduce, constants)
    # Paired broadcast calibration supports a direct comparison. Keep the
    # previous hysteresis for flat vectors and map reductions.
    margin = 1.0 if broadcast else 1.1
    return "eager" if eager * margin < fused else "fused"
