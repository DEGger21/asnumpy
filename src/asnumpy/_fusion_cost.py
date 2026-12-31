"""Experimental 910 resident-device cost features. No device work during planning."""

import math
from functools import lru_cache

from ._broadcast_weights import BROADCAST_WEIGHTS
from ._fusion_weights import WEIGHTS


def _ceil(n, d):
    return (n + d - 1) // d


def vector_tile(shape, inputs):
    """Allow at most two stripes per broadcast row, one register per stripe."""
    if all(s == shape for s in inputs):
        return True
    if len(shape) != 2 or shape[1] > 4096:
        return False
    return all(s in (shape, (shape[1],), (1, shape[1])) for s in inputs)


def parallel_columns(rows, cols):
    """Choose between a single vector stripe kernel and two ordered kernels."""
    # Each column reads the whole tile. Packed stripes below eight
    # columns and the extra traffic above 40 need a longer row axis
    # to amortize the second launch and the repeated reads.
    if not (2 <= cols <= 64 and 2 <= rows <= 65536):
        return False
    return rows >= (2048 if 8 <= cols <= 40 else 4096)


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
    return _vector_terms(n, cols, broadcast, arity, len(ops), reduce)


def _vector_terms(n, cols, broadcast, arity, op_count, reduce):
    waves = _ceil((n // cols) * _ceil(cols, 2048), 32)
    return (
        1,
        int(bool(reduce)),
        op_count,
        n * (arity + 1),
        n * op_count,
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
    return _broadcast_terms(shape, arity, len(ops), ops.count("exp"), constants)


def _broadcast_terms(shape, arity, op_count, exp_count, constants):
    rows, cols = shape
    # Every 2048-element job is assigned to one of 32 vector blocks.
    # The residual row width matters beyond the 8-element DMA alignment.
    # Fit separate penalties for partial halves of the 128-float period
    # observed on 910. Apply them only to the calibrated one-job row layout.
    waves = _ceil(rows * _ceil(cols, 2048), 32)
    tail = cols % 128
    last = waves if cols < 2048 else 0
    return (
        1,
        op_count,
        arity,
        constants,
        waves,
        last * (tail > 32 and tail != 64),
        last * (tail > 96),
        rows * cols * exp_count,
    )


def fused_cost(shape, broadcast, arity, op_count, exp_count, reduce, constants):
    """Use only the fused model for a cut. No opcode sequence is required."""
    if broadcast and not reduce and len(shape) == 2:
        features = _broadcast_terms(shape, arity, op_count, exp_count, constants)
        return sum(a * b for a, b in zip(BROADCAST_WEIGHTS[1], features, strict=True))
    n = math.prod(shape)
    cols = shape[-1] if broadcast else n
    return predict("vector", _vector_terms(n, cols, broadcast, arity, op_count, reduce))


def eager_cost(shape, broadcast, arity, ops, reduce, constants):
    if broadcast and not reduce and len(shape) == 2:
        features = broadcast_features(shape, arity, ops, constants, False)
        return sum(a * b for a, b in zip(BROADCAST_WEIGHTS[0], features, strict=True))
    return predict("eager", vector_features(shape, broadcast, arity, ops, reduce, False))


def vector_costs(shape, broadcast, arity, ops, reduce, constants=0):
    """Estimate resident eager and fused times in microseconds for one group."""
    return (
        eager_cost(shape, broadcast, arity, ops, reduce, constants),
        fused_cost(shape, broadcast, arity, len(ops), ops.count("exp"), reduce, constants),
    )


def vector_choice(shape, broadcast, arity, ops, reduce, constants=0):
    eager, fused = vector_costs(shape, broadcast, arity, ops, reduce, constants)
    # Paired broadcast calibration supports a direct comparison. Keep the
    # previous hysteresis for flat vectors and map reductions.
    margin = 1.0 if broadcast else 1.1
    return "eager" if eager * margin < fused else "fused"


def power_tile(elements):
    """Stay within the measured range for a separate real power dispatch."""
    return 1 <= elements <= 1 << 18


def normalization_chunks(elements):
    """One UB pass or three launches with two aligned statistics per chunk."""
    return _ceil(elements, 8192) if 1 <= elements <= 1 << 20 else 0


def pinned_output(nbytes):
    """Limit direct downloads to the measured 256 KiB through 4 MiB range."""
    return (1 << 18) <= nbytes <= (1 << 22)


def zenith(shapes):
    """One 2048-element tile per core. No cross-tile reuse or broadcasts."""
    return shapes[0] == shapes[1] == shapes[2] and 1 <= math.prod(shapes[0]) <= 32 * 2048
