# *****************************************************************************
# Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# *****************************************************************************

import numpy as np
import pytest

import asnumpy as ap
from asnumpy import _core

pytestmark = pytest.mark.skipif(
    not hasattr(_core, "_fusion_program"), reason="native fusion disabled"
)


@pytest.fixture(autouse=True)
def matrix_policy(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")


def _mae(x, y):
    return ap.mean(ap.mean(ap.absolute(x - y), axis=1, keepdims=True), axis=0, keepdims=True)


def _mse(x, y):
    return ap.mean(ap.mean(ap.square(x - y), axis=1, keepdims=True), axis=0, keepdims=True)


def _relative_rms(x, y):
    unit = ap.full((1, 1), 1, dtype=np.float32)
    rows = ap.mean(ap.square(ap.subtract(unit, ap.divide(y, x))), axis=1, keepdims=True)
    return ap.sqrt(ap.mean(rows, axis=0, keepdims=True))


def _percentage(x, y):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(y, np.ndarray):
        y = ap.ndarray.from_numpy(y)
    rows = ap.mean(ap.absolute(ap.divide(ap.subtract(x, y), x)), axis=1, keepdims=True)
    return ap.multiply(ap.mean(rows, axis=0, keepdims=True), ap.full((1, 1), 100, dtype=np.float32))


def _reference(fn, x, y):
    if fn is _mae:
        values = np.abs(x - y)
    elif fn is _mse:
        values = np.square(x - y)
    elif fn is _relative_rms:
        values = np.square(np.float32(1) - y / x)
    else:
        values = np.abs((x - y) / x)
    result = values.mean(axis=1, keepdims=True).mean(axis=0, keepdims=True)
    if fn is _relative_rms:
        return np.sqrt(result)
    if fn is _percentage:
        return result * np.float32(100)
    return result


def _check(run, actual, expected):
    assert [step["kind"] for step in run.fusion_plan()] == ["matrix_mean"]
    assert actual.shape == (1, 1) and actual.dtype == np.float32
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=5e-5, atol=5e-6, equal_nan=True)


@pytest.mark.parametrize("fn", [_mae, _mse, _relative_rms, _percentage])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (4, 4),
        (31, 17),
        (64, 17),
        (65, 17),
        (32, 64),
        (33, 64),
        (1, 129),
        (255, 127),
        (257, 128),
        (1601, 127),
        (4096, 256),
    ],
)
def test_matrix_mean(fn, shape):
    rng = np.random.default_rng(701)
    x, y = (rng.uniform(0.25, 1, size=shape).astype("f") for _ in range(2))
    dx, dy = ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)
    run = ap.compile(fn)
    ref = _reference(fn, x, y)
    result = run(x, y) if fn is _percentage else run(dx, dy)
    _check(run, result, ref)
    assert run.fusion_info() == {"fused": 1, "fallback": 0}
    np.testing.assert_array_equal(dx.to_numpy(), x)
    np.testing.assert_array_equal(dy.to_numpy(), y)


def test_matrix_mean_scales_rows_before_outer_sum():
    # Each two-element sum is finite. Summing all four values first overflows FP32.
    x = np.full((2, 2), 1.2e38, dtype="f")
    y = np.zeros_like(x)
    with np.errstate(over="ignore"):
        assert np.isinf(x.sum())
    ref = _reference(_mae, x, y)
    assert np.isfinite(ref).all()
    run = ap.compile(_mae)
    _check(run, run(ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)), ref)


@pytest.mark.parametrize("last", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("shape", [(64, 17), (33, 129)])
def test_matrix_mean_nonfinite_tail(last, shape):
    x = np.ones(shape, dtype="f")
    x[-1, -1] = last
    y = np.zeros_like(x)
    dx, dy = ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)
    run = ap.compile(_mse)
    _check(run, run(dx, dy), _reference(_mse, x, y))
    np.testing.assert_array_equal(dx.to_numpy().view("u4"), x.view("u4"))


def test_exact_shape_limits_and_cache_reuse():
    run = ap.compile(_mae)
    for rows, cols in (
        (9, 2048),
        (9, 2049),
        (9, 2047),
        (9, 2048),
        (65536, 1),
        (65537, 1),
        (16384, 65),
        (16385, 65),
        (16385, 64),
        (16384, 65),
        (65536, 1),
    ):
        x = ap.ndarray.from_numpy(np.ones((rows, cols), dtype="f"))
        y = ap.ndarray.from_numpy(np.zeros((rows, cols), dtype="f"))
        out = run(x, y)
        expected = np.ones((1, 1), dtype="f")
        if rows <= (65536 if cols <= 64 else 16384) and cols <= 2048:
            _check(run, out, expected)
        else:
            assert all(s["kind"] != "matrix_mean" for s in run.fusion_plan())
            np.testing.assert_allclose(out.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    assert run.cache_info().hits >= 2


def test_matrix_mean_rechecks_operands_on_cache_hit():
    run = ap.compile(_mae)
    x = ap.ndarray.from_numpy(np.ones((33, 7), dtype="f"))
    y = ap.ndarray.from_numpy(np.zeros((33, 7), dtype="f"))
    expected = np.ones((1, 1), dtype="f")
    _check(run, run(x, y), expected)
    for a, b in (
        (x, ap.ndarray.from_numpy(np.zeros((1, 7), dtype="f"))),
        (x.astype(np.float16), y.astype(np.float16)),
    ):
        np.testing.assert_allclose(run(a, b).to_numpy(), _mae(a, b).to_numpy())
        assert all(s["kind"] != "matrix_mean" for s in run.fusion_plan())
    with pytest.raises(ValueError, match="broadcast"):
        run(x, ap.ndarray.from_numpy(np.zeros((2, 7), dtype="f")))
    assert not run.fusion_plan()
    _check(run, run(x, y), expected)


def test_fusion_shape_checks_each_operand():
    x = ap.ndarray.from_numpy(np.ones((64, 17), dtype="f"))
    assert _core._fusion_shape(x) == (64, 17)
    assert _core._fusion_shape(x.astype(np.float16)) is None
    # A one-row offset breaks the 32-byte alignment. Eight rows restore it.
    assert _core._fusion_shape(x[1:]) is None
    assert _core._fusion_shape(x[8:]) == (56, 17)


def test_matrix_mean_freezes_policy(monkeypatch):
    enabled = ap.compile(_mae)
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    disabled = ap.compile(_mae)
    x = ap.ndarray.from_numpy(np.ones((17, 9), dtype="f"))
    y = ap.ndarray.from_numpy(np.zeros((17, 9), dtype="f"))
    _check(enabled, enabled(x, y), np.ones((1, 1), dtype="f"))
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    np.testing.assert_allclose(disabled(x, y).to_numpy(), _mae(x, y).to_numpy())
    assert all(s["kind"] != "matrix_mean" for s in disabled.fusion_plan())


def test_matrix_mean_launch_failure_is_not_replayed(monkeypatch):
    calls = []

    def fail(*args):
        calls.append(1)
        raise RuntimeError("matrix mean launch failed")

    run = ap.compile(_mse)
    x = ap.ndarray.from_numpy(np.ones((7, 8), dtype="f"))
    monkeypatch.setattr(_core, "_matrix_mean_program", fail)
    with pytest.raises(RuntimeError, match="matrix mean launch failed"):
        run(x, x)
    assert calls == [1] and run.fusion_info() == {"fused": 0, "fallback": 0}


@pytest.mark.parametrize("root,scale", [(0, 1.0), (0, 100.0), (1, 1.0)])
def test_native_matrix_mean_epilogue(root, scale):
    x = np.arange(33 * 9, dtype="f").reshape(33, 9)
    y = np.ones_like(x)
    dx, dy = ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)
    # r6 = subtract(r0, r1), r7 = square(r6).
    raw = _core._matrix_mean_program(dx, dy, dx, (0x101, 0x665), (), root, scale)
    assert raw is not None
    out = ap.ndarray(raw)
    assert out.shape == (1, 1) and out.dtype == np.float32
    ref = _reference(_mse, x, y)
    if root:
        ref = np.sqrt(ref)
    np.testing.assert_allclose(out.to_numpy(), ref * scale, rtol=5e-5, atol=5e-6)


def test_native_matrix_mean_guards():
    x = ap.ndarray.from_numpy(np.ones((33, 9), dtype="f"))
    program = (0x101, 0x664)
    for codes, constants, root, scale in (
        ((), (), 0, 1),
        ((0x101,), (), 0, 1),  # The last instruction is a signed difference.
        ((0x661, 0x664), (), 0, 1),  # Reads r6 before writing it.
        ((0x301, 0x664), (), 0, 1),  # Missing constant.
        (program, (1, 2, 3, 4), 0, 1),
        ((0x004,) * 9, (), 0, 1),
        (program, (), 2, 1),
        (program, (), 0, np.inf),
        (program, (), 0, np.nan),
    ):
        assert _core._matrix_mean_program(x, x, x, codes, constants, root, scale) is None
    for shape in ((9,), (1, 1, 9), (65537, 1), (1, 2049)):
        arg = ap.ndarray.from_numpy(np.ones(shape, dtype="f"))
        assert _core._matrix_mean_program(arg, arg, arg, program, (), 0, 1) is None
    row = ap.ndarray.from_numpy(np.ones((1, 9), dtype="f"))
    assert _core._matrix_mean_program(x, row, x, program, (), 0, 1) is None
    assert _core._matrix_mean_program(x, x.astype(np.float16), x, program, (), 0, 1) is None
    assert _core._fusion_program(x, x, x, program, (), 3) is None


def _signed(x, y):
    return ap.mean(ap.mean(x - y, axis=1, keepdims=True), axis=0, keepdims=True)


def test_signed_reductions_are_not_reassociated():
    v = np.full((64, 7), np.float32(0.1))
    v[:3] = np.array([2**26, 1, -(2**26)], dtype="f")[:, None]
    x, y = ap.ndarray.from_numpy(v), ap.ndarray.from_numpy(np.zeros_like(v))
    run = ap.compile(_signed)
    np.testing.assert_array_equal(run(x, y).to_numpy(), _signed(x, y).to_numpy())
    assert not run.fusion_plan()


@pytest.mark.parametrize("shape", [(65, 3), (2049, 7), (2049, 32), (2049, 33), (4097, 64)])
def test_matrix_mean_batch_padding(shape):
    # 0/0 in padded lanes must never leak into the row reductions.
    rng = np.random.default_rng(702)
    x, y = (rng.uniform(0.5, 1.5, size=shape).astype("f") for _ in range(2))
    run = ap.compile(_relative_rms)
    actual = run(ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y))
    _check(run, actual, _reference(_relative_rms, x, y))


def _scaled_mae(x, y):
    rows = ap.mean(ap.absolute(x - y), axis=1, keepdims=True)
    return ap.multiply(ap.mean(rows, axis=0, keepdims=True), ap.full((1, 1), 100, dtype=np.float32))


@pytest.mark.parametrize("shape", [(1, 3), (3, 1)])
def test_scale_after_correctly_rounded_means(shape):
    # A rounded FP32 reciprocal overestimates the mean by one ULP. The
    # following multiply then overflows despite a finite NumPy result.
    x = np.zeros(shape, dtype="f")
    x[0, 0] = np.float32(1.0208470145625746e37)
    y = np.zeros_like(x)
    run = ap.compile(_scaled_mae)
    ref = x.mean(1, keepdims=True).mean(0, keepdims=True) * np.float32(100)
    assert np.isfinite(ref).all()
    out = run(ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y))
    _check(run, out, ref)
    np.testing.assert_array_equal(out.to_numpy(), ref)


@pytest.mark.parametrize("fn", [_mae, _relative_rms, _percentage])
@pytest.mark.parametrize(
    "shape",
    [
        (2047, 1),
        (2048, 1),
        (2049, 1),
        (65536, 1),
        (8191, 3),
        (8192, 2),
        (8193, 5),
        (16387, 6),
        (32769, 4),
        (65535, 3),
        (65536, 7),
        (8193, 8),
    ],
)
def test_tall_matrix_mean_tails(fn, shape):
    rng = np.random.default_rng(810)
    x, y = (rng.uniform(0.25, 1, shape).astype("f") for _ in range(2))
    # The final row may occupy only part of a DMA block and must contribute.
    y[-1, -1] = np.float32(128)
    a, b = ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)
    run = ap.compile(fn)
    _check(run, run(a, b), _reference(fn, x, y))
    np.testing.assert_array_equal(a.to_numpy(), x)
    np.testing.assert_array_equal(b.to_numpy(), y)


@pytest.mark.parametrize("cols", [1, 3, 7])
def test_tall_matrix_nonfinite_last_element(cols):
    x = np.zeros((8193, cols), dtype="f")
    y = np.zeros_like(x)
    x[-1, -1] = np.nan
    run = ap.compile(_mae)
    _check(run, run(ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)), _reference(_mae, x, y))
