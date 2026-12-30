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


def _standard(x):
    return (x - ap.mean(x, axis=0, keepdims=True)) / (ap.std(x, axis=0, keepdims=True) + 1)


def _zscore(x):
    return (x - ap.mean(x, axis=0)) / ap.std(x, axis=0)


def _expanded(x):
    center = x - ap.mean(x, axis=0, keepdims=True)
    variance = ap.mean(ap.square(center), axis=0, keepdims=True)
    return center / (ap.sqrt(variance) + ap.full((1, 1), 1, dtype=np.float32))


def _nested_mean(x, y):
    return ap.mean(ap.mean(ap.square(x - y), axis=1, keepdims=True), axis=0, keepdims=True)


@pytest.fixture
def ordered(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", "1")
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    monkeypatch.setenv("ASNUMPY_910_COST", "1")


def _reference(x, offset):
    with np.errstate(all="ignore"):
        return (x - x.mean(axis=0)) / (x.std(axis=0, ddof=0) + offset)


@pytest.mark.parametrize("fn,offset", [(_standard, 1), (_zscore, 0), (_expanded, 1)])
@pytest.mark.parametrize(
    "shape",
    [(2, 2), (3, 4096), (4, 4), (255, 7), (257, 65), (1031, 129), (4097, 67), (16384, 4)],
)
def test_ordered_fp32_columns(ordered, fn, offset, shape):
    x = np.random.default_rng(127).normal(size=shape).astype("f")
    # Mix ordinary and ill-conditioned columns within one launch.
    x[:, 0] += np.float32(10000)
    x[:, 1] = np.float32(10000) + x[:, 1] * np.float32(0.01)
    if shape[1] > 2:
        x[:, 2] = np.float32(0.1)
    if shape[1] > 3:
        x[:, 3] = 0
    src = ap.ndarray.from_numpy(x)
    run = ap.compile(fn)
    out = run(src).to_numpy()
    assert out.dtype == x.dtype and out.shape == x.shape
    np.testing.assert_allclose(out, _reference(x, offset), rtol=5e-5, atol=5e-6, equal_nan=True)
    assert [s["kind"] for s in run.fusion_plan()] == ["numpy_fp32_column"]
    assert run.fusion_info() == {"fused": 1, "fallback": 0}
    np.testing.assert_array_equal(src.to_numpy(), x)


def test_ordered_long_columns(ordered):
    x = np.full((65536, 2), 0.1, dtype="f")
    x[:, 1] = np.float32(10000)
    x[-1, 1] = np.nextafter(x[-1, 1], np.float32(np.inf))
    run = ap.compile(_zscore)
    actual = run(ap.ndarray.from_numpy(x)).to_numpy()
    np.testing.assert_allclose(actual, _reference(x, 0), rtol=5e-5, atol=5e-6, equal_nan=True)
    assert run.fusion_plan()[0]["kind"] == "numpy_fp32_column"


def test_ordered_nonfinite_and_cancellation(ordered):
    x = np.zeros((513, 9), dtype="f")
    x[257, :3] = (np.nan, np.inf, -np.inf)
    x[:4, 3] = (2**26, 1, -(2**26), 1)
    x[0, 4] = np.float32(1e5)
    v = ap.ndarray.from_numpy(x)
    for fn, offset in ((_standard, 1), (_zscore, 0)):
        run = ap.compile(fn)
        out = run(v).to_numpy()
        np.testing.assert_allclose(out, _reference(x, offset), rtol=5e-5, atol=5e-6, equal_nan=True)
        assert run.fusion_plan()[0]["kind"] == "numpy_fp32_column"
    np.testing.assert_array_equal(v.to_numpy().view("u4"), x.view("u4"))


def test_ordered_policy_is_frozen_at_compile(ordered, monkeypatch):
    x = np.full((128, 64), 0.1, dtype="f")
    v = ap.ndarray.from_numpy(x)
    fp32 = ap.compile(_zscore)
    monkeypatch.delenv("ASNUMPY_910_NUMPY_FP32")
    stable = ap.compile(_zscore)
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", "1")
    # A repeated FP32 add drifts from 0.1. Stable centering preserves zero variance.
    assert np.isnan(stable(v).to_numpy()).all()
    assert stable.fusion_plan()[0]["kind"] == "stable_column"
    monkeypatch.delenv("ASNUMPY_910_NUMPY_FP32")
    expected = _reference(x, 0)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(fp32(v).to_numpy(), expected, rtol=5e-5, atol=5e-6)
    assert fp32.fusion_plan()[0]["kind"] == "numpy_fp32_column"


@pytest.mark.parametrize("shape", [(1, 8), (37, 1), (65537, 2), (9, 4097)])
def test_ordered_unsupported_layout_is_eager(ordered, shape):
    x = ap.ndarray.from_numpy(np.random.default_rng(177).standard_normal(shape, dtype="f"))
    assert _core._ordered_normalize(x, 1) is None
    run = ap.compile(_standard)
    np.testing.assert_array_equal(run(x).to_numpy(), _standard(x).to_numpy())
    assert run.fusion_info() == {"fused": 0, "fallback": 1}
    assert not run.fusion_plan()


def test_ordered_rejections_and_launch_failure(ordered, monkeypatch):
    x = ap.ndarray.from_numpy(np.ones((7, 17), dtype="f"))
    assert _core._ordered_normalize(x, 2) is None
    assert _core._ordered_normalize(x.astype(np.float16), 1) is None
    calls = []

    def fail(*args):
        calls.append(1)
        raise RuntimeError("ordered launch failed")

    monkeypatch.setattr(_core, "_ordered_normalize", fail)
    run = ap.compile(_standard)
    with pytest.raises(RuntimeError, match="ordered launch failed"):
        run(x)
    assert calls == [1] and run.fusion_info() == {"fused": 0, "fallback": 0}


@pytest.mark.parametrize("shape", [(7, 13), (257, 65)])
def test_nested_matrix_means_keep_their_axes(monkeypatch, shape):
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    rng = np.random.default_rng(51)
    x, y = (rng.standard_normal(shape, dtype="f") for _ in range(2))
    dx, dy = ap.ndarray.from_numpy(x), ap.ndarray.from_numpy(y)
    run = ap.compile(_nested_mean)
    out = run(dx, dy).to_numpy()
    ref = np.mean(np.mean(np.square(x - y), axis=1, keepdims=True), axis=0, keepdims=True)
    assert out.shape == (1, 1) and out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(out, _nested_mean(dx, dy).to_numpy(), rtol=5e-5, atol=5e-6)
    assert [(s["kind"], s["ops"]) for s in run.fusion_plan()] == [
        ("vector", ("subtract", "square")),
        ("eager", ("mean",)),
        ("eager", ("mean",)),
    ]


def _guarded_zscore(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    return (x - ap.mean(x, axis=0)) / ap.std(x, axis=0)


def test_ordered_host_layout(ordered):
    run = ap.compile(_guarded_zscore)
    dense = np.full((513, 64), 0.1, dtype="f")
    np.testing.assert_allclose(run(dense).to_numpy(), _reference(dense, 0), rtol=5e-5, atol=5e-6)
    assert run.fusion_plan()[0]["kind"] == "numpy_fp32_column"
    for x in (np.asfortranarray(dense), dense[:, ::2]):
        # Uploading a strided host input can change NumPy's reduction order.
        np.testing.assert_array_equal(run(x).to_numpy(), _guarded_zscore(x).to_numpy())
        assert not run.fusion_plan()
    assert run.fusion_info() == {"fused": 1, "fallback": 2}


def test_short_matrix_reduction_cost(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    host = np.arange(77, dtype="f").reshape(7, 11)
    x = ap.ndarray.from_numpy(host)
    y = ap.ndarray.from_numpy(np.ones_like(host))
    run = ap.compile(_nested_mean)
    # Eager mean rounds the reciprocal before multiplying. Use the
    # original NumPy expression as the exact oracle for this fixture.
    expected = np.square(host - 1).mean(1, keepdims=True).mean(0, keepdims=True)
    actual = run(x, y).to_numpy()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual, _nested_mean(x, y).to_numpy(), rtol=1e-7, atol=0)
    assert [s["kind"] for s in run.fusion_plan()] == ["matrix_mean"]
    assert run.fusion_plan()[0]["axes"] == (1, 0)
    assert run.cache_info().misses == 1 and not run.template_cache_info().misses


@pytest.mark.parametrize("rows", [511, 512, 513, 2047, 2048, 2049, 8193])
@pytest.mark.parametrize("cols", [2, 3, 4, 5, 6, 7, 8, 9])
def test_ordered_compact_dma_tails(ordered, rows, cols):
    rng = np.random.default_rng(710)
    x = rng.normal(size=(rows, cols)).astype("f")
    x[:, 0] += np.float32(10000)
    x[rows // 2, -1] = np.nan
    device = ap.ndarray.from_numpy(x)
    for fn, offset in ((_standard, 1), (_zscore, 0)):
        run = ap.compile(fn)
        out = run(device).to_numpy()
        assert run.fusion_plan()[0]["kind"] == "numpy_fp32_column"
        np.testing.assert_allclose(out, _reference(x, offset), rtol=5e-5, atol=5e-6, equal_nan=True)
    np.testing.assert_array_equal(device.to_numpy().view("u4"), x.view("u4"))


@pytest.mark.parametrize(
    "rows,cols,parallel",
    [
        (4095, 2, False),
        (4096, 2, True),
        (4097, 7, True),
        (2047, 8, False),
        (2048, 8, True),
        (2051, 9, True),
        (4099, 17, True),
        (8193, 31, True),
        (65535, 3, True),
        (65536, 32, True),
        (2047, 33, False),
        (2048, 33, True),
        (2048, 40, True),
        (2048, 41, False),
        (4095, 64, False),
        (4096, 64, True),
        (4096, 65, False),
    ],
)
def test_ordered_schedule_preserves_row_order(ordered, monkeypatch, rows, cols, parallel):
    host = np.random.default_rng(812).normal(size=(rows, cols)).astype("f")
    host[:, 0] = 0.0
    host[:4, 0] = (2**26, 1, -(2**26), 1)
    host[:, 1] = np.float32(10000) + np.float32(0.01) * host[:, 1]
    if cols > 2:
        host[-1, -1] = np.inf
    device = ap.ndarray.from_numpy(host)
    for fn, offset in ((_standard, 1), (_zscore, 0)):
        monkeypatch.setenv("ASNUMPY_910_COST", "1")
        auto = ap.compile(fn)
        monkeypatch.setenv("ASNUMPY_910_COST", "0")
        baseline = ap.compile(fn)
        ref = baseline(device).to_numpy()
        actual = auto(device).to_numpy()
        assert auto.fusion_plan()[0].get("parallel_columns", False) is parallel
        assert not baseline.fusion_plan()[0].get("parallel_columns")
        np.testing.assert_allclose(
            actual, _reference(host, offset), rtol=5e-5, atol=5e-6, equal_nan=True
        )
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(ref))
        valid = ~np.isnan(ref)
        np.testing.assert_array_equal(actual[valid].view("u4"), ref[valid].view("u4"))
    np.testing.assert_array_equal(device.to_numpy().view("u4"), host.view("u4"))


def test_ordered_parallel_width_guard(ordered):
    x = ap.ndarray.from_numpy(np.ones((4096, 65), dtype="f"))
    assert _core._ordered_normalize(x, 1, True) is None
    assert _core._ordered_normalize(x, 1) is not None
