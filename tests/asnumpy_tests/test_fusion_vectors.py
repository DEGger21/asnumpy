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
from asnumpy import _core, _fusion_cost

pytestmark = pytest.mark.skipif(
    not hasattr(_core, "_vector_normalize"), reason="native fusion disabled"
)


@pytest.fixture(autouse=True)
def cost(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    monkeypatch.delenv("ASNUMPY_910_NUMPY_FP32", raising=False)


def _power(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    return ap.square(ap.absolute(x))


def _scaled(x, y):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(y, np.ndarray):
        y = ap.ndarray.from_numpy(y)
    return ap.multiply(
        ap.mean(ap.absolute(ap.divide(ap.subtract(x, y), x)), axis=0, keepdims=True),
        ap.full((1,), 100, dtype=np.float32),
    )


def _normalize(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    centered = x - ap.mean(x, axis=0, keepdims=True)
    return centered / (
        ap.sqrt(ap.mean(ap.square(centered), axis=0, keepdims=True))
        + ap.full((1,), 1, dtype=np.float32)
    )


def _other_offset(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    centered = x - ap.mean(x, axis=0, keepdims=True)
    return centered / (
        ap.sqrt(ap.mean(ap.square(centered), axis=0, keepdims=True))
        + ap.full((1,), 2, dtype=np.float32)
    )


def _kinds(run):
    return [group["kind"] for group in run.fusion_plan()]


@pytest.mark.parametrize(
    "shape", [(1,), (7,), (8192,), (8193,), (1601, 127), (512, 512), (262145,)]
)
def test_real_power_fresh_result(shape):
    run = ap.compile(_power)
    x = np.random.default_rng(113).standard_normal(shape, dtype=np.float32)
    x.flat[0] = -0.0
    before = x.copy()
    dev = ap.ndarray.from_numpy(x)
    first = run(x)
    assert (_kinds(run) == ["real_power"]) == (x.size <= 262144)
    np.testing.assert_array_equal(x, before)
    x.fill(5)
    second = run(dev)
    np.testing.assert_array_equal(dev.to_numpy(), before)
    for y in (first, second):
        z = y.to_numpy()
        assert not np.signbit(z.flat[0])
        np.testing.assert_array_equal(z, np.square(before))
    np.testing.assert_array_equal(run(x).to_numpy(), np.square(x))


@pytest.mark.parametrize("n", [1, 7, 127, 2047, 2048, 2049, 8193, 65536, 1048576])
def test_scaled_mean_preserves_singleton_and_mixed_upload(n):
    x = np.linspace(0.25, 1, n, dtype="f")
    y = np.linspace(-1, 1, n, dtype="f")
    expected = np.mean(np.abs((x - y) / x), keepdims=True) * np.float32(100)
    run = ap.compile(_scaled)
    for lhs, rhs in ((x, y), (x, ap.ndarray.from_numpy(y)), (ap.ndarray.from_numpy(x), y), (x, x)):
        v = run(lhs, rhs).to_numpy()
        assert v.dtype == np.float32 and v.shape == (1,)
        np.testing.assert_allclose(v, 0 if lhs is rhs else expected, rtol=5e-5, atol=5e-6)
        assert _kinds(run) == ["scaled_mean"]


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("n", [1, 7, 8, 127, 128, 129, 8191, 8192, 8193, 16385, 65537, 1048576])
def test_vector_tree_and_centering(n, ordered, monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", str(int(ordered)))
    run = ap.compile(_normalize)
    x = np.float32(1e4) + np.random.default_rng(n).uniform(-0.01, 0.01, n).astype("f")
    ref = x if ordered else x.astype("d")
    expected = (ref - ref.mean()) / (ref.std() + 1)
    for v in (x, ap.ndarray.from_numpy(x)):
        y = run(v).to_numpy()
        assert y.dtype == np.float32 and y.shape == x.shape
        np.testing.assert_allclose(y, expected, rtol=5e-5, atol=5e-6)
        assert _kinds(run) == ["ordered_vector" if ordered else "stable_vector"]
        assert run.fusion_plan()[0]["chunks"] == (n + 8191) // 8192


def test_vector_guard_rechecked_on_cached_plan(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", "1")
    x = np.arange(97, dtype="f")
    run = ap.compile(_normalize)
    run(x)
    assert _kinds(run) == ["ordered_vector"]
    old = np.getbufsize()
    try:
        np.setbufsize(4096)
        run(x)
        assert "ordered_vector" not in _kinds(run)
    finally:
        np.setbufsize(old)
    run(x)
    assert _kinds(run) == ["ordered_vector"]
    other = ap.compile(_other_offset)
    y = other(x).to_numpy()
    np.testing.assert_allclose(y, (x - x.mean()) / (x.std() + 2), rtol=5e-5, atol=5e-6)
    assert "ordered_vector" not in _kinds(other)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_nonfinite(value):
    x = np.arange(8193, dtype="f")
    x[-1] = value
    assert np.isnan(ap.compile(_normalize)(x).to_numpy()).all()
    np.testing.assert_array_equal(ap.compile(_power)(x).to_numpy(), np.square(x))


def test_native_declines_and_limits(monkeypatch):
    x = np.arange(32, dtype="f")
    for v in (x[::2], x.astype("d"), x[:0], x[0]):
        assert _core._vector_normalize(v, True) is None
        assert _core._real_power(v) is None
    assert _core._scaled_mean((), (5,), (), 1.0) is None
    assert _core._scaled_mean((x,), (5,), (), np.inf) is None
    assert _core._vector_normalize(x.reshape(4, 8), False) is None
    assert _fusion_cost.normalization_chunks(1048577) == 0
    assert not _fusion_cost.power_tile(0)
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    run = ap.compile(_normalize)
    run(x)
    assert "stable_vector" not in _kinds(run)


@pytest.mark.parametrize("value", [0.0, -0.0, np.inf, np.nan])
@pytest.mark.parametrize("same", [True, False])
def test_relative_mean_preserves_nonfinite_values(value, same):
    x = np.ones(65, dtype="f")
    x[-1] = value
    y = x if same else np.full_like(x, 0.5)
    with np.errstate(all="ignore"):
        expected = np.abs((x - y) / x).mean(keepdims=True) * 100
    result = ap.compile(_scaled)(x, y).to_numpy()
    np.testing.assert_array_equal(result, expected)


def test_relative_mean_register_order_and_scale():
    x = np.linspace(0.25, 1.5, 257, dtype="f")
    y = np.linspace(1.5, 0.5, 257, dtype="f")
    for denominator, div in ((x, 0x063), (y, 0x163)):
        expected = np.abs((x - y) / denominator).mean(keepdims=True) * -3.5
        result = _core._scaled_mean((x, y), (0x101, div, 0x774), (), -3.5)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=5e-5, atol=5e-6)
