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
    not hasattr(_core, "_split_normalize"), reason="native fusion disabled"
)


def standard(x):
    return (x - ap.mean(x, axis=0, keepdims=True)) / (ap.std(x, axis=0, keepdims=True) + 1)


def zscore(x):
    return (x - ap.mean(x, axis=0)) / ap.std(x, axis=0)


def criteria(x, epsilon):
    d = x.astype("d")
    with np.errstate(all="ignore"):
        return (d - d.mean(axis=0)) / (d.std(axis=0) + epsilon)


@pytest.fixture
def stable(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    monkeypatch.setenv("ASNUMPY_910_COST", "1")


@pytest.mark.parametrize(
    "shape",
    [
        (2, 1),
        (3, 3),
        (4, 4),
        (255, 7),
        (257, 65),
        (513, 1),
        (513, 73),
        (1025, 129),
        (2049, 63),
        (4096, 256),
        (4097, 257),
        (16384, 4),
        (65536, 8),
        (9, 4096),
    ],
)
@pytest.mark.parametrize("fn,eps", [(zscore, 0), (standard, 1)])
def test_stable_tiles(stable, shape, fn, eps):
    compiled = ap.compile(fn)
    x = np.float32(10000) + np.random.default_rng(12).standard_normal(
        shape, dtype="f"
    ) * np.float32(0.01)
    x[:, 0] = np.float32(0.1)
    src = ap.ndarray.from_numpy(x)
    out = compiled(src).to_numpy()
    np.testing.assert_allclose(out, criteria(x, eps), rtol=5e-5, atol=5e-6, equal_nan=True)
    if shape[0] > 512:
        assert compiled.fusion_plan()[0]["kind"] == "split_normalize"
    assert compiled.fusion_info()["fused"] == 1
    assert out.shape == shape and out.dtype == x.dtype
    np.testing.assert_array_equal(compiled(src).to_numpy(), out)
    np.testing.assert_array_equal(src.to_numpy(), x)


@pytest.mark.parametrize("shape", [(32, 24), (4096, 256)])
@pytest.mark.parametrize("magnitude", [1e-32, 1e-24, 1e-19, 1e-14, 1e19, 1e28])
def test_scaled_norm(stable, shape, magnitude):
    x = np.random.default_rng(98).standard_normal(shape, dtype="f") * np.float32(magnitude)
    y = ap.compile(zscore)(ap.ndarray.from_numpy(x)).to_numpy()
    assert np.isfinite(y).all()
    np.testing.assert_allclose(y, criteria(x, 0), rtol=5e-5, atol=5e-6)


def test_stable_opt_in_and_plan_cache(monkeypatch):
    x = np.full((128, 64), 2**24, dtype="f")
    x[::2] += 2
    u = ap.ndarray.from_numpy(x)
    monkeypatch.delenv("ASNUMPY_910_STABLE", raising=False)
    legacy = ap.compile(standard)
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    compiled = ap.compile(standard)
    np.testing.assert_array_equal(legacy(u).to_numpy(), standard(u).to_numpy())
    np.testing.assert_array_equal(compiled(u).to_numpy(), criteria(x, 1))
    assert compiled.fusion_plan()[0]["kind"] == "stable_column"
    assert legacy.fusion_plan()[0]["kind"] == "column_normalize"


def test_bounds_and_device_failure(stable, monkeypatch):
    u = ap.ndarray.from_numpy(np.zeros((64, 32), dtype="f"))
    for h, w in [(0, 8), (512, 64), (513, 8), (256, 128), (128, 3)]:
        assert _core._split_normalize(u, 1, h, w) is None
    assert _core._split_normalize(u, 2, 256, 8) is None
    assert _core._split_workspace(65536, 1, 128, 8) == 0
    assert _core._split_workspace(65537, 1, 512, 8) == 0
    assert _core._split_workspace(2048, 4097, 256, 64) == 0
    assert _core._split_workspace(4096, 256, 256, 64) == (16 * 2 + 2) * 256
    calls = []

    def fail(*args):
        calls.append(1)
        raise RuntimeError("device failure")

    monkeypatch.setattr(_core, "_split_normalize", fail)
    compiled = ap.compile(standard)
    with pytest.raises(RuntimeError, match="device failure"):
        compiled(u)
    assert calls == [1] and compiled.fusion_info() == {"fused": 0, "fallback": 0}


def test_decisions(stable):
    for shape in [(19, 13), (288, 17), (4000, 120), (65536, 4096)]:
        _, h, w = _fusion_cost.select_tile(*shape)
        assert _core._split_workspace(*shape, h, w) > 0

    def broadcast(x, a, b):
        return (x - a) / b

    run = ap.compile(broadcast)
    for rows in (15, 32768):
        x = ap.ndarray.from_numpy(np.full((rows, 8), 4.0, dtype="f"))
        a = ap.ndarray.from_numpy(np.full((1, 8), 2.0, dtype="f"))
        np.testing.assert_array_equal(run(x, a, a).to_numpy(), np.ones((rows, 8), dtype="f"))
    assert run.fusion_info() == {"fused": 1, "fallback": 1}
