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
from asnumpy import _core, _fusion

pytestmark = pytest.mark.skipif(
    not hasattr(_core, "_inverse_trig"), reason="native fusion disabled"
)


def _angle(x, y, z):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(y, np.ndarray):
        y = ap.ndarray.from_numpy(y)
    if isinstance(z, np.ndarray):
        z = ap.ndarray.from_numpy(z)
    return ap.arccos(
        ap.add(
            ap.multiply(ap.multiply(ap.cos(z), ap.cos(x)), ap.cos(y)),
            ap.multiply(ap.sin(z), ap.sin(x)),
        )
    )


def _reference(x, y, z):
    with np.errstate(invalid="ignore"):
        return np.arccos(np.cos(z) * np.cos(x) * np.cos(y) + np.sin(z) * np.sin(x))


def _check(name, x):
    with np.errstate(all="ignore"):
        ref = getattr(np, name)(x.astype("d")).astype("f")
    a = ap.ndarray.from_numpy(x)
    result = getattr(ap, name)(a).to_numpy()
    assert result.shape == x.shape and result.dtype == x.dtype
    np.testing.assert_array_equal(a.to_numpy().view("u4"), x.view("u4"))
    np.testing.assert_array_equal(np.isnan(result), np.isnan(ref))
    valid = np.isfinite(ref)
    assert np.isfinite(result[valid]).all()
    np.testing.assert_array_equal(np.signbit(result[valid]), np.signbit(ref[valid]))
    np.testing.assert_array_max_ulp(result[valid], ref[valid], maxulp=4)


@pytest.mark.parametrize("name", ["arcsin", "arccos", "arctan"])
@pytest.mark.parametrize("n", [1, 7, 8, 63, 64, 65, 127, 2047, 2048, 2049, 65536, 65537, 131073])
def test_inverse_tile_tails(name, n):
    rng = np.random.default_rng(n)
    x = rng.uniform(-1, 1, n).astype("f")
    if name == "arctan":
        x[::2] *= 10
    _check(name, x)


@pytest.mark.parametrize("name", ["arcsin", "arccos", "arctan"])
def test_inverse_endpoints_and_signed_zero(name):
    thresholds = np.array(
        [0, np.finfo("f").tiny, 2**-13, np.sqrt(2) - 1, 0.5, 1, np.finfo("f").max, np.inf, np.nan],
        dtype="f",
    )
    with np.errstate(all="ignore"):
        v = np.stack(
            (
                np.nextafter(thresholds, np.float32(0)),
                thresholds,
                np.nextafter(thresholds, np.float32(np.inf)),
            )
        )
    _check(name, np.stack((v, -v)))


def test_inverse_declines_unrecognized_modes_and_dtypes():
    a = np.arange(7, dtype="f")
    assert _core._inverse_trig(ap.ndarray.from_numpy(a), 3) is None
    for dtype in ("i", "d", "e"):
        assert _core._inverse_trig(ap.ndarray.from_numpy(a.astype(dtype)), 0) is None
    with pytest.raises(TypeError):
        _core._inverse_trig(a, 0)


@pytest.mark.parametrize("shape", [(1,), (65,), (31, 17), (2048,), (33, 257), (256, 256)])
def test_angle_near_pole(shape, monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    f = ap.compile(_angle)
    x, y, z = np.random.default_rng(13).uniform(-0.95, 0.95, (3, *shape)).astype("f")
    for v, w in ((y, z), (y * 1e-4, x + z * 1e-4), (y * 0, x)):
        result = f(x, v, w).to_numpy()
        assert [item["kind"] for item in f.fusion_plan()] == ["zenith"]
        assert result.shape == shape and result.dtype == np.float32
        np.testing.assert_allclose(
            result, _reference(x, v, w), rtol=5e-5, atol=5e-6, equal_nan=True
        )


def test_angle_rechecks_mutated_host_values(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    f = ap.compile(_angle)
    x, y, z = np.random.default_rng(14).uniform(0.2, 0.8, (3, 257)).astype("f")
    for v, expect in ((1, True), (1.001, False), (np.nan, False), (-1, True)):
        x[-1] = v
        out = f(x, y, z).to_numpy()
        assert bool(f.fusion_plan()) == expect
        ref = _reference(x, y, z) if expect else _angle(x, y, z).to_numpy()
        np.testing.assert_allclose(out, ref, rtol=5e-5, atol=5e-6, equal_nan=True)
    assert f.fusion_info() == {"fused": 2, "fallback": 2}


def test_angle_native_guards_and_policy(monkeypatch):
    x = np.linspace(-1, 1, 128, dtype="f")
    large = np.zeros(65537, dtype="f")
    for args in (
        (x, x),
        (x, x, x[:2]),
        (x, x, x[::-1]),
        (x, x, x.astype("d")),
        (large,) * 3,
        (x, x, ap.ndarray.from_numpy(x)),
    ):
        assert _core._zenith(args) is None
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    f = ap.compile(_angle)
    f(x, x, x)
    assert not f.fusion_plan()


def test_unrelated_trig_is_not_captured():
    def inverse(x):
        return ap.arccos(ap.cos(x))

    assert _fusion._capture(inverse) is None
