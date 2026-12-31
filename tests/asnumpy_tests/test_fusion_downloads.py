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

"""Download lifetime, scheduling boundaries and irregular reduction trees."""

import gc

import numpy as np
import pytest

import asnumpy as ap
from asnumpy import _core, _fusion_cost

pytestmark = pytest.mark.skipif(
    not hasattr(_core, "_fusion_download"), reason="native fusion disabled"
)


def _power(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    return ap.square(ap.absolute(x))


def _ordered(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    centered = x - ap.mean(x, axis=0, keepdims=True)
    return centered / (
        ap.sqrt(ap.mean(ap.square(centered), axis=0, keepdims=True))
        + ap.full((1,), 1, dtype=np.float32)
    )


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    monkeypatch.setenv("ASNUMPY_910_PINNED_OUTPUT", "1")


def test_downloads_remain_independent_and_views_hold_slots(policy):
    gc.collect()
    x = np.linspace(-1, 1, 1601 * 127, dtype="f").reshape(1601, 127)
    f = ap.compile(_power)
    device = f(x)
    a = device.to_numpy()
    b = device.get()
    assert not a.flags.owndata and not b.flags.owndata
    assert a.flags.writeable and a.flags.c_contiguous
    assert not np.shares_memory(a, b)
    a[0, 0] = 99
    view = a[::2, :]
    del a, device
    before = b.copy()
    x.fill(7)
    c = f(x).to_numpy()
    assert c.flags.owndata
    np.testing.assert_array_equal(c, 49)
    assert view[0, 0] == 99
    np.testing.assert_array_equal(b, before)
    del view
    d = f(x).to_numpy()
    assert not d.flags.owndata
    np.testing.assert_array_equal(d, c)
    d.fill(-1)
    np.testing.assert_array_equal(b, before)


@pytest.mark.parametrize("n", [65535, 65536, 65537, 262144, 262145, 1048576, 1048577])
def test_output_size_guard_and_accuracy(policy, n):
    x = np.linspace(-2, 2, n, dtype="f")
    v = ap.compile(_power)(x)
    a = v.to_numpy()
    assert a.flags.owndata != _fusion_cost.pinned_output(x.nbytes)
    assert a.dtype == x.dtype and a.shape == x.shape and a.strides == x.strides
    np.testing.assert_array_equal(a, np.square(x))


def test_ordinary_numpy_ownership_and_policy_capture(policy, monkeypatch):
    x = np.ones(65536, dtype="f")
    on = ap.compile(_power)
    monkeypatch.delenv("ASNUMPY_910_PINNED_OUTPUT")
    off = ap.compile(_power)
    a = off(x).to_numpy()
    assert a.flags.owndata
    a.resize((7,))
    assert not on(x).to_numpy().flags.owndata
    assert ap.ndarray.from_numpy(x).to_numpy().flags.owndata
    monkeypatch.setenv("ASNUMPY_910_PINNED_OUTPUT", "1")
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    assert ap.compile(_power)(x).to_numpy().flags.owndata


def test_pinned_rejects_mismatched_inputs():
    for v in (np.arange(17, dtype="f"), np.zeros(65536, dtype="i"), np.ones(1048577, dtype="f")):
        assert _core._fusion_download(ap.ndarray.from_numpy(v)) is None
    a = np.resize(np.array([-0.0, +0.0, np.inf, -np.inf, np.nan], dtype="f"), 65536)
    result = _core._fusion_download(ap.ndarray.from_numpy(a))
    np.testing.assert_array_equal(result.view("u4"), a.view("u4"))


@pytest.mark.parametrize(
    "n",
    [
        1024,
        1151,
        1152,
        1153,
        1599,
        2047,
        2048,
        2049,
        2304,
        3599,
        4095,
        4096,
        4607,
        4608,
        7901,
        8184,
        8185,
        8191,
        8192,
        8193,
        16093,
    ],
)
def test_irregular_leaf_boundaries(policy, monkeypatch, n):
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", "1")
    x = np.float32(10000) + np.random.default_rng(n).uniform(-0.01, 0.01, n).astype("f")
    expected = (x - x.mean()) / (x.std() + 1)
    f = ap.compile(_ordered)
    z = f(x).to_numpy()
    assert f.fusion_plan()[0]["kind"] == "ordered_vector"
    np.testing.assert_allclose(z, expected, rtol=5e-5, atol=5e-6)


def test_live_view_blocks_explicit_teardown(policy):
    gc.collect()
    host = ap.compile(_power)(np.ones(65536, dtype="f")).to_numpy()
    view = host[::2]
    del host
    assert _core._fusion_downloads_busy()
    for fn, args in (
        (ap.reset_device, (-1,)),
        (ap.reset_device_force, (-1,)),
        (ap.finalize, ()),
        (_core.cann.finalize, ()),
    ):
        with pytest.raises(ValueError, match="pinned NumPy"):
            fn(*args)
        np.testing.assert_array_equal(view, 1)
    del view
    assert not _core._fusion_downloads_busy()


@pytest.mark.parametrize("n", [8, 128, 512, 1152, 4095, 7901, 8184, 8192, 16093])
def test_irregular_sign_of_zero(policy, monkeypatch, n):
    monkeypatch.setenv("ASNUMPY_910_NUMPY_FP32", "1")
    f = ap.compile(_ordered)
    x = np.full(n, -0.0, dtype="f")
    for step in (0, 2):
        if step:
            x[::step] = 0.0
        y = f(x).to_numpy()
        expected = (x - x.mean()) / (x.std() + 1)
        np.testing.assert_array_equal(y.view("u4"), expected.view("u4"))
