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

pytestmark = pytest.mark.skipif(not hasattr(_core, "_vector_tile"), reason="native fusion disabled")


@pytest.fixture(autouse=True)
def cost(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_COST", "1")


def _pricing(x, y, z, w, u):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(y, np.ndarray):
        y = ap.ndarray.from_numpy(y)
    if isinstance(z, np.ndarray):
        z = ap.ndarray.from_numpy(z)
    if isinstance(w, np.ndarray):
        w = ap.ndarray.from_numpy(w)
    if isinstance(u, np.ndarray):
        u = ap.ndarray.from_numpy(u)
    row = ap.exp(w * u)
    return x * ap.exp(row + u * z) + y * row


def _loss(x, y):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(y, np.ndarray):
        y = ap.ndarray.from_numpy(y)
    return ap.mean(ap.mean(ap.absolute(x - y), axis=1, keepdims=True), axis=0, keepdims=True)


def _data(rows, cols):
    rng = np.random.default_rng([rows, cols])
    return [
        rng.uniform(-0.5, 0.5, shape).astype("f")
        for shape in ((rows, cols), (cols,), (rows, cols), (1, cols), (cols,))
    ]


def _ref(x, y, z, w, u):
    row = np.exp(w * u)
    return x * np.exp(row + u * z) + y * row


@pytest.mark.parametrize(
    "shape",
    [
        (1, 17),
        (31, 7),
        (33, 9),
        (257, 17),
        (95, 127),
        (65, 2047),
        (66, 2048),
        (33, 2049),
        (1, 2051),
        (2, 3073),
        (43, 4095),
        (37, 4096),
        (33, 4097),
    ],
)
def test_tile_rebind_and_mixed_operands(shape):
    host = _data(*shape)
    run = ap.compile(_pricing)
    first = run(*host)
    expected = _ref(*host)
    before = run.fusion_plan()
    assert (before[0]["kind"] == "vector_tile") == (shape[1] <= 4096)
    if shape[1] <= 4096:
        # At height one, w already has the full output shape.
        assert before[0]["row_ops"] == (0 if shape[0] == 1 else 3)
        assert before[0]["ops"].count("exp") == 2
        assert before[0]["slots"] <= 16
    host[0][-1, -1] += 2
    host[3][:] *= -1
    for args in (
        host,
        [ap.ndarray.from_numpy(x) if i % 2 else x for i, x in enumerate(host)],
        list(map(ap.ndarray.from_numpy, host)),
    ):
        out = run(*args).to_numpy()
        np.testing.assert_allclose(out, _ref(*host), rtol=5e-5, atol=5e-6)
        assert run.fusion_plan() == before
    np.testing.assert_allclose(first.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    assert run.cache_info().hits == 3


@pytest.mark.parametrize(
    "shape",
    [(1, 1), (64, 17), (255, 127), (64, 256), (65, 256), (128, 256), (129, 256), (513, 1025)],
)
def test_upload_alias_and_new_contents(shape):
    f = ap.compile(_loss)
    host = np.ones(shape, dtype="f")
    previous = f(host, host)
    other = host.copy()
    for value in (3, -4, 5):
        other.fill(value)
        other.flags.writeable = False
        np.testing.assert_array_equal(f(host, other).to_numpy(), [[abs(value - 1)]])
        other.flags.writeable = True
        np.testing.assert_array_equal(host, 1)
    np.testing.assert_array_equal(previous.to_numpy(), [[0]])


def test_upload_decline_and_launch_error(monkeypatch):
    host = _data(37, 17)
    run = ap.compile(_pricing)
    x = run(*host)
    assert run.fusion_plan()[0]["kind"] == "vector_tile"
    host[0] = host[0][::-1]
    np.testing.assert_allclose(run(*host).to_numpy(), _ref(*host), rtol=5e-5, atol=5e-6)
    assert len(run.fusion_plan()) > 1
    host[0] = host[0][::-1]
    np.testing.assert_allclose(x.to_numpy(), _ref(*host), rtol=5e-5, atol=5e-6)
    calls = []

    def fail(*args):
        calls.append(1)
        raise RuntimeError("native failure")

    for api, fn, args in (
        ("_vector_tile", run, host),
        ("_upload_program", ap.compile(_loss), [host[0], host[2]]),
    ):
        monkeypatch.setattr(_core, api, fail)
        before = fn.fusion_info()
        with pytest.raises(RuntimeError, match="native failure"):
            fn(*args)
        assert fn.fusion_info() == before
        assert not fn.fusion_plan()
    assert len(calls) == 2


def test_tile_policy_and_upload_rebinding(monkeypatch):
    xs = _data(47, 19)
    f = ap.compile(_pricing)
    monkeypatch.setenv("ASNUMPY_910_COST", "0")
    legacy = ap.compile(_pricing)
    f(*xs)
    assert f.fusion_plan()[0]["kind"] == "vector_tile"
    legacy(*xs)
    assert len(legacy.fusion_plan()) >= 2
    uploads = []
    original = ap.ndarray.from_numpy

    def track(cls, v):
        uploads.append(v.shape)
        return original(v)

    monkeypatch.setattr(ap.ndarray, "from_numpy", classmethod(track))
    np.testing.assert_allclose(f(*xs).to_numpy(), _ref(*xs), rtol=5e-5, atol=5e-6)
    assert uploads == [v.shape for v in xs]
    assert len(f.fusion_plan()) >= 2


def test_tile_native_guards():
    x = np.ones((33, 17), dtype="f")
    y = x[0]
    for args in (
        (),
        (x,) * 6,
        (x.astype("d"),),
        (x[:, ::2],),
        (x, np.ones(18, dtype="f")),
        (x[:0],),
        (np.array(1, dtype="f"),),
        (None,),
    ):
        assert _core._vector_tile(args, [0x1004], [], 0) is None
    for code, scalars, prefix in (
        ([], [], 0),
        ([0x2004] * 17, [], 0),
        ([0x2009], [], 0),
        ([0x2004], [1.0] * 5, 0),
        ([0x1004], [], 0),
        ([0x2004], [], 1),
        ([0x2004, 0x3004], [], 1),
        ([0x2114, 0x2004], [], 1),
        ([0x2004, 0x2224], [], 0),
        ([0x2334], [], 0),
    ):
        assert _core._vector_tile((x, y), code, scalars, prefix) is None
    assert _core._upload_program((x,) * 4, [0], [], 0, None) is None
    assert _core._upload_program((x, y), [0x101, 0x664], [], 0, 1.0) is None
    assert _core._upload_program((x,), [0x60], [], 0, None) is None


def test_tile_bounds():
    graph = _fusion._capture(_pricing)
    assert _fusion._tile_program(graph, [(17,)] * 5)
    assert _fusion._tile_program(graph, [(2, 17), (17,), (2, 17), (1, 17), (2, 1)]) is None
