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


def _affine(x, a, b):
    return ap.add(ap.multiply(x, a), b)


def _normalize(x, a, b):
    tmp = ap.subtract(x, a)
    return ap.divide(tmp, b)


def _migrated(x, gain, bias):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    if isinstance(gain, np.ndarray):
        gain = ap.ndarray.from_numpy(gain)
    if isinstance(bias, np.ndarray):
        bias = ap.ndarray.from_numpy(bias)
    tmp = ap.multiply(x, gain)
    return ap.add(tmp, bias)


def _inputs(shape):
    rng = np.random.default_rng(104)
    return [rng.random(shape, dtype=np.float32) + 0.125 for _ in range(3)]


@pytest.mark.parametrize("fn", [_affine, _normalize])
@pytest.mark.parametrize("shape", [(1,), (7,), (8,), (2048,), (2051,), (512, 128), (3, 5, 4621)])
def test_pair(fn, shape):
    hosts = _inputs(shape)
    args = [ap.ndarray.from_numpy(t) for t in hosts]
    run = ap.compile(fn)
    actual = run(*args)
    expected = fn(*args).to_numpy()
    x, a, b = hosts
    ref = x * a + b if fn is _affine else (x - a) / b
    for target in (expected, ref):
        np.testing.assert_allclose(actual.to_numpy(), target, rtol=2e-6, atol=1e-7)
    for arg, src in zip(args, hosts, strict=False):
        np.testing.assert_array_equal(arg.to_numpy(), src)
    fused = int(hasattr(_core, "_fused_pair"))
    assert run.fusion_info() == {"fused": fused, "fallback": 1 - fused}


def test_migrated_uploads():
    run = ap.compile(_migrated)
    x, a, b = _inputs((3, 13))
    ref = x * a + b
    np.testing.assert_allclose(run(x, a, b).to_numpy(), ref)
    np.testing.assert_allclose(run(x, ap.ndarray.from_numpy(a), b).to_numpy(), ref)
    assert run.fusion_info()["fused"] == 2 * int(hasattr(_core, "_fused_pair"))


def test_fallback():
    run = ap.compile(_affine)
    x, a, b = (ap.ndarray.from_numpy(t) for t in _inputs((8, 16)))
    for args in ((x, a[0], b), (x.astype(np.float16), a.astype(np.float16), b.astype(np.float16))):
        np.testing.assert_array_equal(run(*args).to_numpy(), _affine(*args).to_numpy())
    np.testing.assert_array_equal(run(x, a, b=b).to_numpy(), _affine(x, a, b).to_numpy())
    assert run.fusion_info() == {"fused": 0, "fallback": 3}


def test_unrecognized_code_executes_once():
    events = []

    @ap.compile
    def with_side_effect(x, a, b):
        events.append("called")
        return ap.add(ap.multiply(x, a), b)

    args = [ap.ndarray.from_numpy(t) for t in _inputs((8,))]
    with_side_effect(*args)
    assert events == ["called"]
    assert with_side_effect.fusion_info()["fallback"] == 1


def test_rebound_operator(monkeypatch):
    run = ap.compile(_affine)
    x, a, b = _inputs((8,))
    monkeypatch.setattr(ap, "add", ap.subtract)
    result = run(*(ap.ndarray.from_numpy(t) for t in (x, a, b)))
    np.testing.assert_allclose(result.to_numpy(), x * a - b)
    assert run.fusion_info()["fallback"] == 1


def test_no_native_support(monkeypatch):
    monkeypatch.delattr(_core, "_fused_pair", raising=False)
    run = ap.compile(_migrated)
    x, a, b = _inputs((8,))
    np.testing.assert_allclose(run(x, a, b).to_numpy(), x * a + b)
    assert run.fusion_info()["fallback"] == 1


def test_launch_error_is_not_replayed(monkeypatch):
    def fail(*args):
        raise RuntimeError("device failure")

    monkeypatch.setattr(_core, "_fused_pair", fail, raising=False)
    run = ap.compile(_migrated)
    with pytest.raises(RuntimeError, match="device failure"):
        run(*_inputs((8,)))
    assert run.fusion_info() == {"fused": 0, "fallback": 0}


@pytest.mark.skipif(not hasattr(_core, "_fused_pair"), reason="native fusion disabled")
def test_native_guards():
    x = ap.ndarray.from_numpy(np.arange(25, dtype=np.float32))
    tail = x[1:]
    assert _core._fused_pair(tail, tail, tail, 0) is None
    assert _core._fused_pair(x, x, x, 2) is None
    assert _core._fused_pair(x, x, x[:8], 1) is None
    empty = ap.ndarray.from_numpy(np.empty(0, dtype=np.float32))
    assert _core._fused_pair(empty, empty, empty, 0) is None


@pytest.mark.parametrize("name", ["affine", "normalize", "variance"])
def test_numpilot_entry(name, monkeypatch):
    from pathlib import Path

    pytest.importorskip("numpilot.agents.analysis")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    from numpilot_fusion import migrate

    run = migrate(name)
    x, a, b = _inputs((13, 11))
    args = (x,) if name == "variance" else (x, a, b)
    reference = {"affine": x * a + b, "normalize": (x - a) / b, "variance": np.var(x, axis=0)}[name]
    for inputs in (args, tuple(ap.ndarray.from_numpy(v) for v in args)):
        actual = run(*inputs).to_numpy()
        np.testing.assert_allclose(actual, reference, rtol=5e-6, atol=1e-6)
    fused = 2 if name != "variance" and hasattr(_core, "_fused_pair") else 0
    assert run.fusion_info() == {"fused": fused, "fallback": 2 - fused}
