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

import os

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
    for args in (
        (x, ap.ndarray.from_numpy(np.ones((8, 1), dtype=np.float32)), b),
        (x.astype(np.float16), a.astype(np.float16), b.astype(np.float16)),
    ):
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


@pytest.mark.parametrize("missing", ["_fused_pair", "_fusion_shape"])
def test_no_native_support(monkeypatch, missing):
    monkeypatch.delattr(_core, missing, raising=False)
    run = ap.compile(_migrated)
    x, a, b = _inputs((8,))
    np.testing.assert_allclose(run(x, a, b).to_numpy(), x * a + b)
    assert run.fusion_info()["fallback"] == 1


@pytest.mark.skipif(not hasattr(_core, "_fusion_program"), reason="native fusion disabled")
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


def _composite(x, y):
    tmp = ap.subtract(x, y)
    return ap.exp(ap.negative(ap.square(tmp)))


def _mae(x, y):
    return ap.mean(ap.absolute(ap.subtract(x, y)), axis=0, keepdims=True)


def _normalized(x):
    avg = ap.mean(x, axis=0, keepdims=True)
    diff = ap.subtract(x, avg)
    var = ap.mean(
        ap.square(ap.subtract(x, ap.mean(x, axis=0, keepdims=True))), axis=0, keepdims=True
    )
    return ap.divide(diff, ap.add(ap.sqrt(var), ap.full((1, 1), 1, dtype=np.float32)))


def _long(x):
    a = ap.absolute(x)
    b = ap.add(a, x)
    c = ap.square(b)
    d = ap.sqrt(c)
    e = ap.add(d, a)
    f = ap.sqrt(e)
    g = ap.square(f)
    h = ap.negative(g)
    i = ap.exp(h)
    return ap.square(ap.absolute(i))


def _nonzero_axis(x, y):
    return ap.mean(ap.absolute(ap.subtract(x, y)), axis=1, keepdims=True)


def _operator_syntax(x, y, z):
    return (x * y + z) - x


def test_unsupported_axis():
    run = ap.compile(_nonzero_axis)
    x, y, _ = map(ap.ndarray.from_numpy, _inputs((3, 5)))
    np.testing.assert_allclose(run(x, y).to_numpy(), _nonzero_axis(x, y).to_numpy())
    assert run.fusion_info()["fallback"] == 1


@pytest.mark.parametrize("width", [1, 4, 9, 128, 2055])
@pytest.mark.parametrize("row", [True, False])
def test_row_broadcast(width, row):
    x, a, b = _inputs((11, width))
    a = a[:1] if row else a[0]
    b = b[0]
    for fn, ref in (
        (_affine, x * a + b),
        (_normalize, (x - a) / b),
        (_operator_syntax, x * a + b - x),
    ):
        run = ap.compile(fn)
        actual = run(*map(ap.ndarray.from_numpy, (x, a, b))).to_numpy()
        np.testing.assert_allclose(actual, ref, rtol=2e-6, atol=2e-7)
        assert run.fusion_info()["fused"] == int(hasattr(_core, "_fusion_program"))


@pytest.mark.parametrize("n", [1, 3, 8, 2047, 2048, 2051, 65539, 1048579])
def test_vector_and_reduce(n):
    x, y, _ = _inputs((n,))
    a, b = map(ap.ndarray.from_numpy, (x, y))
    for fn, ref in (
        (_mae, np.mean(np.abs(x - y), keepdims=True)),
        (_composite, np.exp(-np.square(x - y))),
    ):
        run = ap.compile(fn)
        actual = run(a, b).to_numpy()
        np.testing.assert_allclose(actual, ref, rtol=5e-6, atol=1e-6)
        assert actual.shape == ref.shape
        if hasattr(_core, "_fusion_program"):
            assert len(run.fusion_plan()) == 1
            assert run.fusion_plan()[0]["kind"] == ("map_reduce" if fn is _mae else "vector")


@pytest.mark.parametrize("fn", [_normalized, _long])
def test_shared_subexpressions_and_partition(fn):
    x = ap.ndarray.from_numpy(_inputs((65, 32))[0])
    run = ap.compile(fn)
    np.testing.assert_allclose(run(x).to_numpy(), fn(x).to_numpy(), rtol=5e-6, atol=1e-6)
    if hasattr(_core, "_fusion_program"):
        groups = run.fusion_plan()
        if fn is _normalized and os.getenv("ASNUMPY_910_STABLE") == "1":
            assert [g["kind"] for g in groups] == ["stable_column"]
        elif fn is _long and os.getenv("ASNUMPY_910_COST") == "1":
            assert [g["kind"] for g in groups] == ["vector_tile"]
            assert groups[0]["groups"] >= 2
            assert len(groups[0]["ops"]) == 11
        else:
            assert len(groups) >= 2
        assert all(len(g["ops"]) <= (16 if g["kind"] == "vector_tile" else 8) for g in groups)
        if fn is _normalized:
            assert sum(g["ops"].count("mean") for g in groups) == 2
            assert sum(g["ops"].count("subtract") for g in groups) == 1


@pytest.mark.skipif(not hasattr(_core, "_fusion_program"), reason="native fusion disabled")
def test_cache_and_native_validation():
    run = ap.compile(_composite)
    for n in (9, 9, 33):
        x, y, _ = map(ap.ndarray.from_numpy, _inputs((n,)))
        run(x, y)
    assert (run.cache_info().hits, run.cache_info().misses) == (1, 2)
    for codes in ([], [9], [0x60], [0x30], [0x1000], [0] * 9):
        assert _core._fusion_program(x, y, x, codes, [], 0) is None
    assert _core._fusion_program(x, y, x, [0], [], 3) is None
    assert _core._fusion_program(x, y, x, [0], [1.0] * 4, 0) is None


@pytest.mark.skipif(not hasattr(_core, "_fusion_program"), reason="native fusion disabled")
def test_input_guard_cache_and_columns():
    x, y, _ = _inputs((6, 17))
    run = ap.compile(_composite)
    for bias, expected in ((y[0], ["vector"]), (y[:, :1].copy(), ["eager", "vector"])):
        a, b = map(ap.ndarray.from_numpy, (x, bias))
        np.testing.assert_allclose(run(a, b).to_numpy(), np.exp(-np.square(x - bias)), rtol=3e-6)
        assert [step["kind"] for step in run.fusion_plan()] == expected


def _standard(x):
    m = ap.mean(x, axis=0, keepdims=True)
    return (x - m) / (ap.std(x, axis=0, keepdims=True) + 1)


def _zscore(x):
    return (x - ap.mean(x, axis=0)) / ap.std(x, axis=0)


@pytest.mark.parametrize("fn", [_standard, _normalized, _zscore])
@pytest.mark.parametrize(
    "shape", [(4, 4), (32, 128), (128, 256), (256, 256), (256, 64), (512, 128)]
)
def test_column_normalization(fn, shape):
    run = ap.compile(fn)
    x = _inputs(shape)[0]
    for host in (x, x + np.float32(10000), np.full_like(x, 0.25)):
        arg = ap.ndarray.from_numpy(host)
        expected = fn(arg).to_numpy()
        actual = run(arg)
        stable = hasattr(_core, "_split_normalize") and os.getenv("ASNUMPY_910_STABLE") == "1"
        if stable:
            x64 = host.astype("d")
            with np.errstate(invalid="ignore"):
                reference = (x64 - x64.mean(axis=0)) / (x64.std(axis=0) + int(fn is not _zscore))
            np.testing.assert_allclose(actual.to_numpy(), reference, rtol=5e-5, atol=5e-6)
        else:
            np.testing.assert_array_equal(actual.to_numpy(), expected)
        np.testing.assert_array_equal(arg.to_numpy(), host)
        assert actual.shape == host.shape and actual.dtype == host.dtype
        if hasattr(_core, "_column_normalize"):
            kind = "stable_column" if stable else "column_normalize"
            assert [s["kind"] for s in run.fusion_plan()] == [kind]
    if hasattr(_core, "_column_normalize"):
        assert run.cache_info().hits == 2


@pytest.mark.skipif(not hasattr(_core, "_column_normalize"), reason="native fusion disabled")
@pytest.mark.parametrize("cost", ["0", "1"])
def test_column_rejections_and_cost(monkeypatch, cost):
    monkeypatch.setenv("ASNUMPY_910_COST", cost)

    def sample(x):
        return (x - ap.mean(x, axis=0)) / (ap.std(x, axis=0, ddof=1) + 1)

    a = ap.ndarray.from_numpy(_inputs((64, 128))[0])
    f = ap.compile(sample)
    np.testing.assert_array_equal(f(a).to_numpy(), sample(a).to_numpy())
    assert not f.fusion_plan()
    assert _core._column_normalize(a, 2) is None
    fn = ap.compile(_normalized)
    for shape in ((4096, 256), (16384, 4), (20480, 16), (256, 256)):
        arg = ap.ndarray.from_numpy(_inputs(shape)[0])
        if os.getenv("ASNUMPY_910_STABLE") == "1":
            d = arg.to_numpy().astype("d")
            reference = (d - d.mean(0)) / (d.std(0) + 1)
            np.testing.assert_allclose(fn(arg).to_numpy(), reference, rtol=5e-5, atol=5e-6)
            kind = "split_normalize" if shape[0] > 512 else "stable_column"
            assert [s["kind"] for s in fn.fusion_plan()] == [kind]
        else:
            np.testing.assert_array_equal(fn(arg).to_numpy(), _normalized(arg).to_numpy())
            if shape == (4096, 256):
                # At this height it is cheaper to materialize the row scale
                # before dividing the matrix when cost selection is enabled.
                suffix = (
                    [("sqrt", "add"), ("divide",)] if cost == "1" else [("sqrt", "add", "divide")]
                )
                assert [s["ops"] for s in fn.fusion_plan()] == [
                    ("mean",),
                    ("subtract",),
                    ("square",),
                    ("mean",),
                    *suffix,
                ]
            else:
                assert len(fn.fusion_plan()) == int(shape == (256, 256))
