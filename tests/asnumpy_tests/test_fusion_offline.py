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

"""CPU-only checks for the reviewed angular-distance and friction migrations."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import evaluate_fusion_offline

    return evaluate_fusion_offline


@pytest.mark.parametrize("api", ["original", "migrate"])
def test_unreviewed_driver_rejected(offline, api):
    with pytest.raises(ValueError, match="Unreviewed source"):
        getattr(offline, api)("R0027", "raise AssertionError()")


@pytest.mark.parametrize(
    "stmt",
    [
        "x, y = map(np.radians, (y, x))",
        "y, x = map(np.radians, (x, y))",
        "x, y = map(np.sin, (x, y))",
        "x, y = map(np.radians, (x, x))",
        "x = np.sin(x, dtype=np.float64)",
        "x = np.sin(x, y)",
        "x = np.log(x)",
        "x = np.sin(x) ** 3",
        "x[0] = y",
        "x = z",
    ],
)
def test_unreviewed_constructs_fail_closed(offline, stmt):
    fn = ast.parse(f"def sample(x, y):\n    {stmt}\n    return x").body[0]
    with pytest.raises(ValueError):
        offline.lower_function(fn, [])


@pytest.mark.parametrize("invalid", ["a = np.sin(1)", "a = True", "a, b = 1, 2"])
def test_nonliteral_global_is_refused(offline, invalid):
    fn = ast.parse("def sample(x): return a * x").body[0]
    with pytest.raises(ValueError, match="numeric coefficient"):
        offline.lower_function(fn, ast.parse(invalid).body)


def test_offline_standalone_preserves_bindings(offline, monkeypatch):
    # Synthetic trusted source exercises both global and local coefficients,
    # ordered tuple unpacking and reassignment to a previous input name.
    source = '''"""test input"""
import numpy as np
gain = 1.5

def transform(x, y):
    """test function"""
    x, y = map(np.radians, (x, y))
    factor = 4
    x = np.sin(np.abs(x - y) / 2) ** 2
    a = 2 * factor * np.arcsin(np.sqrt(x))
    return np.arctan(gain * a) + np.cos(y)

x = np.linspace(-4, 4, 8, dtype=np.float32)
y = np.linspace(0, 8, 8, dtype=np.float32)
_result = transform(x, y)
print(_result)
'''
    case = "R0000"
    monkeypatch.setitem(offline.SOURCES, case, offline.b.sha(source.encode()))
    oracle, initial = offline.original(case, source)
    text = offline.migrate(case, source)
    uploads = []

    def upload(x):
        uploads.append(x)
        return x

    def compile_forward(fn):
        def invoke(*xs):
            out = fn(*xs)
            return SimpleNamespace(to_numpy=lambda: out)

        return invoke

    ops = {
        k: getattr(np, k)
        for k in (
            "full",
            "multiply",
            "divide",
            "add",
            "subtract",
            "sin",
            "cos",
            "sqrt",
            "arctan",
            "arcsin",
            "radians",
            "absolute",
            "square",
        )
    }
    stub = SimpleNamespace(
        **ops, compile=compile_forward, ndarray=SimpleNamespace(from_numpy=upload)
    )
    monkeypatch.setitem(sys.modules, "asnumpy", stub)
    scope = {"__name__": "synthetic_migration"}
    exec(compile(text, "<test-offline>", "exec"), scope)
    for actual, expected in zip(scope["build_inputs"](), initial, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for _, xs in offline.workloads(case, initial):
        uploads.clear()
        x, y = xs
        expected = oracle(x, y)
        out = scope["transform"](x, y)
        assert len(uploads) == 2 and uploads[0] is x and uploads[1] is y
        assert out.shape == x.shape and out.dtype == np.float32
        np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("shape", [(8,), (4, 4)])
def test_deterministic_nontrivial_inputs(offline, shape):
    initial = [np.zeros(shape, dtype="f") for _ in range(4)]
    items = list(offline.workloads("R0073", initial))
    assert len(items) == len({name for name, _ in items}) == 5
    assert items[0][1] is initial
    assert items[1][0] == "changed" and items[1][1][0].shape == shape
    again = list(offline.workloads("R0073", initial))
    for (label, xs), (label2, ys) in zip(items, again, strict=True):
        assert label == label2
        assert offline.b.fingerprint(xs) == offline.b.fingerprint(ys)
        if label != "original":
            assert len({offline.b.fingerprint([x]) for x in xs}) == 4
            assert all(x.dtype == np.float32 and x.ndim == len(shape) for x in xs)
