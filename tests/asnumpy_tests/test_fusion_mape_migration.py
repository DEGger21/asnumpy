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

"""CPU-only checks of the reviewed MAPE lowering and scalar output contract."""

import ast
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def mape(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import evaluate_fusion_mape

    return evaluate_fusion_mape


@pytest.mark.parametrize(
    "variant", ["swap_targets", "swap_inputs", "repeat", "denominator", "scale", "operation"]
)
def test_only_checked_formula_is_lowered(mape, variant):
    changed = copy.deepcopy(mape.PATTERN)
    assign, ret = changed.body
    if variant == "swap_targets":
        assign.targets[0].elts.reverse()
    elif variant == "swap_inputs":
        assign.value.elts.reverse()
    elif variant == "repeat":
        assign.value.elts[1].id = "y_true"
    elif variant == "denominator":
        ret.value.left.args[0].args[0].right.id = "y_pred"
    elif variant == "scale":
        ret.value.right.value = 10
    else:
        ret.value.left.func.attr = "sum"
    with pytest.raises(ValueError, match="identity unpack"):
        mape.lower_function(changed)


def test_unreviewed_source_is_refused(mape):
    with pytest.raises(ValueError, match="Unreviewed source"):
        mape.migrate("R0439", ast.unparse(mape.PATTERN))


def test_lowered_body_and_both_uploads(mape, monkeypatch):
    # Evaluate the generated AST against NumPy operations without importing
    # an AsNumpy build. The CPU substitute keeps the singleton mean result.
    uploaded = []

    def upload(x):
        assert x.ndim == 1 and x.dtype == np.float32 and x.flags.c_contiguous
        uploaded.append(x)
        return x

    ap = SimpleNamespace(
        ndarray=SimpleNamespace(from_numpy=upload),
        absolute=np.absolute,
        divide=np.divide,
        subtract=np.subtract,
        mean=np.mean,
        full=np.full,
        multiply=np.multiply,
    )

    def compile_adapter(fn):
        def invoke(*args):
            result = fn(*args)
            return SimpleNamespace(to_numpy=lambda: result)

        return invoke

    ap.compile = compile_adapter
    monkeypatch.setitem(sys.modules, "asnumpy", ap)
    script = mape.standalone(
        "import numpy as np\nimport asnumpy as ap\n"
        + ast.unparse(mape.lower_function(mape.PATTERN))
        + "\n"
    )
    generated = {"__name__": "emitted_mape"}
    exec(compile(script, "<standalone>", "exec"), generated)
    ns = {"ap": ap, "np": np}
    module = ast.Module(body=[mape.PATTERN, mape.lower_function(mape.PATTERN)], type_ignores=[])
    exec(compile(module, "<cpu-test>", "exec"), ns)
    for key, shape in (("R0439", (8,)), ("R0440", (4, 4))):
        initial = [np.full(shape, 0.25, dtype="f") for _ in range(2)]
        for label, xs in mape.workloads(key, initial):
            uploaded.clear()
            ref = ns["mean_absolute_percentage_error"](*xs)
            result = ns["forward"](*mape.flatten_inputs(*xs))
            assert result.shape == (1,) and result.dtype == np.float32
            assert len(uploaded) == 2
            for x, y in zip(xs, uploaded, strict=True):
                np.testing.assert_array_equal(x, y.reshape(x.shape))
            scalar = generated["mean_absolute_percentage_error"](*xs)
            assert type(scalar) is np.float32 and scalar == ref
            assert type(ref) is np.float32
            assert (ref == 0) == (label == "original")
            np.testing.assert_allclose(result[0], ref, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize(
    "other",
    [
        np.ones(4, dtype="d"),
        np.ones((4, 1), dtype="f"),
        np.ones(3, dtype="f"),
        np.ones(0, dtype="f"),
    ],
)
def test_no_cast_or_broadcast(mape, other):
    with pytest.raises(ValueError):
        mape.flatten_inputs(np.ones(4, dtype="f"), other)


def test_scalar_download_and_route_validation(mape):
    x = np.ones(4, dtype="f")

    def fn(a, b):
        return SimpleNamespace(to_numpy=lambda: np.array([7.5], dtype="f"))

    scalar = mape.execute(fn, [x, x])
    assert type(scalar) is np.float32 and scalar == 7.5
    hits = {"fused": 1, "fallback": 0}
    plan = [{"kind": "scaled_mean"}]
    mape.validate((scalar, "x", plan, hits), scalar, "x", 1, False)
    for bad in (float(scalar), np.float32(np.inf), np.array([scalar])):
        with pytest.raises(ValueError, match="finite"):
            mape.validate((bad, "x", plan, hits), scalar, "x", 1, False)
    with pytest.raises(ValueError, match="counters"):
        mape.validate((scalar, "x", plan, hits), scalar, "x", 2, False)
    with pytest.raises(ValueError, match="plan"):
        mape.validate((scalar, "x", [], hits), scalar, "x", 1, False)
    with pytest.raises(AssertionError):
        mape.validate((scalar, "x", plan, hits), np.float32(7.0), "x", 1, False)
