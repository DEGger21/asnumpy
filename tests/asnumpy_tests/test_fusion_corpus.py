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

"""Check the extension cohort and the parent judge without importing a device build."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import evaluate_fusion_corpus

    return evaluate_fusion_corpus


def test_cohorts_are_disjoint(corpus):
    old = set(corpus.b.REVIEWED).union(corpus.b.sci.CASES)
    assert len(old) == 70 and len(corpus.REVIEWED) == 57
    assert not old.intersection(corpus.REVIEWED)
    assert all(len(bytes.fromhex(v)) == 32 for pair in corpus.REVIEWED.values() for v in pair)


def test_rotation_components_are_ordered(corpus):
    values = tuple(np.full(3, i, dtype="f") for i in range(4))
    ref = corpus.reference("R0213", [list(values[:2]), list(values[2:])])
    assert len(ref) == 4
    assert [v["bad"] for v in corpus.compare("R0213", ref, values)] == [0] * 4
    assert [v["bad"] for v in corpus.compare("R0213", ref, values[::-1])] == [3] * 4
    with pytest.raises(ValueError, match="2x2"):
        corpus.reference("R0213", [list(values)])


@pytest.mark.parametrize("variant", ["stacked", "missing", "dtype", "shape"])
def test_multi_output_contract(corpus, variant):
    x = np.arange(5, dtype="f")
    ref = (x, x)
    wrong = {
        "stacked": np.stack(ref),
        "missing": (x,),
        "dtype": (x, x.astype("d")),
        "shape": (x, x[None, :]),
    }
    with pytest.raises(ValueError, match="Unexpected"):
        corpus.compare("R0310", ref, wrong[variant])


def test_singleton_exception_is_bound_to_case(corpus):
    x = np.asarray(4, dtype="f")
    y = x.reshape(1, 1)
    assert corpus.compare("R0215", x, y)[0]["bad"] == 0
    with pytest.raises(ValueError, match="shape"):
        corpus.compare("R0214", x, y)
    with pytest.raises(ValueError, match="shape"):
        corpus.compare("R0311", x, y)


def test_nonfinite_and_wrong_values_cannot_be_timed(corpus):
    y = np.arange(4, dtype="f")

    def observe(v, ref=y):
        return corpus.judge("R0202", ref, (v, "input", [], {"fused": 0, "fallback": 1}), "input", 1)

    finite = observe(y)
    stale = observe(y[::-1])
    nonfinite = observe(np.full_like(y, np.nan))
    invalid = observe(y, ref=np.full_like(y, np.nan))
    for old, new, expected in (
        (finite, finite, "passed"),
        (stale, stale, "identical_failure"),
        (stale, nonfinite, "both_failed"),
        (finite, nonfinite, "candidate_failed"),
        (invalid, invalid, "nonfinite_reference"),
        (stale, finite, "baseline_only"),
    ):
        assert corpus.verdict({"baseline": old, "candidate": new}) == expected
    with pytest.raises(ValueError, match="Input changed"):
        corpus.judge("R0202", y, (y, "changed", [], {}), "input", 1)
    with pytest.raises(ValueError, match="counters"):
        corpus.judge("R0202", y, (y, "input", [], {"fused": 1, "fallback": 0}), "input", 1)


def test_extension_keeps_original_and_reproduces_shapes(corpus):
    xs = [np.eye(8, dtype="f"), np.ones(8, dtype="f")]
    first = list(corpus.workloads("R0219", xs))
    second = list(corpus.workloads("R0219", xs))
    assert first[0][1] is xs
    assert len({label for label, _ in first}) == 4
    for (label, values), (other, repeat) in zip(first, second, strict=True):
        assert label == other
        assert values[1].shape == values[0].shape[1:]
        for x, y in zip(values, repeat, strict=True):
            assert x.dtype == np.float32
            np.testing.assert_array_equal(x, y)
