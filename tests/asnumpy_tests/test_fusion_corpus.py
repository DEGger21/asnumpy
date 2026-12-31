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
from types import SimpleNamespace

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


def test_nonfinite_and_wrong_values_classification(corpus):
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


def _replay(corpus, monkeypatch, baseline, candidate, *, corrupt=None):
    x = np.arange(4, dtype="f")
    pools = {"baseline": baseline, "candidate": candidate}
    counts = {"baseline": 0, "candidate": 0}

    def call(pool, func, cpu, *args):
        key, shift = pool
        timed = func is corpus.timed
        n = args[0] if timed else 0
        counts[key] += n + 1
        new = key == "candidate"
        plan = [{"kind": "vector"}] if new else []
        hits = {"fused": counts[key] if new else 0, "fallback": 0 if new else counts[key]}
        value = x + shift
        if timed and new and corrupt == "output":
            value = value[::-1]
        if timed and new and corrupt == "counter":
            hits["fused"] -= 1
        reply = value, corpus.b.fingerprint([x]), plan, hits
        if not timed:
            return reply
        elapsed = 10 if new else 20
        if new and corrupt == "time":
            elapsed = 0
        return [elapsed] * n, reply

    monkeypatch.setattr(corpus, "call", call)
    workers = {key: (key, shift) for key, shift in pools.items()}
    return corpus.evaluate("R0002", "original", [x], lambda y: y, workers, [1, 2], 3, 0)


@pytest.mark.parametrize("corrected", [False, True])
def test_timing_preserves_oracle_status_and_observed_routes(corpus, monkeypatch, corrected):
    row = _replay(corpus, monkeypatch, int(corrected), 0)
    assert row["calls_per_build"] == 18
    assert row["status"] == ("baseline_only" if corrected else "passed")
    assert row["hits"] == {
        "baseline": {"fused": 0, "fallback": 18},
        "candidate": {"fused": 18, "fallback": 0},
    }
    assert row["results"]["baseline"]["components"][0]["bad"] == (4 if corrected else 0)
    assert row["results"]["candidate"]["components"][0]["bad"] == 0
    assert row["diagnostic_ratio" if corrected else "speed"] == 2
    assert ("speed" if corrected else "diagnostic_ratio") not in row
    assert row["ns"]["candidate"] == [[10] * 3] * 4
    for i in range(2):
        cpu, order = row["orders"][i]
        assert row["orders"][i + 2] == (cpu, order[::-1])


@pytest.mark.parametrize(
    "shift, status", [(0, "candidate_failed"), (1, "identical_failure"), (2, "both_failed")]
)
def test_incorrect_candidate_is_never_timed(corpus, monkeypatch, shift, status):
    row = _replay(corpus, monkeypatch, shift, 1)
    assert row["status"] == status
    assert row["calls_per_build"] == 2
    assert not {"speed", "diagnostic_ratio", "orders", "ns"}.intersection(row)


@pytest.mark.parametrize("corruption", ["output", "counter", "time"])
def test_corrupt_timed_block_is_rejected(corpus, monkeypatch, corruption):
    with pytest.raises(ValueError, match="Changed timed|counters|Invalid timing"):
        _replay(corpus, monkeypatch, 1, 0, corrupt=corruption)


def test_worker_observes_last_timed_result_without_an_extra_call(corpus, monkeypatch):
    ticks = iter((0, 30, 40, 44, 50, 56))
    calls = []

    def download():
        calls.append(len(calls))
        return np.array(calls, dtype="f")

    monkeypatch.setattr(corpus, "time", SimpleNamespace(perf_counter_ns=ticks.__next__))
    monkeypatch.setattr(corpus, "os", SimpleNamespace(sched_setaffinity=lambda *_: None))
    monkeypatch.setattr(corpus, "download", download)
    monkeypatch.setattr(corpus, "sync", lambda: 0, raising=False)
    monkeypatch.setattr(corpus, "snapshot", lambda result: result)
    samples, observed = corpus.timed(1, 2)
    assert samples == [4, 6]
    np.testing.assert_array_equal(observed, [0, 1, 2])
    with pytest.raises(ValueError, match="positive"):
        corpus.timed(1, 0)
