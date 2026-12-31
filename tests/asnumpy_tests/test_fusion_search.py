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
from asnumpy import _core, _fusion, _fusion_cost


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.setenv("ASNUMPY_910_STABLE", "1")
    monkeypatch.setenv("ASNUMPY_910_COST", "1")


def _diamond(x, y):
    a = ap.square(x - y)
    return ap.sqrt(a) + ap.exp(ap.negative(a))


def _fork(x, y, z, w, v):
    shared = ap.absolute(x)
    left = (shared * y) + z
    right = (shared * w) + v
    return left / right


def _with_constant(x, y):
    a = ap.mean(ap.absolute((x - y) / x), axis=0, keepdims=True)
    return ap.multiply(a, ap.full((1,), 100, dtype=np.float32))


def _upload(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    return (x - ap.mean(x, axis=0)) / (ap.std(x, axis=0) + 1)


def test_shared_producer_and_boundaries():
    graph = _fusion._capture(_diamond)
    shapes = [(23, 13)] * 2
    baseline = _fusion._schedule(graph, shapes)
    plan = _fusion._schedule(graph, shapes, cost=True)
    assert len(plan) == 1 < len(baseline)
    assert plan[0].ops.count("square") == 1
    graph = _fusion._capture(_fork)
    plan = _fusion._schedule(graph, [(64,)] * 5, cost=True)
    assert len(plan) >= 2
    assert sum(s.ops.count("absolute") for s in plan) == 1
    ready = set(range(5))
    for step in plan:
        assert step.output not in ready and set(step.inputs) <= ready
        assert len(step.inputs) <= 3 and len(step.program) <= 8
        ready.add(step.output)
    assert len(graph.nodes) - 1 in ready


def test_search_limit_reverts_to_greedy(monkeypatch):
    def exhausted(*args):
        raise _fusion._SearchLimit

    graph = _fusion._capture(_fork)
    shapes = [(23, 13)] * 5
    monkeypatch.setattr(_fusion, "_cuts", exhausted)
    assert _fusion._schedule(graph, shapes, cost=True) == _fusion._schedule(graph, shapes)


def test_local_cost_can_keep_one_branch_eager(monkeypatch):
    def branches(x, a, b, y, z):
        return ((x - a) / b) + ap.exp(ap.negative(ap.square(y - z)))

    costs = _fusion_cost.fused_cost

    def slow_broadcast(shape, broadcast, *args):
        return 1e6 if broadcast else costs(shape, broadcast, *args)

    monkeypatch.setattr(_fusion_cost, "fused_cost", slow_broadcast)
    graph = _fusion._capture(branches)
    matrix = (31, 47)
    plan = _fusion._schedule(graph, [matrix, (47,), (47,), matrix, matrix], cost=True)
    assert any(s.program and "exp" in s.ops for s in plan)
    assert any(not s.program and "divide" in s.ops for s in plan)


@pytest.mark.skipif(not hasattr(_core, "_fusion_program"), reason="native fusion disabled")
@pytest.mark.parametrize("fn", [_diamond, _fork, _with_constant])
@pytest.mark.parametrize("n", [13, 65537])
def test_partition_numerics(policy, fn, n):
    rng = np.random.default_rng(46)
    xs = [rng.uniform(0.3, 1, n).astype("f") for _ in range(fn.__code__.co_argcount)]
    args = [ap.ndarray.from_numpy(x) for x in xs]
    compiled = ap.compile(fn)
    out = compiled(*args).to_numpy()
    np.testing.assert_allclose(out, fn(*args).to_numpy(), rtol=5e-5, atol=5e-6)
    assert compiled.fusion_info()["fused"] == 1
    if fn is _with_constant:
        steps = _fusion._schedule(_fusion._capture(fn), [(n,)] * len(xs), cost=True)
        assert [s.reduce for s in steps] == [1, 0]
        assert steps[1].ops == ("multiply",)
        (plan,) = compiled.fusion_plan()
        assert plan["kind"] == "scaled_mean" and plan["groups"] == len(steps)
    for v, x in zip(args, xs, strict=True):
        np.testing.assert_array_equal(v.to_numpy(), x)


@pytest.mark.skipif(not hasattr(_core, "_normalize_host_tile"), reason="native fusion disabled")
@pytest.mark.parametrize("shape", [(2, 1), (4, 4), (17, 23), (181, 57), (256, 256), (512, 128)])
def test_upload_tile(policy, shape):
    rng = np.random.default_rng(29)
    x = np.float32(1e4) + rng.standard_normal(shape, dtype="f") * np.float32(0.01)
    x = x[::-1, ::-1]
    snapshot = x.copy()
    f = ap.compile(_upload)
    d = x.astype("d")
    out = f(x).to_numpy()
    np.testing.assert_allclose(out, (d - d.mean(0)) / (d.std(0) + 1), rtol=5e-5, atol=5e-6)
    assert f.fusion_plan()[0]["kind"] == "stable_column"
    np.testing.assert_array_equal(out, f(ap.ndarray.from_numpy(x)).to_numpy())
    np.testing.assert_array_equal(x, snapshot)


@pytest.mark.skipif(not hasattr(_core, "_normalize_host_tile"), reason="native fusion disabled")
def test_host_guards_and_device_failure(policy, monkeypatch):
    x = np.ones((4, 4), dtype="f")
    for a in (x.astype("d"), x.reshape(-1), x[:1], np.ones((129, 1), dtype="f")):
        assert _core._normalize_host_tile(a, 1, 128, 8) is None
    assert _core._normalize_host_tile(x, 2, 128, 8) is None
    calls = []

    def reject(*args):
        calls.append(1)
        raise RuntimeError("host launch failed")

    monkeypatch.setattr(_core, "_normalize_host_tile", reject)
    compiled = ap.compile(_upload)
    with pytest.raises(RuntimeError, match="host launch failed"):
        compiled(x)
    assert calls == [1] and compiled.fusion_info() == {"fused": 0, "fallback": 0}


def _pricing(x, y, z, w, u):
    return x * ap.exp(w + u * z) + y


def _pair(x, a, b):
    return (x - a) / b


def test_layout_key_tracks_singletons_and_aligned_axes():
    key = _fusion._layout_key
    assert key([(8, 8), (8,), (1, 8)]) == key([(73, 19), (19,), (1, 19)])
    assert key([(8, 8), (1, 8)]) != key([(8, 8), (8,)])
    assert key([(3, 8), (8,)]) != key([(3, 8), (4,)])
    assert key([(1, 8), (8,)]) != key([(3, 8), (8,)])
    assert key([(3, 8), (3, 1)]) != key([(3, 8), (1, 8)])


def test_repeated_layout_reprices_and_packs_only_winners(monkeypatch):
    g = _fusion._capture(_pricing)
    cache = _fusion._template_cache(g)
    calls = []
    pack = _fusion._pack

    def record(*args):
        calls.append(1)
        return pack(*args)

    monkeypatch.setattr(_fusion, "_pack", record)
    plans = []
    for r, c in ((8, 8), (16384, 4), (31, 17)):
        shapes = ((r, c), (c,), (r, c), (c,), (c,))
        plans.append(_fusion._schedule(g, shapes, cost=True, templates=cache))
    assert len(calls) == sum(bool(step.program) for plan in plans for step in plan)
    assert cache.cache_info().hits == 2 and cache.cache_info().misses == 1
    assert plans[0] != plans[1]
    assert plans[0] == plans[2]


def test_reuse_checks_real_shape_bounds_and_keeps_exact_policy():
    g = _fusion._capture(_pair)
    cache = _fusion._template_cache(g)
    for rows in (15, 32768, 21):
        shapes = [(rows, 8), (1, 8), (1, 8)]
        actual = _fusion._schedule(g, shapes, cost=True, templates=cache)
        assert actual == _fusion._schedule(g, shapes, cost=True)
        assert bool(actual) == (rows != 32768)
    before = cache.cache_info()
    for shapes in (
        [(3, 8), (4,), (1, 8)],
        [(16385, 1), (1, 16385), (1, 16385)],
    ):
        with pytest.raises(ValueError):
            _fusion._schedule(g, shapes, cost=True, templates=cache)
    assert cache.cache_info() == before
    for rank in range(1, 12):
        shapes = [(3,) * rank] * 3
        assert _fusion._schedule(g, shapes, cost=True, templates=cache) == _fusion._schedule(
            g, shapes, cost=True
        )
    assert cache.cache_info().currsize == cache.cache_info().maxsize == 8


@pytest.mark.parametrize("shape", [(19,), (1, 9), (3777, 1025), (2817, 257), (77, 2049)])
def test_cut_cost_matches_original_features(shape):
    for broadcast in (False, True):
        for ops in (("multiply", "exp", "exp"), ("subtract", "divide"), ("square", "sqrt")):
            if broadcast and len(shape) == 2:
                terms = _fusion_cost.broadcast_features(shape, 3, ops, 1, True)
                weights = _fusion_cost.BROADCAST_WEIGHTS[1]
            else:
                terms = _fusion_cost.vector_features(shape, broadcast, 3, ops, 0, True)
                weights = _fusion_cost.WEIGHTS["vector"]
            expected = sum(x * y for x, y in zip(terms, weights, strict=True))
            assert (
                _fusion_cost.fused_cost(shape, broadcast, 3, len(ops), ops.count("exp"), 0, 1)
                == expected
            )


@pytest.mark.skipif(not hasattr(_core, "_fusion_program"), reason="native fusion disabled")
def test_exact_hits_layout_hits_and_fallback_are_separate(policy):
    f = ap.compile(_pricing)
    other = ap.compile(_pricing)
    rng = np.random.default_rng(76)
    for r, c in ((8, 8), (8, 8), (16384, 4), (31, 17), (8, 8)):
        xs = [
            rng.uniform(0.1, 0.9, shape).astype("f") for shape in ((r, c), (c,), (r, c), (c,), (c,))
        ]
        x, y, z, w, u = xs
        output = f(*map(ap.ndarray.from_numpy, xs)).to_numpy()
        np.testing.assert_allclose(output, x * np.exp(w + u * z) + y, rtol=5e-5, atol=5e-6)
    assert (f.cache_info().hits, f.cache_info().misses) == (2, 3)
    info = f.template_cache_info()
    assert (info.hits, info.misses) == (2, 1)
    assert other.template_cache_info().currsize == 0
    f(*[ap.ndarray.from_numpy(x.astype("e")) for x in xs])
    assert not f.fusion_plan() and f.template_cache_info() == info


@pytest.mark.skipif(not hasattr(_core, "_split_normalize"), reason="native fusion disabled")
def test_column_tiling_is_shape_specific(policy):
    f = ap.compile(_upload)
    for shape in ((8, 8), (2048, 8), (17, 13)):
        x = np.random.default_rng(116).standard_normal(shape, dtype="f")
        y = f(x).to_numpy()
        np.testing.assert_allclose(y, (x - x.mean(0)) / (x.std(0) + 1), rtol=5e-5, atol=5e-6)
        assert (f.fusion_plan()[0]["partials"] > 1) == (shape[0] > 512)
    assert f.template_cache_info().currsize == 0
