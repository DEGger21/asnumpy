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
from asnumpy import _fusion


def _gaussian(x, y):
    half = ap.full((1,), 0.5, dtype=np.float32)
    return ap.exp(ap.negative(ap.square((x - y) / half)) * half)


def _rms(x, y):
    one = ap.full((1,), 1, dtype=np.float32)
    return ap.sqrt(ap.mean(ap.square(one - y / x), axis=0, keepdims=True))


@pytest.mark.parametrize(
    "fn, shapes",
    [
        (_gaussian, ((16,), (16,))),
        (_gaussian, ((3, 7), (7,))),
        (_rms, ((31,), (31,))),
    ],
)
def test_linear_plan_packs_once_and_reuses(monkeypatch, fn, shapes):
    graph = _fusion._capture(fn)
    expected = _fusion._greedy(graph, _fusion._shapes(graph, shapes))
    assert len(expected) == 1 and expected[0].program
    calls = []
    pack = _fusion._pack

    def count(*args):
        calls.append(1)
        return pack(*args)

    monkeypatch.setattr(_fusion, "_pack", count)
    cache = _fusion._template_cache(graph)
    for size in (1, 2):
        layout = tuple(tuple(n * size for n in shape) for shape in shapes)
        assert _fusion._schedule(graph, layout, cost=True, templates=cache) == expected
    assert len(calls) == cache.cache_info().hits == cache.cache_info().misses == 1


def _shared(x):
    y = ap.square(x)
    return y + y


def _branch(x, y):
    return ap.square(x) + ap.absolute(y)


@pytest.mark.parametrize(
    "fn, shapes",
    [
        (_shared, ((31,),)),
        (_branch, ((31,), (31,))),
        (_rms, ((3, 7), (3, 7))),
        (_gaussian, ((3, 1), (1, 7))),
    ],
)
def test_other_graphs_keep_greedy_and_partition_search(fn, shapes):
    graph = _fusion._capture(fn)
    concrete = _fusion._shapes(graph, shapes)
    assert _fusion._linear_step(graph, concrete) is None
    plan = _fusion._vector_template(graph, concrete)
    if fn is _branch:
        assert plan == _fusion._greedy(graph, concrete)
    else:
        assert isinstance(plan, _fusion._Choices)
