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

import gc
import linecache
import types
import weakref

import numpy as np
import pytest

import asnumpy as ap
from asnumpy import _fusion

_SOURCE = """def forward(x):
    if isinstance(x, np.ndarray):
        x = ap.ndarray.from_numpy(x)
    return ap.square(ap.negative(x))
"""
_FILE = "<fusion-capture>"


def _make(monkeypatch, text=_SOURCE, filename=_FILE):
    monkeypatch.setitem(
        linecache.cache, filename, (len(text), None, text.splitlines(True), filename)
    )
    namespace = {"ap": ap, "np": np}
    exec(compile(text, filename, "exec", dont_inherit=True), namespace)
    return namespace["forward"]


@pytest.fixture(autouse=True)
def empty_cache():
    _fusion._capture_code.cache_clear()
    yield
    _fusion._capture_code.cache_clear()


def test_generated_source_reuse(monkeypatch):
    text = "def build_inputs():\n    return ()\n\n" + _SOURCE
    fn = _make(monkeypatch, text)
    graph = _fusion._capture(fn)
    assert graph.upload and [n.op for n in graph.nodes] == ["arg", "negative", "square"]
    first = ap.compile(fn)
    again = ap.compile(fn)
    assert _fusion._capture_code.cache_info().hits == 2
    x = np.arange(31, dtype="f")
    np.testing.assert_array_equal(first(x).to_numpy(), x**2)
    assert first is not again and again.fusion_info() == {"fallback": 0, "fused": 0}
    assert again.cache_info().currsize == again.template_cache_info().currsize == 0
    assert again.fusion_plan() == []


@pytest.mark.parametrize("padding", [0, 129])
def test_invalidated_source_and_new_code(monkeypatch, padding):
    source = _SOURCE + "# padding\n" * padding
    first = _make(monkeypatch, source)
    second = _make(monkeypatch, source.replace("square", "absolute"))
    # The same virtual filename now describes another function.
    assert _fusion._capture(first) is None
    assert _fusion._capture(second).nodes[-1].op == "absolute"
    _make(monkeypatch)
    assert _fusion._capture(first).nodes[-1].op == "square"
    wrapper = ap.compile(first)
    first.__code__ = second.__code__
    x = np.arange(-3, 4, dtype="f")
    np.testing.assert_array_equal(wrapper(x).to_numpy(), np.abs(x))
    assert wrapper.fusion_info() == {"fused": 0, "fallback": 1}


def test_unavailable_source_is_retryable(monkeypatch):
    fn = _make(monkeypatch)
    entry = linecache.cache.pop(_FILE)
    assert _fusion._capture(fn) is None
    linecache.cache[_FILE] = entry
    assert _fusion._capture(fn).upload


def test_cache_never_captures_globals(monkeypatch):
    fn = _make(monkeypatch)
    graph = _fusion._capture(fn)
    scope = {"ap": ap, "np": np, "isinstance": lambda *_: True}
    another = types.FunctionType(fn.__code__, scope)
    assert _fusion._capture(another) is graph
    wrapper = ap.compile(another)
    wrapper(np.ones(8, dtype="f"))
    assert wrapper.fusion_info() == {"fused": 0, "fallback": 1}
    ref = weakref.ref(another)
    del wrapper, another
    gc.collect()
    assert ref() is None


@pytest.mark.parametrize(
    "old,new",
    [
        ("isinstance(x,", "isinstance(y,"),
        ("np.ndarray", "other.ndarray"),
        ("np.ndarray)", "np.ndarray, check=True)"),
        ("from_numpy(x)", "from_numpy(x, copy=True)"),
        ("x = ap.ndarray", "y = ap.ndarray"),
        ("from_numpy(x)", "from_numpy(y)"),
        ("from_numpy(x)", "from_numpy(x)\n    else:\n        log(x)"),
        ("from_numpy(x)", "from_numpy(x)\n        log(x)"),
        ("def forward(x)", "def forward(x=None)"),
    ],
)
def test_only_exact_upload_guards(monkeypatch, old, new):
    fn = _make(monkeypatch, _SOURCE.replace(old, new))
    assert _fusion._capture(fn) is None


def test_cache_bound(monkeypatch):
    for i in range(130):
        fn = _make(monkeypatch, filename=f"<capture-{i}>")
        assert _fusion._capture(fn).upload
    info = _fusion._capture_code.cache_info()
    assert info.maxsize == info.currsize == 128


def test_changed_source_file(tmp_path):
    path = tmp_path / "generated.py"
    namespace = {"ap": ap, "np": np}
    exec(compile(_SOURCE, str(path), "exec", dont_inherit=True), namespace)
    path.write_text(_SOURCE.replace("square", "absolute"))
    assert _fusion._capture(namespace["forward"]) is None
    path.write_text(_SOURCE)
    assert _fusion._capture(namespace["forward"]).nodes[-1].op == "square"
