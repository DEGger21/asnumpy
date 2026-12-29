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


import ast
import builtins
import functools
import inspect
import textwrap

import numpy as np

import asnumpy as ap

from . import _core
from .math import add, divide, multiply, subtract
from .utils import ndarray

# ABI order in csrc/fusion/elementwise.asc. Each pair is (inner, outer).
_PAIRS = (("multiply", "add"), ("subtract", "divide"))
_OPS = {"add": add, "multiply": multiply, "subtract": subtract, "divide": divide}


def _tree(statements):
    return [ast.dump(stmt) for stmt in statements]


def _match(fn):
    """Admit only two pure calls, optionally preceded by NumPilot's exact upload guards."""
    if not inspect.isfunction(fn) or fn.__closure__ or hasattr(fn, "__wrapped__"):
        return None
    try:
        nodes = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
    except (OSError, TypeError, SyntaxError):
        return None
    if len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef):
        return None
    node = nodes[0]
    args = node.args
    if (
        args.posonlyargs
        or args.vararg
        or args.kwarg
        or args.kwonlyargs
        or args.defaults
        or len(args.args) != 3
        or node.name != fn.__name__
    ):
        return None
    names = [arg.arg for arg in args.args]
    if set(names) & {"np", "ap", "isinstance"}:
        return None
    x, a, b = names
    body = node.body
    upload = isinstance(body[0], ast.If)
    if upload:
        guards = "".join(
            f"if isinstance({n}, np.ndarray):\n    {n} = ap.ndarray.from_numpy({n})\n"
            for n in names
        )
        if _tree(body[:3]) != _tree(ast.parse(guards).body):
            return None
        body = body[3:]

    # Compare syntax only. Never evaluate a user-provided expression while matching.
    temp = None
    if len(body) == 2 and isinstance(body[0], ast.Assign):
        targets = body[0].targets
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return None
        temp = targets[0].id
        if temp in (*names, "ap", "np", "isinstance"):
            return None
    for mode, (inner, outer) in enumerate(_PAIRS):
        first = f"ap.{inner}({x}, {a})"
        prefix = f"{temp} = {first}\n" if temp else ""
        expected = f"{prefix}return ap.{outer}({temp or first}, {b})"
        if _tree(body) == _tree(ast.parse(expected).body):
            return mode, upload
    return None


def _bindings_match(fn, mode, upload):
    scope = fn.__globals__
    if scope.get("ap") is not ap or any(
        getattr(ap, op, None) is not _OPS[op] for op in _PAIRS[mode]
    ):
        return False
    if upload:
        check = scope.get("isinstance", fn.__builtins__.get("isinstance"))
        return scope.get("np") is np and check is builtins.isinstance and ap.ndarray is ndarray
    return True


def compile(fn):
    """Specialize a small AsNumpy function for optional Ascend C fusion.

    Pass the migrated forward function, or use as a decorator. Unsupported
    calls execute the original function. See docs/numpilot-fusion.md.
    """
    if not callable(fn):
        raise TypeError("compile expects a function")
    plan = _match(fn)
    code = getattr(fn, "__code__", None)
    counters = {"fused": 0, "fallback": 0}

    @functools.wraps(fn)
    def run(*args, **kwargs):
        launch = getattr(_core, "_fused_pair", None)
        if (
            plan is not None
            and launch is not None
            and not kwargs
            and len(args) == 3
            and fn.__code__ is code
            and _bindings_match(fn, *plan)
        ):
            mode, upload = plan
            if all(
                (type(v) is ndarray or (upload and type(v) is np.ndarray))
                and v.dtype == np.float32
                and v.shape == args[0].shape
                and v.ndim > 0
                and 0 not in v.shape
                for v in args
            ):
                if upload:
                    args = tuple(
                        ndarray.from_numpy(v) if type(v) is np.ndarray else v for v in args
                    )
                raw = launch(*args, mode)
                if raw is not None:
                    counters["fused"] += 1
                    return ndarray(raw)
        counters["fallback"] += 1
        return fn(*args, **kwargs)

    run.fusion_info = counters.copy
    return run
