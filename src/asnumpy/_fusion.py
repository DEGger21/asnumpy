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
import math
import os
import textwrap
from collections import Counter
from typing import NamedTuple

import numpy as np

import asnumpy as ap

from . import _core, _fusion_cost
from .array import full
from .math import absolute, add, divide, exp, multiply, negative, sqrt, square, subtract
from .statistics import mean, std
from .utils import ndarray

# Opcode order is shared with Evaluate in csrc/fusion/elementwise.asc.
_VECTOR = ("add", "subtract", "multiply", "divide", "absolute", "square", "sqrt", "negative", "exp")
_OPS = dict(
    zip(
        (*_VECTOR, "mean", "full", "std"),
        (add, subtract, multiply, divide, absolute, square, sqrt, negative, exp, mean, full, std),
        strict=True,
    )
)
_UPLOAD = ndarray.from_numpy
_BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}


class _Node(NamedTuple):
    op: str
    args: tuple
    attr: tuple = ()


class _Graph(NamedTuple):
    arity: int
    upload: bool
    nodes: tuple


def _dump(stmts):
    return [ast.dump(stmt) for stmt in stmts]


def _lower(expr, names, nodes):
    if isinstance(expr, ast.Name) and expr.id in names:
        return names[expr.id]
    # Stay within the pure, fixed-arity AsNumpy subset. Never run user code to trace.
    if isinstance(expr, ast.BinOp) and type(expr.op) in _BINARY:
        op, inputs = _BINARY[type(expr.op)], [expr.left, expr.right]
        if (
            op == "add"
            and isinstance(expr.right, ast.Constant)
            and type(expr.right.value) is int
            and expr.right.value == 1
        ):
            left = _lower(expr.left, names, nodes)
            unit = nodes.setdefault(_Node("unit", ()), len(nodes))
            return nodes.setdefault(_Node("add", (left, unit)), len(nodes))
    elif (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == "ap"
    ):
        op, inputs = expr.func.attr, expr.args
    else:
        raise ValueError
    attrs = ()
    if op == "full":
        if (
            len(inputs) != 2
            or len(expr.keywords) != 1
            or expr.keywords[0].arg != "dtype"
            or ast.unparse(expr.keywords[0].value) != "np.float32"
        ):
            raise ValueError
        shape = ast.literal_eval(inputs[0])
        value = ast.literal_eval(inputs[1])
        if (
            not isinstance(shape, tuple)
            or not 1 <= len(shape) <= 2
            or any(type(v) is not int or v != 1 for v in shape)
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or abs(value) > 3.40282346e38
        ):
            raise ValueError
        attrs = (shape, float(value).hex())
        inputs = []
    elif op in ("mean", "std"):
        if len(inputs) != 1 or [k.arg for k in expr.keywords] not in (
            ["axis"],
            ["axis", "keepdims"],
        ):
            raise ValueError
        axis = ast.literal_eval(expr.keywords[0].value)
        keep = len(expr.keywords) == 2 and ast.literal_eval(expr.keywords[1].value)
        if type(axis) is not int or axis != 0 or type(keep) is not bool:
            raise ValueError
        if not keep:
            attrs = (False,)
    elif (
        op not in _VECTOR
        or len(inputs) != (2 if op in _VECTOR[:4] else 1)
        or getattr(expr, "keywords", [])
    ):
        raise ValueError
    node = _Node(op, tuple(_lower(x, names, nodes) for x in inputs), attrs)
    return nodes.setdefault(node, len(nodes))


def _capture(fn):
    if not inspect.isfunction(fn) or fn.__closure__ or hasattr(fn, "__wrapped__"):
        return None
    try:
        (node,) = ast.parse(textwrap.dedent(inspect.getsource(fn))).body
        if not isinstance(node, ast.FunctionDef) or node.name != fn.__name__:
            return None
        args = node.args
        if (
            args.posonlyargs
            or args.vararg
            or args.kwarg
            or args.kwonlyargs
            or args.defaults
            or not 1 <= len(args.args) <= 8
        ):
            return None
        names = {arg.arg: i for i, arg in enumerate(args.args)}
        reserved = {"ap", "np", "isinstance"}
        if reserved.intersection(names):
            return None
        arity = len(names)
        body = node.body
        if ast.get_docstring(node) is not None:
            body = body[1:]
        upload = bool(body and isinstance(body[0], ast.If))
        if upload:
            guards = "".join(
                f"if isinstance({n}, np.ndarray):\n    {n} = ap.ndarray.from_numpy({n})\n"
                for n in names
            )
            if _dump(body[:arity]) != _dump(ast.parse(guards).body):
                return None
            body = body[arity:]
        if not body or not isinstance(body[-1], ast.Return):
            return None
        nodes = {_Node("arg", (), (i,)): i for i in range(arity)}
        for stmt in body[:-1]:
            if (
                not isinstance(stmt, ast.Assign)
                or len(stmt.targets) != 1
                or not isinstance(stmt.targets[0], ast.Name)
            ):
                return None
            name = stmt.targets[0].id
            if name in reserved or name in names:
                return None
            names[name] = _lower(stmt.value, names, nodes)
        root = _lower(body[-1].value, names, nodes)
        graph = tuple(nodes)
        used = {root}
        for i in reversed(range(len(graph))):
            if i in used:
                used.update(graph[i].args)
        if len(used) != len(graph) or len(graph) > 256:
            return None
        return _Graph(arity, upload, graph)
    except (OSError, TypeError, SyntaxError, ValueError, OverflowError, RecursionError):
        return None


class _Step(NamedTuple):
    output: int
    inputs: tuple
    ops: tuple
    program: tuple = ()
    constants: tuple = ()
    reduce: int = 0
    column_offset: int | None = None
    tiling: tuple = ()


def _shapes(graph, inputs):
    shapes = list(inputs)
    for op, args, attrs in graph.nodes[graph.arity :]:
        if op == "full":
            shape = attrs[0]
        elif op == "mean":
            shape = (1, *shapes[args[0]][1:])
        elif len(args) == 1 or shapes[args[0]] == shapes[args[1]]:
            shape = shapes[args[0]]
        else:
            shape = np.broadcast_shapes(*(shapes[i] for i in args))
        if math.prod(shape) > 1 << 28:
            raise ValueError
        shapes.append(shape)
    return shapes


def _pack(nodes, shapes, group, reduce):
    """Reject a group if its live inputs or their layouts exceed the vector ABI."""
    order = sorted(group)
    leaves = sorted({a for i in order for a in nodes[i].args if a not in group})
    const = [i for i in leaves if nodes[i].op == "full"]
    arrays = [i for i in leaves if i not in const]
    if not arrays or len(arrays) > 3 or len(const) > 3 or len(order) > 8:
        return None
    shape = shapes[order[-1]]
    arrays.sort(key=lambda i: shapes[i] != shape)
    if shapes[arrays[0]] != shape or (reduce and len(shape) != 1):
        return None
    for i in arrays[1:]:
        if shapes[i] != shape and not (
            len(shape) == 2 and shapes[i] in ((shape[1],), (1, shape[1]))
        ):
            return None
    reg = {k: i for i, k in enumerate(arrays)}
    reg.update({k: i + 3 for i, k in enumerate(const)})
    code = []
    for i in order:
        args = nodes[i].args
        code.append(_VECTOR.index(nodes[i].op) | reg[args[0]] << 4 | reg[args[-1]] << 8)
        reg[i] = 5 + len(code)
    return tuple(arrays), tuple(code), tuple(float.fromhex(nodes[i].attr[1]) for i in const)


def _column_pattern(graph):
    """Match either x.std or NumPilot's two-pass expansion, including the shared producer."""
    nodes = graph.nodes
    root = nodes[-1]
    if graph.arity != 1 or root.op != "divide":
        return None
    center, scale = root.args
    numerator = nodes[center]
    if numerator.op != "subtract" or numerator.args[0] != 0:
        return None
    mu = nodes[numerator.args[1]]
    if mu.op != "mean" or mu.args != (0,):
        return None
    offset = 0
    if nodes[scale].op == "add":
        scale, coeff = nodes[scale].args
        if nodes[coeff] not in (
            _Node("unit", ()),
            _Node("full", (), ((1, 1), float(1).hex())),
        ):
            return None
        offset = 1
    if nodes[scale] == _Node("std", (0,), mu.attr):
        return offset
    if nodes[scale].op != "sqrt":
        return None
    variance = nodes[nodes[scale].args[0]]
    if variance.op != "mean" or variance.attr != mu.attr:
        return None
    if nodes[variance.args[0]] != _Node("square", (center,)):
        return None
    return offset


def _prefer_columns(shape):
    """Only admit the bounded 910 layouts with a verified FP32 reduction order."""
    return len(shape) == 2 and hasattr(_core, "_column_layout") and _core._column_layout(*shape)


def _cuts(nodes, shapes, users, root, budget):
    """Enumerate consumer-closed tiles. An external user forces materialization."""
    op, args, _ = nodes[root]
    yield _Step(root, args, (op,))
    last = root
    suffix = ()
    if op == "sqrt" and nodes[args[0]].op == "mean" and users[args[0]] == {root}:
        last = args[0]
        suffix = ("sqrt",)
    if nodes[last].op == "mean":
        src = nodes[last].args[0]
        if len(shapes[src]) != 1 or users[src] != {last}:
            return
        suffix = ("mean", *suffix)
        last = src
    if nodes[last].op not in _VECTOR:
        return
    seen = set()
    todo = [frozenset((last,))]
    while todo:
        group = todo.pop()
        if group in seen:
            continue
        seen.add(group)
        budget[0] -= 1
        if budget[0] < 0:
            raise _SearchLimit
        packed = _pack(nodes, shapes, group, len(suffix))
        if packed:
            leaves, code, coeff = packed
            # A folded full() avoids its own launch even for a single vector op.
            if len(group) + len(suffix) + len(coeff) > 1 + bool(suffix):
                ops = tuple(nodes[i].op for i in sorted(group)) + suffix
                yield _Step(root, leaves, ops, code, coeff, len(suffix))
        if len(group) == 8:
            continue
        # An intermediate cut can exceed three inputs even when the completed
        # group fits. Do not prune it until all internal edges are considered.
        frontier = {a for i in group for a in nodes[i].args if a not in group}
        for i in sorted(frontier):
            if nodes[i].op in _VECTOR and users[i] <= group:
                todo.append(group | {i})


class _SearchLimit(Exception):
    """Bound compile time on unusually wide expression DAGs."""


def _graph_schedule(graph, shapes):
    """Minimize estimated total time over a bounded DAG of pending outputs."""
    nodes = graph.nodes
    users = [set() for _ in nodes]
    for i, node in enumerate(nodes):
        for a in node.args:
            users[a].add(i)

    budget = [2048]

    def estimate(step):
        if not step.program:
            # Amortize eager setup over a pair, not once per node. A full()
            # constant is materialized only if a consumer needs it as an array.
            op = step.ops[0]
            if op == "full":
                return _fusion_cost.predict("eager", (1, 0, 0, 0, 0, 0, 0)) / 2
            shape = shapes[step.inputs[0]] if op == "mean" else shapes[step.output]
            broadcast = any(shapes[i] != shape for i in step.inputs)
            return (
                _fusion_cost.vector_costs(
                    shape, broadcast, len(step.inputs), (op, op), int(op == "mean")
                )[0]
                / 2
            )
        shape = shapes[step.inputs[0]]
        broadcast = any(shapes[i] != shape for i in step.inputs[1:])
        return _fusion_cost.vector_costs(
            shape, broadcast, len(step.inputs), step.ops, step.reduce, len(step.constants)
        )[1]

    @functools.cache
    def options(root):
        return tuple((s, estimate(s)) for s in _cuts(nodes, shapes, users, root, budget))

    @functools.cache
    def solve(pending):
        if not pending:
            return 0.0, ()
        # The largest node is topologically last. Other consumers of a shared
        # input are always solved before that input, so it is paid for once.
        root = max(pending)
        rest = pending - {root}
        best = math.inf, ()
        for step, cost in options(root):
            budget[0] -= 1
            if budget[0] < 0:
                raise _SearchLimit
            required = rest.union(i for i in step.inputs if i >= graph.arity)
            prefix_cost, prefix = solve(required)
            total = prefix_cost + cost
            if (total, len(prefix) + 1) < (best[0], len(best[1])):
                best = total, (*prefix, step)
        return best

    try:
        _, chosen = solve(frozenset((len(nodes) - 1,)))
        return chosen if any(s.program for s in chosen) else ()
    finally:
        options.cache_clear()
        solve.cache_clear()


def _schedule(graph, inputs, stable=False, cost=False):
    """Grow groups backwards from consumers. Materialize shared producers exactly once."""
    nodes = graph.nodes
    offset = _column_pattern(graph)
    if stable and offset is not None and len(inputs[0]) == 2 and hasattr(_core, "_split_workspace"):
        r, c = inputs[0]
        if not (2 <= r <= 65536 and 1 <= c <= 4096):
            return ()
        if cost:
            choice = _fusion_cost.select_tile(r, c)
            if choice is None:
                return ()
            _, h, w = choice
        else:
            h, w = (512, 8) if r <= 512 else (256, 64)
        if not _core._split_workspace(r, c, h, w):
            return ()
        ops = tuple(n.op for n in nodes[1:] if n.op not in ("unit", "full"))
        tile = (h, w, (r + h - 1) // h)
        return (_Step(len(nodes) - 1, (0,), ops, column_offset=offset, tiling=tile),)
    if offset is not None and _prefer_columns(inputs[0]):
        ops = tuple(n.op for n in nodes[1:] if n.op not in ("unit", "full"))
        return (_Step(len(nodes) - 1, (0,), ops, column_offset=offset),)
    # Calibration for the expanded two-pass formula only. On tall, narrow
    # matrices the repeated row copies cost more than the saved launches.
    if offset == 1 and len(inputs[0]) == 2 and any(n.op == "full" for n in nodes):
        rows, cols = inputs[0]
        if 12288 <= rows <= 32768 and cols in (4, 8, 16, 32, 64):
            return ()
    # New syntax must never leak into the original vector planner.
    if any(n.op in ("std", "unit") or (n.op == "mean" and n.attr) for n in nodes):
        return ()
    shapes = _shapes(graph, inputs)
    users = Counter(a for node in nodes for a in node.args)
    steps = []
    emitted = set(range(graph.arity))

    def visit(root):
        if root in emitted:
            return
        op, args, _ = nodes[root]
        last = root
        suffix = ()
        reduction = 0
        if op == "sqrt" and users[args[0]] == 1 and nodes[args[0]].op == "mean":
            last = args[0]
            suffix = ("sqrt",)
        if nodes[last].op == "mean":
            src = nodes[last].args[0]
            if len(shapes[src]) == 1 and users[src] == 1:
                reduction = 2 if suffix else 1
                suffix = ("mean", *suffix)
                last = src
            else:
                last = root
                suffix = ()
        group = set()
        packed = None
        pending = [last]
        while pending and len(group) < 8:
            i = pending.pop()
            if nodes[i].op not in _VECTOR or (i != last and users[i] > 1):
                continue
            candidate = _pack(nodes, shapes, group | {i}, reduction)
            if candidate is not None:
                group.add(i)
                packed = candidate
                pending.extend(nodes[i].args)
        # One vector launch, plus a second stage for a reduction. Only fuse
        # when the group removes at least one dispatch.
        if packed and len(group) + len(suffix) > 1 + bool(reduction):
            leaves, code, coeff = packed
            step = _Step(
                root,
                leaves,
                tuple(nodes[i].op for i in sorted(group)) + suffix,
                code,
                coeff,
                reduction,
            )
        else:
            step = _Step(root, args, (op,))
        for i in step.inputs:
            visit(i)
        steps.append(step)
        emitted.add(root)

    visit(len(nodes) - 1)
    if cost and len(steps) == 1 and steps[0].program:
        # A complete group can be compared to eager without a partition search.
        step = steps[0]
        layout = shapes[step.inputs[0]]
        broadcast = any(shapes[i] != layout for i in step.inputs[1:])
        choice = _fusion_cost.vector_choice(
            layout, broadcast, len(step.inputs), step.ops, step.reduce, len(step.constants)
        )
        if choice == "eager":
            return ()
    elif cost and 1 < len(steps) and len(nodes) <= 48:
        try:
            return _graph_schedule(graph, shapes)
        except _SearchLimit:
            pass  # Keep the validated greedy plan if the search is too wide.
    return tuple(steps) if any(step.program for step in steps) else ()


def _execute(graph, steps, inputs):
    values = list(inputs) + [None] * (len(graph.nodes) - len(inputs))
    for step in steps:
        args = tuple(values[i] for i in step.inputs)
        if step.column_offset is not None:
            if step.tiling:
                raw = _core._split_normalize(args[0], step.column_offset, *step.tiling[:2])
            else:
                raw = _core._column_normalize(args[0], step.column_offset)
            if raw is None:
                raise RuntimeError("device rejected a scheduled column reduction")
            value = ndarray(raw)
        elif step.program:
            # Keep the original pair ABI as a fast path for common two-op calls.
            if step.program in ((0x102, 0x260), (0x101, 0x263)) and not step.reduce:
                raw = _core._fused_pair(*args, int(step.program[0] == 0x101))
            else:
                arrays = args + (args[0],) * (3 - len(args))
                raw = _core._fusion_program(*arrays, step.program, step.constants, step.reduce)
            if raw is None:
                raise RuntimeError("device rejected a scheduled AsNumpy fusion group")
            value = ndarray(raw)
        elif step.ops == ("mean",):
            value = mean(*args, axis=0, keepdims=True)
        elif step.ops == ("full",):
            shape, scalar = graph.nodes[step.output].attr
            value = full(shape, float.fromhex(scalar), dtype=np.float32)
        else:
            value = _OPS[step.ops[0]](*args)
        values[step.output] = value
    return values[-1]


def compile(fn):
    """Compile a pure AsNumpy function into shape-specialized NPU groups.

    Accepts NumPilot input guards, single-assignment expressions and a single
    array return. Unsupported calls stay eager. See docs/numpilot-fusion.md.
    """
    if not callable(fn):
        raise TypeError("compile expects a function")
    # Freeze policy at the compiler boundary. The default retains legacy
    # FP32 behavior; the experiment explicitly opts in to stable centering.
    stable = os.environ.get("ASNUMPY_910_STABLE") == "1"
    cost = os.environ.get("ASNUMPY_910_COST") == "1"
    graph = _capture(fn)
    code = getattr(fn, "__code__", None)
    ops = {node.op for node in graph.nodes if node.op not in ("arg", "unit")} if graph else set()
    counters = {"fused": 0, "fallback": 0}
    latest = ()

    @functools.lru_cache(maxsize=64)
    def plan(shapes):
        try:
            return _schedule(graph, shapes, stable=stable, cost=cost)
        except ValueError:
            return ()

    def compatible(args):
        if len(args) != graph.arity or fn.__code__ is not code:
            return False
        scope = fn.__globals__
        if scope.get("ap") is not ap or any(getattr(ap, op, None) is not _OPS[op] for op in ops):
            return False
        if graph.upload or "full" in ops:
            if scope.get("np") is not np or ap.ndarray is not ndarray:
                return False
        if (
            graph.upload
            and scope.get("isinstance", fn.__builtins__.get("isinstance"))
            is not builtins.isinstance
        ):
            return False
        return all(
            (type(v) is ndarray or (graph.upload and type(v) is np.ndarray))
            and v.dtype == np.float32
            and v.ndim > 0
            and 0 not in v.shape
            and math.prod(v.shape) <= 1 << 28
            for v in args
        )

    @functools.wraps(fn)
    def run(*args, **kwargs):
        nonlocal latest
        latest = ()
        if graph and not kwargs and hasattr(_core, "_fused_pair") and compatible(args):
            steps = plan(tuple(v.shape for v in args))
            if steps:
                single = steps[0]
                if (
                    graph.upload
                    and single.tiling
                    and single.tiling[2] == 1
                    and type(args[0]) is np.ndarray
                    and ndarray.from_numpy == _UPLOAD
                    and hasattr(_core, "_normalize_host_tile")
                ):
                    raw = _core._normalize_host_tile(
                        args[0], single.column_offset, *single.tiling[:2]
                    )
                    if raw is not None:
                        result = ndarray(raw)
                        latest = steps
                        counters["fused"] += 1
                        return result
                if graph.upload:
                    args = tuple(
                        ndarray.from_numpy(v) if type(v) is np.ndarray else v for v in args
                    )
                if all(_core._fusion_supported(v) for v in args):
                    result = _execute(graph, steps, args)
                    latest = steps
                    counters["fused"] += 1
                    return result
        counters["fallback"] += 1
        return fn(*args, **kwargs)

    def describe():
        result = []
        for s in latest:
            if s.tiling:
                kind = "split_normalize" if s.tiling[2] > 1 else "stable_column"
            elif s.column_offset is not None:
                kind = "column_normalize"
            else:
                kind = "map_reduce" if s.reduce else "vector" if s.program else "eager"
            item = {"output": s.output, "inputs": s.inputs, "ops": s.ops, "kind": kind}
            if s.tiling:
                item.update(tile=s.tiling[:2], partials=s.tiling[2])
            result.append(item)
        return result

    run.fusion_info = counters.copy
    run.fusion_plan = describe
    run.cache_info = plan.cache_info
    return run
