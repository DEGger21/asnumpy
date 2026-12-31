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
import linecache
import math
import os
import textwrap
from collections import Counter
from typing import NamedTuple

import numpy as np

import asnumpy as ap

from . import _core, _fusion_cost
from .array import full
from .math import (
    absolute,
    add,
    arccos,
    cos,
    divide,
    exp,
    multiply,
    negative,
    sin,
    sqrt,
    square,
    subtract,
)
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
_ANGLES = {"sin": sin, "cos": cos, "arccos": arccos}
_OPS.update(_ANGLES)
_UPLOAD = ndarray.from_numpy
_PAIR = getattr(_core, "_fused_pair", None)
_ROW_MEAN = (True, 1)
_BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}


class _Node(NamedTuple):
    op: str
    args: tuple
    attr: tuple = ()


class _Graph(NamedTuple):
    arity: int
    upload: bool
    nodes: tuple


# This order preserves the intermediate FP32 products before arccos.
_ZENITH = (
    _Node("cos", (2,)),
    _Node("cos", (0,)),
    _Node("multiply", (3, 4)),
    _Node("cos", (1,)),
    _Node("multiply", (5, 6)),
    _Node("sin", (2,)),
    _Node("sin", (0,)),
    _Node("multiply", (8, 9)),
    _Node("add", (7, 10)),
    _Node("arccos", (11,)),
)


def _attribute(expr, name, attr):
    return (
        isinstance(expr, ast.Attribute)
        and expr.attr == attr
        and isinstance(expr.value, ast.Name)
        and expr.value.id == name
    )


def _upload_guard(stmt, name):
    """Match exactly the NumPilot upload guard without constructing a reference AST."""
    if not isinstance(stmt, ast.If) or stmt.orelse or len(stmt.body) != 1:
        return False
    test = stmt.test
    assignment = stmt.body[0]
    if not (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Name)
        and test.func.id == "isinstance"
        and len(test.args) == 2
        and not test.keywords
        and isinstance(test.args[0], ast.Name)
        and test.args[0].id == name
        and _attribute(test.args[1], "np", "ndarray")
        and isinstance(assignment, ast.Assign)
        and len(assignment.targets) == 1
        and isinstance(assignment.targets[0], ast.Name)
        and assignment.targets[0].id == name
    ):
        return False
    call = assignment.value
    return (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "from_numpy"
        and _attribute(call.func.value, "ap", "ndarray")
        and len(call.args) == 1
        and not call.keywords
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == name
    )


def _function_node(code, filename):
    # NumPilot registers short generated modules with linecache. Skip the
    # input builder and the inspect/tokenize round trip for top-level defs.
    source = None
    if filename.startswith("<") and filename.endswith(">"):
        lines = linecache.getlines(filename)
        start = code.co_firstlineno - 1
        if not 0 <= start < len(lines):
            raise OSError("source unavailable")
        if len(lines) - start <= 128 and lines[start].startswith(("def ", "@")):
            tail = "".join(lines[start:])
            if len(tail) <= 16384:
                source = tail
    if source is None:
        source = textwrap.dedent(inspect.getsource(code))
    tree = ast.parse(source)
    if not tree.body:
        raise ValueError("empty source")
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef) or node.name != code.co_name:
        raise ValueError("unexpected source")
    # Source files and linecache entries can change before the first call.
    # Recompile the definition without executing decorators or user code.
    # Dedenting a local function changes its location and nested flag.
    module = ast.Module(body=[node], type_ignores=[])
    check = builtins.compile(module, filename, "exec", dont_inherit=True)
    for candidate in check.co_consts:
        if inspect.iscode(candidate) and candidate.co_name == code.co_name:
            if candidate == code.replace(
                co_firstlineno=candidate.co_firstlineno,
                co_linetable=candidate.co_linetable,
                co_flags=candidate.co_flags,
            ):
                return node
    raise ValueError("stale source")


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
            or not _attribute(expr.keywords[0].value, "np", "float32")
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
        if type(axis) is not int or type(keep) is not bool:
            raise ValueError
        if axis == 1 and op == "mean" and keep:
            attrs = _ROW_MEAN
        elif axis != 0:
            raise ValueError
        elif not keep:
            attrs = (False,)
    elif (
        (op not in _VECTOR and op not in _ANGLES)
        or len(inputs) != (2 if op in _VECTOR[:4] else 1)
        or getattr(expr, "keywords", [])
    ):
        raise ValueError
    node = _Node(op, tuple(_lower(x, names, nodes) for x in inputs), attrs)
    return nodes.setdefault(node, len(nodes))


def _capture(fn):
    if (
        not inspect.isfunction(fn)
        or fn.__closure__
        or fn.__code__.co_flags
        & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR)
        or hasattr(fn, "__wrapped__")
        or fn.__defaults__
        or fn.__kwdefaults__
        or fn.__name__ != fn.__code__.co_name
    ):
        return None
    code = fn.__code__
    try:
        return _capture_code(code, code.co_filename)
    except (OSError, TypeError, SyntaxError, ValueError, OverflowError, RecursionError):
        # Missing or stale source can be restored. Do not cache these failures.
        return None


@functools.lru_cache(maxsize=128)
def _capture_code(code, filename):
    """Cache only immutable syntax. Policies, globals and plans stay per wrapper."""
    node = _function_node(code, filename)
    try:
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
            if len(body) < arity or not all(
                _upload_guard(body[i], name) for i, name in enumerate(names)
            ):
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
        if any(n.op in _ANGLES for n in graph[arity:]):
            if not upload or arity != 3 or graph[arity:] != _ZENITH:
                return None
        # Accept a row mean only inside a nested 2-D mean. Other axes
        # and dropped dimensions are outside the matrix program ABI.
        for i, n in enumerate(graph):
            if n.op == "mean" and n.attr == _ROW_MEAN:
                if i == root or any(
                    user != _Node("mean", (i,)) for user in graph if i in user.args
                ):
                    return None
        used = {root}
        for i in reversed(range(len(graph))):
            if i in used:
                used.update(graph[i].args)
        if len(used) != len(graph) or len(graph) > 256:
            return None
        return _Graph(arity, upload, graph)
    except (TypeError, ValueError, OverflowError, RecursionError):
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
    numpy_fp32: bool = False
    matrix_scale: float | None = None
    parallel_columns: bool = False


def _shapes(graph, inputs):
    shapes = list(inputs)
    for op, args, attrs in graph.nodes[graph.arity :]:
        if op == "full":
            shape = attrs[0]
        elif op == "mean" and attrs == _ROW_MEAN:
            if len(shapes[args[0]]) != 2:
                raise ValueError
            shape = (shapes[args[0]][0], 1)
        elif op == "mean":
            shape = (1, *shapes[args[0]][1:])
        elif len(args) == 1 or shapes[args[0]] == shapes[args[1]]:
            shape = shapes[args[0]]
        else:
            a, b = (shapes[i] for i in args)
            # Most migrated graphs combine a row or all-ones constant
            # with a matrix. Use NumPy for the remaining broadcast rules.
            if len(a) < len(b):
                a, b = b, a
            if b == (1,) or (len(a) == 2 and b in ((1, 1), (a[1],), (1, a[1]))):
                shape = a
            else:
                shape = np.broadcast_shapes(a, b)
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


def _column_pattern(graph, *, vector=False):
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
            _Node("full", (), ((1,) if vector else (1, 1), float(1).hex())),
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


def _indices(mask):
    """Yield a node set in topological order."""
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def _cuts(nodes, shapes, root, users, dependencies, vectors, constants, layouts, budget):
    """Enumerate closed groups without assigning registers to losing candidates."""
    last = root
    suffix = ()
    if nodes[root].op == "sqrt":
        src = nodes[root].args[0]
        if nodes[src].op == "mean" and users[src] == 1 << root:
            last = src
            suffix = ("sqrt",)
    if nodes[last].op == "mean":
        src = nodes[last].args[0]
        if len(shapes[src]) != 1 or users[src] != 1 << last:
            return
        suffix = ("mean", *suffix)
        last = src
    if not vectors & (1 << last):
        return

    # These masks are the layout checks in _pack. Always encode the chosen
    # steps through _pack as a final validation before native execution.
    shape = shapes[last]
    same = layouts[shape]
    allowed = same
    if len(shape) == 2:
        allowed |= layouts.get((shape[1],), 0) | layouts.get((1, shape[1]), 0)
    seen = set()
    todo = [(1 << last, dependencies[last])]
    while todo:
        group, frontier = todo.pop()
        if group in seen:
            continue
        seen.add(group)
        budget[0] -= 1
        if budget[0] < 0:
            raise _SearchLimit
        size = group.bit_count()
        arrays = frontier & ~constants
        coeffs = (frontier & constants).bit_count()
        if (
            arrays & same
            and not arrays & ~allowed
            and arrays.bit_count() <= 3
            and coeffs <= 3
            and size + len(suffix) + coeffs > 1 + bool(suffix)
        ):
            yield group, arrays, suffix, coeffs, bool(arrays & ~same), last
        if size == 8:
            continue
        # Expanding a producer removes one leaf. Its dependencies might
        # already belong to the group. Shared values cannot be duplicated.
        for i in _indices(frontier & vectors):
            if not users[i] & ~group:
                expanded = group | (1 << i)
                todo.append((expanded, (frontier | dependencies[i]) & ~expanded))


class _SearchLimit(Exception):
    """Bound compile time on unusually wide expression DAGs."""


class _Choices(NamedTuple):
    # Edges store (predecessor state, candidate index, cost feature index)
    # in tie-breaking order. Candidates only retain node masks and suffixes.
    transitions: tuple
    candidates: tuple
    features: tuple

    def choose(self, graph, shapes):
        # Boundaries with identical cost features share a single dot product.
        # Recompute every cost for the new physical dimensions.
        costs = []
        for idx, broadcast, arity, op_count, exps, reduce, constants, op in self.features:
            if op == "full":
                cost = _fusion_cost.predict("eager", (1, 0, 0, 0, 0, 0, 0)) / 2
            elif op is not None:
                cost = (
                    _fusion_cost.eager_cost(shapes[idx], broadcast, arity, (op, op), reduce, 0) / 2
                )
            else:
                cost = _fusion_cost.fused_cost(
                    shapes[idx], broadcast, arity, op_count, exps, reduce, constants
                )
            costs.append(cost)

        # Evaluate the saved dependencies in topological order. Only keep a
        # backpointer per state. Break equal cost by length, then visit order.
        totals = [0.0]
        lengths = [0]
        winners = [None]
        for edges in self.transitions:
            best = math.inf
            count = math.inf
            winner = None
            for edge in edges:
                prefix, _, price = edge
                total = totals[prefix] + costs[price]
                if total < best or (total == best and lengths[prefix] < count):
                    best, count, winner = total, lengths[prefix], edge
            totals.append(best)
            lengths.append(count + 1)
            winners.append(winner)

        steps = []
        state = len(self.transitions)
        while state:
            state, candidate, _ = winners[state]
            root, group, suffix = self.candidates[candidate]
            if not group:
                op, args, _ = graph.nodes[root]
                steps.append(_Step(root, args, (op,)))
                continue
            members = tuple(_indices(group))
            ops = tuple(graph.nodes[i].op for i in members) + suffix
            reduction = len(suffix)
            packed = _pack(graph.nodes, shapes, set(members), reduction)
            if packed is None:
                raise ValueError("Incompatible vector group")
            leaves, code, coeff = packed
            steps.append(_Step(root, leaves, ops, code, coeff, reduction))
        return tuple(reversed(steps)) if any(s.program for s in steps) else ()


def _graph_template(graph, shapes):
    """Build the search space once per layout. No costs or concrete sizes are cached."""
    nodes = graph.nodes
    users = [0] * len(nodes)
    dependencies = [0] * len(nodes)
    layouts = {}
    vectors = constants = exponentials = 0
    for i, (op, args, _) in enumerate(nodes):
        bit = 1 << i
        for a in args:
            users[a] |= bit
            dependencies[i] |= 1 << a
        if op in _VECTOR:
            vectors |= bit
        elif op == "full":
            constants |= bit
        if op == "exp":
            exponentials |= bit
        layouts[shapes[i]] = layouts.get(shapes[i], 0) | bit

    budget = [2048]
    # Bits below graph.arity are arguments and never need computation.
    internal = -1 << graph.arity
    candidates = []
    features = {}
    # Shapes in one equality class stay equal for every cache hit.
    representatives = [layouts[s].bit_length() - 1 for s in shapes]
    choices = {}
    states = {0: 0}
    transitions = []

    def options(root):
        node = nodes[root]
        idx = node.args[0] if node.op == "mean" else root
        broadcast = any(shapes[i] != shapes[idx] for i in node.args)
        # Amortize eager launch overhead over a pair as in the previous search.
        key = (
            representatives[idx],
            broadcast,
            len(node.args),
            2,
            0,
            int(node.op == "mean"),
            0,
            node.op,
        )
        result = [
            (
                dependencies[root] & internal,
                len(candidates),
                features.setdefault(key, len(features)),
            )
        ]
        candidates.append((root, 0, ()))
        for group, arrays, suffix, coeffs, repeat, last in _cuts(
            nodes, shapes, root, users, dependencies, vectors, constants, layouts, budget
        ):
            key = (
                representatives[last],
                repeat,
                arrays.bit_count(),
                group.bit_count() + len(suffix),
                (group & exponentials).bit_count(),
                len(suffix),
                coeffs,
                None,
            )
            result.append(
                (arrays & internal, len(candidates), features.setdefault(key, len(features)))
            )
            candidates.append((root, group, suffix))
        return result

    def visit(pending):
        # The highest pending bit is topologically last. All consumers of a
        # shared producer are processed before its materialization is charged.
        root = pending.bit_length() - 1
        rest = pending ^ (1 << root)
        if root not in choices:
            choices[root] = options(root)
        edges = []
        for inputs, candidate, price in choices[root]:
            budget[0] -= 1
            if budget[0] < 0:
                raise _SearchLimit
            required = rest | inputs
            if required not in states:
                visit(required)
            edges.append((states[required], candidate, price))
        transitions.append(tuple(edges))
        states[pending] = len(transitions)

    try:
        visit(1 << (len(nodes) - 1))
        return _Choices(tuple(transitions), tuple(candidates), tuple(features))
    finally:
        # Release the recursive closure and its search scratch immediately.
        visit = None


def _layout_key(shapes):
    """Keep singleton axes, ranks and equality on each right-aligned axis."""
    axes = [{1: 1} for _ in range(max(map(len, shapes)))]
    key = []
    known = {}
    for shape in shapes:
        if shape in known:
            key.append(known[shape])
            continue
        dims = []
        for axis, size in enumerate(shape, start=-len(shape)):
            classes = axes[axis]
            dims.append(classes.setdefault(size, len(classes) + 1))
        known[shape] = tuple(dims)
        key.append(known[shape])
    return tuple(key)


def _template_cache(graph):
    # The outer cache still specializes on exact input shapes. This inner
    # cache only stores legal partitions for this one captured function.
    @functools.lru_cache(maxsize=8)
    def template(layouts):
        return _vector_template(graph, layouts)

    return template


def _matrix_mean_step(graph, inputs):
    """Recognize a bounded map, two ordered means and an optional epilogue."""
    nodes = graph.nodes
    if graph.arity > 3 or len(inputs[0]) != 2 or not hasattr(_core, "_matrix_mean_program"):
        return None
    rows, cols = inputs[0]
    # Wider rows use one reduction per iteration. Beyond 16K rows
    # the calibrated cost of serial iterations outweighs saved launches.
    limit = 65536 if cols <= 64 else 16384
    if not (1 <= rows <= limit and 1 <= cols <= 2048) or any(
        shape != inputs[0] for shape in inputs[1:]
    ):
        return None
    outer = nodes[-1]
    scale = 1.0
    if outer.op == "sqrt":
        outer = nodes[outer.args[0]]
    elif outer.op == "multiply":
        outer, factor = (nodes[i] for i in outer.args)
        if outer.op == "full":
            outer, factor = factor, outer
        if factor.op != "full" or factor.attr[0] != (1, 1):
            return None
        scale = float.fromhex(factor.attr[1])
    if outer.op != "mean" or outer.attr:
        return None
    inner = nodes[outer.args[0]]
    if inner.op != "mean" or inner.attr != _ROW_MEAN:
        return None
    # Restrict reassociation to nonnegative row elements. Signed sums can
    # lose all significant bits when partial row sums cancel.
    src = inner.args[0]
    if nodes[src].op not in ("absolute", "square"):
        return None
    group = []
    for i in range(graph.arity, src + 1):
        if nodes[i].op == "full":
            continue
        if nodes[i].op not in _VECTOR:
            return None
        group.append(i)
    shapes = _shapes(graph, inputs)
    packed = _pack(nodes, shapes, group, 0)
    if packed is None:
        return None
    arrays, code, coeff = packed
    ops = tuple(n.op for n in nodes[graph.arity :] if n.op != "full")
    return _Step(len(nodes) - 1, arrays, ops, code, coeff, matrix_scale=scale)


def _schedule(graph, inputs, stable=False, cost=False, templates=None, numpy_fp32=False):
    """Check exact-shape rules before consulting any reusable vector template."""
    nodes = graph.nodes
    if cost and nodes[-1].op in ("mean", "sqrt", "multiply"):
        step = _matrix_mean_step(graph, inputs)
        if step is not None:
            return (step,)
        # Retain the original eager decision when two standalone means
        # would otherwise cancel the benefit of a two-operation prefix.
        if (
            len(nodes) == graph.arity + 4
            and nodes[-2].op == "mean"
            and nodes[-2].attr == _ROW_MEAN
            and all(n.op in _VECTOR for n in nodes[graph.arity : -2])
        ):
            return ()
    offset = _column_pattern(graph)
    if numpy_fp32 and offset is not None:
        # A single contiguous column uses a different NumPy reduction order.
        if len(inputs[0]) != 2 or not hasattr(_core, "_ordered_normalize"):
            return ()
        r, c = inputs[0]
        if not (2 <= r <= 65536 and 2 <= c <= 4096):
            return ()
        ops = tuple(n.op for n in nodes[1:] if n.op not in ("unit", "full"))
        parallel = cost and _fusion_cost.parallel_columns(r, c)
        return (
            _Step(
                len(nodes) - 1,
                (0,),
                ops,
                column_offset=offset,
                numpy_fp32=True,
                parallel_columns=parallel,
            ),
        )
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
    if any(n.op in ("std", "unit") or (n.op == "mean" and n.attr == (False,)) for n in nodes):
        return ()
    shapes = _shapes(graph, inputs)
    if cost and len(nodes) <= 48:
        # Infer the concrete shapes before the template lookup to recheck
        # broadcasting and size bounds. Column tiling never uses this cache.
        plan = (
            templates(_layout_key(shapes))
            if templates is not None
            else _vector_template(graph, shapes)
        )
        if isinstance(plan, _Choices):
            return plan.choose(graph, shapes)
        steps = plan
    else:
        steps = _greedy(graph, shapes)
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
    return tuple(steps) if any(step.program for step in steps) else ()


def _linear_step(graph, shapes):
    """Pack a single-use chain with optional scalar operands in one pass."""
    nodes = graph.nodes
    root = end = len(nodes) - 1
    if nodes[end].op == "sqrt" and nodes[nodes[end].args[0]].op == "mean":
        end -= 1
    if nodes[end].op == "mean":
        if nodes[end].attr == _ROW_MEAN:
            return None
        end -= 1
    reduction = root - end
    group = set()
    previous = None
    for i in range(graph.arity, end + 1):
        op, args, _ = nodes[i]
        if op == "full":
            continue
        if op not in _VECTOR or shapes[i] != shapes[end]:
            return None
        # Every proper greedy prefix then has just one dense array plus
        # a subset of the final constants. Only the final cut needs packing.
        if previous is not None:
            if previous not in args:
                return None
            if len(args) == 2:
                other = args[1] if args[0] == previous else args[0]
                if nodes[other].op != "full":
                    return None
        group.add(i)
        previous = i
    if len(group) + reduction <= 1 + bool(reduction):
        return None
    packed = _pack(nodes, shapes, group, reduction)
    if packed is None:
        return None
    leaves, code, coeff = packed
    ops = tuple(n.op for n in nodes[graph.arity :] if n.op != "full")
    return _Step(root, leaves, ops, code, coeff, reduction)


def _vector_template(graph, shapes):
    # A complete vector program cannot take four inputs or more than
    # eight instructions plus an optional sqrt after a reduction.
    greedy = None
    if graph.arity <= 3 and sum(n.op in _VECTOR for n in graph.nodes) <= 9:
        step = _linear_step(graph, shapes)
        if step is not None:
            return (step,)
        greedy = _greedy(graph, shapes)
        if len(greedy) <= 1:
            return greedy
    try:
        return _graph_template(graph, shapes)
    except _SearchLimit:
        return greedy if greedy is not None else _greedy(graph, shapes)


def _greedy(graph, shapes):
    nodes = graph.nodes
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
    return tuple(steps)


class _Tile(NamedTuple):
    inputs: tuple
    code: tuple
    constants: tuple
    prefix: int


def _tile_program(graph, shapes):
    """Join pure vector partitions, keeping row invariants live across tiles."""
    nodes = graph.nodes
    if graph.arity > 5 or len(nodes) > graph.arity + 20:
        return None
    body = range(graph.arity, len(nodes))
    if any(nodes[i].op != "full" and nodes[i].op not in _VECTOR for i in body):
        return None
    # Prefer the matrix even when it contains a single row.
    arrays = sorted(
        range(graph.arity), key=lambda i: (len(shapes[i]), math.prod(shapes[i])), reverse=True
    )
    shape = shapes[arrays[0]]
    if not _fusion_cost.vector_tile(shape, shapes):
        return None
    const = [i for i in body if nodes[i].op == "full"]
    if len(const) > 4 or len(nodes) - len(const) - graph.arity > 16:
        return None
    if any(len(nodes[i].attr[0]) > len(shape) for i in const):
        return None

    repeated = {i for i in arrays if shapes[i] != shape}
    invariant = repeated.union(const)
    prefix, varying = [], []
    for i in body:
        if i in const:
            continue
        if repeated and all(j in invariant for j in nodes[i].args):
            invariant.add(i)
            prefix.append(i)
        else:
            varying.append(i)
    if not varying or varying[-1] != len(nodes) - 1:
        return None
    order = prefix + varying
    # The CPU schedules last uses once. The device never overwrites the
    # sources of the current instruction or a value used in another row.
    last = {arg: i for i in order for arg in nodes[i].args}
    slots = {arg: i for i, arg in enumerate(arrays + const)}
    free = list(range(15, len(slots) - 1, -1))
    code = []
    for i in order:
        if not free:
            return None
        op, args, _ = nodes[i]
        dst = slots[i] = free.pop()
        code.append(_VECTOR.index(op) | slots[args[0]] << 4 | slots[args[-1]] << 8 | dst << 12)
        for arg in dict.fromkeys(args):
            if arg >= graph.arity and arg not in invariant and last[arg] == i:
                free.append(slots.pop(arg))
    constants = tuple(float.fromhex(nodes[i].attr[1]) for i in const)
    return _Tile(tuple(arrays), tuple(code), constants, len(prefix))


class _Special(NamedTuple):
    kind: str
    chunks: int = 0
    scale: float = 1.0


def _specialize(graph, shapes, steps, stable, ordered):
    """Replace a complete, verified expression. Keep the old partition for declines."""
    nodes = graph.nodes
    if graph.arity == 1:
        if (
            len(nodes) == 3
            and hasattr(_core, "_real_power")
            and nodes[1] == _Node("absolute", (0,))
            and nodes[2] == _Node("square", (1,))
            and _fusion_cost.power_tile(math.prod(shapes[0]))
        ):
            return _Special("real_power")
        if (stable or ordered) and len(shapes[0]) == 1 and nodes[-1].op == "divide":
            chunks = _fusion_cost.normalization_chunks(shapes[0][0])
            if (
                chunks
                and hasattr(_core, "_vector_normalize")
                and _column_pattern(graph, vector=True) == 1
            ):
                return _Special("ordered_vector" if ordered else "stable_vector", chunks)
    if len(steps) == 2 and nodes[-1].op == "multiply":
        first, last = steps
        if (
            first.reduce == 1
            and first.program
            and nodes[first.output].op == "mean"
            and not nodes[first.output].attr
            and last.inputs == (first.output,)
            and last.ops == ("multiply",)
            and hasattr(_core, "_scaled_mean")
        ):
            a, b = nodes[-1].args
            if a != first.output:
                a, b = b, a
            factor = nodes[b]
            if a == first.output and factor.op == "full" and factor.attr[0] == (1,):
                return _Special("scaled_mean", scale=float.fromhex(factor.attr[1]))
    return None


def _run_special(choice, args, steps):
    if choice.kind == "zenith":
        return _core._zenith(args)
    if choice.kind == "real_power":
        return _core._real_power(args[0])
    if choice.kind == "scaled_mean":
        step = steps[0]
        return _core._scaled_mean(
            tuple(args[i] for i in step.inputs), step.program, step.constants, choice.scale
        )
    if choice.kind == "ordered_vector" and np.getbufsize() != 8192:
        return None
    return _core._vector_normalize(args[0], choice.kind == "stable_vector")


def _execute(graph, steps, inputs):
    values = list(inputs) + [None] * (len(graph.nodes) - len(inputs))
    for step in steps:
        args = tuple(values[i] for i in step.inputs)
        if step.matrix_scale is not None:
            arrays = args + (args[0],) * (3 - len(args))
            raw = _core._matrix_mean_program(
                *arrays,
                step.program,
                step.constants,
                int(step.ops[-1] == "sqrt"),
                step.matrix_scale,
            )
            if raw is None:
                raise RuntimeError("device rejected a scheduled matrix mean")
            value = ndarray(raw)
        elif step.column_offset is not None:
            if step.numpy_fp32:
                raw = _core._ordered_normalize(args[0], step.column_offset, step.parallel_columns)
            elif step.tiling:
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
            axis = 1 if graph.nodes[step.output].attr == _ROW_MEAN else 0
            value = mean(*args, axis=axis, keepdims=True)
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
    numpy_fp32 = os.environ.get("ASNUMPY_910_NUMPY_FP32") == "1"
    pinned = cost and os.environ.get("ASNUMPY_910_PINNED_OUTPUT") == "1"
    graph = _capture(fn)
    code = getattr(fn, "__code__", None)
    ops = {node.op for node in graph.nodes if node.op not in ("arg", "unit")} if graph else set()
    counters = {"fused": 0, "fallback": 0}
    latest = ()
    latest_tile = None
    latest_special = None

    templates = _template_cache(graph)

    @functools.lru_cache(maxsize=64)
    def plan(shapes):
        if "arccos" in ops:
            if cost and hasattr(_core, "_zenith") and _fusion_cost.zenith(shapes):
                return (), None, _Special("zenith")
            return (), None, None
        try:
            steps = _schedule(
                graph, shapes, stable=stable, cost=cost, templates=templates, numpy_fp32=numpy_fp32
            )
            tile = _tile_program(graph, shapes) if cost and len(steps) > 1 else None
            special = _specialize(graph, shapes, steps, stable, numpy_fp32) if cost else None
            return steps, tile, special
        except ValueError:
            return (), None, None

    def checked_shapes(args):
        if len(args) != graph.arity or fn.__code__ is not code:
            return None
        scope = fn.__globals__
        if scope.get("ap") is not ap or any(getattr(ap, op, None) is not _OPS[op] for op in ops):
            return None
        if graph.upload or "full" in ops:
            if scope.get("np") is not np or ap.ndarray is not ndarray:
                return None
        if (
            graph.upload
            and scope.get("isinstance", fn.__builtins__.get("isinstance"))
            is not builtins.isinstance
        ):
            return None
        shapes = []
        for v in args:
            if type(v) is ndarray:
                shape = _core._fusion_shape(v)
                if shape is None:
                    return None
            elif graph.upload and type(v) is np.ndarray:
                shape = v.shape
                if (numpy_fp32 and not v.flags.c_contiguous) or v.dtype != np.float32:
                    return None
                if not shape or 0 in shape or math.prod(shape) > 1 << 28:
                    return None
            else:
                return None
            shapes.append(shape)
        return tuple(shapes)

    def output(value):
        # Only register the download policy on this call's fresh result.
        # Allocation is deferred until the caller actually requests NumPy.
        if _fusion_cost.pinned_output(value.nbytes):
            value._fusion_download = getattr(_core, "_fusion_download", None)
        return value

    @functools.wraps(fn)
    def run(*args, **kwargs):
        nonlocal latest, latest_tile, latest_special
        latest_special = None
        latest = ()
        latest_tile = None
        if (
            graph
            and not kwargs
            and hasattr(_core, "_fused_pair")
            and hasattr(_core, "_fusion_shape")
        ):
            shapes = checked_shapes(args)
            steps, tile, special = plan(shapes) if shapes is not None else ((), None, None)
            if special and (not graph.upload or ndarray.from_numpy == _UPLOAD):
                raw = _run_special(special, args, steps)
                if raw is not None:
                    result = ndarray(raw)
                    latest, latest_special = steps, special
                    counters["fused"] += 1
                    return output(result) if pinned else result
            if steps:
                single = steps[0]
                if cost and (not graph.upload or ndarray.from_numpy == _UPLOAD):
                    raw = None
                    if tile and hasattr(_core, "_vector_tile"):
                        raw = _core._vector_tile(
                            tuple(args[i] for i in tile.inputs),
                            tile.code,
                            tile.constants,
                            tile.prefix,
                        )
                    elif (
                        len(steps) == 1
                        and single.program
                        and graph.upload
                        and any(type(v) is np.ndarray for v in args)
                        and hasattr(_core, "_upload_program")
                        and getattr(_core, "_fused_pair", None) is _PAIR
                    ):
                        reduce = (
                            single.reduce
                            if single.matrix_scale is None
                            else int(single.ops[-1] == "sqrt")
                        )
                        raw = _core._upload_program(
                            tuple(args[i] for i in single.inputs),
                            single.program,
                            single.constants,
                            reduce,
                            single.matrix_scale,
                        )
                    if raw is not None:
                        result = ndarray(raw)
                        latest, latest_tile = steps, tile
                        counters["fused"] += 1
                        return output(result) if pinned else result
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
                        return output(result) if pinned else result
                if graph.upload:
                    args = tuple(
                        ndarray.from_numpy(v) if type(v) is np.ndarray else v for v in args
                    )
                if not graph.upload or all(_core._fusion_supported(v) for v in args):
                    result = _execute(graph, steps, args)
                    latest = steps
                    counters["fused"] += 1
                    return output(result) if pinned else result
        counters["fallback"] += 1
        return fn(*args, **kwargs)

    def describe():
        if latest_special:
            item = {
                "output": len(graph.nodes) - 1,
                "inputs": tuple(range(graph.arity)),
                "ops": tuple(
                    n.op for n in graph.nodes[graph.arity :] if n.op not in ("full", "unit")
                ),
                "kind": latest_special.kind,
                "groups": 1 if latest_special.kind == "zenith" else len(latest),
            }
            if latest_special.chunks:
                item["chunks"] = latest_special.chunks
            return [item]
        if latest_tile:
            return [
                {
                    "output": latest[-1].output,
                    "inputs": latest_tile.inputs,
                    "ops": tuple(n.op for n in graph.nodes[graph.arity :] if n.op != "full"),
                    "kind": "vector_tile",
                    "groups": len(latest),
                    "row_ops": latest_tile.prefix,
                    "slots": max(x >> 12 for x in latest_tile.code) + 1,
                }
            ]
        result = []
        for s in latest:
            if s.matrix_scale is not None:
                kind = "matrix_mean"
            elif s.numpy_fp32:
                kind = "numpy_fp32_column"
            elif s.tiling:
                kind = "split_normalize" if s.tiling[2] > 1 else "stable_column"
            elif s.column_offset is not None:
                kind = "column_normalize"
            else:
                kind = "map_reduce" if s.reduce else "vector" if s.program else "eager"
            item = {"output": s.output, "inputs": s.inputs, "ops": s.ops, "kind": kind}
            if s.matrix_scale is not None:
                item.update(axes=(1, 0), keepdims=True)
            if s.parallel_columns:
                item["parallel_columns"] = True
            if s.tiling:
                item.update(tile=s.tiling[:2], partials=s.tiling[2])
            if s.ops == ("mean",) and graph.nodes[s.output].attr == _ROW_MEAN:
                item.update(axis=1)
            result.append(item)
        return result

    run.fusion_info = counters.copy
    run.fusion_plan = describe
    run.cache_info = plan.cache_info
    run.template_cache_info = templates.cache_info
    return run
