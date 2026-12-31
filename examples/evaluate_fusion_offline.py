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

"""Offline, source-checked migrations for angular distance and tire friction on 910."""

import argparse
import ast
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import benchmark_fusion_routing as b
import evaluate_fusion_corpus as corpus
import numpy as np

# These five reviewed drivers failed the original closed-program migration.
SOURCES = {
    "R0027": "ab78ea96edef283f1d62d84dd13fcaca9046682b1d0bc888abd3b3d9e1f6f092",
    "R0073": "6b6a826ac04cd0fac67a2d77e5156ae6b093b5f65525930e3d4febb113e0e345",
    "R0074": "780c81e96e458628a927739e6569a6fddae582d7aca336d8a13c937ae79d7879",
    "R0360": "6a380edfaf1f1cb605ad1dcf5aedc630969e00b907bb29e2cf16a597d3a2d560",
    "R0361": "ea32297a96d391ab83b549c905d3b6c66eb9a9308d2eccfc62f01e54dc7c4625",
}
# Keep generated code under review independently of its source driver.
MIGRATIONS = {
    "R0027": "c89057fbf19a2e611d060fc9242db2a0e19b741c5ccec4fb20f69bdedae0ad40",
    "R0073": "d5e0c91faa935e0b6ce18335083822cb7b79687233667b666a57d337a65b65c1",
    "R0074": "4c4bdceb50f846e04c1ee555136ab9aec755862ac0dc64dab5bd01791aa1a47f",
    "R0360": "51e6d85ccedb736d85c0f1e205a5773661e7b3eaba97af89529c5c12ef46359c",
    "R0361": "2ce340f5191f5a58cedd597ff5672eedc700bc6ad8ffbe591b1da4eaf0d05f2d",
}
BINARY = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
UNARY = {"abs", "sqrt", "arcsin", "arctan", "sin", "cos", "degrees", "radians"}


def checked_tree(case, source):
    if b.sha(source.encode()) != SOURCES.get(case):
        raise ValueError(f"Unreviewed source for {case}")
    tree = ast.parse(source)
    (index,) = [i for i, node in enumerate(tree.body) if isinstance(node, ast.FunctionDef)]
    return tree, index


def original(case, source):
    # The friction drivers define three coefficients before the function.
    tree, index = checked_tree(case, source)
    scope = {"np": np}
    body = ast.Module(body=tree.body[2:-2], type_ignores=[])
    exec(compile(body, f"<original-{case}>", "exec"), scope)
    args = [scope[node.id] for node in tree.body[-2].value.args]
    return scope[tree.body[index].name], args


def literal_assignment(stmt):
    if (
        not isinstance(stmt, ast.Assign)
        or len(stmt.targets) != 1
        or not isinstance(stmt.targets[0], ast.Name)
        or not isinstance(stmt.value, ast.Constant)
        or type(stmt.value.value) not in (int, float)
    ):
        raise ValueError("Expected a reviewed numeric coefficient")
    return stmt.targets[0].id, stmt.value.value


def lower_function(fn, prelude):
    """Lower the reviewed straight-line bodies, including rebinding and map(radians)."""
    args = [a.arg for a in fn.args.args]
    lines = [f"def forward({', '.join(args)}):"]
    env = dict(literal_assignment(stmt) for stmt in prelude)
    for name in args:
        lines.extend(
            (
                f"    if isinstance({name}, np.ndarray):",
                f"        {name} = ap.ndarray.from_numpy({name})",
            )
        )
        env[name] = name

    def tensor(v):
        if isinstance(v, str):
            return v
        return f"ap.full((1,), {v!r}, dtype=np.float32)"

    def expr(node):
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp):
            a, z = expr(node.left), expr(node.right)
            if isinstance(node.op, ast.Pow) and z == 2:
                return f"ap.square({tensor(a)})"
            if type(node.op) in BINARY:
                # Keep the integer-only 2 * radius expression exact up to the cast.
                if isinstance(node.op, ast.Mult) and type(a) is type(z) is int:
                    return a * z
                return f"ap.{BINARY[type(node.op)]}({tensor(a)}, {tensor(z)})"
        if (
            isinstance(node, ast.Call)
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "np"
            and node.func.attr in UNARY
        ):
            op = "absolute" if node.func.attr == "abs" else node.func.attr
            return f"ap.{op}({tensor(expr(node.args[0]))})"
        raise ValueError("Unsupported expression in reviewed driver")

    def bind(name, value):
        # Bind to a fresh name only after the right-hand side has been lowered.
        slot = f"_v{len(lines)}"
        lines.append(f"    {slot} = {value}")
        env[name] = slot

    for i, stmt in enumerate(fn.body):
        if i == 0 and isinstance(stmt, ast.Expr) and ast.get_docstring(fn) is not None:
            continue
        if isinstance(stmt, ast.Return) and stmt is fn.body[-1]:
            lines.append(f"    return {tensor(expr(stmt.value))}")
            return "\n".join(lines)
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            raise ValueError("Expected a straight-line driver")
        target = stmt.targets[0]
        if isinstance(target, ast.Name):
            if isinstance(stmt.value, ast.Constant):
                name, v = literal_assignment(stmt)
                env[name] = v
            else:
                bind(target.id, expr(stmt.value))
        elif isinstance(target, ast.Tuple):
            names = [x.id for x in target.elts if isinstance(x, ast.Name)]
            if (
                names != args
                or len(names) != len(target.elts)
                or ast.unparse(stmt.value) != f"map(np.radians, ({', '.join(args)}))"
            ):
                raise ValueError("Expected an ordered map of radians")
            for name in names:
                bind(name, f"ap.radians({env[name]})")
        else:
            raise ValueError("Unexpected target")
    raise ValueError("Missing return")


def migrate(case, source):
    tree, index = checked_tree(case, source)
    fn = tree.body[index]
    args = ", ".join(a.arg for a in fn.args.args)
    body = lower_function(fn, tree.body[2:index])
    builder = "\n".join(f"    {ast.unparse(t)}" for t in tree.body[index + 1 : -2])
    return f"""import numpy as np
import asnumpy as ap


def build_inputs():
{builder}
    return ({args},)


{body}


_compiled = ap.compile(forward)


def {fn.name}({args}):
    return _compiled({args}).to_numpy()


if __name__ == "__main__":
    print({fn.name}(*build_inputs()))
"""


def programs(archive):
    if b.sha(archive.read_bytes()) != b.sci.ARCHIVE:
        raise ValueError("Expected the pinned NumPilot realworld-v2 archive")
    with ZipFile(archive) as z:
        for case in SOURCES:
            (path,) = [p for p in z.namelist() if f"/{case}_" in p and p.endswith("/program.py")]
            source = z.read(path).decode()
            text = migrate(case, source)
            if b.sha(text.encode()) != MIGRATIONS[case]:
                raise ValueError(f"Unreviewed migration for {case}")
            yield case, source, text


def workloads(case, initial):
    yield "original", initial
    shapes = (
        [(63,), (2049,), (65536,)] if initial[0].ndim == 1 else [(31, 17), (64, 127), (257, 129)]
    )
    for i, shape in enumerate([initial[0].shape, *shapes]):
        rng = np.random.default_rng([91013, int(case[1:]), *shape])
        # Latitude/longitude in degrees. Avoid antipodal singularities.
        limit = 1.0 if len(initial) == 1 else 45.0
        xs = [rng.uniform(-limit, limit, size=shape).astype("f") for _ in initial]
        label = "changed" if not i else "extra-" + "x".join(map(str, shape))
        yield label, xs


def run(opts):
    os.environ.update(ASNUMPY_910_COST="1", ASNUMPY_910_STABLE="1", ASNUMPY_910_NUMPY_FP32="1")
    report = {
        "archive": b.sci.ARCHIVE,
        "numpy": np.__version__,
        "packages": {},
        "rounds": opts.rounds,
        "rows": [],
    }
    rows = report["rows"]
    pools = {}
    scripts = {}
    with ExitStack() as stack:
        for name, path in (("baseline", opts.baseline), ("candidate", opts.candidate)):
            pool = stack.enter_context(
                ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            )
            pools[name] = pool
            report["packages"][name] = corpus.call(pool, corpus.load_build, path.resolve())
        if report["packages"]["baseline"] == report["packages"]["candidate"]:
            raise ValueError("Identical builds")
        for case, source, text in programs(opts.archive):
            oracle, initial = original(case, source)
            scripts[case] = text
            for pool in pools.values():
                corpus.call(pool, corpus.prepare, case, text, initial)
            for label, xs in workloads(case, initial):
                row = corpus.evaluate(
                    case, label, xs, oracle, pools, opts.cpus, opts.rounds, len(rows)
                )
                row.update(source=SOURCES[case], migration=b.sha(text.encode()))
                rows.append(row)
                print(case, label, row["status"], flush=True)
    if len(rows) != 5 * len(SOURCES) or len({(r["key"], r["label"]) for r in rows}) != len(rows):
        raise ValueError("Incomplete migration replay")
    with opts.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")
    if any(r["status"] not in ("passed", "baseline_only") for r in rows):
        raise ValueError("New migrations must match every finite original result")
    if opts.emit_dir is not None:
        opts.emit_dir.mkdir()
        for case, text in scripts.items():
            with (opts.emit_dir / f"{case}.py").open("x") as stream:
                stream.write(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit-dir", type=Path, help="New directory for standalone programs")
    parser.add_argument("--cpus", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=6)
    opts = parser.parse_args()
    if opts.emit_dir and (
        opts.emit_dir.exists() or opts.emit_dir.resolve() == opts.output.resolve()
    ):
        parser.error("Use a fresh program directory distinct from the report")
    opts.cpus = opts.cpus or sorted(os.sched_getaffinity(0))[:4]
    if opts.rounds < 1 or opts.output.exists() or not set(opts.cpus) <= os.sched_getaffinity(0):
        parser.error("Use a fresh output path, available CPUs and positive rounds")
    run(opts)
