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

"""Extract static task descriptions. No archived program or migrated source is executed."""

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import benchmark_fusion_routing as bench


def graph_of(forward):
    """Intern identical expressions, preserve operand order, attributes and fan-out."""
    nodes = []
    slots = {}

    def intern(op, inputs=(), attrs=()):
        key = (op, tuple(inputs), tuple(attrs))
        if key not in slots:
            slots[key] = len(nodes)
            nodes.append({"op": op, "inputs": list(inputs), "attrs": dict(attrs)})
        return slots[key]

    names = {
        arg.arg: intern("input", attrs=(("slot", i),)) for i, arg in enumerate(forward.args.args)
    }

    def lower(expr):
        if isinstance(expr, ast.Name) and expr.id in names:
            return names[expr.id]
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id == "ap"
        ):
            positional = [lower(a) for a in expr.args]
            keywords = [(k.arg, ast.unparse(k.value)) for k in expr.keywords]
            return intern(expr.func.attr, positional, keywords)
        if isinstance(expr, ast.Tuple):
            return intern("tuple", [lower(v) for v in expr.elts])
        if isinstance(expr, (ast.Constant, ast.UnaryOp)):
            ast.literal_eval(expr)
            return intern("literal", attrs=(("text", ast.unparse(expr)),))
        raise ValueError("unsupported expression in forward")

    for stmt in forward.body:
        if isinstance(stmt, ast.If):
            # The migration audit has already checked NumPilot's upload guards.
            if len(stmt.body) != 1 or stmt.orelse or not isinstance(stmt.body[0], ast.Assign):
                raise ValueError("unexpected conditional")
            item = stmt.body[0]
            target = ast.unparse(item.targets[0])
            if (
                target not in names
                or ast.unparse(stmt.test) != f"isinstance({target}, np.ndarray)"
                or ast.unparse(item.value) != f"ap.ndarray.from_numpy({target})"
            ):
                raise ValueError("unexpected upload guard")
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            names[stmt.targets[0].id] = lower(stmt.value)
        elif isinstance(stmt, ast.Return) and stmt is forward.body[-1]:
            root = lower(stmt.value)
            return {"root": root, "nodes": nodes}
        else:
            raise ValueError("unsupported statement in forward")
    raise ValueError("missing return")


def describe(text):
    body = ast.parse(text).body
    fns = {f.name: f for f in body if isinstance(f, ast.FunctionDef)}
    graph = graph_of(fns["forward"])
    nodes = graph["nodes"]
    users = Counter(i for n in nodes for i in n["inputs"])
    reductions = [
        i for i, n in enumerate(nodes) if n["op"] in {"mean", "std", "sum", "max", "min", "prod"}
    ]
    shared = [
        i
        for i, n in enumerate(nodes)
        if users[i] > 1 and n["op"] not in ("literal", "input", "full")
    ]
    signature = bench.sha(json.dumps(graph, sort_keys=True).encode())
    return {
        "graph": graph,
        "signature": signature,
        "shared": shared,
        "reductions": reductions,
        "input_builder": bench.sha(ast.dump(fns["build_inputs"]).encode()),
        "inputs": [
            ast.unparse(s.value) for s in fns["build_inputs"].body if isinstance(s, ast.Assign)
        ],
    }


def reviewed(case, source, migration):
    if case in bench.REVIEWED:
        return (source, migration) == bench.REVIEWED[case]
    return case in bench.sci.CASES and bench.sci.MIGRATIONS.get(source) == migration


def workloads(case):
    if case in bench.sci.CASES:
        shapes = (
            [(256, 256), (4096, 256), *bench.EXTRA] if case == "R0562" else [(65536,), (1048576,)]
        )
    else:
        shapes = bench._shapes(case)
    return {
        "original": True,
        "additional_shapes": shapes,
        "expected_plan": case not in bench.FALLBACK_CONTROLS,
    }


def inventory(archive):
    if bench.sha(archive.read_bytes()) != bench.sci.ARCHIVE:
        raise ValueError("Expected the pinned NumPilot realworld-v2 archive")
    rows = []
    info = {}
    with ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            match = re.search(r"/(R\d{4})_[^/]+/program.py$", path)
            if not match:
                continue
            case = match[1]
            raw = z.read(path)
            src = raw.decode()
            row = {"case": case, "source": bench.sha(raw), "path": path}
            rows.append(row)
            try:
                text = bench.sci.migrate(src, info)
            except (SyntaxError, ValueError, NotImplementedError) as error:
                row.update(status="blocked", reason=str(error)[:240])
                continue
            entry = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef))
            row.update(entry=entry.name, line=entry.lineno, migration=bench.sha(text.encode()))
            try:
                row.update(describe(text))
            except ValueError as error:
                row.update(status="unmapped", reason=str(error))
                continue
            if reviewed(case, row["source"], row["migration"]):
                row.update(status="reviewed", workloads=workloads(case))
            else:
                row.update(status="review_required")
    if len(rows) != 1000 or len({r["case"] for r in rows}) != len(rows):
        raise ValueError("Incomplete task inventory")
    if {r["case"] for r in rows if r["status"] == "reviewed"} != set(bench.REVIEWED).union(
        bench.sci.CASES
    ):
        raise ValueError("Reviewed set changed or a pinned migration differs")
    return {
        "archive": bench.sci.ARCHIVE,
        **info,
        "contract": {
            "oracle": "original NumPy driver",
            "baseline": "compiled AsNumpy baseline build",
            "dtype": "float32 arrays",
            "rtol": 5e-5,
            "atol": 5e-6,
            "output": "benchmark_fusion_routing.compare_outputs",
            "timing": "host inputs through synchronized NumPy download",
        },
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.archive.resolve():
        parser.error("The output must differ from the archive")
    tasks = inventory(args.archive)
    args.output.write_text(json.dumps(tasks, indent=2, allow_nan=False) + "\n")
    print(Counter(row["status"] for row in tasks["rows"]))
