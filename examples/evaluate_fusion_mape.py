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

"""Lower two pinned MAPE drivers and compare the scalar ABI on isolated 910 builds."""

import argparse
import ast
import inspect
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import benchmark_fusion_routing as b
import evaluate_fusion_corpus as corpus
import evaluate_fusion_tasks as ev
import numpy as np

SOURCES = {
    "R0439": "b2e0f756bb7d7b8c145bb688bbb8957cd48b3cfb122ca4cebf67e9778fa78883",
    "R0440": "74376f7face64a848b3f5b260fe8b0677531b4207e9e4fa70f4cbbc9f0d25452",
}
PATTERN = ast.parse("""def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = (y_true, y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
""").body[0]
LENGTHS = (1, 7, 63, 65, 2047, 8192, 8193, 65536)
MATRICES = ((31, 17), (64, 127), (512, 512))
METHODS = ("baseline", "candidate", "eager")


def lower_function(fn):
    """Elide exactly the identity unpack, then lower the verified scalar expression."""
    if ast.dump(fn) != ast.dump(PATTERN):
        raise ValueError("Expected the reviewed MAPE expression with identity unpack")
    # The checked tuple assignment cannot reorder or change either argument.
    # Flattening before dispatch makes axis zero the original global mean.
    return ast.parse("""def forward(y_true, y_pred):
    if isinstance(y_true, np.ndarray):
        y_true = ap.ndarray.from_numpy(y_true)
    if isinstance(y_pred, np.ndarray):
        y_pred = ap.ndarray.from_numpy(y_pred)
    return ap.multiply(ap.mean(ap.absolute(ap.divide(ap.subtract(y_true,y_pred),y_true)), axis=0, keepdims=True),ap.full((1,),100,dtype=np.float32))
""").body[0]


def migrate(case, source):
    if b.sha(source.encode()) != SOURCES.get(case):
        raise ValueError(f"Unreviewed source for {case}")
    tree = ast.parse(source)
    forward = lower_function(tree.body[2])
    module = ast.parse("""import numpy as np
import asnumpy as ap

def build_inputs():
    return (y_true,y_pred)
""")
    module.body[-1].body[:0] = tree.body[3:-2]
    module.body.append(forward)
    return ast.unparse(module) + "\n"


def programs(archive):
    if b.sha(archive.read_bytes()) != b.sci.ARCHIVE:
        raise ValueError("Expected the pinned NumPilot realworld-v2 archive")
    with ZipFile(archive) as z:
        for case in SOURCES:
            (path,) = [
                name
                for name in z.namelist()
                if f"/{case}_" in name and name.endswith("/program.py")
            ]
            src = z.read(path).decode()
            yield case, src, migrate(case, src)


def workloads(case, initial):
    yield "original", initial
    shapes = [(n,) for n in LENGTHS] if case == "R0439" else list(MATRICES)
    for i, shape in enumerate([initial[0].shape, *shapes]):
        rng = np.random.default_rng([91012, int(case[1:]), *shape])
        x = rng.uniform(0.25, 2, size=shape).astype("f")
        x.flat[::2] *= -1
        y = rng.uniform(-1.5, 1.5, size=shape).astype("f")
        label = "changed" if i == 0 else "extra-" + "x".join(map(str, shape))
        yield label, [x, y]
        if i == 1 and case == "R0440":
            yield "negative-stride", [x[:, ::-1], y[:, ::-1]]


def flatten_inputs(y_true, y_pred):
    if any(
        type(x) is not np.ndarray or x.dtype != np.float32 or x.ndim not in (1, 2) or not x.size
        for x in (y_true, y_pred)
    ):
        raise ValueError("Expected nonempty FP32 vectors or matrices")
    if y_true.shape != y_pred.shape:
        raise ValueError("MAPE requires matching shapes in this migration")
    return y_true.ravel(order="C"), y_pred.ravel(order="C")


def execute(fn, xs):
    value = fn(*flatten_inputs(*xs)).to_numpy()
    if value.shape != (1,) or value.dtype != np.float32:
        raise ValueError("Expected the singleton FP32 result")
    return value[0]


def standalone(text):
    """Keep the input and scalar adapters with the emitted AsNumpy program."""
    return (
        text
        + "\n"
        + inspect.getsource(flatten_inputs)
        + "\n"
        + inspect.getsource(execute)
        + """
_compiled = ap.compile(forward)


def mean_absolute_percentage_error(y_true, y_pred):
    return execute(_compiled, (y_true, y_pred))


if __name__ == "__main__":
    print(mean_absolute_percentage_error(*build_inputs()))
"""
    )


# Each spawned process loads one build and retains its own compiled function
# across shape and value changes. The NumPy oracle stays in the parent.
def prepare(case, text, initial):
    global compiled, eager
    eager = b.forward(case, text, initial)
    compiled = corpus.ap.compile(eager)


def observe(use_eager, cpu, items=None, offset=0):
    global inputs, initial_counts
    os.sched_setaffinity(0, {cpu})
    if items is not None:
        inputs = []
        for v, negative in items:
            x = ev.copy_at(v, offset)
            inputs.append(x[..., ::-1] if negative else x)
        initial_counts = compiled.fusion_info()
    out = execute(eager if use_eager else compiled, inputs)
    if corpus.sync():
        raise RuntimeError("Device synchronization failed")
    hits = {k: v - initial_counts[k] for k, v in compiled.fusion_info().items()}
    return out, b.fingerprint(inputs), [] if use_eager else compiled.fusion_plan(), hits


def timed(use_eager, cpu, n):
    os.sched_setaffinity(0, {cpu})
    fn = eager if use_eager else compiled
    samples = []
    for _ in range(n + 1):
        start = time.perf_counter_ns()
        out = execute(fn, inputs)
        rc = corpus.sync()
        elapsed = time.perf_counter_ns() - start
        if rc or elapsed <= 0:
            raise RuntimeError("Invalid timed call")
        samples.append(elapsed)
        del out
    return samples[1:]


def validate(reply, reference, digest, count, use_eager):
    value, checksum, plan, hits = reply
    if checksum != digest or hits != {"fused": 0 if use_eager else count, "fallback": 0}:
        raise ValueError("Input mutation or unexpected counters")
    if [row["kind"] for row in plan] != ([] if use_eager else ["scaled_mean"]):
        raise ValueError("Unexpected MAPE plan")
    if (
        type(value) is not np.float32
        or type(reference) is not np.float32
        or not np.isfinite([value, reference]).all()
    ):
        raise ValueError("Expected two finite NumPy FP32 scalars")
    np.testing.assert_allclose(value, reference, rtol=5e-5, atol=5e-6, equal_nan=False)
    return {"value": float(value), "plan": plan, "out": b.fingerprint([value])}


def measure(pools, case, label, xs, oracle, cpus, n, index):
    digest = b.fingerprint(xs)
    ref = oracle(*xs)
    if b.fingerprint(xs) != digest or (label != "original" and ref <= 0):
        raise ValueError("Reference changed the input or the probe is trivial")
    items = [(x[..., ::-1], True) if x.strides[-1] < 0 else (x, False) for x in xs]
    cpu = cpus[index % len(cpus)]
    offset = (0, 4, 32, 128)[index % 4]
    results = {}
    for name in METHODS:
        reply = corpus.call(pools[name], observe, name == "eager", cpu, items, offset)
        results[name] = validate(reply, ref, digest, 1, name == "eager")
    samples = {k: [] for k in METHODS}
    orders = []
    for i in range(3 * len(cpus)):
        start = (index + i % len(cpus) + i // len(cpus)) % 3
        order = METHODS[start:] + METHODS[:start]
        core = cpus[i % len(cpus)]
        orders.append((core, order))
        for name in order:
            samples[name].append(corpus.call(pools[name], timed, name == "eager", core, n))
    count = 2 + len(orders) * (n + 1)
    for name in METHODS:
        reply = corpus.call(pools[name], observe, name == "eager", cpu)
        if validate(reply, ref, digest, count, name == "eager") != results[name]:
            raise ValueError(f"Changed output or route for {case} {label} {name}")
    speed = {
        key: median(
            median(x) / median(y) for x, y in zip(samples[key], samples["candidate"], strict=True)
        )
        for key in ("baseline", "eager")
    }
    return {
        "key": case,
        "label": label,
        "input": digest,
        "shape": xs[0].shape,
        "strides": xs[0].strides,
        "offset": offset,
        "reference": float(ref),
        "results": results,
        "ns": samples,
        "orders": orders,
        "calls_per_method": count,
        "speed": speed,
    }


def run(opts):
    os.environ.update(ASNUMPY_910_COST="1", ASNUMPY_910_STABLE="1", ASNUMPY_910_NUMPY_FP32="1")
    scripts = {}
    report = {
        "archive": b.sci.ARCHIVE,
        "numpy": np.__version__,
        "packages": {},
        "rounds": opts.rounds,
        "rows": [],
    }
    rows = report["rows"]
    pools = {}
    with ExitStack() as stack:
        for name in METHODS:
            package = opts.baseline if name == "baseline" else opts.candidate
            pools[name] = stack.enter_context(
                ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            )
            report["packages"][name] = corpus.call(
                pools[name], corpus.load_build, package.resolve()
            )
        packages = report["packages"]
        if (
            packages["baseline"] == packages["candidate"]
            or packages["candidate"] != packages["eager"]
        ):
            raise ValueError("Unexpected build identities")
        for case, src, text in programs(opts.archive):
            scripts[case] = standalone(text)
            oracle, initial = b.original(src)
            for pool in pools.values():
                corpus.call(pool, prepare, case, text, initial)
            for label, xs in workloads(case, initial):
                row = measure(pools, case, label, xs, oracle, opts.cpus, opts.rounds, len(rows))
                row.update(source=SOURCES[case], migration=b.sha(text.encode()))
                rows.append(row)
                print(case, label, row["speed"], flush=True)
    expected = 2 * len(SOURCES) + len(LENGTHS) + len(MATRICES) + 1
    if len(rows) != expected or len({(r["key"], r["label"]) for r in rows}) != expected:
        raise ValueError("Incomplete MAPE replay")
    report["programs"] = {key: b.sha(text.encode()) for key, text in scripts.items()}
    if opts.emit_dir is not None:
        opts.emit_dir.mkdir()
        for key, text in scripts.items():
            with (opts.emit_dir / f"{key}.py").open("x") as stream:
                stream.write(text)
    with opts.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")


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
