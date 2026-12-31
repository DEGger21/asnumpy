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

"""Alternating isolated stock builds with a NumPy-only parent judge."""

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median

import benchmark_fusion_routing as b
import numpy as np
from extract_fusion_tasks import inventory


def copy_at(x, offset):
    buf = np.empty(x.size + 1024, dtype=np.float32)
    k = ((offset - buf.ctypes.data) % 4096) // 4
    v = buf[k : k + x.size].reshape(x.shape)
    v[:] = x
    return v


def worker(pipe, package):
    try:
        sys.path.insert(0, str(package))
        import asnumpy as ap
        from asnumpy import _core, _fusion

        sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
        core, python = Path(_core.__file__), Path(_fusion.__file__)
        if (
            core.resolve().parent != (package / "asnumpy").resolve()
            or python.resolve().parent != core.resolve().parent
        ):
            raise RuntimeError("The worker imported a different build")
        pipe.send({"core": b.sha(core.read_bytes()), "fusion": b.sha(python.read_bytes())})
        active = None
        while True:
            msg = pipe.recv()
            if msg is None:
                break
            if msg[0] == "start":
                _, key, text, items, offset, cpu = msg
                os.sched_setaffinity(0, {cpu})
                xs = [copy_at(x, offset) for x in items]
                if active != key:
                    f = ap.compile(b.forward(key, text, xs))
                    active = key
                initial = f.fusion_info()
                leased = 0
            elif msg[0] == "time":
                _, cpu, n = msg
                os.sched_setaffinity(0, {cpu})
                samples = []
                for i in range(n + 1):
                    t = time.perf_counter_ns()
                    out = f(*xs).to_numpy()
                    rc = sync()
                    dt = time.perf_counter_ns() - t
                    if rc:
                        raise RuntimeError(rc)
                    leased += int(not out.flags.owndata)
                    if i:
                        samples.append(dt)
                    del out
                pipe.send(samples)
                continue
            elif msg[0] != "end":
                raise ValueError(msg[0])
            out = f(*xs).to_numpy()
            if sync():
                raise RuntimeError("device synchronization")
            diff = {
                k: v - initial[k] for k, v in f.fusion_info().items() if k in ("fused", "fallback")
            }
            leased += int(not out.flags.owndata)
            pipe.send((out, b.fingerprint(xs), f.fusion_plan(), diff, leased))
            del out
    except BaseException:
        pipe.send({"error": traceback.format_exc()})


def judge(key, ref, reply, digest):
    out, checksum, plan, hits, *leases = reply
    if checksum != digest:
        raise ValueError(f"Input changed for {key}")
    y, expected = b.compare_outputs(key, out, ref)
    if not (
        y.shape == expected.shape
        and y.dtype == expected.dtype
        and np.isfinite(y).all()
        and np.isfinite(ref).all()
    ):
        raise ValueError(f"Unexpected output for {key}")
    np.testing.assert_allclose(y, expected, rtol=5e-5, atol=5e-6, equal_nan=False)
    return {
        "out": b.fingerprint([out]),
        "shape": out.shape,
        "dtype": str(out.dtype),
        "plan": plan,
        "hits": hits,
        "leased": leases[0] if leases else 0,
        "max_abs": float(np.abs(y - expected).max()),
    }


def measure(pool, key, text, src, label, xs, fn, n, cpus, idx):
    ref = np.asarray(fn(*xs))
    digest = b.fingerprint(xs)
    offset = (0, 4, 32, 128)[idx % 4]
    names = list(pool)
    starts = {}
    for name, p in pool.items():
        p.send(("start", key, text, xs, offset, cpus[idx % len(cpus)]))
        starts[name] = judge(key, ref, receive(p), digest)
    samples = {v: [] for v in names}
    orders = []
    for j in range(2 * len(cpus)):
        shift = (idx + j % len(cpus) + j // len(cpus)) % len(names)
        order = names[shift:] + names[:shift]
        cpu = cpus[j % len(cpus)]
        orders.append([cpu, order])
        for name in order:
            p = pool[name]
            p.send(("time", cpu, n))
            block = receive(p)
            if len(block) != n or any(type(t) is not int or t <= 0 for t in block):
                raise ValueError("Missing or invalid sample")
            samples[name].append(block)
    for name, p in pool.items():
        p.send(("end",))
        end = judge(key, ref, receive(p), digest)
        hits = end.pop("hits")
        first = starts[name].pop("hits")
        initial_leases = starts[name].pop("leased")
        leases = end.pop("leased")
        route = "fused" if end["plan"] else "fallback"
        counts = {k: int(k == route) for k in ("fused", "fallback")}
        total = 2 + 2 * len(cpus) * (n + 1)
        if (
            leases != initial_leases * total
            or end != starts[name]
            or first != counts
            or hits != {k: v * total for k, v in counts.items()}
        ):
            raise ValueError(f"Output, routing or counters changed for {key} {label} {name}")
        if bool(end["plan"]) == (key in b.FALLBACK_CONTROLS):
            raise ValueError(f"Unexpected route for {key} {label} {name}")
        starts[name]["hits"] = hits
        starts[name]["leased"] = leases
    times = {k: median(median(t) for t in v) / 1000 for k, v in samples.items()}
    ratio = {
        k: median(median(a) / median(c) for a, c in zip(v, samples["candidate"], strict=True))
        for k, v in samples.items()
        if k != "candidate"
    }
    row = {
        "key": key,
        "label": label,
        "offset": offset,
        "source": b.sha(src.encode()),
        "migration": b.sha(text.encode()),
        "input": digest,
        "reference": b.fingerprint([ref]),
        "shape": [x.shape for x in xs],
        "results": starts,
        "ns": samples,
        "orders": orders,
        "us": times,
        "speed": ratio,
    }
    print(
        idx,
        key,
        label,
        [(v, round(x, 3)) for v, x in ratio.items()],
        [p["kind"] for p in starts["candidate"]["plan"]],
        flush=True,
    )
    return row


def receive(pipe):
    if not pipe.poll(90):
        raise TimeoutError("Timed out waiting for the 910 worker")
    result = pipe.recv()
    if isinstance(result, dict) and "error" in result:
        raise RuntimeError(result["error"])
    return result


@contextmanager
def launch(package):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=worker, args=(child, package))
    process.start()
    child.close()
    try:
        yield parent, receive(parent)
    finally:
        if process.is_alive():
            try:
                parent.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
        parent.close()
        process.join(15)
        if process.is_alive():
            process.terminate()
            process.join(5)
    if process.exitcode != 0:
        raise RuntimeError(f"Worker exited with {process.exitcode}")


def run(opts):
    # Strictly bind review, input shapes and precision to the same pinned corpus.
    tasks = inventory(opts.archive)
    reviewed = {r["case"]: r for r in tasks["rows"] if r["status"] == "reviewed"}
    os.environ.update(ASNUMPY_910_STABLE="1", ASNUMPY_910_COST="1", ASNUMPY_910_NUMPY_FP32="1")
    report = {
        "archive": tasks["archive"],
        "contract": tasks["contract"],
        "pinned_output": os.getenv("ASNUMPY_910_PINNED_OUTPUT") == "1",
        "env": np.__version__,
        "n": opts.rounds,
        "packages": {},
        "rows": [],
    }
    pool = {}
    rows = report["rows"]
    with ExitStack() as stack:
        for name, package in (("baseline", opts.baseline), ("candidate", opts.candidate)):
            pool[name], report["packages"][name] = stack.enter_context(launch(package.resolve()))
        if report["packages"]["baseline"] == report["packages"]["candidate"]:
            raise ValueError("Identical builds")
        for key, src, text in b.programs(opts.archive, report):
            task = reviewed[key]
            fn, initial = b.original(src)
            start = len(rows)
            for label, xs in b.data(key, initial):
                row = measure(
                    pool, key, text, src, label, xs, fn, opts.rounds, opts.cpus, len(rows)
                )
                row["signature"] = task["signature"]
                rows.append(row)
            if len(rows) - start != 1 + len(task["workloads"]["additional_shapes"]):
                raise ValueError(f"Incomplete workload for {key}")
    if len(rows) != b.TOTAL or len({(r["key"], r["label"]) for r in rows}) != b.TOTAL:
        raise ValueError("Incomplete replay")
    with opts.output.open("x") as f:
        json.dump(report, f, allow_nan=False)
        f.write(chr(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=6)
    opts = parser.parse_args()
    opts.cpus = opts.cpus or sorted(os.sched_getaffinity(0))[:4]
    if opts.rounds < 1 or opts.output.exists() or not set(opts.cpus) <= os.sched_getaffinity(0):
        parser.error("Use a fresh output path, available CPUs and positive rounds")
    run(opts)
