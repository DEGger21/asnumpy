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

"""Checked NumPilot-scientific migrations and original array drivers for realworld-v2."""

import argparse
import ast
import hashlib
import json
import linecache
from pathlib import Path
from zipfile import ZipFile

import benchmark_scientific_fusion as sci
import numpy as np

# Source and NumPilot output digests, reviewed together before execution.
REVIEWED = {
    "R0174": (
        "edc65f6379a5b834b54be39fbba7beb0c7962aeb9cddf9937df5c759ac9e5d34",
        "fbd76ebe4af6fb6a7d7a352c36b706d15b7bf6316ecf3133e6ab5792e2253f92",
    ),
    "R0221": (
        "cf7205c2940433395f49a165aca5f6ae01a7bfb725532aea9685d23f34dddebf",
        "2f3828b06e0a00d9f8b6d24b61bddb161d81a301c16f4cc979d4a65e1a105497",
    ),
    "R0251": (
        "ab08b589e41ad00da2ea5a26601604f556b31c77c85064ce6db96de27660ee9a",
        "d31e95cba54957424673494c17e02297cb99138908e485e3bc800b34cef4cc38",
    ),
    "R0271": (
        "0ed06e949eea0e29e333622a243cc215ee104fe8a346717eaed8c9ee4f25c7e2",
        "b45896cdec8d5630652eeca745af41ba42e5aa5281f577e560dd1861b429bb68",
    ),
    "R0384": (
        "ceac66c214a86213da2e9206c12bcea44a16fd757cbf47207de21c8f3ddeb7cb",
        "003d5a0e3bd39594a71cc961bdec151d56a22935fd6b0bc05831bfb20ccf4f86",
    ),
    "R0407": (
        "bd0923461ee691fb1e635af1ca144c5ce11975ca802a51a9ed4880b5779f5d2a",
        "406a2a9b9d6aef76f3dcdc8faee975ad8bf1bd7695abbb07b58505f4b0e87006",
    ),
    "R0463": (
        "fe0f0c141b3e14c660a7f1c0a81551c4e7bc2107ff7df134e93188e4fb37e8ea",
        "0b349e8e8bcc72f3b1d80ac285d1f5608ba6b67a50d6d02eb2d4b388bedd5890",
    ),
}
EXTRA = ((512, 128), (2048, 256), (8192, 128), (16384, 4), (3073, 129))
MATRIX_CASES = ("R0174", "R0221", "R0251", "R0384")
MATRIX_EXTRA = ((64, 8), (3073, 129), (16384, 4))
TOTAL = 3 * (len(sci.CASES) + len(REVIEWED)) + len(EXTRA) + len(MATRIX_CASES) * len(MATRIX_EXTRA)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(xs):
    return sha(b"".join(x.tobytes() for x in xs))


def programs(path, info):
    if sha(path.read_bytes()) != sci.ARCHIVE:
        raise ValueError("Expected the pinned NumPilot realworld-v2 archive")
    with ZipFile(path) as archive:
        for case in (*sci.CASES, *REVIEWED):
            (file,) = [
                p for p in archive.namelist() if f"/{case}_" in p and p.endswith("/program.py")
            ]
            src = archive.read(file).decode()
            key = sha(src.encode())
            if case in REVIEWED:
                expected, digest = REVIEWED[case]
                if key != expected:
                    raise ValueError(f"Source mismatch for {case}")
            else:
                digest = sci.MIGRATIONS[key]
            text = sci.migrate(src, info)
            if sha(text.encode()) != digest:
                raise ValueError(f"Unexpected migration for {case}")
            yield case, src, text


def original(src):
    # Preserve non-array arguments in place, including K before f0 in R0174.
    tree = ast.parse(src)
    fn = tree.body[2]
    scope = {"np": np}
    exec(compile(ast.Module(body=tree.body[2:-2], type_ignores=[]), "<driver>", "exec"), scope)
    args = [scope[node.id] for node in tree.body[-2].value.args]
    slots = [i for i, x in enumerate(args) if isinstance(x, np.ndarray)]
    initial = [args[i] for i in slots]

    def oracle(*xs):
        actual = args.copy()
        for i, value in zip(slots, xs, strict=True):
            actual[i] = value
        return scope[fn.name](*actual)

    return oracle, initial


def forward(case, text, initial):
    file = f"<{case}-{sha(text.encode())}>"
    linecache.cache[file] = len(text), None, text.splitlines(True), file
    scope = {"__name__": f"migrated_{case}"}
    exec(compile(text, file, "exec"), scope)
    for a, b in zip(initial, scope["build_inputs"](), strict=True):
        if a.dtype != b.dtype or not np.array_equal(a, b):
            raise ValueError(f"Input mismatch in {case}")
    return scope["forward"]


def data(case, initial):
    if case in sci.CASES:
        yield from sci.dataset(case, initial)
        if case == "R0562":
            for h, w in EXTRA:
                rng = np.random.default_rng([20261230, h, w])
                yield f"extra-{h}x{w}", [rng.uniform(-1, 1, (h, w)).astype("f")]
        return
    yield "original", initial
    matrix = case in MATRIX_CASES
    shapes = ((256, 256), (4096, 256), *MATRIX_EXTRA) if matrix else ((65536,), (1048576,))
    for j, shape in enumerate(shapes):
        rng = np.random.default_rng([910, int(case[1:]), *shape])
        xs = []
        for k, x in enumerate(initial):
            # Retain the row broadcasts and keep square roots and divisors in domain.
            positive = (case, k) in (("R0174", 1), ("R0463", 0))
            xs.append(rng.uniform(0.25 if positive else -1, 1, size=shape[-x.ndim :]).astype("f"))
        yield str(np.prod(shape)) if j < 2 else f"extra-{shape[0]}x{shape[1]}", xs


def benchmark(args):
    import ctypes
    import os
    import statistics
    import time

    import asnumpy as ap
    from asnumpy import _core

    if not hasattr(_core, "_normalize_host_tile"):
        raise RuntimeError("Rebuild AsNumpy with ASNUMPY_ENABLE_FUSION=ON")
    sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
    sync.argtypes = []
    sync.restype = ctypes.c_int
    info = {
        "archive": sci.ARCHIVE,
        "numpy": np.__version__,
        "policy": {k: os.getenv(k, "0") for k in ("ASNUMPY_910_STABLE", "ASNUMPY_910_COST")},
        "warmup": args.warmup,
        "rounds": args.rounds,
    }
    rows = []
    for case, source, text in programs(args.archive, info):
        oracle, initial = original(source)
        eager = forward(case, text, initial)
        compiled = ap.compile(eager)
        for scale, xs in data(case, initial):
            before = fingerprint(xs)
            expected = np.asarray(oracle(*xs))
            timings = {"eager": [], "compiled": []}
            methods = (("eager", eager), ("compiled", compiled))
            for i in range(-args.warmup, args.rounds):
                for name, fn in methods[:: -1 if i % 2 else 1]:
                    start = time.perf_counter_ns()
                    out = fn(*xs).to_numpy()
                    if sync():
                        raise RuntimeError("Device synchronization failed")
                    elapsed = (time.perf_counter_ns() - start) / 1000
                    if i >= 0:
                        timings[name].append(elapsed)
                    if i in (-args.warmup, args.rounds - 1):
                        if out.shape == (1,) and expected.ndim == 0:
                            out = out.reshape(())
                        if (
                            out.dtype != expected.dtype
                            or out.shape != expected.shape
                            or not np.isfinite(out).all()
                        ):
                            raise ValueError(f"Unexpected output for {case} {scale} {name}")
                        np.testing.assert_allclose(out, expected, rtol=5e-5, atol=5e-6)
                    del out
            if before != fingerprint(xs):
                raise RuntimeError("An input changed during measurement")
            us = {k: statistics.median(t) for k, t in timings.items()}
            plan = compiled.fusion_plan()
            rows.append(
                {
                    "case": case,
                    "scale": scale,
                    "input_sha256": before,
                    "source_sha256": sha(source.encode()),
                    "migration_sha256": sha(text.encode()),
                    "median_us": us,
                    "samples_us": timings,
                    "plan": plan,
                }
            )
            print(case, scale, us, [s["kind"] for s in plan] or ["fallback"])
    if len(rows) != TOTAL:
        raise RuntimeError("Incomplete run")
    args.output.write_text(json.dumps({"info": info, "rows": rows}, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=30)
    opts = parser.parse_args()
    if opts.rounds < 1 or opts.warmup < 1:
        parser.error("Both counts must be positive")
    if opts.output.resolve() == opts.archive.resolve():
        parser.error("The output must differ from the input archive")
    benchmark(opts)
