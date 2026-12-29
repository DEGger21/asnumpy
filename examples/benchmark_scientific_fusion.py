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

"""Reproduce realworld-v2 inference timings. Run each backend in its own environment."""

import argparse
import ast
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ARCHIVE = "b45b30594ba11884107433e8a366321da9e2c0b194c07ea6e819038a58c11336"
CASES = ("R0452", "R0459", "R0467", "R0484", "R0562")


def programs(path):
    # Execute only the five inspected functions in the exact NumPilot archive.
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Expected the original NumPilot realworld-v2 archive")
    with ZipFile(path) as z:
        for key in CASES:
            (file,) = [
                name for name in z.namelist() if f"/{key}_" in name and name.endswith("/program.py")
            ]
            yield key, z.read(file).decode()


def original(src, xp=np):
    tree = ast.parse(src)
    fn = tree.body[2]
    scope = {"np": xp}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<original>", "exec"), scope)
    driver = {"np": np}
    exec(compile(ast.Module(body=tree.body[3:-2], type_ignores=[]), "<inputs>", "exec"), driver)
    args = [driver[node.id] for node in tree.body[-2].value.args]
    constants = [v for v in args if not isinstance(v, np.ndarray)]
    arrays = [v for v in args if isinstance(v, np.ndarray)]
    return lambda *xs: scope[fn.name](*xs, *constants), arrays


def dataset(case, initial):
    yield "original", initial
    rng = np.random.default_rng(910 + int(case[1:]))
    for n in (65536, 1048576):
        shape = (n // 256, 256) if case == "R0562" else (n,)
        arrays = [
            rng.uniform(0.25 if case == "R0467" else -1, 1, size=shape).astype("f") for _ in initial
        ]
        yield str(n), arrays


def torch_program(case, torch):
    def normalize(x):
        mu = torch.mean(x, dim=0, keepdim=True)
        return (x - mu) / (torch.sqrt(torch.mean(torch.square(x - mu), dim=0, keepdim=True)) + 1)

    return {
        "R0452": lambda x, y: torch.exp(-torch.square((x - y) / 0.5) / 2.0),
        "R0459": lambda x, y: torch.mean(torch.abs(x - y)),
        "R0467": lambda x, y: torch.sqrt(torch.mean(torch.square(1 - y / x))),
        "R0484": lambda x: 0.1 * torch.exp(2.5 + 0.75 * torch.abs(x)),
        "R0562": normalize,
    }[case]


# Only the exact previously audited migrations may be loaded from a saved run.
MIGRATIONS = {
    "d3e37a191cb57b128c9cc284900eefb22b7293e6373d9ae27b8a8ee0f463bee6": "568411f81e231819a8ccb6ba600b3657b4dfb0fa23fff53160e3e8062e906f88",
    "57b99f5d22768152c88546ae20150a7d4a7092b07bfdb4215ab86a86d3c7cff0": "5a6f19f149801e1c8a9c1d3e6f09c5d11bf09c04bb5eb742f08ebee5359bdbbc",
    "a0092697e4588538014ae85be3f10c0723869f86e608f81173ac8a594bc12040": "223b951545ba6b642111415fc465228aca315cb091b92438120260ff199a7899",
    "0f1dbaa18819fd95186d0128e4fc14e8e728b08dca7b3e068cb9709e306106fc": "8a9709822b265aee2143c8cbf07aaa17e19335f3301507b8ad7c0103305f97e2",
    "ce8179bdde3478740367288bf6bf604b0186722946a60a2f28112e4cd93be26f": "b6695a1cd946f488cf518c6aeda110beeb67f3fdb1f96b91e30f78679dcb28f8",
}


def migrate(src, info):
    import inspect

    from numpilot.agents.analysis import AnalysisAgent
    from numpilot.agents.decision import DecisionAgent
    from numpilot.agents.migration import MigrationAgent
    from numpilot.closed_program import device_program, project_program
    from numpilot.engines.ast_rewrite import audit_forward_surface

    for obj in (
        project_program,
        AnalysisAgent,
        DecisionAgent,
        MigrationAgent,
        audit_forward_surface,
    ):
        path = Path(inspect.getfile(obj))
        info.setdefault("numpilot_source_hashes", {})[path.name] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    canonical = device_program(project_program(src))
    analysis = AnalysisAgent().analyze(canonical)
    if analysis.unsupported:
        raise ValueError(analysis.unsupported)
    result = MigrationAgent().migrate(canonical, DecisionAgent().plan(analysis))
    audit = audit_forward_surface(result.migrated_source)
    if audit.violations or not (audit.ap_calls == result.rewrites == result.expected_rewrites):
        raise ValueError(audit)
    return result.migrated_source


def asnumpy_program(src, info, replay):
    import ctypes
    import importlib.util
    import tempfile

    import asnumpy as ap

    sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
    key = hashlib.sha256(src.encode()).hexdigest()
    if replay:
        migrated = json.loads(replay.read_text())["info"]["migrations"][key]
        if hashlib.sha256(migrated.encode()).hexdigest() != MIGRATIONS[key]:
            raise ValueError("Replay differs from the audited migration")
        info["replay"] = True
    else:
        migrated = migrate(src, info)
    info.setdefault("migrations", {})[key] = migrated
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "migrated.py"
        path.write_text(migrated, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("migrated", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        run = ap.compile(mod.forward)

    def wrap(f):
        def call(*xs):
            value = f(*xs).to_numpy()
            if sync() != 0:
                raise RuntimeError("device synchronization failed")
            return value

        return call

    return {"eager": wrap(mod.forward), "fused": wrap(run)}, run


def prepare(opts, case, src, info):
    if opts.engine == "jax":
        import jax
        import jax.numpy as jnp

        info.update(
            jax=jax.__version__, device=str(jax.devices()[0]), backend=jax.default_backend()
        )
        original_fn = original(src, jnp)[0]
        fn = jax.jit(original_fn)

        def wrap(func):
            def call(*xs):
                return np.asarray(func(*(jax.device_put(t) for t in xs)).block_until_ready())

            return call

        return {
            "jax_eager_" + jax.default_backend(): wrap(original_fn),
            "jax_" + jax.default_backend(): wrap(fn),
        }, fn
    if opts.engine == "ge":
        import torch
        import torch_npu
        import torch_npu.dynamo.torchair as torchair

        info.update(
            torch=torch.__version__,
            torch_npu=torch_npu.__version__,
            device=torch.npu.get_device_name(0),
        )
        ref = torch_program(case, torch)
        fn = torch.compile(ref, backend=torchair.get_npu_backend(), fullgraph=True, dynamic=False)

        def wrap(f):
            def call(*xs):
                value = f(*(torch.from_numpy(v).npu() for v in xs)).cpu().numpy()
                torch.npu.synchronize()
                return value

            return call

        return {"torch_eager": wrap(ref), "torchair_ge": wrap(fn)}, None
    return asnumpy_program(src, info, opts.replay)


def observe(func, inputs):
    start = time.perf_counter_ns()
    value = func(*inputs)
    return (time.perf_counter_ns() - start) / 1000, value


def check(result, expected):
    out = np.asarray(result)
    ref = np.asarray(expected)
    if out.shape == (1,) and ref.ndim == 0:
        out = out.reshape(())
    assert out.shape == ref.shape and out.dtype == ref.dtype, (
        out.shape,
        ref.shape,
        out.dtype,
        ref.dtype,
    )
    np.testing.assert_allclose(out, ref, rtol=5e-5, atol=5e-6, equal_nan=False)
    return float(np.max(np.abs(out - ref)))


def run(opts):
    info = {
        "numpy": np.__version__,
        "python": platform.python_version(),
        "warmup": opts.warmup,
        "rounds": opts.rounds,
        "archive": ARCHIVE,
    }
    rows = []
    for case, src in programs(opts.archive):
        if opts.case and case != opts.case:
            continue
        oracle, initial = original(src)
        methods, fn = prepare(opts, case, src, info)
        if opts.engine == "asnumpy":
            methods = {"numpy": oracle, **methods}
        for scale, arrays in dataset(case, initial):
            if opts.trace:
                if scale == "65536":
                    for _ in range(3):
                        methods[opts.trace](*arrays)
                continue
            expected = oracle(*arrays)
            row = {
                "case": case,
                "scale": scale,
                "shape": arrays[0].shape,
                "input_sha256": hashlib.sha256(b"".join(t.tobytes() for t in arrays)).hexdigest(),
                "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "results": {},
            }
            for name, f in methods.items():
                cold, out = observe(f, arrays)
                row["results"][name] = {
                    "first_us": cold,
                    "max_abs_error": check(out, expected),
                    "samples_us": [],
                }
            keys = list(methods)
            for i in range(opts.warmup + opts.rounds):
                offset = i % len(keys)
                for name in keys[offset:] + keys[:offset]:
                    dt, out = observe(methods[name], arrays)
                    if i >= opts.warmup:
                        row["results"][name]["samples_us"].append(dt)
                    if i == opts.warmup + opts.rounds - 1:
                        check(out, expected)
            for result in row["results"].values():
                times = result["samples_us"]
                result.update(
                    median_us=statistics.median(times), p90_us=float(np.percentile(times, 90))
                )
            if opts.engine == "jax" and scale == "65536":
                import jax

                opts.output.with_name(case + ".jaxpr.txt").write_text(
                    str(jax.make_jaxpr(original(src, jax.numpy)[0])(*arrays))
                )
                lowered = fn.lower(*arrays)
                opts.output.with_name(case + ".stablehlo.mlir").write_text(
                    str(lowered.compiler_ir())
                )
                opts.output.with_name(case + ".hlo.txt").write_text(lowered.compile().as_text())
            if opts.engine == "asnumpy":
                row["route"] = fn.fusion_info()
                row["schedule"] = fn.fusion_plan()
                assert row["route"]["fallback"] == 0 and row["route"]["fused"] > 0
            rows.append(row)
            opts.output.write_text(json.dumps({"info": info, "rows": rows}, indent=2) + "\n")
            print(
                case, scale, [round(v["median_us"], 2) for v in row["results"].values()], flush=True
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--engine", choices=["asnumpy", "jax", "ge"], default="asnumpy")
    p.add_argument("--case", choices=CASES)
    p.add_argument("--trace", choices=["eager", "fused"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--warmup", type=int, default=9)
    p.add_argument("--rounds", type=int, default=45)
    p.add_argument(
        "--replay", type=Path, help="Use audited generated code from a previous AsNumpy result"
    )
    opts = p.parse_args()
    if (
        opts.rounds < 1
        or opts.warmup < 0
        or (opts.engine != "asnumpy" and (opts.replay or opts.trace))
    ):
        p.error("Invalid timing or backend options")
    run(opts)


if __name__ == "__main__":
    main()
