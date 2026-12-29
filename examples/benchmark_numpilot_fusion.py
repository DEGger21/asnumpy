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

"""Measure migrated functions on a 910B with ASNUMPY_ENABLE_FUSION=ON."""

import argparse
import ctypes
import gc
import json
from statistics import median
from time import perf_counter_ns

import numpy as np
from numpilot_fusion import migrate

import asnumpy as ap


def measure(run, args, roundtrip):
    sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
    calls = [run.__wrapped__, run]
    times = [[], []]
    before = run.fusion_info()["fused"]
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        for i in range(60):
            pair = []
            for idx in (0, 1) if i % 2 == 0 else (1, 0):
                start = perf_counter_ns()
                out = calls[idx](*args)
                if roundtrip:
                    out = out.to_numpy()
                if sync() != 0:
                    raise RuntimeError("NPU synchronization failed")
                elapsed = (perf_counter_ns() - start) / 1000
                if i >= 10:
                    times[idx].append(elapsed)
                pair.append(out)
            if i == 0:
                results = pair if roundtrip else [v.to_numpy() for v in pair]
                np.testing.assert_allclose(*results, rtol=5e-6, atol=1e-6)
            del pair, out
    finally:
        if gc_enabled:
            gc.enable()
    if run.fusion_info()["fused"] - before != 60:
        raise RuntimeError("Expected the 910B fused kernel on every call")
    eager, fused = map(median, times)
    return {"eager_us": eager, "fused_us": fused, "speedup": eager / fused, "samples_us": times}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trace", choices=["eager", "fused"], help="Run only three calls per pattern under msprof"
    )
    parser.add_argument("--output", default="numpilot-fusion.json")
    options = parser.parse_args()
    records = []
    rng = np.random.default_rng(104)
    shapes = [(512, 128)] if options.trace else [(8,), (512, 128), (1024, 1024)]
    for shape in shapes:
        hosts = [rng.random(shape, dtype=np.float32) + 0.25 for _ in range(3)]
        device = [ap.ndarray.from_numpy(x) for x in hosts]
        for name in ("affine", "normalize"):
            forward = migrate(name)
            if options.trace:
                call = forward if options.trace == "fused" else forward.__wrapped__
                for _ in range(3):
                    call(*device)
                if options.trace == "fused" and forward.fusion_info()["fused"] != 3:
                    raise RuntimeError("Fused backend unavailable")
                continue
            for inputs, scope in ((device, "resident"), (hosts, "roundtrip")):
                result = measure(forward, inputs, scope == "roundtrip")
                records.append({"program": name, "shape": shape, "scope": scope, **result})
                print(name, shape, scope, f"{result['speedup']:.2f}x")
    if not options.trace:
        with open(options.output, "w", encoding="utf-8") as stream:
            json.dump(records, stream, indent=2)


if __name__ == "__main__":
    main()
