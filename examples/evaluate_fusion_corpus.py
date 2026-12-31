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

"""Check pinned NumPilot migrations, including multiple outputs.

Only pairs that both pass the NumPy oracle contribute speedups. When the
candidate fixes an invalid baseline, retain the matched times and a separate
diagnostic ratio to expose the cost of the fix. A wrong baseline cannot
establish a speedup at equivalent accuracy.
"""

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import benchmark_fusion_routing as b
import evaluate_fusion_tasks as ev
import numpy as np
from extract_fusion_tasks import inventory

# Reviewed source and migration pairs for the separate extension cohort.
# The original 70-program benchmark remains unchanged.
REVIEWED = {
    "R0002": (
        "e2707fb3feabc9edad6de6d671dc3d104f4fbeeb780dae7228fc7f09ea7700ba",
        "8b03f48235e41142a90e63a56d669f677d6a654acaaa3fb4fab7f8f5a36c26ff",
    ),
    "R0003": (
        "9941aa3044ef97676f981dc14644379ff44fe0e6f41f891e24fbd513ac5bce23",
        "2f12fc02841bec35d2c9d5e8a99ad7fb7988bd4b9c8942d8a1116c56e2c18060",
    ),
    "R0004": (
        "3efa242144dfc12a73c4f19018d09752c1f9e4ecff201348270e60ff527234d4",
        "6385684f6ad0bc1322e1712457a1d74c5cfad3a0e03d567bf22aa4c6750a109f",
    ),
    "R0005": (
        "49c5f6cba8aab53c7c4be5c557dca09f1b27b8482675d9e3dc073730fa9da957",
        "9f9f521adb21b295d7236930d1a369423bd307eafda798891a1f671d58192071",
    ),
    "R0028": (
        "956df13cbdc1471058cb76a11b83c1fd81c6b6d475687c63c5849963ffa7bb51",
        "dc28a3d7feff2c09bf078b7f1f2870fb87503d77f07f5689fdaff267fa1a4552",
    ),
    "R0044": (
        "e9198a1ff12357976a04b3fec9ae83ab59f53a22044636ccd20d8775d7a5949a",
        "5b66375d2704204754c038bd0ba49f1ad0462a8bdd966a42cf489ab256f0f5cb",
    ),
    "R0095": (
        "ce9b5f2d6c48d7f60dea547a527df2f5e4c06124ff4cbad4fee3d6056ce91daf",
        "c1fd70d30e8198f62df4ca8cb87555b5f0fcaabe0af00d8dfcbc7e0bf3befa5a",
    ),
    "R0096": (
        "a3cc9ef03b462404cd49cac5467f957ad9d83af63dd46a1dd371e664743a56e2",
        "1e29dc991137a2d8acb08e08b7b0ef2811d27322b1063e70492c965909c6e0b4",
    ),
    "R0140": (
        "3d5a11f81e53fdca1574c8488d0f50e7ea950ebda175a78d7c7197549e7ea7ec",
        "6bd5844e549a48cae0e1ddb2e210fc569627879e7504cef84c33304081d25272",
    ),
    "R0141": (
        "fdb4a98e47fb247021157b05d08387acc314a399044e12c9979604eb81ac448b",
        "e0be8307f981175831d09d77eb48f1afe3b011ce155080bc44aca5479b5e62fb",
    ),
    "R0146": (
        "bdc2f2f089484402b53a2d039920327e61c48c2488067dd3bcb506c20f535e2b",
        "ac6a4f2f6fd9406d362dd08d16186a56e87d568138a3d77022cb97d25644d6c6",
    ),
    "R0147": (
        "1b844e4edf1456c6d38b83c387ab113394f2f7de4224f22ed244901df6f93bd9",
        "60a3f9f5a6f50fd77e62472ddc57bb72f58c07cfee25cef1e44d8caf077d1a79",
    ),
    "R0163": (
        "811901eb1496fed24df6872c352cd25ff0ecaa878665ddf875af90632b1014b2",
        "bea5866fff9d6ec65eea9611b5e9654761e1a46a7db29f27ce6203c0726be725",
    ),
    "R0164": (
        "be208b267611a955d9b77bbf55ab1ec3e6df7ebf5af3e6d569a60b1ff347f518",
        "cddc171ab2ebb292536d73ec8a966f212830f02252a5679cfeca4c12a57422d8",
    ),
    "R0202": (
        "34d5145ae77b0e35d431cbf41bf5afcefe34d8e76368eaa28a9e3a51b3639b01",
        "f5c0ba5b4ce958983d561eb04f357dfad93b509e5a86120cf57846f3ac47f83e",
    ),
    "R0203": (
        "1581846077437b433b94f1ecca5e201f648b72bda659e39fdc3bcb6e085e9028",
        "01a099f54ccbb3b58d0897abaf174dc77ee12a31d073798a0d5385fbce68a838",
    ),
    "R0204": (
        "5590d7a0fa9bffe602bb263afaa14600b125eaadd95d7661733bdeeffebf12ea",
        "18cf1e7663a6098450d57c9bbafd7949a0db3769a45f8fcebd27f94bc8effe77",
    ),
    "R0205": (
        "7f7178e1d587dc49d44d60dd337b45f62ad68e50a6fd28175b890bb57d5dcf3d",
        "884f9e6ab58ee01a9fac2501e49ecdab7a706ce32e6aef7a0109e76051125deb",
    ),
    "R0208": (
        "9bd6d8aa6d7433ddf86d526a1056c40f1affddec5cf4b76915a2e5f6769142b0",
        "5aee1f71387bf9058c294aed51865fe457b41f6277eacc84a164cef5d0479d6f",
    ),
    "R0213": (
        "bbee5661c9c61c87259fe574d1271569b26ee15a7e4bb11b0807ecf5063ca153",
        "a7939f2dbf73d911a90aa78f81308bd3c0a24171dac44865c4fe89b5cfdf8b3e",
    ),
    "R0214": (
        "0912f162698420f1900248b3cee72f2db96f5071947617c8ffb4bb7738fe21b9",
        "afdd18d0ca614804e99300d8d620ab77c8b12c66862009fe87ba401ca6bfb893",
    ),
    "R0215": (
        "854e2adb58a1e0eeca354f3811b6ea511db95e6def05fe145e456a74f0da578a",
        "9e567af0cc05f76d7f194700f76c8b37158bafc06507007978a0f5d99b4896dc",
    ),
    "R0219": (
        "0d8d8eba72fe7eaaf78b4cddd3b2474fbb45c4e55ed1457a071b6072fbdeb14d",
        "a58dba5577df4d28b777b096ce556fcb9bb2dcc6b753e02bd2d7c104c3b410a0",
    ),
    "R0288": (
        "5032e0178b722b88d3328eb30a9653b788938df7cc26d646aa04bfd828d16b5c",
        "5567c841177171e262888cc0169a15030484d15601739f66af97cc8dc97f657e",
    ),
    "R0289": (
        "152e26d679cc2e05ebb5a363688ef501c2d4fddb07dfe502b7ec9a37d78e5e94",
        "314cdedc30e0a4593a0e12b6ecfcdb40739cc67c7d3ca0d5ba7c98a6f83a4a20",
    ),
    "R0302": (
        "2bebe3e19e86856c0881fb372091ecb505df5f3802af67d52ebea727aed80d24",
        "bb61296eab5881a15bf1a297d43d6077c0e8185d6c45c2e02faab69a1ec87f91",
    ),
    "R0310": (
        "8b0d46d0d284a5977f81c4bb33eedf25104143750a96b5231245892c8041f68b",
        "b710b7d4cc843739d5cce4ef9c91c6b952d4864a51b287887272ed2ab7c9edcb",
    ),
    "R0311": (
        "63756d7e5a09ea48d8dfe39ba295efd5f77023951383043a938d8d7144a173ec",
        "b3ae1b4e15ee3239c0b7babe1d2bad84a8d41a11abbbe4245c16ed062a51aa93",
    ),
    "R0327": (
        "f055e82da7ff0a1e641910ea5bc400776381615d62d103179697c20565df54a1",
        "0eece1a58806e0627df232dd2cfa77dad63034c867d170eac896373ac9e9644d",
    ),
    "R0328": (
        "8d64324bbe11c51f6eeecb2d331f0b1d53227a1969c7b1ffbcd8f08a184f30db",
        "b08562c7faf5d0c8eb1b1f0e3336cca83f13da804cdb52eade976f1e3e8f9a70",
    ),
    "R0329": (
        "1a471cbe31b705a4aa5bd6bf634c19043307d6ac8deb5fa507b44bd6be872f24",
        "804ecea199e433d0a7f23d288ea2754c63f7b5dbd7a9eaaca2cbabac26a4cd03",
    ),
    "R0330": (
        "f7af6c1ac5ef3338c7805f5b1e97e9727a6caf265be747b56d2d0d92ca164a75",
        "570e5c3ff3dc55ad68cf86342331d9cd54149dd49b68cad16f4a7bc7a5fb20ed",
    ),
    "R0347": (
        "8b974b03804c1359bb445b35a1f366b1a7bfa8227b540775ecfcb72835af5706",
        "7fcee45627db8eb9e9bb5f7e2e12b58f5b379af73a8e7d39ce00d4913e1e4021",
    ),
    "R0348": (
        "41139e26d2bc9427a9dedd4a65563796d4730f964fffed7d52728cc4d6738d38",
        "6a0946cde9b856b64595539c40787734742e1743d1dc911163bf4ab1d327aeb9",
    ),
    "R0380": (
        "2cf7476254b9176dc58cccc6f51a78d740b485805e7efd6971c450a92d1a46cc",
        "4b7fe580900c0e4a724a0fd96a0b0373e3213afa31797246c98f961bc6a16f86",
    ),
    "R0381": (
        "b39983e749952c226c05143cece97e3f20819afef3a86a7d8cfc3ba381d8c9e4",
        "4fe755efe710ff86325c534ffa059191d56469b6d793b4d7f7ec25eface58935",
    ),
    "R0382": (
        "5f208081183f4288300e3079b10e270bdef0a48e7a77c717a983912a6afb2be2",
        "e8286f6425c2812f103036b50e3fa457c9cf03fde6f8da85b86f24744448b662",
    ),
    "R0383": (
        "5de2b7eb021828b11c51959990107dacffb99a19744bc4fd39469b04fd59b5ca",
        "37637ef5df6fadf8fb9ddfb2153ef7ef0bf479c3cba14a5df56e97003fdb93a4",
    ),
    "R0391": (
        "40dd0c60ab4d4905b0595520f77bc99d7d72ef843ab1cf912b932dcd5ec2f6ad",
        "e8286f6425c2812f103036b50e3fa457c9cf03fde6f8da85b86f24744448b662",
    ),
    "R0392": (
        "cf0b7dbe64e7364e88a8ff6ff2948ad26cf6b04c56506fe8c87f88fab87bcc58",
        "37637ef5df6fadf8fb9ddfb2153ef7ef0bf479c3cba14a5df56e97003fdb93a4",
    ),
    "R0393": (
        "0715998300b33da83db8e3ca12e210b510fc7acf63e12fb9b3f5af648f096fe4",
        "4b7fe580900c0e4a724a0fd96a0b0373e3213afa31797246c98f961bc6a16f86",
    ),
    "R0394": (
        "b5091d3d83c3d134a2c74dacd683bd36d8e9c86751a7965466fdf8cfca388ad1",
        "4fe755efe710ff86325c534ffa059191d56469b6d793b4d7f7ec25eface58935",
    ),
    "R0398": (
        "79d56820d2bd1d227f001a4d4e28089447ea88cd68b979fa24c0b8f715fa6f94",
        "cdf50bc60d2caa9f693dcbb1d05be4ba265e5141288b27731bab4ea7648681bf",
    ),
    "R0399": (
        "c0b201702cc130ec19f2fa53be16340bd0cd458929701198ed634341ddfd75e2",
        "0f03a0bdb54cb77d540ee754bbd41ae548b9d8df3e4b14e9edacd45f5cc13f1b",
    ),
    "R0400": (
        "b3c3b4a28718f69b0fa07c7e111ddf10e5638cbbdcc765bc660fc0afacebab71",
        "4b7fe580900c0e4a724a0fd96a0b0373e3213afa31797246c98f961bc6a16f86",
    ),
    "R0401": (
        "471a3e7390a1110d07c8e6d7c84da96e11abb828ea841335a19d07fd23698dfa",
        "4fe755efe710ff86325c534ffa059191d56469b6d793b4d7f7ec25eface58935",
    ),
    "R0402": (
        "2e04379b684e63df39120c89df1680afc4c02507caeb6a34af9739bb8f723c32",
        "17d9b56879b7ae2622a9f27956a7aa5bb8d79af6609430ded4209407f6656008",
    ),
    "R0403": (
        "bf548eff61669a083b25b6e1da12395a56786f2c1921c89e5a71a5e8dfc06c76",
        "6c861b58abe73426b6df5d5009e7a94d4b76740f5d50d5b57f72ff4124305cc3",
    ),
    "R0414": (
        "04e6e16844f1d6065efe0ab5799cd5ad3343ada27604a7eec26dc8a2eea36b1d",
        "f02b95ecf8d2191084f5e218ee5072e63d5975aa72aa85a3f96a3c0b1704b50c",
    ),
    "R0415": (
        "5556f3480e8c84c7508f5de55587398b5cfd1dd939bf345150d2b39cda7ec0cc",
        "ee8f227223c9df9e5499231861ca33a16bafdf8b131f8e702564320c27e7c172",
    ),
    "R0416": (
        "2a35a56a6b189657b71d1ef1a4c34383cd4c4b9643bfcf8ca8d0bc00620f022b",
        "d13ef676c1ad83f8e43159c4f86025cbe7782093c0b675dd1ad95ffd128a2872",
    ),
    "R0417": (
        "d4187f647987eeb0cd6faa259381410230be9e681de99e28f8fea9801bca8426",
        "cee5c33bff0b9652ee455b0978833c080513382ccaa65812750d3cfea55f9f27",
    ),
    "R0423": (
        "6fab3d62717dfde21545efa50077b3f92fb2342c24a0313c2cf076f8e133570e",
        "e00f598064f0708651a874e3752087df9d70472f342f4fceebd5e82fcf30fdbc",
    ),
    "R0425": (
        "927ddf9503233e80e70eb637263308d0f01e70359ce66ad537964fcc49fcf515",
        "7930c53fb3186efc5fcfef5e9afe8cd990f14071d004785211993c125dbfbe98",
    ),
    "R0426": (
        "d431461a9d741bd2700dbe1d47fdd00a3604e8b80f6f6439e2b200b79477d94c",
        "c5572f4fcf7d6f39231cd2bd125af8270213457954cd41683fbb56f610b5dcdc",
    ),
    "R0465": (
        "640fea2b5280e0db8ae56a779d43ec1ac3e5a8d8550818d4b16903791491cfb3",
        "87d77c2601a63bacafc5798cb284217090cd696991f0404b39a158018ac754a3",
    ),
    "R0466": (
        "69d547879ab4661c040b53045a7c945632ac8d58c45127388640739c4811aede",
        "93f25cee1de188aed179b89748de0522fff3f1bb2a9aa0979c352007e9cc919d",
    ),
}

# NumPilot flattens these nested 2x2 returns in row-major order.
ROTATIONS = {"R0213", "R0425", "R0426"}
SCALARS = {"R0208": (1,), "R0214": (1,), "R0215": (1, 1), "R0423": (1,)}
THREE = {"R0329", "R0330", "R0347", "R0348"}


def programs(archive, report):
    tasks = inventory(archive)
    pending = {row["case"]: row for row in tasks["rows"] if row["status"] == "review_required"}
    if set(pending) != set(REVIEWED):
        raise ValueError("Migration inventory changed")
    with ZipFile(archive) as z:
        for case, row in pending.items():
            src = z.read(row["path"]).decode()
            text = b.sci.migrate(src, report)
            if (b.sha(src.encode()), b.sha(text.encode())) != REVIEWED[case]:
                raise ValueError(f"Digest mismatch for {case}")
            yield case, src, text, row["signature"]


def workloads(case, initial):
    # Preserve the original, even for singular generated drivers. Each new
    # workload is independent of the original and preserves row broadcasts.
    yield "original", initial
    for j, (h, w) in enumerate(((31, 17), (64, 127), (33, 257))):
        rng = np.random.default_rng([91012, int(case[1:]), h, w])
        xs = []
        for i, x in enumerate(initial):
            shape = (
                (h, w)
                if x.ndim == 2
                else (w,)
                if any(a.ndim == 2 for a in initial)
                else (2047 + j,)
            )
            low, high = -0.85, 0.85
            if case in ("R0140", "R0141", "R0163", "R0164") and i >= len(initial) - 2:
                # Nonzero length, and c safely above |v|.
                low, high = 1.25, 2
            if case in ("R0214", "R0215", "R0219", "R0302", "R0327", "R0328"):
                low, high = 0.25, 1
            if case in ("R0288", "R0289") and i == 1:
                low, high = 2, 32
            if case == "R0423" and i == 0:
                a = rng.choice([-1, 1], size=shape)
            else:
                a = rng.uniform(low, high, shape)
            xs.append(a.astype("f"))
        yield "extra-" + "x".join(map(str, max((x.shape for x in xs), key=len))), xs


def reference(case, raw):
    if case in ROTATIONS:
        if (
            not isinstance(raw, list)
            or len(raw) != 2
            or any(not isinstance(v, list) or len(v) != 2 for v in raw)
        ):
            raise ValueError("Expected a 2x2 list")
        raw = tuple(v for row in raw for v in row)
    if isinstance(raw, (list, tuple)):
        expected = 4 if case in ROTATIONS else 3 if case in THREE else 2
        if len(raw) != expected:
            raise ValueError(f"Unexpected original arity for {case}")
        return tuple(np.asarray(v) for v in raw)
    return np.asarray(raw)


def components(value):
    return value if isinstance(value, tuple) else (value,)


def compare(case, ref, out):
    if type(ref) is not type(out) or len(components(ref)) != len(components(out)):
        raise ValueError(f"Unexpected output structure for {case}")
    parts = []
    for i, (r, v) in enumerate(zip(components(ref), components(out), strict=True)):
        shape = SCALARS.get(case, r.shape)
        if (
            not isinstance(v, np.ndarray)
            or v.shape != shape
            or v.dtype != r.dtype
            or r.dtype != np.float32
        ):
            raise ValueError(f"Unexpected shape or dtype for {case} output {i}")
        if case in SCALARS and r.shape != ():
            raise ValueError(f"Expected a scalar reference for {case}")
        y = v.reshape(r.shape)
        valid = np.isfinite(r)
        finite = np.isfinite(y)
        bad = valid & ~np.isclose(y, r, atol=5e-6, rtol=5e-5, equal_nan=False)
        error = np.abs(np.subtract(y, r, out=np.zeros_like(y), where=valid & finite))
        parts.append(
            {
                "index": i,
                "shape": shape,
                "dtype": str(y.dtype),
                "reference": b.fingerprint([r]),
                "out": b.fingerprint([v]),
                "reference_nonfinite": int((~valid).sum()),
                "actual_nonfinite": int((~finite).sum()),
                "bad": int(bad.sum()),
                "max_abs_finite": float(np.max(error)),
            }
        )
    return parts


def load_build(package):
    global ap, sync
    sys.path.insert(0, str(package))
    import asnumpy as ap
    from asnumpy import _core, _fusion

    sync = ctypes.CDLL("libascendcl.so").aclrtSynchronizeDevice
    paths = {"core": Path(_core.__file__), "fusion": Path(_fusion.__file__)}
    if any(p.resolve().parent != (package / "asnumpy").resolve() for p in paths.values()):
        raise RuntimeError("Unexpected worker build")
    return {k: b.sha(p.read_bytes()) for k, p in paths.items()}


def prepare(case, text, initial):
    global fn
    fn = ap.compile(b.forward(case, text, initial))


def download():
    value = fn(*inputs)
    if isinstance(value, tuple):
        return tuple(v.to_numpy() for v in value)
    return value.to_numpy()


def snapshot(out):
    hits = {k: v - counters[k] for k, v in fn.fusion_info().items()}
    return out, b.fingerprint(inputs), fn.fusion_plan(), hits


def observe(cpu, items=None, offset=0):
    global inputs, counters
    os.sched_setaffinity(0, {cpu})
    if items is not None:
        inputs = [ev.copy_at(x, offset) for x in items]
        counters = fn.fusion_info()
    out = download()
    if sync():
        raise RuntimeError("Device synchronization failed")
    return snapshot(out)


def timed(cpu, n):
    if n < 1:
        raise ValueError("Expected a positive timing count")
    os.sched_setaffinity(0, {cpu})
    samples = []
    for i in range(n + 1):
        t = time.perf_counter_ns()
        result = download()
        rc = sync()
        elapsed = time.perf_counter_ns() - t
        if rc or elapsed <= 0:
            raise RuntimeError("Invalid measurement")
        if i:
            samples.append(elapsed)
        if i < n:
            del result
    # Check an actual timed result outside the timer. An extra untimed
    # call could conceal stale output in this block.
    return samples, snapshot(result)


def judge(case, ref, reply, digest, count):
    out, checksum, plan, hits = reply
    if checksum != digest:
        raise ValueError(f"Input changed for {case}")
    if hits != {"fused": count if plan else 0, "fallback": 0 if plan else count}:
        raise ValueError(f"Unexpected counters for {case}")
    return {"components": compare(case, ref, out), "plan": plan}


def verdict(results):
    def invalid(item):
        return any(v["bad"] or v["actual_nonfinite"] for v in item["components"])

    old, new = results["baseline"], results["candidate"]
    if any(v["reference_nonfinite"] for v in old["components"]):
        return "nonfinite_reference"
    if invalid(old):
        return (
            "baseline_only"
            if not invalid(new)
            else "both_failed"
            if old["components"] != new["components"]
            else "identical_failure"
        )
    return "candidate_failed" if invalid(new) else "passed"


def call(pool, func, *args):
    return pool.submit(func, *args).result(timeout=90)


def evaluate(case, label, xs, oracle, pools, cpus, n, index):
    digest = b.fingerprint(xs)
    with np.errstate(all="ignore"):
        ref = reference(case, oracle(*xs))
    if digest != b.fingerprint(xs):
        raise ValueError("Reference mutated the inputs")
    cpu = cpus[index % len(cpus)]
    offset = (0, 4, 32, 128)[index % 4]
    outcomes = {
        name: judge(case, ref, call(pool, observe, cpu, xs, offset), digest, 1)
        for name, pool in pools.items()
    }
    status = verdict(outcomes)
    row = {
        "key": case,
        "label": label,
        "shape": [v.shape for v in xs],
        "input": digest,
        "offset": offset,
        "status": status,
        "results": outcomes,
    }
    count = 1
    if status in ("passed", "baseline_only"):
        samples = {k: [] for k in pools}
        orders = []
        for j in range(2 * len(cpus)):
            order = list(pools)
            if (index + j % len(cpus) + j // len(cpus)) % 2:
                order.reverse()
            core = cpus[j % len(cpus)]
            orders.append((core, order))
            count += n + 1  # Include the warmup on each worker.
            for name in order:
                block, reply = call(pools[name], timed, core, n)
                if len(block) != n or any(type(t) is not int or t <= 0 for t in block):
                    raise ValueError("Invalid timing block")
                if judge(case, ref, reply, digest, count) != outcomes[name]:
                    raise ValueError(f"Changed timed result or route in {case} {label} {name}")
                samples[name].append(block)
        ratio = median(
            median(a) / median(c)
            for a, c in zip(samples["baseline"], samples["candidate"], strict=True)
        )
        row.update(orders=orders, ns=samples)
        row["speed" if status == "passed" else "diagnostic_ratio"] = ratio
    count += 1  # Final untimed observation.
    row["hits"] = {}
    for name, pool in pools.items():
        final = call(pool, observe, cpu)
        if judge(case, ref, final, digest, count) != outcomes[name]:
            raise ValueError(f"Changed output or route in {case} {label} {name}")
        row["hits"][name] = final[3]
    row["calls_per_build"] = count
    return row


def run(opts):
    os.environ.update(ASNUMPY_910_COST="1", ASNUMPY_910_STABLE="1", ASNUMPY_910_NUMPY_FP32="1")
    report = {
        "archive": b.sci.ARCHIVE,
        "numpy": np.__version__,
        "packages": {},
        "rounds": opts.rounds,
        "pinned_output": os.getenv("ASNUMPY_910_PINNED_OUTPUT") == "1",
        "rows": [],
    }
    rows = report["rows"]
    pools = {}
    with ExitStack() as stack:
        for name, path in (("baseline", opts.baseline), ("candidate", opts.candidate)):
            pool = stack.enter_context(
                ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
            )
            pools[name] = pool
            report["packages"][name] = call(pool, load_build, path.resolve())
        if report["packages"]["baseline"] == report["packages"]["candidate"]:
            raise ValueError("Identical builds")
        for case, src, text, signature in programs(opts.archive, report):
            oracle, initial = b.original(src)
            for pool in pools.values():
                call(pool, prepare, case, text, initial)
            for label, xs in workloads(case, initial):
                row = evaluate(case, label, xs, oracle, pools, opts.cpus, opts.rounds, len(rows))
                row.update(
                    source=REVIEWED[case][0], migration=REVIEWED[case][1], signature=signature
                )
                rows.append(row)
                print(case, label, row["status"], flush=True)
    if len(rows) != 4 * len(REVIEWED) or len({(r["key"], r["label"]) for r in rows}) != len(rows):
        raise ValueError("Incomplete corpus")
    with opts.output.open("x") as stream:
        json.dump(report, stream, allow_nan=False)
        stream.write("\n")
    if any(r["status"] in ("candidate_failed", "both_failed") for r in rows):
        raise ValueError("Numerical regressions or changed failing outputs need review")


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
