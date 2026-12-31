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

"""Exercise the task contract without NumPilot, an archive or a device launch."""

import ast
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tasks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    import extract_fusion_tasks

    return extract_fusion_tasks


def test_signature_is_structural_and_keeps_attributes(tasks):
    def describe(x, axis, keep):
        return tasks.describe(f"""def build_inputs():
    a=np.arange(32,dtype=np.float32)
    return (a,)
def forward({x}):
    t=ap.square({x})
    return (ap.mean(t,axis={axis},keepdims={keep}),ap.sqrt(ap.square({x})))
""")

    a = describe("x", 0, True)
    assert a["shared"] == [1] and a["reductions"] == [2]
    assert a["signature"] == describe("y", 0, True)["signature"]
    assert a["signature"] != describe("x", 1, True)["signature"]
    assert a["signature"] != describe("x", 0, False)["signature"]


def test_unknown_task_is_not_executed(tasks, tmp_path):
    file = tmp_path / "untrusted.zip"
    file.write_bytes(b"test")
    with pytest.raises(ValueError, match="pinned"):
        tasks.inventory(file)
    f = ast.parse("def forward(x):\n    return unknown(x)").body[0]
    with pytest.raises(ValueError, match="unsupported expression"):
        tasks.graph_of(f)
    assert not tasks.reviewed("unseen", "source", "migration")


@pytest.mark.parametrize("variant", ["input", "shape", "dtype", "nonfinite", "stale"])
def test_parent_rejects_incorrect_reply(tasks, variant):
    import evaluate_fusion_tasks as ev

    y = np.asarray([1, 2], dtype="f")
    outputs = {
        "input": y,
        "shape": y[None, :],
        "dtype": y.astype("d"),
        "nonfinite": y * np.nan,
        "stale": y[::-1],
    }
    checksum = "changed" if variant == "input" else "original"
    with pytest.raises((ValueError, AssertionError)):
        ev.judge("case", y, (outputs[variant], checksum, [], {}), "original")
