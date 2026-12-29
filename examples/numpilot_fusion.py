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

"""Migrate three fixed NumPy programs via NumPilot, then dispatch through AsNumpy."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpilot.agents.analysis import AnalysisAgent
from numpilot.agents.decision import DecisionAgent
from numpilot.agents.migration import MigrationAgent
from numpilot.engines.ast_rewrite import audit_forward_surface

import asnumpy as ap

PROGRAMS = {
    "affine": """import numpy as np
def forward(x, gain, bias):
    tmp = np.multiply(x, gain)
    return np.add(tmp, bias)
""",
    "normalize": """import numpy as np
def forward(x, center, scale):
    return np.divide(np.subtract(x, center), scale)
""",
    "variance": """import numpy as np
def forward(x):
    return np.var(x, axis=0)
""",
}


def migrate(name):
    """Run the static NumPilot path on one of this file's trusted examples."""
    source = PROGRAMS[name]
    contracts = {}
    if name == "variance" and callable(getattr(ap, "var", None)):
        # The pinned NumPilot coverage snapshot predates ap.var. Keep this contract local.
        contracts["var"] = (("a",), 2, frozenset({"a", "axis", "keepdims"}), ("a", "axis"))
    analysis = AnalysisAgent().analyze(source, custom_contracts=contracts)
    if analysis.unsupported:
        raise RuntimeError(f"Unsupported NumPy calls: {analysis.unsupported}")
    plan = DecisionAgent().plan(analysis)
    result = MigrationAgent().migrate(source, plan)
    audit = audit_forward_surface(result.migrated_source)
    if (
        audit.violations
        or not audit.ap_calls
        or not (result.rewrites == result.expected_rewrites == audit.ap_calls)
    ):
        raise RuntimeError(f"Unexpected migration: {audit}")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}.py"
        path.write_text(result.migrated_source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return ap.compile(module.forward)


def main():
    rng = np.random.default_rng(104)
    x, a, b = (rng.standard_normal((512, 128), dtype=np.float32) for _ in range(3))
    b = np.abs(b) + np.float32(0.5)
    for name, reference in (
        ("affine", x * a + b),
        ("normalize", (x - a) / b),
        ("variance", np.var(x, axis=0)),
    ):
        forward = migrate(name)
        args = (x,) if name == "variance" else (x, a, b)
        for inputs in (args, tuple(ap.ndarray.from_numpy(t) for t in args)):
            eager = forward.__wrapped__(*inputs).to_numpy()
            actual = forward(*inputs).to_numpy()
            for expected in (reference, eager):
                np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1e-6)
        print(name, forward.fusion_info())


if __name__ == "__main__":
    main()
