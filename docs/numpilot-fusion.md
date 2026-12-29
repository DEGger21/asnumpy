# NumPilot migration and AsNumpy fusion on Ascend 910B

NumPilot translates NumPy source into an AsNumpy function. The first two
examples here illustrate single-kernel execution. The current compiler also
partitions longer graphs and supports row broadcasts and map reductions.
See [the scientific benchmark and design notes](scientific-fusion.md).

## Reproduce the experiment

Use a Python 3.10 environment with the usual [build prerequisites](developer_guide.md),
a 910B and an initialized CANN environment. The tested setup used a 910B3,
CANN 9.2.1, Python 3.10.12 and NumPy 2.2.6. Start in the AsNumpy checkout.

```bash
git clone https://gitcode.com/li-xingHIT/numpilot.git ../numpilot-demo
git -C ../numpilot-demo checkout --detach b569ed06990be66dee43220d70a8c810ec15980a
export PYTHONPATH="$PWD/../numpilot-demo:${PYTHONPATH:-}"
CMAKE_ARGS="-DASNUMPY_ENABLE_FUSION=ON" python -m pip install .
python examples/numpilot_fusion.py
python -m pytest -q tests/asnumpy_tests/test_fusion.py tests/asnumpy_tests/test_var.py
python examples/benchmark_numpilot_fusion.py --output measurements.json
```

The build option defaults to OFF. Turning it on requires `bisheng` and the
Ascend C runtime for `dav-2201`. It embeds the precompiled vector kernel in
`_core`. There is no compiler invocation at inference time.

## Integration boundary

[The example](../examples/numpilot_fusion.py) uses the analysis, placement and
migration agents in sequence. It rejects unsupported operations and checks the
rewrites against the migrated function's API audit. It loads only three fixed,
trusted examples. Review generated Python before importing it. The call audit
does not sandbox arbitrary user programs.

```python
# Wrap the migrated Python function while its source is available.
import asnumpy as ap

forward = ap.compile(migrated_module.forward)
result = forward(x, gain, bias)
print(forward.fusion_info())
eager_result = forward.__wrapped__(x, gain, bias)
```

The compiler supports straight-line pure functions with single assignments
and optional input conversion guards. The examples below use the two original
pair expressions and a separate variance example.

| Program | Migrated expression | Device tasks per call |
| --- | --- | --- |
| Affine transform | `ap.add(ap.multiply(x, gain), bias)` | Mul + Add → 1 |
| Center and scale | `ap.divide(ap.subtract(x, center), scale)` | Sub + RealDiv → 1 |
| Variance | `ap.var(x, axis=0)` | Standard device reductions |

Center and scale are **input arrays**. The kernel does not compute them.
The variance example registers a local API contract with the analysis agent
because this version of NumPilot predates `ap.var`. The implementation accepts
real inputs, integer `ddof` and a floating-point result dtype. It does not
support `out`, complex inputs or masked reductions.

A vector group accepts up to three nonempty, dense, 32-byte-aligned FP32
arrays of at most 2²⁸ elements. Matrix inputs can reuse last-axis vectors.
Unsupported functions remain eager. Device errors propagate without replay.

## Historical pair-only measurement at commit `2f78bee`

The baseline runs the same migrated function with separate AsNumpy operators.
Times below are median wall-clock microseconds for 512 × 128 FP32 inputs.
Each path was warmed up 10 times and measured 50 times in alternating order,
including Python dispatch and a device synchronization. The round trip also
includes three uploads and one result copy to the host. Migration, building
and pattern matching are outside the timed region. Standard output was
redirected to /dev/null.

| Expression | Input and output | Eager µs | Fused µs | Ratio |
| --- | --- | ---: | ---: | ---: |
| Multiply then add | Device | 206.43 | 82.80 | 2.49× |
| Subtract then divide | Device | 143.37 | 80.67 | 1.78× |
| Multiply then add | Host | 750.56 | 569.10 | 1.32× |
| Subtract then divide | Host | 692.26 | 557.33 | 1.24× |

At 1024 × 1024 the host round trip improved by only 1.01× and 1.03× in this
run. These are microbenchmarks on a shared server. The timings do not establish
a speedup over CPU NumPy or predict whole-program performance.

To check task counts separately from timing, run each program three times
under the CANN profiler and inspect the exported `op_summary*.csv` files.

```bash
for mode in eager fused
do
    msprof --output="profile-$mode" --task-time=on --ai-core=off --runtime-api=on \
        --application="$(command -v python) $PWD/examples/benchmark_numpilot_fusion.py --trace $mode"
done
```

The six calls produced 12 tasks in the eager trace and six
`asnumpy_fused_pair` tasks in the fused trace.
