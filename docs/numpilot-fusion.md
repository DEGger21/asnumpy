# NumPilot migration and AsNumpy fusion on Ascend 910

NumPilot translates NumPy source into an AsNumpy function. The first two
examples here illustrate single-kernel execution. The current compiler also
partitions longer graphs and supports row broadcasts and map reductions.
See [the scientific benchmark and design notes](scientific-fusion.md).

## Reproduce the experiment

Use a Python 3.10 environment with the usual [build prerequisites](developer_guide.md),
a 910 and an initialized CANN environment. The tested setup used a 910,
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

## Opt-in graph routing on Ascend 910

Build with `ASNUMPY_ENABLE_FUSION=ON`. Set the two experimental switches
before decorating a function or calling `ap.compile`. They default to off.

```python
import os

import asnumpy as ap

os.environ["ASNUMPY_910_STABLE"] = "1"
os.environ["ASNUMPY_910_COST"] = "1"


@ap.compile
def standardize(x):
    center = ap.mean(x, axis=0, keepdims=True)
    return (x - center) / (ap.std(x, axis=0, keepdims=True) + 1)
```

Pass an AsNumpy array to `standardize`. Use `standardize.fusion_plan()`
after the call to inspect the executed steps and `standardize.cache_info()`
to inspect the per-function shape cache. An empty plan indicates eager
execution. Ordinary functions without the decorator retain their behavior.

* Stable normalization supports aligned dense two-dimensional FP32 inputs
  with 2–65536 rows and 1–4096 columns, population standard deviation on
  axis 0 and an optional unit offset. It recognizes the equivalent two-pass
  NumPilot expansion. One-tile execution uses the resident input to center
  each column. Larger inputs produce partial statistics, merge them using
  actual tile lengths, and apply the result on the same stream. The new
  reduction order can change FP32 rounding. A constant column still yields
  NaNs without an offset. Values near the FP32 limits may overflow.
* Cost selection compares tile layouts and calibrated vector costs on the
  910. It can leave part of a graph eager. The search works backward from
  the output and keeps shared producers outside a group unless it contains
  all consumers. It uses a 48-node limit and a combined budget of 2048
  candidate expansions and transitions. Larger searches retain greedy
  grouping. The first call for a new shape pays planning overhead.
* Single-group broadcast calibration used 252 synthetic expression/shape
  pairs. The trained parameters describe the 910, including width-dependent
  transfer costs. Recheck them when hardware or runtime versions change.

### Reuse across input shapes

With `ASNUMPY_910_COST=1`, each decorated function keeps up to 64 exact
input-shape plans. For eligible vector graphs it can also retain eight
layout templates. The template records feasible groups and their
dependencies. It retains neither device buffers nor user inputs. View the
two cache statistics separately after invoking a function.

```python
print(forward.cache_info())
print(forward.template_cache_info())
print(forward.fusion_plan())
```

On an exact-shape miss the compiler checks concrete broadcasts and size
limits. It classifies the shapes of every node by rank, singleton axes
and equality on each right-aligned axis. For example, a matrix plus a
row vector can share search structure across `(8, 8) + (8,)` and
`(31, 17) + (17,)`. A column broadcast requires a different layout.
The compiler evaluates the existing 910 cost model using the new sizes,
including tail widths and vector waves. It reconstructs the selected
multi-step partition, validates it and emits instructions only for the
winning groups. The same layout can therefore choose different partitions
for a short matrix and a tall one. Specialized column normalization
continues to select tiles independently for each exact shape.

The search keeps the original candidate order and uses integer sets of
pending node indices. Partial plans share predecessor states. Edges with
the same cost features share one estimate per decision. Graphs exceeding
the search budget still use greedy grouping. Native input checks run on
every invocation, including exact-shape cache hits.

### Real-world replay

Use the audited NumPilot-scientific checkout providing
`numpilot.closed_program` and the original realworld-v2 archive. The [routing
benchmark](../examples/benchmark_fusion_routing.py) checks archive, source
and migration digests before running the trusted drivers. The corpus is
external. The benchmark runs the installed compiler against eager AsNumpy
and validates both outputs with NumPy.

```bash
export PYTHONPATH="/path/to/NumPilot-scientific:${PYTHONPATH:-}"
ASNUMPY_910_STABLE=1 ASNUMPY_910_COST=1 \
  python examples/benchmark_fusion_routing.py /path/to/numpilot-benchmark-realworld-v2.zip \
  --warmup 10 --rounds 30 --output routing.json
```

### Layout-template measurements on Ascend 910

The expanded replay covers 21 realworld-v2 program IDs and 104 inputs
(21 original drivers and 83 shape variants). Four additional IDs change
the input rank of existing formulas. Another five exercise explicit eager
fallbacks. The replay records function capture, first calls, cache activity
and warm calls separately. Use a fresh process for each run.

The paired evaluation loaded the planner at `4d63782` and the new planner
with separate cost modules and the same native 910 build. All 104 inputs
passed NumPy checks in each of three processes. The 45 multi-step, 44
single-step and 15 fallback decisions agreed across planners. Of 81
inputs that exercised the layout cache, 15 built templates and 66 reused
one. The eight column normalization shapes used the exact tiling path.

The table shows median microseconds across inputs after taking the median
within each process, then across processes. New-wrapper calls start with
empty caches. A shape stream reuses one wrapper per program. Planning
probes exclude device work. Calls start with NumPy arrays and end after
device synchronization and download. Capture is outside the call unless
explicitly included.

| Measurement | Inputs | Previous | Current |
| --- | ---: | ---: | ---: |
| Multi-step planning with empty caches | 45 | 1276 | 451 |
| Multi-step planning after a compatible shape | 39 | 1277 | 197 |
| First call with a new wrapper | 45 | 2590 | 1629 |
| Capture plus first call with a new wrapper | 45 | 4315 | 3713 |
| First call after a compatible shape | 39 | 2760 | 1030 |
| Warm multi-step call | 45 | 506 | 512 |
| Single-step planning with empty caches | 44 | 72 | 85 |

Each planning probe used 12 repetitions. Each empty-cache comparison used
four new wrappers per input per process. The shape stream used one first
call per distinct input shape per process, 10 warmup iterations and 30
rotating timed iterations. The device runtime was initialized before
measurement. The main benefit was lower first-call latency for multi-step
graphs. Single-step template setup adds overhead on the first shape. The
median paired warm speed ratio across all inputs was 0.999.

### Historical routing experiment at `4d63782`

On the test 910 with CANN 9.2.1, all 53 input groups across 12 programs
passed in three processes. These include 12 original drivers and 41
resized inputs. The paired research run also loaded the previous compiler
with its own weights on the same native build. It lowered per-call log
verbosity for all paths and rotated execution order. The times below
are medians of three process medians, in microseconds, including uploads,
dispatch, synchronization and result download. Warm timings exclude the
first call, compilation, migration and dataset construction.

| Program | Shape | Previous planner | New planner |
| --- | --- | ---: | ---: |
| R0562 | 4 × 4 | 170.68 | 155.28 |
| R0174 | 8 × 8 | 488.52 | 311.45 |
| R0221 | 16384 × 4 | 1850.19 | 773.67 |
| R0463 | 1048576 | 2317.61 | 2461.92 |

Of 27 previously multi-step groups, 19 ran faster after warmup. The
median first call in this subset rose from 1.02 to 4.35 ms. Across all
53 groups, the median previous/new time ratio was 1.003. In separate
full-build comparisons, 8 of 9 small shapes improved and 512 × 128 was
4.2% slower. For near-constant columns, all 756 stress cases passed
against a float64 reference computed from rounded FP32 inputs. In 220
cases the result differed from NumPy FP32 beyond the same tolerance
(`rtol=5e-5`, `atol=5e-6`, matching NaNs accepted).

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
