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

Build with `ASNUMPY_ENABLE_FUSION=ON`. Set the experimental switches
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

### Function capture and short graphs

`ap.compile` accepts the existing NumPilot upload guards and returns a
fresh wrapper on each call. A process-local LRU keeps up to 128 immutable
syntax results keyed by the Python code object and filename. The cache
does not retain function objects, globals, inputs or device allocations.
Missing or stale source can be retried. For short generated modules the
compiler reads the definition from the registered source lines, skipping
the input builder. It checks the definition against the code object without
executing the function. The original binding checks, policies, shape caches
and counters remain local to each wrapper.

For a single-use chain the planner validates the input layout and encodes
one program. Shared expressions, branches and failed layout checks retain
the original planning paths.

### Two-axis matrix means

With `ASNUMPY_910_COST=1`, the planner recognizes a map ending in
`absolute` or `square`, a mean on axis 1 and then a mean on axis 0.
Both means must retain dimensions. The optional last operation is a square
root or multiplication by a finite FP32 constant of shape `(1, 1)`.
The public Python expression stays unchanged.

```python
@ap.compile
def mse(x, y):
    rows = ap.mean(ap.square(x - y), axis=1, keepdims=True)
    return ap.mean(rows, axis=0, keepdims=True)
```

The specialized plan requires dense, equally shaped FP32 matrices and a
valid vector program. The planner checks the actual dimensions before
selecting the plan. It avoids partition search for a complete match and
keeps the exact-shape cache. Other expressions retain the previous
partition or eager path.

| Columns | Maximum rows selected by cost | Rows per vector tile |
| ---: | ---: | ---: |
| 1–32 | 65536 | 64 |
| 33–64 | 65536 | 32 |
| 65–2048 | 16384 | 1 |

The plan reports a single `matrix_mean` step and returns shape `(1, 1)`.
It launches two kernels. The first computes the vector prefix, masks
padding, divides each row sum by its width and stores block partials.
The second combines those partials, divides by the row count and applies
the optional last operation. The distinction matters for large values.
Four FP32 values of `1.2e38` overflow when summed together, but two
successive means of a 2 × 2 matrix stay finite. The two means use
exact power-of-two scaling or a shared integer significand calculation
for correctly rounded division. This matters near the overflow limit
when a scale follows the outer mean. The grouping of additions can still
change rounding. The ordered FP32 policy below applies to column
normalization only.

The short-row path batches adjacent rows and uses one vector repeat per
row. Above 64 columns each row uses a separate reduction. A shape sweep
showed regressions on tall matrices with this layout, so the cost policy
retains the previous path above 16384 rows.

### Matching the NumPy FP32 reduction order

Set `ASNUMPY_910_NUMPY_FP32=1` **before** `ap.compile` to prioritize
agreement with NumPy 2.2.6 FP32 on C-contiguous, multi-column inputs.
For a recognized axis-0 normalization this policy takes precedence over
stable centering and tile selection. The plan reports `numpy_fp32_column`.
It accepts 2–65536 rows and 2–4096 columns. Single columns use a different
NumPy reduction order. Unsupported sizes and non-C-contiguous host views
use the eager function. For device inputs the reference is the dense
matrix after upload.

Each 910 vector core owns a stripe of columns. It accumulates rows in input
order, carries FP32 sums across tiles and rounds division by the row count
to nearest even. This avoids a one-ULP error in the mean that can dominate
a centered, nearly constant column. The kernel sets one vector mask per
tile and keeps the dependency barrier between successive rows. For 2–7
columns and at least 512 rows, it moves each tile contiguously and expands
or compacts rows locally using reusable byte offsets. Eight-column inputs
already match the DMA block size. Very tall inputs give up parallel
reduction across rows. The switch is intended for numerical compatibility.
It can be slower and can reproduce FP32 cancellation or overflow. For a
more accurate statistical estimate, use `ASNUMPY_910_STABLE=1` with the
FP32 compatibility switch off. Neither mode promises bitwise equality.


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

### Matrix reduction measurements on Ascend 910

With stable normalization and cost selection enabled, 125 of 172 inputs
used fusion, up from 107 at `29c7d29`. The remaining 47 were fallback
controls. The 30 matrix loss inputs cover R0321, R0408, R0460, R0464
and R0468. Previously 18 stayed eager and 12 used four steps. All 30
now use the two-kernel matrix plan. The other 142 inputs kept their plans.
The benchmark checks the original NumPy drivers, eager migrations and
compiled functions, including the scalar conventions documented below.

Each of three processes compared the Python planner at `29c7d29` with the
new planner on the same stock build with logging enabled. For each matrix
input it rotated execution order, measured four cold calls, four warmups
and fourteen warm calls. Pure planning uses ten fresh-cache probes on the
12 previously planned inputs. The 18 previously eager inputs had no
planning cost to compare. The figures below are medians in microseconds
within process, across processes and then across inputs.

| Measurement | Inputs | Previous | Current |
| --- | ---: | ---: | ---: |
| Planning with empty caches | 12 | 302.13 | 44.62 |
| First invocation after compilation | 30 | 866.96 | 390.53 |
| Compilation and first invocation | 30 | 1332.92 | 831.19 |
| Warm invocation | 30 | 578.63 | 333.50 |

All 30 matrix cases improved on both warm calls and first calls after
compilation. Including compilation, 29 improved and the 4096 × 256 input
of R0460 took 1.0% longer (2168 to 2189 µs). Timed invocations
include uploads, dispatch, synchronization and download. Migration, data
generation and process startup are excluded. The 142 unchanged routes
used two cold calls, two warmups and six timed calls. Their median paired
warm speed ratio was 1.004. Six of those inputs were over 5% slower in
the main comparison. A separate follow-up of four sets of 40 alternating
calls kept those differences within 1.2%.

A device trace of R0408 and R0464 repeated three times showed eight
compute tasks per pair before the change and four after it. Each program
now launches `asnumpy_matrix_rows` and `asnumpy_finish_mean` once.

A separate sweep with device-resident inputs and timed downloads checked
74 synthetic cases. All passed the NumPy comparisons. Of 60 cases using
the new plan, 58 ran faster. Mean absolute error took 355 to 394 µs at
65535 × 3 and 349 to 362 µs at 65536 × 1. The other 14 retained the old
plans due to the height limit. Their median ratio of previous to current
time was 0.964, with mean absolute error at 65536 × 129 taking 464 to
530 µs. These shapes remain candidates for further tuning.

### Ordered FP32 column normalization on Ascend 910

Separate processes ran the previous and current native builds in
alternating order, with four warmups and 16 timed calls per mode. Across
192 comparisons, finite results were bitwise identical. NaN positions
and infinity signs agreed. The following medians in microseconds include
synchronization and download, with inputs already on the device.

| Shape | `29c7d29` | Current |
| --- | ---: | ---: |
| 16384 × 4 | 1680.92 | 813.48 |
| 65535 × 3 | 6916.60 | 2819.34 |
| 65536 × 2 | 7948.98 | 2856.85 |
| 65536 × 8 | 3233.78 | 2977.72 |

Ordered reduction still costs more than stable centering. In a separate
comparison on the current build, 65536 × 2 took 2465 µs in ordered mode
and 465 µs in stable mode. On 756 inputs, each mode matched its own
reference within tolerance. The NumPy FP32 and FP64 references differed
beyond that tolerance on 220 inputs.

### Historical capture and planning measurements at `29c7d29`

That replay covered 35 audited program IDs and 172 inputs, including
35 original drivers. With stable centering and cost selection enabled,
107 inputs used fusion, 18 stayed eager by cost and 47 exercised unsupported
graphs. The 104 inputs retained from `db2ea39` preserved their source,
migration and input hashes and execution plans.

Both the eager and compiled results passed the original NumPy value checks
(`rtol=5e-5`, `atol=5e-6`). Of 172 results, 104 also matched the original
shape and dtype exactly. The other 68 were reviewed scalar reductions with
one or two retained singleton dimensions. In 12 of those the original
driver wrapped the FP32 result in a Python `float`. The comparison widens
the migrated result for those cases. The report preserves raw shapes and
dtypes separately. These are properties of the existing migrations.

Each of three processes compared both Python planners with the same
previous native binary and reduced logging. The final native build was
replayed separately with both normalization policies. Times below are
medians in microseconds. Take the median within each process, then across
processes for each input, then across inputs. A cold capture builds a fresh
wrapper with an empty syntax cache. Repeat compilation creates a second
wrapper for the same function. The runtime is already initialized.

| Measurement | Inputs | `db2ea39` | `29c7d29` |
| --- | ---: | ---: | ---: |
| Cold compile, one original input per program | 35 | 1078.65 | 412.04 |
| Repeat compile, one original input per program | 35 | 1029.82 | 35.79 |
| Single-step planning with empty caches | 44 | 84.17 | 57.20 |
| Multi-step planning with empty caches | 45 | 436.56 | 422.60 |
| Cold compile and first call, retained inputs | 104 | 2484.28 | 1511.11 |
| Warm call, retained inputs | 104 | 509.76 | 508.07 |

Each input had four cold trials, ten planning probes where applicable,
four warmup calls and fourteen timed warm calls per process. End-to-end
measurements include host uploads, execution, synchronization and download.
They exclude migration, data generation and building. The median paired
warm time ratio on the retained inputs was 0.998. All 36 single-step vector inputs planned faster (137 to 74 µs).
The other eight single-step inputs use dedicated column normalization.
Four warm timings regressed by more than 5% in the original comparison.
Their differences were below 1% in a separate follow-up with four sets
of 40 alternating measurements. The 12 newly fused
nested-mean cases paid more for a first call after compilation (750 to
1003 µs), but improved with capture included (1939 to 1471 µs) and after
warmup (673 to 545 µs).

On the same 756 normalization stress cases, ordered mode passed all checks
against NumPy FP32 and stable mode passed all checks against a float64
reference computed from the rounded inputs. The two references disagreed
beyond tolerance in 220 cases. The checks include matching NaNs and
distinguish the signs of infinities. A further 144 ordered checks passed
on 12 shapes with near-constant values and scales from 1e-32 to 1e32.
The cost of row ordering is most visible on tall, narrow matrices.
For 65536 × 2, a device-resident input with result download took 0.47 ms
in stable mode and 7.72 ms in ordered mode (16 warm measurements).

### Historical layout-template measurements at `db2ea39`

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
