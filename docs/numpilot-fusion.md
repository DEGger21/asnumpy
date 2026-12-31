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
python -m pytest -q tests/asnumpy_tests/test_fusion.py tests/asnumpy_tests/test_fusion_tile.py tests/asnumpy_tests/test_var.py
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

The original vector group accepts up to three nonempty, dense, 32-byte-aligned FP32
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
| 1 | 65536 | 512 from 2048 rows, otherwise 64 |
| 2–32 | 65536 | 64 |
| 33–64 | 65536 | 32 |
| 65–2048 | 16384 | 1 |

The plan reports a single `matrix_mean` step and returns shape `(1, 1)`.
The row kernel computes the vector prefix, masks padding and divides each
row sum by its width. If one block covers the input, the same kernel
divides by the row count, applies the optional last operation and writes
exactly four bytes. Otherwise each block writes one aligned partial and
a second kernel combines them before applying the same final operations.
The distinction between a nested mean and a flat sum matters for large values.
Four FP32 values of `1.2e38` overflow when summed together, but two
successive means of a 2 × 2 matrix stay finite. The two means use
exact power-of-two scaling or a shared integer significand calculation
for correctly rounded division. This matters near the overflow limit
when a scale follows the outer mean. The grouping of additions can still
change rounding. The ordered FP32 policy below applies to column
normalization only.

The general short-row path batches adjacent rows and uses one vector
repeat per row. Above 64 columns each row uses a separate reduction.
A shape sweep showed regressions on tall matrices with this layout, so the cost policy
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

In the single-kernel path each 910 vector core owns a stripe of columns.
It accumulates rows in input order, carries FP32 sums across tiles and
rounds division by the row count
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


### Tall matrices and ordered reductions

The original NumPy source and the migrated AsNumpy function retain their
syntax. The compiler checks exact shapes before choosing a reduction.
For a device operand, a single native call checks layout, alignment,
element count, dtype and device support and returns the shape. These
checks run on every invocation, including cache hits. The native launch
still validates its operands. Host inputs are checked before a direct
upload or after conversion on the older path. Private partials and statistics use aligned pool buffers
whose lifetime extends through stream synchronization.

```mermaid
flowchart TD
    A["Captured function and exact input shapes"] --> B{"Eligible reduction?"}
    B -->|"Two means with cost selection"| C{"Tall and narrower than one DMA block?"}
    C -->|Yes| D["Packed rows and local gather or single-column sum"]
    C -->|No| E["General row means"]
    D --> F["Finish mean across cores and apply epilogue"]
    E --> L{"One block?"}
    L -->|Yes| M["Finish locally and write one scalar"]
    L -->|No| F
    B -->|"Ordered FP32 normalization"| G{"Enough rows for parallel columns?"}
    G -->|Yes| H["One statistics core per column"]
    H --> I["Apply mean and scale in parallel row tiles"]
    G -->|No| J["Single kernel with vector stripes"]
    B -->|Other| K{"Selected multi-step vector graph fits a tile?"}
    K -->|Yes| N["Allocate slots and retain row invariants"]
    N --> O["Check live inputs and stage host arrays"]
    O -->|Ready| P["Launch one vector tile program"]
    O -->|Declined| Q["Execute the original partition"]
    K -->|No| R["Stable, single-program, partitioned or eager path"]
```

The original 910 calibration covered 100 normalization shapes and 50
matrix loss shapes. A follow-up compared the previous build with a
parallel candidate on 90 normalization shapes from 2 to 64 columns.
The thresholds are empirical breakpoints for this configuration. Recalibrate after
runtime or hardware changes. A compact DMA block contains eight FP32
elements. For a single column there is no inner scaling or gather cost.
For 2–7 columns, packing pays for the gather table on longer inputs.

| Operation | Columns | Minimum rows | Schedule |
| --- | ---: | ---: | --- |
| Nested means | 1 | 2048 | Read up to 512 values contiguously and reduce the tile |
| Nested means | 2–7 | 8192 | Evaluate the prefix on 64 packed rows, then gather locally |
| Ordered normalization | 2–7 | 4096 | Compute one column per core, then apply by row |
| Ordered normalization | 8–40 | 2048 | Compute one column per core, then apply by row |
| Ordered normalization | 41–64 | 4096 | Amortize repeated tile reads over a longer reduction |

The two-kernel normalization path requires both `ASNUMPY_910_COST=1` and
`ASNUMPY_910_NUMPY_FP32=1`. The `numpy_fp32_column` plan reports
`parallel_columns=True` when it selects this path. Each statistics core
reads contiguous tiles and accumulates a single column in row order,
including across tile boundaries. The second pass uses the rounded mean
before squaring deviations. Each core writes its mean and denominator in a
private 32-byte slot. The next kernel consumes these slots in stream
order and distributes independent row tiles over up to 32 cores. Each
tile covers 512 rows up to 32 columns or 256 rows at 33–64 columns.
Both sizes fit the 16384-element working buffer with row padding.
Statistics loads are grouped in runs of 16, followed by a scalar tail.
All additions still update one FP32 accumulator in input order. Wider
matrices use the vector stripe kernel to bound replicated reads.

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

### Inverse trig, zenith angles and offline migration after `3468883`

Following the [KDA](https://github.com/NVlabs/kda/tree/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce)
workflow, extract the failure from a real call, test the kernel independently
and replay the entire program. The mathematical reference is the original
NumPy program. The timing baseline is the previous fusion build at
`3468883`. Measurements below used a 910, CANN 9.2.1 and NumPy 2.2.6.

#### Dispatch and numerical limits

Build with `-DASNUMPY_ENABLE_FUSION=ON` to enable the experimental path.
Public `arcsin`, `arccos` and `arctan` use an Ascend C kernel for supported
dense, aligned FP32 AsNumpy arrays on 910. The default build and unsupported
inputs retain the existing path. The kernel reduces the argument before
evaluating an odd polynomial. Near +1, acos uses the half-angle result
directly to avoid subtraction of nearly equal numbers.

The unary change alone corrected 36 of 38 failing workloads. The remaining
two were R0095 and R0096. Close to a pole, rounding an intermediate cosine
by one ULP can change the angle substantially or cross the domain boundary.
Two multiply-add variants rounded twice in the device probe. Compensated
polynomial evaluation matched the local NumPy sine and cosine for all
65,536 probe values. The final products and sum still round separately to
FP32. There is no clipping. A separate comparison covered 1,545,486 angles
including near-pole inputs and checked NaN locations. Other NumPy builds
may use different trigonometric implementations.

With `ASNUMPY_910_COST=1`, `ap.compile` recognizes the exact upload graph
`arccos(cos(z)*cos(x)*cos(y) + sin(z)*sin(x))`. It requires three non-scalar,
C-contiguous FP32 NumPy inputs of the same shape, 1 to 65,536 elements each,
and finite angles of magnitude at most one radian. The host range check
runs on every call, including reused buffers, and is timed. An ineligible
call executes the original expression. Device inputs stay on device.

#### Reproduce on a trusted realworld-v2 archive

Use separate module roots for the old and new builds and a reviewed
NumPilot-scientific checkout. Select one available 910, substitute available
CPU IDs and use fresh output paths. Run from the candidate checkout.

```bash
export PYTHONPATH="/path/to/NumPilot-scientific:${PYTHONPATH:-}"
export ASNUMPY_910_STABLE=1 ASNUMPY_910_COST=1 ASNUMPY_910_NUMPY_FP32=1
archive=/path/to/numpilot-benchmark-realworld-v2.zip
builds=(--baseline /path/to/old/module --candidate /path/to/new/module)
python examples/evaluate_fusion_corpus.py "$archive" "${builds[@]}" \
  --cpus 50 64 --rounds 3 --output corpus.json
python examples/evaluate_fusion_offline.py "$archive" "${builds[@]}" \
  --cpus 50 64 --rounds 6 --emit-dir migrated --output offline.json
PYTHONPATH="/path/to/new/module:$PYTHONPATH" python migrated/R0027.py
```

The offline driver checks the archive, source and generated script hashes.
It handles five reviewed programs using a restricted AST transformation
without a model service. These cover angular distance (R0027), haversine
(R0073, R0074) and tire friction (R0360, R0361). Each runs on its original
input, a same-shape replacement and three additional shapes. A replay of
the emitted scripts recorded 25 inverse trig launches. The two zenith
programs recorded eight fused launches across their workload sets.

#### Results and timing boundaries

The FP32 unary sweep compared 13,297,479 outputs to FP64 results rounded to
FP32, using `rtol=5e-5`, `atol=5e-6` and matching NaNs. The baseline had
41,666 out-of-tolerance values and the candidate had zero. Observed maximum
errors in ULP were 3 for asin, 1 for acos and 3 for atan.

| Program set | Programs | Workloads | Both pass | Only candidate passes | Nonfinite NumPy reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing tasks | 70 | 513 | 513 | 0 | 0 |
| Extended corpus | 57 | 228 | 179 | 38 | 11 |
| MAPE | 2 | 16 | 16 | 0 | 0 |
| Offline additions | 5 | 25 | 17 | 8 | 0 |
| Total | 134 | 782 | 725 | 46 | 11 |

The evaluator labels a failure confined to the baseline `baseline_only`.
Its `diagnostic_ratio` is excluded from speedups. Nonfinite NumPy references
remain unresolved. The other 866 archive programs are outside this evaluation.

For jointly passing workloads, the following are geometric means of
baseline / candidate median wall times. Timing starts at host inputs and
ends after synchronized output download. It includes transfers and runtime
instrumentation and excludes compilation, initial planning, IPC and reference
evaluation. Reversing CPU affinity order gave a second measurement.

| Set | First | Reversed CPU order |
| --- | ---: | ---: |
| Extended corpus (179) | 1.029x | 1.014x |
| MAPE (16) | 0.976x | 1.001x |
| Offline additions (17) | 1.070x | 1.068x |

On the original R0095 and R0096 inputs the first ratios were 8.11x and
8.17x, including baseline logging overhead. The six scaled cases failed
baseline accuracy. Across the 179 matched corpus cases, 24 first-run and
60 repeat ratios fell below 0.95. On the separate 513-workload set the
ordinary and pinned output policies gave 1.025x and 1.007x respectively,
each compared with the same policy on the baseline.

Device-only profiling used 25 launches per length and the median of the
last 20. Atan averaged 1.353x geometrically across 12 matching lengths.
Only one asin length and two acos lengths met baseline accuracy, too few
to infer a general gain. At 1,048,576 elements asin took 27.34 microseconds
versus 24.30 for the baseline, which missed tolerance on 18,270 values.

### Host transfer, reduction scheduling and direct migration after `51ae91f`

This experiment follows the [KDA](https://github.com/NVlabs/kda/tree/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce)
practice of extracting tasks from real programs, keeping the reference
outside the candidate process and checking the winning schedule back in
the full program. All timings here are from a 910. The baseline is
`51ae91f` with the same precision and cost switches unless specified.
The mathematical reference is the original NumPy function. Ratios above
one mean that the candidate was faster.

#### Reproduce the paired runs

Use separate fusion-enabled module roots, the reviewed NumPilot-scientific
checkout and the unmodified realworld-v2 ZIP. Set `ASCEND_RT_VISIBLE_DEVICES`
to one available 910. The CPU IDs below are examples from the measurement
host. Use available cores on your machine and fresh output paths.

```bash
export ASNUMPY_910_STABLE=1 ASNUMPY_910_COST=1 ASNUMPY_910_NUMPY_FP32=1
builds=(--baseline /path/to/old/module --candidate /path/to/new/module)
for pinned in 0 1; do
  ASNUMPY_910_PINNED_OUTPUT=$pinned python examples/evaluate_fusion_tasks.py \
    "$ARCHIVE" "${builds[@]}" --cpus 50 56 64 69 --rounds 6 --output "tasks-$pinned.json"
done
ASNUMPY_910_PINNED_OUTPUT=1 python examples/evaluate_fusion_corpus.py \
  "$ARCHIVE" "${builds[@]}" --cpus 50 64 --rounds 3 --output corpus.json
python examples/evaluate_fusion_mape.py "$ARCHIVE" "${builds[@]}" \
  --cpus 50 56 64 69 --rounds 10 --emit-dir migrated --output mape.json
python migrated/R0440.py
```

Each timed call takes host inputs and returns a synchronized NumPy result.
Compilation, first planning, IPC, reference execution and profiler runs
are outside the timer. Each block drops its first call. We pair medians
on the same CPU, reverse or rotate the execution order, then take the
median ratio for each workload. The tables report geometric means of
these ratios. A separate ratio of summed workload medians gives greater
weight to expensive calls. Different benchmark cohorts stay separate.

#### Bounded host output reuse

Set `ASNUMPY_910_PINNED_OUTPUT=1` before `ap.compile` to opt in. Cost
selection must also be enabled. This changes the ownership of eligible
NumPy results, so it defaults to off. Only fresh compiled results can
request the policy. On `.to_numpy()` or `.get()`, a dense FP32 output of
256 KiB through 4 MiB can copy directly into one of two reusable pinned
host allocations. No output buffer is reserved for a device-only result.
The limit is 8 MiB per module. If allocation fails or both buffers have
live readers, the ordinary owned download is used. Copy errors propagate.

Each returned array is writable. Its base capsule keeps the allocation
busy until the last derived view is released. Such arrays have
`OWNDATA=False`. Call `.copy()` before resizing or if independent ownership
is required. Explicit AsNumpy CANN reset and finalization raise `ValueError`
while a view is live. Release all pinned arrays and views first. On exit
with outstanding views, process teardown reclaims the pool so later exit
handlers can still read the results.

For R0272 at 1601 × 127, the same build was measured with and without
pinning on four CPUs at eight address offsets. The 32 paired blocks used
ABBA or BAAB order with 24 retained calls per path and block.

| Measurement in µs | Ordinary p50 | Pinned p50 | Ordinary p95 | Pinned p95 |
| --- | ---: | ---: | ---: | ---: |
| Upload and compute | 273.41 | 276.72 | 397.23 | 382.40 |
| Download and sync | 138.95 | 75.85 | 189.56 | 109.06 |
| End to end | 413.65 | 352.37 | 580.41 | 487.40 |
| Including CPU sum | 544.13 | 487.43 | 775.43 | 679.43 |

The upload and compute portion still varies. Pinning only targets the
download. The CPU consumer measurement includes a NumPy sum over the
downloaded result. A separate growth probe measured the first 4 MiB
pinned transfer at 445.96 µs after warming the ordinary path. The median
for repeated transfers of the same size was 261.86 µs.

| Paired workloads | Count | First run | Reversed CPU order |
| --- | ---: | ---: | ---: |
| Ordinary downloads, all | 513 | 0.983× | 0.986× |
| Ordinary downloads, original | 70 | 0.980× | 0.960× |
| Ordinary downloads, scaled | 443 | 0.983× | 0.991× |
| Pinned policy, all | 513 | 1.026× | 1.020× |
| Pinned policy, original | 70 | 1.000× | 0.966× |
| Pinned policy, scaled | 443 | 1.031× | 1.029× |
| Pinned policy, used a slot | 83 | 1.168× | 1.287× |
| Pinned policy, no slot | 430 | 1.001× | 0.975× |

With ordinary downloads, the ratios of summed medians were
0.986× and 0.999×. 26 workloads were below 0.95× in both runs.
With the pinned policy, the ratios of summed medians were
1.041× and 1.061×. Two workloads were below 0.95× in both runs.

Of the 26 recurring slowdowns with ordinary downloads, 18 were eager
controls and five used matrix means. This leaves an unresolved
end-to-end regression in the ordinary configuration. These observations
do not isolate the cost of a single code change.

The original cohort has 326 planned executions and 187 intentional
eager controls. All 83 eligible workloads used the pool on all 58
observed calls, including checks and warmups. The other 430 never did.
R0484 (original) and R0217 (64 × 127) were the two repeat slowdowns
with the pinned policy. Neither used the pool. **There is no general
small-input speedup.** The transfer decision uses the byte count and
actual availability of a free slot. The graph partitioner does not
assume that a future download will occur.

#### Normalization on the device

For R0561 the kernel batches the eight FP32 accumulators in each leaf
and merges adjacent pairs with alternating even and odd gathers. For
irregular chunks it reconstructs the original split positions, stages
only the missing eight-lane groups as zeros and explicitly processes
the rightmost tail. Batching requires 16, 32 or 64 leaves with at least
nine complete groups per leaf and space for the padding. Other shapes
retain the balanced or depth-first schedule. The per-core buffer uses
74,816 bytes. No additional global pass is required.

For each of 23 lengths from 8 to 1,048,576 we summed the durations of
the one or three device tasks in each call. The median uses the last
18 of 23 profiler repetitions. Inputs were already on the device.

| Precision | All lengths | ≤1024 | 7901 | 8192 | 1,048,576 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordered | 1.221× | 0.949× | 4.01× | 1.80× | 1.53× |
| Stable | 1.214× | 0.943× | 3.99× | 1.80× | 1.51× |

The short-vector penalty is at most 0.22 µs in this sweep. The
end-to-end ratio for the 16 R0561 workloads with ordinary outputs is
1.006× in the first run and 0.996× with the CPU order reversed.

Both precision policies replayed all 513 workloads with unchanged
outputs and plans. A separate 17,054-output sweep covered lengths
1–8192, multi-core tails and adversarial data. Only 53 mixed signed-zero
outputs changed. They now preserve the zero signs of the shifted reference.
The ordered mode targets NumPy FP32 and the stable mode targets the
higher-precision result. Each passed 756 matrix checks against its own
reference. A candidate using a different pair reduction was discarded
after it failed the numerical checks.

#### Independent evaluation of the other 57 migrations

The [additional evaluator](../examples/evaluate_fusion_corpus.py) checks
both source and migrated code digests. It validates every output in
order, including three reviewed 2 × 2 list returns flattened by NumPilot
and four scalar conventions. Workers receive the migrated source and
inputs. The parent evaluates the original function, checks input
fingerprints, every shape, dtype, finite value and numerical error
(`rtol=5e-5`, `atol=5e-6`), and compares the initial and final observations.

| Workloads | Passed | Same error in both builds | Nonfinite NumPy reference |
| --- | ---: | ---: | ---: |
| Original drivers | 44 | 2 | 11 |
| Three additional inputs per driver | 135 | 36 | 0 |
| Total | 179 | 38 | 11 |

All 108 workloads from 27 multiple-output programs passed. The 38
mismatches involve R0002–R0005, R0028, R0044, R0095–R0096, R0140–R0141
and R0146–R0147. All 228 outcomes, including component digests, matched
the baseline. Only the 179 passing workloads were timed. Every one used
eager execution. The first run measured 0.968× and the reversed order
measured 0.978×. These are coverage and regression controls. This covers
all 127 migrations from the original inventory, with 692 passing workloads
out of 741. Successful migration alone does not establish numerical parity.

In a separate diagnostic, we reproduced the 38 output mismatches
and substituted NumPy only for inverse trigonometric calls on the
same intermediate FP32 values. 36 of the 38 results then met tolerance.
These substitutions are excluded from all pass counts and timings.
R0095 at length 2048 and R0096 at 33 × 257 remained outside tolerance.
No CPU workaround was added to AsNumpy.

#### Two direct migrations and a one-launch relative mean

R0439 and R0440 were outside those 127 programs. The existing front end
rejected a tuple assignment. The [MAPE evaluator](../examples/evaluate_fusion_mape.py)
accepts only the reviewed sources and checks that both operands are
assigned back to themselves in the same order. It emits standalone
AsNumpy programs locally without a model service. The entry point
`mean_absolute_percentage_error(y_true, y_pred)` flattens equally shaped,
nonempty FP32 vectors or matrices in C order, calls the compiled
`forward` and restores the NumPy FP32 scalar. The timer includes these
adapters and any required copies. The original front end remains unchanged.

For a single tile of up to 2,048 elements, the native dispatcher checks
the exact validated register sequence for `abs((x - a) / x)` followed
by a mean. An Ascend C kernel now applies the final scale after the
reduction on one vector core. Other programs and longer reductions
keep their existing dispatch. There is no program ID check in the runtime.

Profiler traces of the emitted programs confirm 11 single launches
and five two-launch controls. Across 14 resident lengths from 1 to 2048,
the device-only geometric mean was 1.710× against the build immediately
before this specialization (`f989497`). Each length used 25 repetitions
with the first five dropped. End to end against `51ae91f`, the 11 hits
measured 1.032×, the five controls 0.989× and all 16 workloads
1.019×. The reported comparison uses the previous compiled path.
The extra eager worker includes the runtime's logging overhead.

One control, R0440 at 512 × 512, ran at 0.944× in this comparison.
Both original drivers produce zero error. The other 14 inputs include
same-shape value changes, tails, a negative-stride view and larger arrays.
All 16 matched the original NumPy scalar within tolerance. The two
compiled builds agreed bit for bit. They are counted separately from
the 127 automatic migrations. This is a reviewed lowering for one
expression family, with no general support for tuple reassignment.

### Task extraction and 910 vector fusion after `50ae6b2`

The [static extractor](../examples/extract_fusion_tasks.py) and
[paired evaluator](../examples/evaluate_fusion_tasks.py) follow the task
structure used in [KDA](https://github.com/NVlabs/kda/tree/0fdb470214e5ffe2e299f7b915c5a637dbbbd1ce).
Each task records the original function, source and migration hashes, input
builder, graph edges, shared values, reductions, numerical contract and
performance baseline. The evaluator runs on Ascend 910 with the normal
NumPilot and AsNumpy syntax. No CUDA tooling is required.

```bash
# Each module root contains its own asnumpy package and compiled extension.
python examples/extract_fusion_tasks.py "$ARCHIVE" --output tasks.json
python examples/evaluate_fusion_tasks.py "$ARCHIVE" \
  --baseline /path/to/baseline/module --candidate /path/to/candidate/module \
  --rounds 6 --output evaluation.json
```

Use the same external NumPilot-scientific source as the routing benchmark
and a fresh output path. Set `ASCEND_RT_VISIBLE_DEVICES` to one available
910 before starting. Both builds need fusion enabled. The evaluator sets
the stable, cost and ordered FP32 flags in both workers. The standalone
routing benchmark above also supports stable mode alone.

#### From a real call to a measured task

* The extractor parses the pinned archive and NumPilot migrations without
  executing their Python source. It interns identical expressions while
  preserving operand order, constants, shapes, axes and keepdims. An
  unreviewed digest cannot authorize execution. Two scans produced identical
  manifests. Of 1,000 programs, 873 were blocked by the migration front end
  and 127 yielded 101 distinct graph signatures. At that revision, 57 awaited review,
  including 27 with tuple outputs. A migration failure alone says little about
  whether the underlying operators are available.
* The parent regenerates the inventory, runs only reviewed NumPy drivers
  and checks outputs from two separately spawned processes. Each worker
  imports its own build, receives inputs and migrated code, and returns
  results, input hashes, plan information and counter deltas. The reference
  stays in the parent. This separates measurement and checking for trusted
  builds. It provides no security sandbox for arbitrary code.
* The parent checks finite values, shapes and dtypes before comparison at
  `rtol=5e-5`, `atol=5e-6`. There were 275 exact metadata matches and 238
  explicitly reviewed scalar/keepdims conversions per policy. Every case
  checks the first and last output and the expected route on every call
  via counters. Separate tests change values at a fixed address.
* The 70 approved programs contributed 70 original and 443 scaled inputs,
  including all 435 previous inputs with identical source, migration,
  input and result contracts. The expansion adds 34 shape probes and 44
  inputs from 11 eager controls. Each precision policy passed all 513
  comparisons for eager and compiled AsNumpy. There were 326 planned
  calls and 187 intentional eager controls per sweep.
* A separate trial of R0002–R0005 found 14 failures on 16 inputs with
  inverse trigonometric functions and degree conversion. Baseline and
  candidate produced identical outputs on all 16, with no fusion in
  either build. Maximum absolute error was 0.00320435. These programs
  remain outside the timing cohort. The unchanged tolerance still rejects
  them.

#### Execution choices

The cost policy recognizes expression structure and sizes. It has no
program IDs, cached operand addresses or cached tensor values. Unsupported
layouts and missing native bindings retain the previous path.

| Expression | Eligibility and schedule |
| --- | --- |
| Real FP32 `square(abs(x))` | Use one multiply for at most 262,144 elements. A host input uploads into a fresh output. A resident input always uses a separate output. One core owns each 8,192-element tile. Larger inputs keep the previous vector program. |
| Vector map, mean and constant multiply | Match a complete two-group plan with a singleton FP32 scale. Apply the scale after the mean in the existing final reduction kernel. Preserve the singleton output and rounding order. |
| `(x - mean(x)) / (std(x) + 1)` | Require the shared centered producer or the equivalent standard deviation expression, a one-dimensional input and stable or ordered mode. Keep up to 8,192 elements in one local tile. For larger vectors through 1,048,576 elements, launch sum, center/squared sum and normalization in order. Reuse only the private output for the centered data. Two aligned slots per chunk occupy at most 8 KiB. |

Stable normalization shifts by a common first value to retain small
deviations. Ordered normalization follows NumPy 2.2.6's contiguous FP32
pairwise addition order with eight accumulators, 128-element leaves and
8,192-element buffers. A changed NumPy buffer size disables that ordered
specialization even on a cache hit. These modes have different references.
The ordered contract covers the normalization pattern. It makes no general
bitwise promise for all vector means or transcendental operations.

#### Paired results against `50ae6b2`

The timed region begins with NumPy inputs and includes dispatch, upload,
device execution, NumPy download and device synchronization. It excludes
source migration, function capture, process startup, IPC and comparison.
Workers alternated order on each of four CPUs. Each of eight blocks
discarded one call then timed six. Each row's speedup is the median of
paired block ratios (baseline divided by candidate). The geometric mean
weights rows equally. The final column divides the sums of per-row median
times. Neither aggregate models an application's production call mix.

| Scope | Inputs | Geometric mean | Ratio of sums |
| --- | ---: | ---: | ---: |
| All | 513 | 1.069× | 1.065× |
| Original drivers | 70 | 1.035× | 1.011× |
| Scaled | 443 | 1.075× | 1.072× |
| Changed plans | 48 | 1.786× | 1.787× |
| Unchanged plans | 465 | 1.014× | 1.027× |
| R0272, real power | 15 | 1.115× | 1.121× |
| R0463, percentage error | 13 | 1.534× | 1.422× |
| R0561, normalization | 16 | 3.497× | 3.083× |

An additional run with an independent pair of workers yielded 1.066×
overall, 1.030× on original inputs and 1.786× on changed plans. Both runs
had 30 rows below 0.95×, all on unchanged plans. Only three repeated in
both runs. The 48 changed plans include six inputs from the related
one-dimensional R0271. A same-process ablation disabled only the three
new choices before planning. Geometric means on matching rows were
1.050× for R0272 (13), 1.565× for R0463 (13) and 3.468× for R0561 (16).
Some power shapes were close to break-even, down to 0.972×.

#### R0272 and the cost of transfers

The original R0272 driver uses a 4 × 4 matrix. The earlier regression
occurred on a scaled 1,601 × 127 matrix (813,308 bytes each way).
Host transfer latency varied with source alignment, CPU and process.
An extra host copy through pinned memory increased latency in the
staging experiment. With the same buffer and process, replacing only
the two vector instructions by a multiply took 336.5 µs against 328.4 µs.
The dedicated route with private output reuse took 322.8 µs. The first
sweep at 1,048,576 elements regressed, and a second sweep disagreed.
The cost policy therefore retains the previous route beyond 1 MiB.

The two full sweeps gave 1.044× and 1.061× on the affected shape.
In the first of those, separately aggregated medians were 401.3 and
426.4 µs, reversing the paired comparison. A separate same-process
comparison gave 1.060× with medians of 402.5 and 376.1 µs. A three-build
comparison gave 1.165× against `8dd062d` and 1.042× against `50ae6b2`.
That experiment also showed substantial process effects on large arrays
even when the plan was unchanged.

A final retest reversed process startup order. For each of eight input
offsets and four CPUs it ran four blocks in ABBA or BAAB order, with
ten timed calls per block. On the affected R0272 shape the median paired
speedup was 1.024× and the ratio of sums was 1.032×. The candidate won
19 of 32 blocks. Eleven blocks were below 0.95×. The earlier 0.879×
regression did not repeat in aggregate, but some transfer conditions
still favored the baseline. The three unchanged rows below 0.95× in both
full sweeps retested at 0.9995× (R0188 original), 0.988× (R0221,
3,073 × 129) and 0.983× (R0443, 255 × 127) by median paired ratio.

#### Device evidence and failure checks

A separate msprof trace repeated four calls 21 times without downloads.
The calls were R0463 at 8,193 elements, R0272 at 1,601 × 127 and R0561
at lengths 8,192 and 8,193. Per sequence, task counts changed from
3 + 1 + 6 + 6 to 2 + 1 + 1 + 3. Stream synchronizations fell from
11 to 4 and memcpy calls from 5 to 4. The median sum of device task
durations after five warm-ups **increased** from 28.05 to 37.62 µs.
Fewer host calls and synchronizations explain the practical benefit.
One plan can still require several device launches.

Additional checks covered 351 executions with changed inputs on host,
device or both, 400 vector accuracy checks, 756 matrix checks per
precision mode, 540 ordered comparisons and 456 boundary checks.
All 15,288 CPU partition comparisons retained the prior generic schedule
before specialization. Injected wrong values, shapes, dtypes, stale or
modified inputs, missing records and altered timing or hit counts were
rejected. The default build continues to disable experimental fusion.

### Historical shared uploads and multi-group execution at `50ae6b2`

The changes below require `ASNUMPY_910_COST=1`. The same migrated Python
functions run on both builds. No input values or addresses enter the plan
cache. A cache hit still validates operands and reads their current data.

#### Upload and execution rules

* For an eligible single program with NumPilot input guards, a native
  binding accepts C-contiguous FP32 NumPy arrays together with supported
  device arrays. Within one call, repeated references to the same host
  object share a copy. Different views remain distinct. Host inputs use
  32-byte-aligned slices in a temporary pool allocation. When multiple
  distinct inputs fit in 128 KiB including padding, one packed copy moves
  them to the device. Larger batches copy directly to their own slices.
  Batches over 64 MiB and unsupported layouts decline this fast path.
* For an already selected multi-step partition, the compiler checks
  whether the whole expression fits a vector tile. This check allows up
  to five arrays, four scalar constants, 16 vector instructions and 16
  local slots. It excludes reductions. The compiler computes last uses
  at planning time. A slot can be reused after its final consumer, never
  as a destination aliasing a current operand. The native binding checks
  bytecode, shape compatibility and the invariant prefix before launch.
* Equal-shaped arrays flatten into 2048-element tiles. With a broadcast
  row, each active core loads its stripe once and computes the row-only
  prefix once. Temporary results stay in the unified buffer for the
  remaining operations. For widths 2049–4096, two cores split each row
  into nearly equal stripes. Wider broadcasts retain the old partition.
  Dense and broadcast paths use at most 32 vector cores. The extra
  shaping rules are heuristics on top of the existing partition model.
* `fusion_plan()` reports `vector_tile`, the number of original groups,
  the invariant operation count and the local slot count for this route.
  When the binding declines, execution uses the previous plan. A device
  error after launch propagates without a second execution. Temporary
  buffers live through synchronization. To disable this experiment, unset
  `ASNUMPY_910_COST` and compile the original function again.

#### Validation

Both precision policies replayed 59 realworld-v2 drivers, including
59 original inputs and 376 scaled inputs per policy. The 355 earlier
inputs kept their source, migration and input hashes and output contracts.
The additions comprise eight control programs with four inputs each and
12 more shapes for each of four broadcast programs. Of 435 inputs, 292
had a nonempty plan and 143 took the expected eager route. Eager here
describes AsNumpy dispatch and does not identify the execution device.

Eager and compiled results passed against NumPy with `rtol=5e-5` and
`atol=5e-6`. Shape and dtype matched directly for 219 inputs. Another
216 reductions used the previously reviewed singleton output convention,
including 40 Python float results compared after widening the migrated
FP32 scalar. The reference was never rounded down.

A separate run changed the data at fixed host addresses for nine drivers
and eight new shapes each, also checking mixed device and host arguments,
reversed views and the lifetime of earlier outputs. A CPU check compared
15,288 planner decisions with the previous build before coalescing. It
symbolically replayed 3,088 joined programs twice, including 841 with an
invariant prefix. These symbolic checks do not count as device runs.

For column normalization, stable mode passed 756 cases against the FP64
reference and ordered mode passed the same 756 against NumPy FP32. In
each direction 220 cases failed the other reference. The modes answer
different numerical questions. Ordered execution also passed 540 paired
checks and 456 boundary checks.

#### Paired timing against `8dd062d`

Both complete builds used separate processes on the same 910. Timed
calls include the migrated function with host inputs, upload, dispatch,
device work, result download and a device synchronization. They exclude
migration, compilation, first-call planning and numerical checks. The
ordered FP32 policy was enabled for these comparisons. The two versions
received matching input bytes in alternating order. Each ratio uses
the median time of the previous build divided by the median time of the
current build for that input. The total ratio divides the sums of these
medians, giving each input one invocation. No production frequency
distribution was available.

The full paired run used eight blocks of ten measured calls per input
and version, discarding the first call of each block. Each pair ran on
the same CPU, rotating among four CPUs and reversing order. Each row
below is a subset of the full run. Rows overlap.

| Inputs | Count | Median ratio | Total ratio | Faster | More than 5% slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 435 | 1.130× | 1.128× | 352 | 24 |
| Original | 59 | 1.032× | 1.088× | 43 | 8 |
| Scaled | 376 | 1.145× | 1.133× | 309 | 16 |
| Nonempty plans | 292 | 1.252× | 1.247× | 264 | 11 |
| Either new binding | 256 | 1.279× | 1.309× | 244 | 4 |
| Single-program upload | 172 | 1.231× | 1.159× | 161 | 4 |
| Vector tile | 84 | 1.668× | 1.542× | 83 | 0 |
| Unchanged fusion route | 36 | 1.004× | 1.013× | 20 | 7 |
| Eager controls | 143 | 1.005× | 1.005× | 88 | 13 |
| Previously multi-step | 93 | 1.602× | 1.459× | 87 | 4 |
| Still multi-step | 9 | 0.972× | 0.961× | 4 | 4 |

An independent untimed pass ran each input three times per version.
It checked the actual successful binding returns, the plan and per-call
counter changes. The new build recorded 516 single-program uploads,
252 vector tiles, 108 other planned calls and 429 eager controls. The old
build had zero hits on either new binding. Among the original inputs,
19 used the new bindings and 18 of those were faster. The remaining
multi-step cases involve reductions in R0463 and R0561.

The 84 joined inputs span four expressions (R0174, R0221, R0251 and
R0384). To check sensitivity to scheduling, two other paired runs covered
all 292 nonempty plans. The first used four warmups and 18 alternating
calls. The second reversed process startup order and used eight blocks
of ten after warmup. A further matched-CPU run used 16 blocks of ten for
124 inputs, including all 93 previously multi-step inputs, two MAE shapes
and every input over 5% slower in either run.

| Joined inputs only | Median ratio | Total ratio | Faster out of 84 | More than 5% slower |
| --- | ---: | ---: | ---: | ---: |
| Alternating calls | 1.687× | 1.505× | 82 | 2 |
| Reversed startup, blocks | 1.538× | 1.515× | 83 | 1 |
| Targeted matched CPUs | 1.653× | 1.477× | 80 | 4 |

The MAE driver R0321 reached 1.20× at `64 × 17` and 1.28× at
`255 × 127` in the full paired run. The corresponding targeted retest
gave 1.33× and 1.23×. In a first prototype, broadcasts stopped at 2048
columns and packing stopped at 256 KiB. R0251 at `33 × 2049` regressed
by more than 5% in all four measurements of that prototype. The revised
two-stripe path gave 1.67× in the full paired run.

#### Device trace and attribution

A separate msprof trace covered R0174, R0221 and R0384 at `64 × 17`,
`255 × 127` and `32 × 2048`. It ran each input 21 times without output
download. The counts below include all iterations. Across the nine inputs
the median ratio of summed device task durations per call was 1.80×
after discarding the first five iterations.

| Observed count | Previous | Current |
| --- | ---: | ---: |
| Vector kernel tasks | 441 | 189 |
| `aclrtMemcpy` | 819 | 567 |
| `aclrtSynchronizeStream` | 1260 | 189 |

A separate experiment kept the native build fixed. Across four programs
and four shapes, comparing explicit per-input conversion with the new
upload path gave a median ratio of 1.13×. With resident inputs, comparing
separate groups with the joined tile gave 1.68×. Both comparisons included
result download and improved all 16 inputs. These comparisons have different
baselines, so their ratios cannot be multiplied to predict program speed.

#### Boundary checks and remaining regressions

On a separate 54-input diagnostic sweep, two independent processes ran
the previous build alongside the initial prototype and revised build.
Every process occupied each timing position on each CPU. The median
absolute difference of the A/A ratios from 1 was 3.6%. For four broadcast
drivers at `33 × 2049`, `33 × 4095` and `33 × 4096`, median ratios against
the first baseline were 1.39×, 1.46× and 1.47×. At `33 × 4097` the
previous grouping resumed and the ratio was 0.99×. Across five matrix
losses at `255 × 127` the revised build gave 1.11× against the prototype.
This diagnostic sweep is separate from the 435-input replay.

Seven inputs were over 5% slower in all four comparisons. Two independent
restarts reversed the worker launch order and repeated each of those
inputs. Only R0272 (MFCC magnitude squared, `1601 × 127`) stayed more than
5% slower in all six comparisons. In the full run it took 354.1 µs versus
311.2 µs previously. Within the current build, enabling the new upload
binding took 511.7 µs versus 547.1 µs with it disabled in the same process.
The within-build test did not reproduce the direction of the cross-build
regression. Its cause remains open. These measurements support keeping
the new scheduling rules opt-in.

### Historical short losses and ordered columns at `8dd062d`

The replay covers 51 realworld-v2 programs with 51 original inputs and
304 generated inputs. In both precision policies all 355 inputs passed
against NumPy with `rtol=5e-5` and `atol=5e-6`. The 263 retained inputs
kept their source, migration, input digests and output contracts. This
round adds ten shapes for each of five matrix losses and for R0562, plus
eight programs with four inputs each. Euclidean distance, L2 and maximum
reductions exercise the eager fallback. Each policy fused 244 inputs and
left 111 eager as expected.

On 147 inputs the shape and dtype match the original result directly.
The remaining 208 use reviewed scalar conventions. The migrated reduction
keeps dimensions and must return FP32 with the expected singleton shape.
For 40 Python `float` results the benchmark widens the migrated scalar to
FP64 for comparison. It never rounds the reference to fit the output.

#### Investigating the MAE timings

The previous 6–7% increase for two synthetic MAE shapes did not reproduce
consistently. With both builds pinned to the same host CPU per block,
`0dbe5a4` and `25ea3fc` took 115.95 and 116.57 µs at 64 × 17, then
117.39 and 114.71 µs at 255 × 127. These timings include dispatch,
device synchronization and download from resident inputs. Neither
shape used packed rows. The original timing variation remains unexplained.

To isolate the Python overhead, both wrappers used the new native binary
and the same device arrays. After four warmups per block, 16 blocks of 24
calls alternated on four host cores. Combining device checks with shape
extraction reduced the median compiled call from 83.25 to 64.11 µs and
from 81.36 to 57.72 µs, respectively. This test excludes result download.

With the complete builds, the same two shapes improved in the pinned
test below. Each of 12 blocks per build measured 24 calls after four
warmups, rotating between four host cores. A separate 122-input sweep
also matched previous output fingerprints and passed NumPy checks.

| Resident MAE input | `0dbe5a4` (µs) | `25ea3fc` (µs) | Current (µs) | Kernel launches before → after |
| --- | ---: | ---: | ---: | ---: |
| 64 × 17 | 124.88 | 118.80 | 100.15 | 2 → 1 |
| 255 × 127 | 117.61 | 120.70 | 99.93 | 2 → 2 |

The 910 task trace confirmed the launch counts above. Over the last 30
of 41 repetitions, the median sum of device task durations changed from
7.24 to 6.35 µs at 64 × 17 and from 9.21 to 8.70 µs at 255 × 127. These
durations exclude host scheduling, synchronization and copies. They
explain only part of the change in wall time.

#### End-to-end comparison with `25ea3fc`

Two processes alternated calls on the same 910 with CPU affinity 48–71.
Each timed call includes the migrated program's host upload, dispatch,
execution, synchronization and download. Capture and first planning
are outside the timed region. The first run used four warmups and 18
timed calls per input. A second run reversed process startup order and
alternated eight blocks of ten calls after one warmup block, discarding
the first additional call in each block. Ratios are medians of per-input
speedups. The 157 inputs cover five matrix losses and normalization.

| Real inputs | Count | Alternating calls | Alternating blocks |
| --- | ---: | ---: | ---: |
| Single-block matrix losses | 25 | 1.01× | 1.02× |
| Multi-block matrix losses | 105 | 1.01× | 1.00× |
| Previously parallel ordered columns | 6 | 1.07× | 1.07× |
| Newly parallel ordered columns | 6 | 1.12× | 1.16× |
| Unchanged ordered stripes | 15 | 1.04× | 1.01× |
| All | 157 | 1.02× | 1.01× |

For R0321, a third run pinned both workers to the same CPU for each
pair of blocks, rotating across four cores. It used 16 blocks of 20
timed calls per build. The table shows old → new medians in microseconds.

| MAE shape | Alternating calls | Alternating blocks | Matched cores |
| --- | ---: | ---: | ---: |
| 64 × 17 | 408.06 → 394.98 | 296.71 → 296.53 | 235.00 → 219.64 |
| 255 × 127 | 472.39 → 466.88 | 295.29 → 307.93 | 252.97 → 247.85 |

Only nine of 16 matched blocks improved for each MAE input. The
end-to-end gain varies with host overhead. All 12 parallel normalization
inputs improved in the matched run, with a 1.13× median speedup for
the six newly parallel inputs. Fresh planning medians changed from
20.92 to 21.03 µs for matrix losses and 9.27 to 9.38 µs for normalization.

Eight real inputs were over 5% slower in the first run, and 16 in the
second. The sets did not overlap. A matched-core follow-up measured
160 calls per build on each of these 24 inputs and two synthetic outliers.
None remained over 5% slower. R0468 at 65535 × 3 was still 1.8% slower
and synthetic relative RMS at 32768 × 65 was 0.4% slower. These local
measurements do not guarantee a speedup on every input or host.

#### Ordered normalization

Two isolated processes alternated 16 timed calls per shape on the same
device. The resident measurements include device synchronization. A
separate run includes downloading the result. Each ratio is the median
of per-shape speedups over `25ea3fc`.

| Schedule | Shapes | Resident | Including download |
| --- | ---: | ---: | ---: |
| Previously parallel columns | 22 | 1.11× | 1.09× |
| Newly parallel columns | 10 | 1.44× | 1.22× |
| Unchanged stripe route | 13 | 1.06× | 1.06× |

All 45 shapes improved with resident output. Including download, four
were up to 1% slower, including 4096 × 64 and 65536 × 64. Timing includes
Python dispatch. The stripe route also benefits from the cheaper guards.

All 540 ordered comparisons across both normalization functions matched
the previous build on finite bits, NaN positions and infinity signs.
Another 456 cases at the schedule and FP32 range boundaries passed
the NumPy tolerance. Of 756 separate reference checks per policy,
stable mode passed all against FP64 and ordered mode passed all against
NumPy FP32. On 220 inputs the two references disagree beyond tolerance.
Ordered mode can reproduce cancellation or overflow and remains opt-in.

### Historical paired measurements at `25ea3fc`

The earlier replay included 43 programs and 263 inputs per precision policy.
All 172 previous inputs retained their source, migration, input digests
and output contracts. The five matrix losses add ten shapes each, and
R0562 adds nine. The eight new programs exercise fallback on clipping,
nonlinear functions and maximum reductions, with four inputs each.
In each policy 184 inputs used fusion and 79 exercised fallback. Counts
include 43 original drivers and 220 inputs generated at other scales.

All cases passed the NumPy value checks at `rtol=5e-5` and `atol=5e-6`.
Of these, 137 matched the original shape and dtype. The remaining 126
used the reviewed scalar conventions described below. In 22 cases the
driver converted its result to Python `float`. The paired measurements
use the same migrations, with cost selection and ordered FP32 enabled.

Separate processes loaded the native builds at `0dbe5a4` and `25ea3fc`
on the same device. Both used the CPU affinity range reported for that
device. For 97 inputs across the six affected programs, calls alternated
between builds with four warmups and 18 timed calls per input. A second
run reversed process startup order and alternated eight blocks of ten
timed calls after a warmup block, discarding the first additional call
in each block. Each time includes host input upload, dispatch, execution,
synchronization and download. Capture, planning and process startup were
outside the timed region. Ratios are medians of per-input speedups.

| Real inputs | Count | Alternating calls | Alternating blocks |
| --- | ---: | ---: | ---: |
| Packed matrix means | 15 | 1.29× | 1.47× |
| Parallel ordered columns | 6 | 1.54× | 1.80× |
| All changed schedules | 21 | 1.41× | 1.54× |
| Unchanged schedules | 76 | 1.00× | 1.01× |

Of the 21 inputs routed to new kernels, 20 improved with alternating
calls and all 21 improved with alternating blocks. R0562 at 2049 × 8
took 343 to 346 µs in the first run and 289 to 271 µs in the second.
Of the 76 unchanged schedules, 18 took over 5% longer in the first run
and 15 in the second. Two exceeded that threshold in both runs, R0562
at 4096 × 256 and R0468 at 31 × 17. A further 160 calls per build and
input did not reproduce those slowdowns. Keep the original results
when assessing host-side timing variability.

For a separate sweep the inputs were already on the device. The times
below are medians in microseconds including synchronization and download.
Mean absolute error used 20 timed calls, and normalization used 16.
All 24 synthetic cases routed to packed rows and all 22 shapes routed
to parallel ordered columns were faster in this comparison.

| Operation | Shape | `0dbe5a4` | `25ea3fc` |
| --- | ---: | ---: | ---: |
| Mean absolute error | 65536 × 1 | 489.00 | 322.61 |
| Mean absolute error | 65535 × 3 | 565.71 | 454.63 |
| Ordered normalization | 65536 × 2 | 2619.91 | 1456.57 |
| Ordered normalization | 32769 × 9 | 3103.66 | 994.17 |

The eager times for the two mean absolute error shapes were 711.48 and
721.57 µs in the same run. Across 396 ordered comparisons the builds
agreed bitwise on finite results, NaN positions and infinity signs.
All 312 additional boundary cases passed. Each precision policy passed
756 checks against its own reference. In a separate test at `25ea3fc`,
65536 × 2 took 461 µs in stable mode and 1288 µs with the ordered policy.
The latter preserves the sequential FP32 behavior even when cancellation
makes it less accurate than the stable result.

Among 74 synthetic inputs on the original schedule, six took over 5%
longer in both the sweep and the first follow-up. In a further 160 calls,
two still exceeded that threshold. Mean absolute error at 64 × 17 took
171 to 184 µs and at 255 × 127 took 173 to 184 µs. These shapes use the
unchanged general kernel. The next experiment above revisits these two shapes.

### Historical matrix reduction measurements at `0dbe5a4`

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

| Measurement | Inputs | `29c7d29` | `0dbe5a4` |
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

### Historical ordered normalization measurements at `0dbe5a4`

Separate processes ran the previous and current native builds in
alternating order, with four warmups and 16 timed calls per mode. Across
192 comparisons, finite results were bitwise identical. NaN positions
and infinity signs agreed. The following medians in microseconds include
synchronization and download, with inputs already on the device.

| Shape | `29c7d29` | `0dbe5a4` |
| --- | ---: | ---: |
| 16384 × 4 | 1680.92 | 813.48 |
| 65535 × 3 | 6916.60 | 2819.34 |
| 65536 × 2 | 7948.98 | 2856.85 |
| 65536 × 8 | 3233.78 | 2977.72 |

Ordered reduction still costs more than stable centering. In a separate
comparison at `0dbe5a4`, 65536 × 2 took 2465 µs in ordered mode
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
