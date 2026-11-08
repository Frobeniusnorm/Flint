# Performance measurements

GPU: gfx1010 (AMD, ROCm OpenCL). Benchmark: `examples/mnist/mnist_train`, batch
size 512, averaged from batch 4 on (batches 1-2 include compilation). Kernel
times come from `mnist_train --debug`, which logs for every kernel `compilation
took X, execution took Y for N elements of OP` and the generated source the first
time a kernel is compiled. Always redirect that output to a file; piping it into
`grep` inflates the times.

## 1. Where mnist stands (2026-10-31)

| | ms per batch |
|---|---|
| wall time | **32.4** (gradient 18.0) |
| GPU execution, 57 kernels | 28.5 |
| conv2 forward, `FREDUCE_SUM` over 288, 3964928 elements | **10.5** |
| conv2 weight gradient, split reduction over 968 + 2nd stage | **8.8 + 1.6** |
| conv2 data gradient, window tensor, 17842176 elements | 2.35 |
| bias + relu + maxpool + layout change (`FTRANSPOSE`, 819200) | 0.21 |
| 42 kernels below 0.1 ms | 1.4 together |
| host side (codegen, cache lookup, sync) | ~4 |

History: 268 ms -> 90 ms (2026-08) -> 32.4 ms after the symbolic indices.

One batch is ~7.3 GFLOP: three conv2 contractions of 2.28 GFLOP each, plus
conv1 and dense. A tiled kernel reaches ~3.7 TFLOP/s on this GPU (below), so
compute alone is ~2 ms, and the floor with memory traffic and the small
kernels is **3-5 ms per batch**. Realistic next stage: ~10-12 ms, see the
order in `TODO.md`.

## 2. The conv2 forward kernel in isolation

Flint's generated kernel copied into a standalone harness with the real shapes.
All variants produce bit-identical results.

| variant | ms | GFLOP/s |
|---|---|---|
| A: Flint's kernel verbatim | 10.5 | 220 |
| E: loop nest 3x3x32 instead of a flat loop of 288 with div/mod | 5.1 | 445 |
| B: weight stored `[288][64]`, the load coalesces over id0 | 3.2 | 716 |
| B + E | 1.27 | 1790 |
| D: local memory tiling, 64x64 tile, 4x4 outputs per work item | **0.61** | 3730 |
| G: D with the original weight layout `[64][288]` | 0.70 | 3260 |
| F: A with the launch order swapped (id0 = position) | 42 | 54 |

The weight is read as `P0[288 * oc + r]` with `oc = get_global_id(0)`:
neighbouring work items read 288 floats apart. `materialize_permutations` does
not catch this, it only reacts to `FTRANSPOSE` nodes, and this stride comes from
the layout `fconvolve` builds.

Coalescing (B) and the loop nest (E) are independent and multiply. Tiling (G)
makes the layout question disappear for contractions: the cooperative tile load
can walk whichever dimension is contiguous. So materializing the weight is a
stopgap that pays now and becomes unnecessary for the kernels that get tiled.

The weight gradient kernel (8.8 ms) already reads coalesced or broadcast and
runs at 260 GFLOP/s. Only tiling helps it.

## 3. When is materializing a coalesced copy worth it?

Questions: is a copy always worth it when the coefficient of the id0 atom at a
load is > 1, what does "small" mean, and is there anything cheaper than a copy
kernel?

### 3.1 Strided vs. coalesced read, without the cost of the copy

`P` is `[J][K]` (coefficient of id0 = `K`) or `[K][J]` (coefficient 1); `J` is
the extent of id0, `I` is the reuse (how often every entry is read). Two
families: `red` reduces over `k` inside the work item (conv, matmul), `ew` is
elementwise with `k` as a launch dimension. Median speedup of the coalesced
layout, grouped by how often the load executes (`I*J*K`):

| stride K | red <1e5 | red <1e6 | red <1e7 | red >=1e7 | ew <1e5 | ew <1e6 | ew <1e7 | ew >=1e7 |
|---|---|---|---|---|---|---|---|---|
| 2 | 1.02 | 1.00 | 4.62* | - | 1.00 | 1.01 | 1.21 | - |
| 4 | 0.96 | 0.97 | 1.04 | - | 1.05 | 1.29 | 1.16 | - |
| 8 | 0.89 | 1.04 | 1.02 | 1.06 | 1.00 | 0.99 | 2.76* | 1.00 |
| 16 | 1.00 | 1.12 | 1.01 | 2.63* | 1.00 | 1.21 | 2.59* | 1.00 |
| 32 | 0.56 | 1.14 | 1.99 | 2.28 | 1.05 | 1.31 | 1.01 | 1.30 |
| 64 | 0.72 | 1.06 | 2.66 | 3.19 | 1.17 | 1.79 | 1.75 | 1.76 |
| 288 | **0.32** | 0.73 | 1.88 | 2.88 | 1.13 | 1.54 | 1.37 | 1.32 |
| 1024 | 0.56 | 1.70 | 1.72 | **11.88** | 2.64 | 5.83 | 4.92 | 3.04 |

`*` = a single power-of-two configuration (`J = 512`), DRAM channel aliasing, not
a trend.

So the answer to "always when the coefficient is > 1" is **no**:

- **Stride below 32 elements (128 bytes, one cache line) gains nothing.**
  The wavefront touches only a few lines either way.
- **Few executions lose.** A reduction with little parallelism is *faster*
  strided (down to 0.29x for the coalesced layout): each work item streams its
  own row sequentially and the few rows stay in cache, while the "coalesced"
  layout makes every work item stride through memory in its loop.
- **Many executions at stride >= 32 win, 1.7-12x.** The conv2 forward load
  executes 1.1e9 times and gains 7.3 ms.

### 3.2 The cost of the copy

GPU time of the copy itself (ms, median of events):

| shape | naive, coalesced write | naive, coalesced read | 16x16 local tile | 32x32 tile, 32x8 threads, diagonal | plain copy | `clEnqueueCopyBuffer` |
|---|---|---|---|---|---|---|
| 64 x 288 (72 KB) | 0.0022 | 0.0033 | 0.0019 | 0.0032 | 0.0018 | 0.0023 |
| 512 x 512 (1 MB) | 0.046 | 0.065 | 0.008 | 0.008 | 0.007 | 0.010 |
| 1024 x 1024 (4 MB) | 0.62 | 1.03 | 0.15 | 0.028 | 0.026 | 0.022 |
| 4096 x 1024 (16 MB) | 12.7 | 4.3 | 0.47 | 0.18 | 0.082 | 0.085 |
| 4096 x 4096 (64 MB) | 52 | 65 | 5.2 | 0.38 | 0.33 | 0.34 |
| 3000 x 3000 (36 MB) | 0.41 | 0.59 | 0.20 | 0.23 | 0.18 | 0.18 |
| 61952 x 64 (16 MB) | 1.31 | 0.42 | 0.083 | 0.084 | 0.077 | 0.080 |

- Below ~1 MB the copy takes about 2 us on the GPU. **The cost is the launch,
  not the copy:** an empty kernel with `clFinish` costs 0.023 ms; a small kernel in
  Flint (codegen, cache lookup, execution) averages **0.056 ms**.
- A naive transpose is 10-150x slower than a copy from 1 MB up. A 16x16
  local-memory tile is close to copy speed except for power-of-two squares
  (5.2 ms at 4096^2, partition camping). 32x32 tiles with 8 rows per thread and
  diagonal block order stay within 1.1-2.2x of a copy everywhere (the diagonal
  order is only applied to square block grids so far, hence 4096x1024).
- Flint's current `FTRANSPOSE` code is the naive form.

### 3.3 Is there a cheaper OpenCL function?

No.

- `clEnqueueCopyBuffer` is a blit kernel in the driver, the same speed as a copy
  kernel.
- `clEnqueueCopyBufferRect` cannot express a transpose. A one-element-wide
  region with `src_slice_pitch = 4` is `CL_INVALID_VALUE` (-30), because the slice
  pitch has to be at least `region[1] * row_pitch`. One legal rect copy per
  column works, but 288 calls take 1.6 ms of wall time for a 72 KB tensor that a
  kernel transposes in 2 us.
- Images (`clEnqueueCopyBufferToImage` + `read_imagef`) need a copy as well.
  Not measured.

### 3.4 What "small" means: a decision rule

"Small" is not a property of the tensor. What matters is how often the strided
load executes compared with what the copy costs. At stride >= 32 the gain is
roughly 3-5 ps per executed load (0.195 ms for 3.8e7 loads, 0.25 ms for 7.5e7).
The rule that follows:

Materialize a coalesced copy of the parameter at a load when **all** of these hold:

1. it is stored data (`result_data` or `FSTORE`), so the copy costs a copy and
   not a recomputation,
2. `|coefficient of id0| * element size >= 128 bytes`,
3. no launch order removes it (3.5 below), which is free and comes first,
4. `executions * 4 ps > 0.056 ms + 2 * bytes / 200 GB/s` (launch, then read
   and write). With Flint's current overhead the break-even is ~1.5e7
   executions for anything below a few MB.
   `executions` = launch size * trip counts of the loops the load sits in.

Also cache the copy by source buffer and invalidate it when the source is written.
Then forward and backward share it, and between optimizer steps it costs
nothing.

The conv weight passes with a margin of 100x. Since tiling (G) absorbs layouts
for contractions, this rule is mainly for kernels that will not be tiled.

### 3.5 Launch order first

The launch order needs no extra kernel, so it is decided before any copy.
Today `launchRange` always gives id0 to the innermost output dimension. That is
right for the store but can be wrong for the loads.

#### What a strided access costs

A load instruction is executed by a whole wavefront at once: **32 lanes** on this
GPU (`CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE`). The memory system serves it
in **128 byte cache lines** (`CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE`). What one
execution costs is the number of distinct lines the 32 addresses fall into:

- 1 line: all lanes read the same address (broadcast), or consecutive addresses
  (coalesced, 32 floats = 128 bytes),
- up to 32 lines: every lane in a line of its own (stride >= 32 floats).

The launch order decides which output coordinate changes from lane to lane, so
it decides this count for every access in the kernel.

#### The heuristic

Input: the kernel's output dimensions `d` with extents `n_d`, and for every
memory access `m` (each load and the final store):
- its flattened address, the `IndexExpr` the load already builds,
- its execution count `e_m`: launch size times the trip counts of all loops
  that enclose it (the store: launch size).

For every output dimension `d` with `n_d > 1` as a candidate for id0 (the
other dimensions keep their current order behind it):

1. **Lay out one wavefront.** Lane `l = 0..31` gets coordinate `l` along `d`. If
   `n_d < 32`, lane `l` gets `l % n_d` along `d` and the rest `l / n_d` carries
   into the next launch dimension, just as the hardware assigns work items. All
   other coordinates and all loop variables are 0.
2. **Count lines per access.** Evaluate every access's address for the 32 lanes.
   An atom that is a split of a launch coordinate (`x % n`, `x / n`) is
   evaluated from that coordinate; a runtime atom (loaded index, kernel
   argument) is held constant. `L_m(d)` = number of distinct
   `floor(address * element size / 128)`, between 1 and 32.
3. **Cost of the candidate:** `cost(d) = sum over m of e_m / 32 * L_m(d)`,
   which is the number of cache line transactions of the whole kernel.

Then:

4. Let `b` be the cheapest candidate and `t` today's choice (the innermost
   dimension with `n_t > 1`). **Switch to `b` only if
   `cost(t) >= 1.5 * cost(b)`**, otherwise keep `t`.
5. **Keep `t` if the launch has fewer than 8192 work items.**

#### Why the two guards

The count of step 3 sees per-instruction transactions, not caches.
- **The 1.5 margin** protects ties. A transpose has one strided access whichever
  order is chosen, and the measurement goes either way: write-coalesced is
  faster at 512^2 (0.046 vs 0.065 ms) and 4096^2 (52 vs 65 ms), read-coalesced at
  64x4096 (0.021 vs 0.033) and 4096x1024 (4.3 vs 12.7). The model cannot predict
  that, so it must not act on it.
- **The 8192 work items** come from the reduction sweep (3.1). With up to 1024
  work items, rows that each work item streams sequentially beat coalescing
  (0.29-0.73x). From 8192 on coalescing wins. In between it is not measured.

#### The three measured kernels

| kernel | candidate id0 | lines per wavefront execution | cost (x N/32, N = launch size) | decision | measured |
|---|---|---|---|---|---|
| bias + relu + maxpool + layout change, output `[512,64,5,5]` | dim 3 (5, today) | 4 loads x 25 (stride 128, lanes span dims 3 and 2), bias 1, store 1 | 102 | | 0.118 ms |
| | dim 1 (64, channel) | 4 loads x 1, bias 1, store 25 (stride 25) | 30 | **switch, 3.4x cheaper** | **0.047 ms** |
| conv2 forward, output `[61952,64]`, loop 288 | dim 1 (oc, today) | weight 32 (stride 288) x 288, input 1 x 288, store 1 | 9505 | **keep, tie** | 10.5 ms |
| | dim 0 (position) | weight 1 x 288, input 32 (stride 32 via `p % 11`) x 288, store 32 | 9536 | | 42 ms |
| transpose `[J][K] -> [K][J]` | either | one access 1, the other 32 | 33 / 33 | keep, tie | either way, see above |

Conv2 forward shows the limit: the counts tie, yet the swapped order is 4x
slower. Its strided lines come from the 73 KB weight, which stays in cache, and
the swapped order's lines come from the 11 MB input, which does not. The
heuristic does not model that. The margin keeps it from acting on such ties, but
it also cannot fix the conv. That is exactly the case for the coalesced copy
(3.4): no launch order is cheap, so the parameter's layout has to change.

#### Where it goes in the code

The coordinates of the result are atoms (`index_dimX`). Only the header
`index_decl` binds them to `get_global_id(k)`, and it is prepended at the very
end of `generateCode`. So:
- during the traversal, record every load's flattened `IndexExpr` with its
  execution count (the reduce knows its trip count when it pushes its parameter),
- after the traversal, evaluate the candidates and emit `index_decl` for the
  chosen order,
- the flat `index` must stay the row-major output offset, built from the
  `index_dimX` and not from the ids,
- `launchRange` in `oclimpl.cpp` must use the same order, so it has to be
  returned with the code (or be part of the kernel cache entry).
