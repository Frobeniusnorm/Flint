Improvements:
Measurements and their reasoning are in `PERFORMANCE.md`. mnist: 32.4 ms/batch
today, ~10-12 ms reachable with the steps below, hardware floor 3-5 ms.

Done: symbolic indices. Every operation carries coordinates per dimension and
maps them with `mutate_index` (elementwise, reduce, reshape/flatten, transpose,
repeat, slice, sliding window, extend, concat, inverse broadcasting); only loads
flatten. A load drops its modulo when the flattened map's bound proves it is in
range. 3D launch via `launchRange`.

In order of expected gain on mnist:

1. Coalesced copy of the conv weight (~7 ms, conv2 forward 10.5 -> 3.2 ms).
 The weight load is `P0[288 * oc + r]` with oc = id0. Generalize
 `materialize_permutations` from "FTRANSPOSE below a reduction" to the rule in
 PERFORMANCE.md 3.4, decided per load from the coefficient of the id0 atom:
 stored data, stride >= 128 bytes, no launch order fixes it,
 `executions * 4 ps > 0.056 ms + 2 * bytes / 200 GB/s`. Cache the copy per
 source buffer, invalidate on write, so forward and backward share it.
 Not "always when the coefficient is > 1": below 128 bytes it gains nothing,
 and with few executions the strided layout is faster (down to 0.29x).
 Make the copy an ordinary `FTRANSPOSE` node that is executed, like
 `materialize_permutations` does. Flint's code for it is the naive form, which
 is fine below ~1 MB (conv weight, 72 KB: 0.0022 ms naive vs 0.0019 tiled, both
 far below the 0.056 ms launch). From 1 MB up it is 10-150x slower than a copy:
 then emit a hand-written kernel for root kernels that are a pure permutation of
 stored data (32x32 local tiles, 32x8 threads, diagonal block order; leading
 dimensions on id2). Tiling (5.) will not produce it on its own: it stages loads
 that are *reused* across a launch id, and a transpose's load depends on every
 id. Later fold it into tiling as "stage for coalescing". No OpenCL copy
 function is cheaper, `clEnqueueCopyBufferRect` cannot express a transpose.
 Stopgap: tiling (5.) absorbs the layout for contractions (0.70 vs 0.61 ms).
2. Loop nests instead of div/mod on loop atoms (conv2 forward 3.2 -> 1.3 ms on
 top of 1., 2x on its own). A reshape that splits a reduce's loop atom by exact
 factors (288 = 3*3*32) should turn the loop into a nest, so the coordinates are
 loop variables and the addresses step by their stride (hoisting). Same for the
 `/ 11`, `/ 121` per iteration in the weight gradient. Touches the loop emission
 of `reducing()`.
3. Launch order from a cost model (the fused pool/transpose kernel 0.118 ->
 0.047 ms). `launchRange` always puts id0 on the innermost output dimension.
 The heuristic is spelled out in PERFORMANCE.md 3.5: per id0 candidate, cache
 lines per wavefront for every access times its executions; switch only at
 >= 1.5x and >= 8192 work items. Never a fixed rule: the swapped order makes
 conv forward 4x slower. Comes before 1. in the decision (it is free), after it
 in gain.
4. Remaining index work:
 - Inverse broadcasting still divides the flat offset by `iv` and splits it
   again (`codegen_lazy.cpp`); as coordinates this is dropping the trailing
   ones, no division.
 - `IndexImpl`, `SetIndexImpl`, `UnslideWindowImpl` are on the flat path.
 - CSE: `collectReusable`/`same_index` still use `passesIndexOn`; with maps it
   is equality of coordinates, which also works inside loops.
 - Cleanup once nothing takes the flat path: `index_defs`, `index_bound`,
   `pred_index_bound`, `same_index`, the `index_mod`/`index_div`/
   `index_coordinate` helpers.
5. Tiling (conv2 forward 0.61 ms tiled, 17x over today; the only fix for the
 8.8 ms weight gradient, which is already coalesced). A load whose address does
 not depend on a launch id is shared by the work group along that id -> stage it
 in local memory. First the contraction `reduce_sum(mul(broadcast, broadcast))`
 (conv weight gradients, matmul), then sliding window tiles with halo. Loop order
 and tile sizes are not expressible in the index maps, the loop nest needs to be
 its own data. Needs explicit local sizes:
 - group size (product over all dims) multiple of the preferred multiple, at most
   CL_KERNEL_WORK_GROUP_SIZE, per dim at most CL_DEVICE_MAX_WORK_ITEM_SIZES
 - pad the global range, guard every id separately (not the flat index), predicate
   instead of early return once barriers exist
 - local size belongs into the kernel cache key when tiles are compile time constants
6. Register blocking (each work item a small output block), then tune tile sizes.
 Afterwards revisit the graph level split reduction and `reduce_operation`'s eager
 barrier, the split currently depends on that barrier.
7. Host overhead (~4 ms of 32): 57 kernels per batch, a small one costs 0.056 ms
 in Flint against 0.023 ms for a bare enqueue + `clFinish`, and 0.014 ms
 without the `clFinish` per kernel.

Rules that still hold while operations take the flat path:
- Save and restore `index` around a folded node, outside the operation's own
  `old_index` save (the parent and siblings still read it).
- Queue the fold before `generate_ocl_lazy` runs (`push_front`: later pushed is
  earlier in the code); prepend the restore before the call.
- `expr_per_dim` must carry a correct bound, nothing recomputes it: a too tight
  bound drops a range test (slice without `derive_bound` read past an extend).
- A condition (extend, concat) encloses the whole parameter subtree as a block,
  never an early `return`: every work item has to reach a barrier.
