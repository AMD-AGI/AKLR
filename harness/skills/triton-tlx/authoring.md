# Write a gfx950 TLX kernel

## LDS ring

Local data share (LDS) holds tiles for the workgroup. Registers hold the operands for `tl.dot`.
Use the [Triton guide](../kernel-optimization-book/triton/authoring.md) for the host entry, grid, capture and validation.
The examples here are standalone probes for full tiles. Keep their host checks outside AKLR kernel sources.

Start with [a tiled copy](examples/01-tiled-copy.py).
Allocate a ring once before the loop. Select a view for each transfer.
The Python buffer has tile shape and a separate slot count in `.type.num`.
The underlying allocation has a leading slot dimension.
Keep the buffer and its view in separate variables. A loop variable must retain its type.

```python
tiles = tlx.local_alloc((BM, BK), tlx.dtype_of(a_ptr), S)
slot = tlx.local_view(tiles, 0)
token = tlx.async_load(a_ptrs, slot)
tlx.async_load_commit_group([token])
tlx.async_load_wait_group(0)
a = tlx.local_load(slot)
```

Match the pointer tensor to the tile. Use `tiles[i]` for the same view as `tlx.local_view(tiles, i)`.
Use `(i % S).to(tl.int32)` for a symbolic tile index.
For B in N-by-K order, try `tlx.local_load(tlx.local_trans(b_tiles[i]))`.
This changes the view without a second allocation.

Compare the two paths in [one matrix product](examples/02-mma.py).
Use `tl.load` and `tlx.local_store` to transform data before it enters LDS.
Use `tlx.async_load` when a copy can overlap other work.
A pinned layout that transposes data can force the copy through registers.
Check the [copy instructions](profiling.md#copy-and-compute).

## Wait rule

Draw one row per commit. Mark the last group that supplies any input to the next read.
Count the newer groups that every path commits before that read.
Set `pendings` no higher than this count. Zero waits for all committed groups.
An uncommitted copy has no place in this count.

In [the pipelined GEMM](examples/03-pipelined-gemm.py), `S >= 2` is the slot count for each operand.
Use this schedule for at least `S - 1` full K tiles.

1. Fill tiles zero through `S - 2`. Commit A and B together for each tile.
   If no new tile remains, go to step 6.
2. Before tile `k`, wait with `tlx.async_load_wait_group(S - 2)`.
   Only the newer tiles can remain pending.
3. Read both operands from slot `k % S`.
4. Issue tile `k + S - 1` into slot `(k + S - 1) % S`.
   This slot is initially free. On later iterations it holds tile `k - 1`. Commit the pair.
5. Compute `tl.dot(a, b, acc)`. Repeat steps 2–5 while a new tile remains.
6. Wait with zero. Consume the last `S - 1` tiles in order without a refill.

For three slots, commit tiles 0 and 1. Wait with 1 before tile 0.
Read slot 0 and fill slot 2. Wait with 1 before tile 1.
If each tile has two separate groups, the same schedule permits `2 * (S - 2)` pending groups.
Count again if a branch skips a commit. Never apply the steady-state count to a shrinking queue.

A wait protects a read from an incomplete copy. Also protect a refill from a late reader in another wave.
Check workgroup synchronization at both boundaries. Use `tl.debug_barrier()` at a uniform point when waves must rendezvous.
A workgroup barrier cannot replace a copy wait.

## Buffer loads and tails

Use [buffer operations](language_api.md#buffer-operations) for a common base and element offsets.
Keep the large stride product in a wide scalar base calculation.
Prove that the residual offsets fit before narrowing them. Mask all invalid lanes.

```python
tok = tlx.buffer_load_to_local(tiles[i], base, offsets.to(tl.int32), mask=valid, other=0.0)
tlx.async_load_commit_group([tok])
```

Apply the same wait rule. Check the target lowering for masked copies.
For a short K loop, reduce the prologue or use direct loads.
For a partial reduction tile, try a separate masked `tl.load` with zero fill.
The plugin's padded addmm path handles a partial K tile synchronously.
Mask invalid output rows and columns. Duplicating a K element changes the sum.

## Warp pipeline

First check the ring without stages. Then mark the compute and memory regions of the loop.
[The warp-pipelined GEMM](examples/05-warp-pipelined-gemm.py) shows the full pattern below.
The AMD pass can stagger wave groups across stage boundaries.
Each group runs both stages. The markers do not manage slots or wait for data.

The plugin's addmm core uses a different prologue from the example above.
It fills **all** `S` slots and loads the first operands into registers before the main loop.
For iteration `k` it waits outside the stages, computes tile `k` and refills slot `k % S` with tile `k + S`.
It reads the next operands from `(k + 1) % S`. Preserve the final register product before the LDS drain.

- Use `with tlx.warp_pipeline_stage("mfma", priority=0):` for the register product.
- Try `with tlx.warp_pipeline_stage("mem", priority=1):` for the refill, commit and next LDS reads.
- Keep waits outside these regions. Check the first read and last refill for both wave groups.
  Do not transfer this refill index to the shorter prologue.

See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/inductor/gfx950_addmm_warppipe_core.py:34`
and `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/warp_pipeline.py:1`.

## LDS budget

For separate rings, budget `SA * BM * BK * bytes_A + SB * BK * BN * bytes_B`.
Include scales, padding, other live tiles and layout conversions.
Use packed extents for packed data. Check `metadata.shared` against the
[resource limits](amd_targets.md#resource-limits) after each change.
Do not alias allocations until you prove that their lifetimes cannot overlap across waves.
