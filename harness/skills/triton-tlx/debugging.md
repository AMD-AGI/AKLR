# Debug a TLX kernel

## Symptoms

| Symptom | Likely cause | Test |
|---|---|---|
| Only long loops fail, or errors vary | The consumer reads a pending group. | Set each wait to zero. If the result changes, recount the commits. Check the refill race separately. |
| Errors repeat at the ring period | The producer and consumer index different tiles. | Activate one K tile at a time. Track its slot from the prologue through the drain. |
| The final products are wrong | The drain uses a steady-state wait or omits a live register tile. | List the last product in registers and each unread slot. Check that each contributes once. |
| Only short loops fail | The prologue exceeds K or the compiler folds a single iteration. | Test lengths just below, at and above the prologue depth. Inspect the folded loop in TTGIR. |
| Only partial tiles fail | Invalid reduction lanes contribute data. | Use a masked register load with zero fill for the tail. Check scale padding independently. |
| A copy adds time | A single slot has an immediate zero wait. | Try a direct load or place independent work before the wait. Check for a copy through registers. |
| A stage changes the result | A wave refills a slot before another wave finishes its read. | Remove stage markers while retaining waits. Check every wave at the reuse boundary. |
| A loop variable changes type | A view replaced the buffer variable. | Use separate names for the allocation and each view. |
| A layout request fails | The wave grid, rank or K width disagrees with the dot. | Check the [layout signature](language_api.md#layouts) and both operand indices. |
| A schedule change gives identical code | The plugin drops a hint. | Check [stages and hints](language_api.md#stages-and-hints) before another sweep. |
| A build exits during import or the first compile | The plugin and Triton can have incompatible interfaces. | Isolate the import and the first copy as described below. |

## Isolate a race

Use one configuration and the same input for both paths.
Compare with a synchronous `tl.load` path for each failing workload.
A zero wait can hide a race by changing timing. It cannot prove the correct count.
Trace the slot, commit number, last reader and next writer on each loop path.
Apply the [wait rule](authoring.md#wait-rule) at every read.
Check the workgroup barrier separately. Repeat the full driver check after the change.

## Isolate the plugin

Repeat the [build probe](SKILL.md#probe-the-build) with the driver's interpreter.
Compare the path and names with the expected build.
An import alone cannot check lowering. On the campaign GPU, test [the copy](examples/01-tiled-copy.py)
before [the ring](examples/03-pipelined-gemm.py).
If the copy fails, record the first failing phase, signature, target and diagnostic.
Check for [missing exports](porting.md#missing-exports) before you change the kernel.
For other errors, see [Triton debugging](../kernel-optimization-book/triton/debugging.md) §4–6.
