# uTLX language API

## Exports

Use `import triton.language.extra.tlx as tlx`. Prefix the names below with `tlx.`.
The tables cover `__all__` in
`triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/__init__.py:6`.
The module also sets `SUPPORTS_MULTI_CTA = False` (line 256).

| Task | Section |
|---|---|
| Allocate slots, copy and wait | [LDS and copies](language_api.md#lds-and-copies) |
| Use pointer offsets | [Buffer operations](language_api.md#buffer-operations) |
| Place operands or pad rows | [Layouts](language_api.md#layouts) |
| Check a scheduling hint | [Stages and hints](language_api.md#stages-and-hints) |
| Check a vote or dtype | [Waves and utilities](language_api.md#waves-and-utilities) |
| Identify a foreign call | [Other targets](language_api.md#other-targets) or [missing exports](porting.md#missing-exports) |
| Read a type error | [Types](language_api.md#types) |

The last column gives the file and line under the same plugin directory.
Calls omit compiler arguments. Type signatures describe internal objects. Use the operations to create them.
Status describes the source path on gfx950. It does not certify a GPU run.

- **AMD** means the plugin has an AMD path or uses ordinary Triton operations.
- **Hint** means the requested control has no effect. The call can still check arguments or compute a value.
- **Check** means the frontend exists but the gfx950 result needs a test.
- **Avoid** marks interfaces for other targets or unsupported paths.

## LDS and copies

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `local_alloc(shape, dtype, num, storage=tlx.storage_kind.smem, layout=None, reuse=None)` | AMD | Allocate `num` slots of constant shape. Use FP8, FP16, BF16, FP32, FP64 or signed or unsigned 8/16/32/64-bit integers. Other carrier types raise `ValueError`. | `mem_ops.py:140` |
| `local_view(local_allocated_buffers, buffer_idx)` | AMD | Select a slot with `buffers[i]` or this call. Use an int32 index for symbolic K. | `mem_ops.py:324` |
| `local_load(src, token=None, layout=None, relaxed=False, rematerialize_coordinates=False, rematerialize_coordinates_group=None)` | AMD | Read a view into registers. An optional layout constrains the result. The plugin ignores `relaxed` and both rematerialization options. | `mem_ops.py:683` |
| `local_store(dst, src)` | AMD | Write registers to an LDS view. | `mem_ops.py:732` |
| `local_slice(buffer, offset, shape)` | AMD | Use static offsets and sizes, one per axis. Check their order against `extract_slice`. | `mem_ops.py:471` |
| `local_trans(input, dims=(1, 0))` | AMD | Permute a view. A rank mismatch or repeated axis raises `ValueError`. | `mem_ops.py:504` |
| `local_reinterpret(src, dtype, shape=None, layout=None, pin=True)` | AMD | View the same bytes. Only SMEM permits reshaping. Supply a shared encoding or retain the source layout. The plugin checks the boolean `pin` but ignores its value. | `mem_ops.py:523` |
| `async_load(src, result, mask=None, other=None, cache_modifier='', eviction_policy='', is_volatile=False, bulk=False, bulk_size=None, barrier=None)` | AMD | Copy a pointer tensor to a view. Block pointers raise `NotImplementedError`. Supply a mask with `other`. Leave bulk options at their defaults. | `mem_ops.py:570` |
| `async_load_commit_group(tokens=None)` | AMD | Close one group. Pass a list of copy tokens to group both operands. | `mem_ops.py:650` |
| `async_load_wait_group(pendings, tokens=None)` | AMD | Allow at most `pendings` outstanding groups. Use a constexpr integer. See the [wait rule](authoring.md#wait-rule). | `mem_ops.py:665` |
| `storage_alias_spec(storage=tlx.storage_kind.smem, buffer_size_bytes=None)` | Check | Describe shared storage for `local_alloc(reuse=...)`. A buffer can also supply the storage. Mismatched storage kinds fail. | `mem_ops.py:116` |
| `reuse_group(*args, group_type=tlx.reuse_group_type.shared, group_size=1)` | Check | Supply at least one buffer or nested group. Use a positive integer group size. | `types.py:633` |
| `prefetch(pointer, level='L2', mask=None, tensormap=False)` | Hint | Emits nothing. Only `L1` and `L2` are valid levels. A tensor map requires a descriptor. | `mem_ops.py:997` |

The ordinary async path parses cache and eviction strings but passes neither to the copy builder.
It ignores `is_volatile`. A barrier or bulk size requires bulk mode.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/mem_ops.py:619`.
The copy, commit and wait return tokens. A token alone does not complete a copy.

## Buffer operations

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `buffer_load(base, offsets, mask=None, other=None, cache=None, contiguity=1)` | AMD | Load from `base + offsets`. The result follows the offset layout if present. | `layout_ops.py:422` |
| `buffer_store(value, base, offsets, mask=None, cache=None, contiguity=1)` | AMD | Store through Triton's store path. Put the value first. | `layout_ops.py:443` |
| `buffer_load_to_local(dest, ptr, offsets, mask=None, other=None, cache_modifier='', contiguity=1)` | AMD | Apply `async_load` to `ptr + offsets`. Commit the token and wait before use. | `amd_ops.py:76` |
| `buffer_atomic_add(ptr, offsets, value, mask=None, sem=None, scope=None, contiguity=1)` | AMD | Apply an atomic add and return old values. Use FP16, BF16, FP32, FP64, or 32/64-bit integer elements. | `amd_ops.py:105` |

Use a scalar base and a tensor of int32 or uint32 element offsets.
The last two calls explicitly check these types. The first two use pointer arithmetic.
All four check that `contiguity` is a positive power of two.
The backend selects the vector width. Check the ISA for a buffer instruction.

## Layouts

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `amd_mfma_layout(version, instr_shape, transposed=False, warps_per_cta=None)` | AMD | Use version 4 for gfx950. Supply three instruction dimensions. The wave grid defaults to `[num_warps, 1]`. A batch adds a leading dimension. | `layout_ops.py:141` |
| `dot_operand_layout(op_idx, parent, k_width=None)` | AMD | Use 0 for A and 1 for B. An AMD MFMA parent requires a nonzero `k_width`. | `layout_ops.py:176` |
| `slice_layout(parent, dim)` | AMD | Remove axis `dim` from a parent layout. | `layout_ops.py:201` |
| `require_layout(src, layout, pin=False, late_address_compute=False)` | AMD | Request a register layout. The plugin ignores `pin` and `late_address_compute`. | `layout_ops.py:214` |
| `release_layout(src, relaxed=False)` | AMD | Remove an explicit layout. The plugin checks the boolean `relaxed` but ignores its value. | `layout_ops.py:229` |
| `zeros(shape, dtype, layout=None)` | AMD | Make a zero tensor with an optional register layout. | `layout_ops.py:255` |
| `extract_slice(source, shape, offsets)` | AMD | Match the source rank. For a plain tensor, use aligned pieces with a power-of-two piece count per axis. An encoded HIP tensor takes a separate slice path. | `amd_ops.py:146` |
| `layout(shape=None, stride=None)` | Check | Both arguments must be pairs of thread and value modes. Use power-of-two extents and flat strides. There is no `spec` keyword. | `types.py:500` |
| `padded_shared_layout_encoding(intervals, paddings, order, shape, numCTAsPerCGA=None, numCTASplit=None, numCTAOrder=None, offset_bases=None, block_bases=None)` | AMD | Match interval and padding counts. This encoding pins ordinary LDS allocations. | `types.py:164` |
| `shared_linear_layout_encoding(offset_bases, block_bases=None, alignment=16)` | AMD | Pin an offset map. Use nonempty offset bases, vectors of equal rank and power-of-two alignment. | `types.py:261` |
| `swizzled_shared_layout_encoding(vectorSize, perPhase, maxPhase, order, numCTAs, numCTAsPerCGA, numCTASplit, numCTAOrder)` | Hint | Ordinary `local_alloc` ignores this layout argument. | `types.py:64` |
| `swizzled_layout(bits, base=0, shift=0, order=None)` | Hint | This swizzle specification also cannot pin an ordinary allocation. | `layout_ops.py:263` |

For `padded_shared_layout_encoding`, use `.with_identity_for(interval_padding_pairs, shape, order=None)`
or `.with_bases(interval_padding_pairs, offset_bases, shape, block_bases=None)`.
Each pair gives an interval and its padding. Give each basis vector one entry per axis.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/types.py:204`.

## Stages and hints

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `warp_pipeline_stage(label=None, *, priority=None)` | AMD | Use `with` inside a loop. Give a string label and an optional keyword priority from 0 to 3. Invalid values raise `ValueError`. | `warp_pipeline.py:1` |
| `amd_sched_barrier(mask=0)` | Hint | Emits nothing. Use a constexpr mask in 0–0xFFF. | `amd_ops.py:329` |
| `amd_iglp_opt(variant)` | Hint | Emits nothing. Valid integer variants range from 0 to 3. | `amd_ops.py:343` |
| `amd_scheduled_mfma(a, b, acc, accumulator_role, resident_operand=None, accumulator_register_class=None, initialize=False)` | Hint | Computes a dot. Initialization replaces the accumulator with zeros. Use role `transient` or `persistent`, operand 0, 1 or None and class `agpr`, `vgpr` or None. | `amd_ops.py:272` |
| `amd_mfma_commit(value, preserve=None)` | Hint | Returns the tensor or nonempty tuple. A preserve tensor extends the tuple. This call does not commit copies. | `amd_ops.py:311` |
| `amd_register_resident(value, register_class='agpr', registers_per_group=1)` | Hint | Returns the tensor unchanged. Use `agpr` or `vgpr`. | `amd_ops.py:230` |
| `amd_register_class_anchor(value, register_class='vgpr')` | Hint | Same class check and result. | `amd_ops.py:260` |
| `assume_uniform(value)` | Hint | Returns the tensor unchanged. Use a scalar pointer or a value of at least 16 bits. | `amd_ops.py:243` |
| `assert_same_layout(lhs, rhs)` | Hint | Checks the right operand type only. It accepts a tensor, buffer or layout encoding. | `amd_ops.py:129` |
| `rematerialized_range(start, end, identity, placement=None)` | Hint | Gives `tl.arange(start, end)`. Use constant integers for the bounds and identity with `end > start`. | `amd_ops.py:211` |

## Waves and utilities

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `num_warps()` | AMD | Returns the launch wave count as a constexpr. | `amd_ops.py:356` |
| `warp_any(pred)` | AMD | Reduces the boolean predicate across the entire workgroup. | `amd_ops.py:362` |
| `warp_predicate(predicate, inits, body, args=(), wave_uniform=False)` | AMD | Every lane computes `body(*inits, *args)`. A boolean predicate selects results or initial values. Match the nonzero count of carried tensors. Do not guard unsafe loads this way. | `amd_ops.py:372` |
| `dtype_of(v)` | AMD | Gives the element or pointee type. Accepts tensors and tensor descriptors. | `utility.py:73` |
| `size_of(dtype)` | AMD | Requires a dtype. Returns its bit width divided by eight with integer division. | `utility.py:91` |
| `get_fp8_format_name(dtype)` | AMD | Accepts only `tl.float8e5` and `tl.float8e4nv`. Returns `e5m2` and `e4m3`, respectively. | `utility.py:99` |
| `is_hip()` | AMD | Host query. Returns false on a target query error. | `utility.py:20` |
| `thread_id(axis)` | Check | Returns int32. Axes outside 0–2 raise `ValueError`. | `utility.py:52` |
| `clock64()` | Check | Returns an int64 IR value. Use the driver for timing. | `utility.py:115` |
| `vote_ballot_sync(mask, pred)` | Check | Uses a 32-bit mask and result. Do not assume a full wave ballot. | `warp_ops.py:80` |
| `fence(scope)` | Check | Accepts `gpu`, `sys` or `async_shared`. Avoid the last scope on CDNA. Other scopes raise `ValueError`. | `mem_ops.py:792` |

## Other targets

Do not build a CDNA pipeline with these interfaces. A frontend check can succeed before lowering fails.
Use [explicit copies](authoring.md#lds-ring) and `tl.dot` or `tl.dot_scaled`.

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `async_tasks(*args, **kwargs)` | Check | Context for task regions. Use one default task. | `async_task_utils.py:49` |
| `async_task(*args, **kwargs)` | Check | Context for a task. Forms include `async_task("default")` and `async_task(num_warps=w, num_regs=r)`. Upstream lacks `warp_group_start_id`. | `async_task_utils.py:4` |
| `async_task_replica_id()` | Check | Requires an active replica context. | `utility.py:62` |
| `alloc_barriers(num_barriers, arrive_count=1)` | Check | Creates mbarriers. | `barrier.py:24` |
| `barrier_expect_bytes(bar, size, pred=None)` | Check | Sets a byte expectation for a barrier. | `barrier.py:67` |
| `barrier_wait(bar, phase, pred=None)` | Check | Requires a tensor or constexpr phase. | `barrier.py:86` |
| `barrier_arrive(bar, arrive_count=1, remote_cta_rank=None)` | Check | HIP requires an arrival count of one. | `barrier.py:115` |
| `alloc_warp_barrier(num_barriers, num_warps=1, num_arrivals=1)` | Avoid | Warp barrier allocation. | `barrier.py:44` |
| `named_barrier_arrive(bar, arrive_count)` | Avoid | Named barrier. | `barrier.py:162` |
| `named_barrier_wait(bar, arrive_count)` | Avoid | Named barrier. | `barrier.py:148` |
| `cluster_barrier()` | Avoid | Cluster synchronization. | `barrier.py:19` |
| `cluster_cta_rank()` | Avoid | Cluster rank. | `utility.py:38` |
| `cluster_size_1d()` | Avoid | Cluster size. | `utility.py:45` |
| `remote_view(local_allocated_buffer, remote_cta_rank)` | Avoid | Raises `NotImplementedError` for remote mapping. | `mem_ops.py:365` |
| `remote_shmem_store(dst, src, remote_cta_rank)` | Avoid | Requires remote rank. | `mem_ops.py:407` |
| `async_remote_shmem_store(dst, src, remote_cta_rank, barrier)` | Avoid | Requires remote rank and barrier. | `mem_ops.py:424` |
| `subslice(local_allocated_buffer, offset, size)` | Avoid | Requires TMEM. Use `local_slice` for LDS. | `mem_ops.py:443` |
| `tmem_copy(src, dst)` | Avoid | Requires a TMEM destination. | `mem_ops.py:755` |
| `async_store(dst_global_ptr, src_smem, size)` | Check | Shared-to-global bulk operation. Use a register store on gfx950. | `mem_ops.py:772` |
| `fence_async_shared()` | Avoid | Deprecated form of `fence("async_shared")`. | `mem_ops.py:807` |

The submodule `triton.language.extra.tlx.warp_spec` defines `get_bufidx_phase(accum_cnt, NUM_BUFFERS)`.
It returns a slot and wrap parity. Import it from the submodule only.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/warp_spec.py:17`.

### Descriptors, MMA and launch control

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `allocate_tensor_descriptor(num)` | Avoid | Descriptor allocation requires a constant count. | `mem_ops.py:813` |
| `make_tensor_descriptor(desc_ptr, base, shape, strides, block_shape, padding_option='zero')` | Avoid | Match the ranks of shape, strides and block shape. | `mem_ops.py:836` |
| `reinterpret_tensor_descriptor(desc_ptr, block_shape, dtype)` | Avoid | Requires a descriptor pointer. | `mem_ops.py:906` |
| `async_descriptor_load(desc, result, offsets, barrier, pred=None, cache_modifier='', eviction_policy='', multicast_targets=None, two_ctas=False)` | Avoid | TMA. Match the offset count to the rank. | `mem_ops.py:925` |
| `async_descriptor_prefetch_tensor(desc, offsets, pred=None, eviction_policy='')` | Avoid | TMA prefetch. | `mem_ops.py:972` |
| `async_descriptor_store(desc, source, offsets, eviction_policy='', store_reduce='')` | Avoid | TMA store. | `mem_ops.py:1014` |
| `async_descriptor_store_wait(pendings, read_only=True)` | Avoid | TMA completion. | `mem_ops.py:1060` |
| `async_dot(A, B, acc=None, use_acc=None, pred=None, mBarriers=None, two_ctas=False, force_async=False, input_precision=None, out_dtype=tl.float32)` | Avoid | Requires a CUDA architecture. | `mma_ops.py:109` |
| `async_dot_scaled(A, B, acc, A_scale, A_format, B_scale, B_format, use_acc=None, pred=None, mBarriers=None, two_ctas=False, force_async=False, out_dtype=tl.float32)` | Avoid | Requires Blackwell or later. | `mma_ops.py:199` |
| `async_dot_wait(pendings, inp)` | Avoid | Async MMA completion. | `mma_ops.py:277` |
| `tcgen05_commit(mBarrier, two_ctas=False)` | Avoid | Tensor core commit. | `mma_ops.py:289` |
| `warp_redux(x, op)` | Avoid | PTX reduction. | `warp_ops.py:57` |
| `stoch_round(src, dst_ty, rand_bits)` | Avoid | Requires CUDA capability 100 or higher. | `utility.py:122` |
| `_to_mxfp8_block(data_input, data_out_tile, scale_out_tile, VEC_SIZE, dtype)` | Avoid | Uses PTX. | `mxfp8_utils.py:237` |
| `_alloc_clc_responses(num_responses)` | Avoid | Cluster launch control. | `dynamic_launch.py:12` |
| `_clc_issue(clc_response_addr, barrier)` | Avoid | Issue a launch request. | `dynamic_launch.py:22` |
| `_clc_query(clc_response_addr)` | Avoid | Query a response. | `dynamic_launch.py:29` |
| `clc_create_context(num_consumers, num_stages=1)` | Avoid | Cluster launch context. | `dynamic_launch.py:36` |
| `clc_producer(context, p_producer=None, multi_ctas=False, k=0)` | Avoid | Producer protocol. | `dynamic_launch.py:55` |
| `clc_consumer(context, p_consumer=None, multi_ctas=False, k=0)` | Avoid | Consumer protocol. | `dynamic_launch.py:80` |

## Types

| Call or name | gfx950 | Behavior and limits | Source |
|---|---|---|---|
| `storage_kind` | AMD | Use `.smem` for LDS. Avoid `.tmem` and `.smemCluster`. | `types.py:604` |
| `buffered_tensor(handle, element_ty, shape, num, storage, layout=None)` | AMD | Buffer or slot view. Read `.shape`, `.dtype` and `.type.num`. | `types.py:698` |
| `buffered_tensor_type(element_ty, shape, num, storage, layout=None)` | AMD | Buffer type. | `types.py:749` |
| `async_token(handle)` | AMD | Dependency for copies, commits and waits. | `types.py:1052` |
| `layout_encoding()` | AMD | Base class for encodings. | `types.py:33` |
| `shared_layout_encoding()` | AMD | Base class for shared layouts. | `types.py:47` |
| `storage_alias_spec_type_class(handle, storage, buffer_size_bytes=None)` | Check | Value class behind `storage_alias_spec`. | `types.py:953` |
| `storage_alias_spec_type(storage, buffer_size_bytes=None)` | Check | Alias type. Its `to_ir` raises `NotImplementedError`. | `types.py:1005` |
| `reuse_group_type` | Check | Enum with `.shared` and `.distinct`. | `types.py:628` |
| `reuse_group_ir_type(group_kind)` | Check | Group type. | `types.py:936` |
| `mbarrier(handle, num, layout=None, storage=tlx.storage_kind.smem, is_warp_barrier=False)` | Check | Barrier handle. | `types.py:826` |
| `mbarrier_type(num, layout, storage, is_warp_barrier=False)` | Check | Barrier type. | `types.py:848` |
| `nv_mma_shared_layout_encoding(shape, order, elemType, numCTAsPerCGA, numCTASplit, numCTAOrder, fp4Padded, swizzled)` | Avoid | NVIDIA MMA. | `types.py:361` |
| `tensor_memory_layout_encoding(blockM, blockN, colStride, CTASplitM, CTASplitN)` | Avoid | TMEM. | `types.py:328` |
| `tensor_memory_scales_layout_encoding(CTASplitM=1, CTASplitN=1)` | Avoid | TMEM scales. | `types.py:451` |
| `DummyRegisterLayoutEncoding(shape, element_type, tmem_compatible=False)` | Avoid | Placeholder. | `types.py:575` |
| `DummyTMEMLayoutEncoding()` | Avoid | Placeholder. | `types.py:610` |
| `clc_response(handle, num, layout)` | Avoid | Launch response. | `types.py:883` |
| `clc_response_type(num, layout)` | Avoid | Launch response type. | `types.py:896` |
| `CLCPipelineContext(clc_mbars_empty, clc_mbars_full, clc_responses)` | Avoid | Launch context. | `types.py:920` |
| `tensor_descriptor_ptr(handle, num, descriptor_size)` | Avoid | Descriptor pointer. | `types.py:1095` |
| `tensor_descriptor_ptr_type(num, size=128)` | Avoid | Descriptor pointer type. | `types.py:1114` |
