# Created by OpenAI
from dataclasses import dataclass

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna4
from triton.experimental.gluon.language.amd.cdna4 import async_copy
from triton.runtime.jit import constexpr_function


@gluon.constexpr_function
def _next_power_of_two(n):
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class FP8PrecisionConfig:
    dtype: torch.dtype
    max_finite: float
    group_quant_max: float


FP8_E4M3_FN = FP8PrecisionConfig(torch.float8_e4m3fn, 448.0, 448.0)


@constexpr_function
def _async_layout(shared_layout, shape, num_warps):

    bases = shared_layout.offset_bases
    warp_end = 10 + num_warps.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=bases[:4] + bases[warp_end:],
        lane_bases=bases[4:10],
        warp_bases=bases[10:warp_end],
        block_bases=[],
        shape=shape,
    )


@constexpr_function
def _permuted_acc_layout(linear, order, shape):

    return gl.DistributedLinearLayout(
        reg_bases=[linear.reg_bases[i] for i in order],
        lane_bases=linear.lane_bases,
        warp_bases=linear.warp_bases,
        block_bases=linear.block_bases,
        shape=shape,
    )


@gluon.jit
def _stage_group(
    a_smem,
    b_smem,
    b_right_smem,
    a_ptr,
    b_ptr,
    a_offsets,
    b_offsets,
    a_mask,
    b_mask,
    kg,
    GROUP_K: gl.constexpr,
    SXK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
    FULL_B: gl.constexpr,
):

    if FULL_B:
        async_copy.buffer_load_to_shared(
            a_smem,
            a_ptr + kg * GROUP_K * SXK,
            a_offsets,
            mask=a_mask,
            other=0,
        )
        async_copy.buffer_load_to_shared(
            b_smem,
            b_ptr + kg * GROUP_K * SWK,
            b_offsets,
            mask=b_mask,
            other=0,
        )
    else:
        async_copy.buffer_load_to_shared(
            b_smem,
            b_ptr,
            b_offsets + kg * GROUP_K * SWK,
        )
        async_copy.buffer_load_to_shared(
            b_right_smem,
            b_ptr + 64 * SWN,
            b_offsets + kg * GROUP_K * SWK,
        )
        async_copy.buffer_load_to_shared(
            a_smem,
            a_ptr,
            a_offsets + kg * GROUP_K * SXK,
        )
    async_copy.commit_group()


@gluon.jit
def _store_half(
    acc,
    Y,
    pm,
    pn,
    M: gl.constexpr,
    N: gl.constexpr,
    BM: gl.constexpr,
    COLUMN_OFFSET: gl.constexpr,
    CACHE: gl.constexpr,
    COMPACT: gl.constexpr,
):

    result = acc.to(gl.bfloat16)
    output_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    if not COMPACT:

        output_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [BM, 64],
            gl.SwizzledSharedLayout(8, 2, 8, [1, 0]),
        )
        output_smem.store(result)
        gl.barrier()
        result = output_smem.load(output_layout)
    else:
        result = gl.convert_layout(result, output_layout)
    om = gl.arange(0, BM, layout=gl.SliceLayout(1, output_layout))
    on = gl.arange(0, 64, layout=gl.SliceLayout(0, output_layout))
    if M % BM == 0:
        valid_m = gl.full((BM,), True, gl.int1, gl.SliceLayout(1, output_layout))
    else:
        valid_m = pm * BM + om < M
    if COMPACT:
        valid_n = gl.full((64,), True, gl.int1, gl.SliceLayout(0, output_layout))
    else:
        valid_n = pn * 128 + COLUMN_OFFSET + on < N
    cdna4.buffer_store(
        ptr=Y + pm * BM * N + pn * 128 + COLUMN_OFFSET,
        offsets=om[:, None] * N + on[None, :],
        stored_value=result,
        mask=valid_m[:, None] & valid_n[None, :],
        cache=CACHE,
    )


@gluon.jit
def _stage_scales(
    XS,
    WS,
    pm,
    pn,
    M: gl.constexpr,
    BM: gl.constexpr,
    NUM_GROUPS: gl.constexpr,
    SXSM: gl.constexpr,
    SXSK: gl.constexpr,
    SWSN: gl.constexpr,
    SWSK: gl.constexpr,
    GROUP_N: gl.constexpr,
    COMPACT: gl.constexpr,
    WEIGHT_LAYOUT: gl.constexpr,
):

    SCALE_K: gl.constexpr = _next_power_of_two(NUM_GROUPS)
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [4, 1], [1, 0])
    scale_rows = pm * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, scale_layout))
    scale_groups = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, scale_layout))
    if M % BM == 0:
        row_mask = gl.full((BM,), True, gl.int1, gl.SliceLayout(1, scale_layout))
    else:
        row_mask = scale_rows < M

    activation_scales = cdna4.buffer_load(
        XS + pm * BM * SXSM,
        (scale_rows[:, None] - pm * BM) * SXSM + scale_groups[None, :] * SXSK,
        mask=row_mask[:, None] & (scale_groups[None, :] < NUM_GROUPS),
        other=0.0,
    )

    activation_scale_smem = gl.allocate_shared_memory(
        gl.float32,
        [BM, SCALE_K],
        (
            gl.SwizzledSharedLayout(1, 1, 16, [1, 0])
            if COMPACT and BM == 128 and SCALE_K >= 16
            else gl.SwizzledSharedLayout(1, 1, 1, [0, 1])
        ),
    )
    activation_scale_smem.store(activation_scales)

    weight_groups = gl.arange(0, SCALE_K, layout=WEIGHT_LAYOUT)
    weight_scales = cdna4.buffer_load(
        WS + ((pn * 128) // GROUP_N) * SWSN,
        weight_groups * SWSK,
        mask=weight_groups < NUM_GROUPS,
        other=0.0,
    )
    weight_scale_smem = gl.allocate_shared_memory(
        gl.float32,
        [SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    weight_scale_smem.store(weight_scales)

    gl.barrier()
    return activation_scale_smem, weight_scale_smem


@gluon.jit
def _tile_coordinates(
    pid,
    M: gl.constexpr,
    N: gl.constexpr,
    BM: gl.constexpr,
    GROUP_M: gl.constexpr,
    COMPACT: gl.constexpr,
):

    index_type: gl.constexpr = gl.uint32 if COMPACT else gl.int32
    pid = pid.to(index_type)
    gl.static_assert(triton.cdiv(M, BM) % GROUP_M == 0)
    group_id = pid // gl.cast(GROUP_M * (N // 128), index_type)
    within_group = pid % gl.cast(GROUP_M * (N // 128), index_type)
    pm = group_id * GROUP_M + within_group % gl.cast(GROUP_M, index_type)
    pn = within_group // gl.cast(GROUP_M, index_type)
    return pm.to(gl.int32), pn.to(gl.int32)


@gluon.jit
def _gemm_tile(
    pid,
    X,
    XS,
    W,
    WS,
    Y,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SXM: gl.constexpr,
    SXK: gl.constexpr,
    SXSM: gl.constexpr,
    SXSK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
    SWSN: gl.constexpr,
    SWSK: gl.constexpr,
    GROUP_N: gl.constexpr,
    GROUP_K: gl.constexpr,
    BM: gl.constexpr,
    GROUP_M: gl.constexpr,
    CACHE: gl.constexpr,
    FULL_B: gl.constexpr,
    COMPACT: gl.constexpr,
):
    gl.static_assert(K % GROUP_K == 0)
    gl.static_assert(N % 128 == 0)
    gl.static_assert(GROUP_N % 128 == 0)
    pm, pn = _tile_coordinates(pid, M, N, BM, GROUP_M, COMPACT)

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[2, 2],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a,
        [BM, GROUP_K],
        gl.uint8,
    )
    STAGE_N: gl.constexpr = 128 if FULL_B else 64
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b,
        [GROUP_K, STAGE_N],
        gl.uint8,
    )
    load_a: gl.constexpr = _async_layout(shared_a, [BM, GROUP_K], 4)
    load_b: gl.constexpr = _async_layout(shared_b, [GROUP_K, STAGE_N], 4)
    a_smem = gl.allocate_shared_memory(gl.uint8, [BM, GROUP_K], shared_a)
    b_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, STAGE_N], shared_b)
    if FULL_B:
        b_left_smem = b_smem.slice(0, 64, 1)
        b_right_smem = b_smem.slice(64, 64, 1)
    else:
        b_left_smem = b_smem
        b_right_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 64], shared_b)

    am = gl.arange(0, BM, layout=gl.SliceLayout(1, load_a))
    ak = gl.arange(0, GROUP_K, layout=gl.SliceLayout(0, load_a))
    bk = gl.arange(0, GROUP_K, layout=gl.SliceLayout(1, load_b))
    bn = gl.arange(0, STAGE_N, layout=gl.SliceLayout(0, load_b))

    a_mask = pm * BM + am[:, None] < M
    b_mask = pn * 128 + bn[None, :] < N
    if M % BM != 0:
        am = gl.where(pm * BM + am < M, am, 0)
    a_offsets = am[:, None] * SXM + ak[None, :] * SXK
    b_offsets = bn[None, :] * SWN + bk[:, None] * SWK
    a_ptr = X.to(gl.pointer_type(gl.uint8)) + pm * BM * SXM
    b_ptr = W.to(gl.pointer_type(gl.uint8)) + pn * 128 * SWN

    NUM_GROUPS: gl.constexpr = K // GROUP_K
    weight_scale_layout: gl.constexpr = gl.BlockedLayout(
        [8 if BM == 128 and M <= 4096 else 1],
        [64],
        [4],
        [0],
    )
    activation_scale_smem, weight_scale_smem = _stage_scales(
        XS,
        WS,
        pm,
        pn,
        M,
        BM,
        NUM_GROUPS,
        SXSM,
        SXSK,
        SWSN,
        SWSK,
        GROUP_N,
        COMPACT,
        weight_scale_layout,
    )
    _stage_group(
        a_smem,
        b_smem,
        b_right_smem,
        a_ptr,
        b_ptr,
        a_offsets,
        b_offsets,
        a_mask,
        b_mask,
        0,
        GROUP_K,
        SXK,
        SWN,
        SWK,
        FULL_B,
    )

    zero = gl.full((BM, 64), 0, gl.float32, layout=mma)
    if BM == 128 and COMPACT and M > 4096:

        linear: gl.constexpr = gl.to_linear_layout(mma, [BM, 64])
        acc_layout: gl.constexpr = _permuted_acc_layout(
            linear,
            (0, 1, 3, 2, 4),
            [BM, 64],
        )
    else:
        acc_layout: gl.constexpr = mma
    acc_left = gl.full((BM, 64), 0, gl.float32, layout=acc_layout)
    acc_right = gl.full((BM, 64), 0, gl.float32, layout=acc_layout)
    for kg in range(NUM_GROUPS):
        scale_index = gl.full((BM, 1), kg, gl.int32, layout=mma)
        xs = gl.sum(activation_scale_smem.gather(scale_index, 1), 1)
        weight_index = gl.full((1,), kg, gl.int32, layout=weight_scale_layout)
        weight_value = gl.sum(weight_scale_smem.gather(weight_index, 0), 0)
        if BM == 128 and COMPACT and M > 4096:

            weight_value = gl.inline_asm_elementwise(
                "v_readfirstlane_b32 $0, $1",
                constraints="=s,v",
                args=[weight_value],
                dtype=gl.float32,
                is_pure=True,
                pack=1,
            )
        xs_acc = gl.convert_layout(xs[:, None], acc_layout)

        async_copy.wait_group(0)
        a = async_copy.load_shared_relaxed(a_smem, dot_a)
        b_left = async_copy.load_shared_relaxed(b_left_smem, dot_b)
        partial_left = cdna4.mfma_scaled(
            a,
            None,
            "e4m3",
            b_left,
            None,
            "e4m3",
            zero,
        )
        acc_left += gl.convert_layout(partial_left, acc_layout) * xs_acc * weight_value
        b_right = async_copy.load_shared_relaxed(b_right_smem, dot_b)
        if kg + 1 < NUM_GROUPS:

            gl.barrier()
            _stage_group(
                a_smem,
                b_smem,
                b_right_smem,
                a_ptr,
                b_ptr,
                a_offsets,
                b_offsets,
                a_mask,
                b_mask,
                kg + 1,
                GROUP_K,
                SXK,
                SWN,
                SWK,
                FULL_B,
            )
        partial_right = cdna4.mfma_scaled(
            a,
            None,
            "e4m3",
            b_right,
            None,
            "e4m3",
            zero,
        )
        acc_right += (
            gl.convert_layout(partial_right, acc_layout) * xs_acc * weight_value
        )

    gl.barrier()
    for half in gl.static_range(2):
        RIGHT = gl.constexpr((half == 0) == (CACHE == ".wt" or BM == 64))
        _store_half(
            acc_right if RIGHT else acc_left,
            Y,
            pm,
            pn,
            M,
            N,
            BM,
            64 if RIGHT else 0,
            CACHE,
            COMPACT,
        )


@gluon.jit
def _gemm_kernel(
    X,
    XS,
    W,
    WS,
    Y,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SXM: gl.constexpr,
    SXK: gl.constexpr,
    SXSM: gl.constexpr,
    SXSK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
    SWSN: gl.constexpr,
    SWSK: gl.constexpr,
    GROUP_N: gl.constexpr,
    GROUP_K: gl.constexpr,
    BM: gl.constexpr,
    GROUP_M: gl.constexpr,
    CACHE: gl.constexpr,
    FULL_B: gl.constexpr,
    COMPACT: gl.constexpr,
):
    pid = gl.program_id(0)
    if COMPACT:
        pid = pid.to(gl.uint32)
    ROW_TAIL: gl.constexpr = M % BM
    HAS_TAIL: gl.constexpr = M >= BM and ROW_TAIL > 0 and ROW_TAIL <= BM // 2
    FULL_M: gl.constexpr = M - ROW_TAIL if HAS_TAIL else M
    FULL_CTAS: gl.constexpr = triton.cdiv(FULL_M, BM) * (N // 128)
    if not HAS_TAIL or pid < FULL_CTAS:
        _gemm_tile(
            pid,
            X,
            XS,
            W,
            WS,
            Y,
            FULL_M,
            N,
            K,
            SXM,
            SXK,
            SXSM,
            SXSK,
            SWN,
            SWK,
            SWSN,
            SWSK,
            GROUP_N,
            GROUP_K,
            BM,
            GROUP_M,
            CACHE,
            FULL_B,
            COMPACT,
        )
    else:

        _gemm_tile(
            pid - FULL_CTAS,
            X + FULL_M * SXM,
            XS + FULL_M * SXSM,
            W,
            WS,
            Y + FULL_M * N,
            ROW_TAIL,
            N,
            K,
            SXM,
            SXK,
            SXSM,
            SXSK,
            SWN,
            SWK,
            SWSN,
            SWSK,
            GROUP_N,
            GROUP_K,
            32,
            1,
            CACHE,
            FULL_B,
            COMPACT,
        )


@gluon.jit
def _wide_stage(
    a_smem,
    b0_smem,
    b1_smem,
    b2_smem,
    a_ptr,
    b_ptr,
    a_offsets,
    b_offsets,
    kg,
    GROUP_K: gl.constexpr,
    SXK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
):

    async_copy.buffer_load_to_shared(
        b0_smem,
        b_ptr,
        b_offsets + kg * GROUP_K * SWK,
    )
    async_copy.buffer_load_to_shared(
        b1_smem,
        b_ptr + 64 * SWN,
        b_offsets + kg * GROUP_K * SWK,
    )
    async_copy.buffer_load_to_shared(
        b2_smem,
        b_ptr + 128 * SWN,
        b_offsets + kg * GROUP_K * SWK,
    )
    async_copy.buffer_load_to_shared(
        a_smem,
        a_ptr,
        a_offsets + kg * GROUP_K * SXK,
    )
    async_copy.commit_group()


@gluon.jit
def _wide_store(
    acc,
    Y,
    pm,
    pn,
    N: gl.constexpr,
    BM: gl.constexpr,
    PANEL: gl.constexpr,
    CACHE: gl.constexpr,
):
    output_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [4, 1], [1, 0])
    result = gl.convert_layout(acc.to(gl.bfloat16), output_layout)
    om = gl.arange(0, BM, layout=gl.SliceLayout(1, output_layout))
    on = gl.arange(0, 64, layout=gl.SliceLayout(0, output_layout))
    cdna4.buffer_store(
        ptr=Y + pm * BM * N + pn * 192 + PANEL * 64,
        offsets=om[:, None] * N + on[None, :],
        stored_value=result,
        cache=CACHE,
    )


@gluon.jit
def _wide_kernel(
    X,
    XS,
    W,
    WS,
    Y,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SXM: gl.constexpr,
    SXK: gl.constexpr,
    SXSM: gl.constexpr,
    SXSK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
    SWSN: gl.constexpr,
    SWSK: gl.constexpr,
    GROUP_N: gl.constexpr,
    GROUP_K: gl.constexpr,
    BM: gl.constexpr,
    GROUP_M: gl.constexpr,
    CACHE: gl.constexpr,
):

    gl.static_assert(M % BM == 0 and N % 192 == 0)
    gl.static_assert((M // BM) % GROUP_M == 0)
    gl.static_assert(GROUP_N % 128 == 0 and K % GROUP_K == 0)
    pid = gl.program_id(0).to(gl.uint32)
    group_id = pid // (GROUP_M * (N // 192))
    within_group = pid % (GROUP_M * (N // 192))
    pm = (group_id * GROUP_M + within_group % GROUP_M).to(gl.int32)

    N_INTERLEAVE: gl.constexpr = 2 if M == 2048 else 4
    pn = within_group // GROUP_M
    gl.static_assert((N // 192) % N_INTERLEAVE == 0)
    pn = ((pn % N_INTERLEAVE) * ((N // 192) // N_INTERLEAVE) + pn // N_INTERLEAVE).to(
        gl.int32
    )

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[2, 2],
        tiles_per_warp=[4 if M == 4096 else 1, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a,
        [BM, GROUP_K],
        gl.uint8,
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b,
        [GROUP_K, 64],
        gl.uint8,
    )
    load_a: gl.constexpr = _async_layout(shared_a, [BM, GROUP_K], 4)
    load_b: gl.constexpr = _async_layout(shared_b, [GROUP_K, 64], 4)
    a_smem = gl.allocate_shared_memory(gl.uint8, [BM, GROUP_K], shared_a)
    b0_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 64], shared_b)
    b1_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 64], shared_b)
    b2_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 64], shared_b)
    am = gl.arange(0, BM, layout=gl.SliceLayout(1, load_a))
    ak = gl.arange(0, GROUP_K, layout=gl.SliceLayout(0, load_a))
    bk = gl.arange(0, GROUP_K, layout=gl.SliceLayout(1, load_b))
    bn = gl.arange(0, 64, layout=gl.SliceLayout(0, load_b))
    a_offsets = am[:, None] * SXM + ak[None, :] * SXK
    b_offsets = bn[None, :] * SWN + bk[:, None] * SWK
    a_ptr = X.to(gl.pointer_type(gl.uint8)) + pm * BM * SXM
    b_ptr = W.to(gl.pointer_type(gl.uint8)) + pn * 192 * SWN

    if M == 8192:
        _wide_stage(
            a_smem,
            b0_smem,
            b1_smem,
            b2_smem,
            a_ptr,
            b_ptr,
            a_offsets,
            b_offsets,
            0,
            GROUP_K,
            SXK,
            SWN,
            SWK,
        )

    NUM_GROUPS: gl.constexpr = K // GROUP_K
    SCALE_K: gl.constexpr = _next_power_of_two(NUM_GROUPS)
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [4, 1], [1, 0])
    scale_rows = gl.arange(0, BM, layout=gl.SliceLayout(1, scale_layout))
    scale_groups = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, scale_layout))
    activation_scales = cdna4.buffer_load(
        XS + pm * BM * SXSM,
        scale_rows[:, None] * SXSM + scale_groups[None, :] * SXSK,
        mask=scale_groups[None, :] < NUM_GROUPS,
        other=0.0,
    )
    activation_scale_smem = gl.allocate_shared_memory(
        gl.float32,
        [BM, SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0, 1]),
    )
    activation_scale_smem.store(activation_scales)
    weight_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    wg = gl.arange(0, SCALE_K, layout=weight_layout)
    w0 = cdna4.buffer_load(
        WS + (pn * 192 // GROUP_N) * SWSN,
        wg * SWSK,
        mask=wg < NUM_GROUPS,
        other=0.0,
    )
    w2 = cdna4.buffer_load(
        WS + ((pn * 192 + 128) // GROUP_N) * SWSN,
        wg * SWSK,
        mask=wg < NUM_GROUPS,
        other=0.0,
    )
    weight0_smem = gl.allocate_shared_memory(
        gl.float32,
        [SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    weight2_smem = gl.allocate_shared_memory(
        gl.float32,
        [SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    weight0_smem.store(w0)
    weight2_smem.store(w2)
    gl.barrier()
    if M != 8192:
        _wide_stage(
            a_smem,
            b0_smem,
            b1_smem,
            b2_smem,
            a_ptr,
            b_ptr,
            a_offsets,
            b_offsets,
            0,
            GROUP_K,
            SXK,
            SWN,
            SWK,
        )

    PANEL_ORDER: gl.constexpr = (0, 1, 2) if BM == 64 else (0, 2, 1)
    if M == 8192:

        linear: gl.constexpr = gl.to_linear_layout(mma, [BM, 64])
        acc_layout: gl.constexpr = _permuted_acc_layout(
            linear,
            (0, 1, 2, 4, 3),
            [BM, 64],
        )
    else:
        acc_layout: gl.constexpr = mma
    zero = gl.full((BM, 64), 0, gl.float32, layout=mma)
    acc0 = gl.full((BM, 64), 0, gl.float32, layout=acc_layout)
    acc1 = gl.full((BM, 64), 0, gl.float32, layout=acc_layout)
    acc2 = gl.full((BM, 64), 0, gl.float32, layout=acc_layout)
    for kg in range(NUM_GROUPS):
        scale_index = gl.full((BM, 1), kg, gl.int32, layout=mma)
        xs = gl.sum(activation_scale_smem.gather(scale_index, 1), 1)
        xs_acc = gl.convert_layout(xs[:, None], acc_layout)
        weight_index = gl.full((1,), kg, gl.int32, layout=weight_layout)
        sw0 = gl.sum(weight0_smem.gather(weight_index, 0), 0)
        sw2 = gl.sum(weight2_smem.gather(weight_index, 0), 0)

        sw1 = gl.where(
            (pn * 192 + 64) // GROUP_N == pn * 192 // GROUP_N,
            sw0,
            sw2,
        )
        async_copy.wait_group(0)
        a = async_copy.load_shared_relaxed(a_smem, dot_a)
        for slot in gl.static_range(3):
            panel = gl.constexpr(PANEL_ORDER[slot])
            if panel == 0:
                b = async_copy.load_shared_relaxed(b0_smem, dot_b)
                sw = sw0
            elif panel == 1:
                b = async_copy.load_shared_relaxed(b1_smem, dot_b)
                sw = sw1
            else:
                b = async_copy.load_shared_relaxed(b2_smem, dot_b)
                sw = sw2
            if slot == 2:  # noqa: SIM102 - retain the compile-time stage boundary.
                if kg + 1 < NUM_GROUPS:
                    gl.barrier()
                    _wide_stage(
                        a_smem,
                        b0_smem,
                        b1_smem,
                        b2_smem,
                        a_ptr,
                        b_ptr,
                        a_offsets,
                        b_offsets,
                        kg + 1,
                        GROUP_K,
                        SXK,
                        SWN,
                        SWK,
                    )
            partial = cdna4.mfma_scaled(a, None, "e4m3", b, None, "e4m3", zero)
            scaled = gl.convert_layout(partial, acc_layout) * xs_acc * sw
            if panel == 0:
                acc0 += scaled
            elif panel == 1:
                acc1 += scaled
            else:
                acc2 += scaled

    gl.barrier()
    _wide_store(acc0, Y, pm, pn, N, BM, 0, CACHE)
    _wide_store(acc1, Y, pm, pn, N, BM, 1, CACHE)
    _wide_store(acc2, Y, pm, pn, N, BM, 2, CACHE)


@gluon.jit
def _small_stage(
    a_smem,
    b0_smem,
    b1_smem,
    b2_smem,
    a_ptr,
    b_ptr,
    a_offsets,
    b_offsets,
    a_mask,
    b_mask,
    kg,
    GROUP_K: gl.constexpr,
    SXK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
):

    async_copy.buffer_load_to_shared(
        b0_smem,
        b_ptr + kg * GROUP_K * SWK,
        b_offsets,
        mask=b_mask,
        other=0,
    )
    async_copy.buffer_load_to_shared(
        b1_smem,
        b_ptr + 32 * SWN + kg * GROUP_K * SWK,
        b_offsets,
        mask=b_mask,
        other=0,
    )
    async_copy.buffer_load_to_shared(
        b2_smem,
        b_ptr + 64 * SWN + kg * GROUP_K * SWK,
        b_offsets,
        mask=b_mask,
        other=0,
    )
    async_copy.buffer_load_to_shared(
        a_smem,
        a_ptr + kg * GROUP_K * SXK,
        a_offsets,
        mask=a_mask,
        other=0,
    )
    async_copy.commit_group()


@gluon.jit
def _small_kernel(
    X,
    XS,
    W,
    WS,
    Y,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    SXM: gl.constexpr,
    SXK: gl.constexpr,
    SXSM: gl.constexpr,
    SXSK: gl.constexpr,
    SWN: gl.constexpr,
    SWK: gl.constexpr,
    SWSN: gl.constexpr,
    SWSK: gl.constexpr,
    GROUP_N: gl.constexpr,
    GROUP_K: gl.constexpr,
):

    BM: gl.constexpr = 64
    GROUP_M: gl.constexpr = 2
    gl.static_assert(M % (BM * GROUP_M) == 0 and N % 96 == 0)
    gl.static_assert(GROUP_N % 128 == 0 and K % GROUP_K == 0)
    pid = gl.program_id(0).to(gl.uint32)
    group = pid // (GROUP_M * (N // 96))
    within = pid % (GROUP_M * (N // 96))
    pm = (group * GROUP_M + within % GROUP_M).to(gl.int32)
    pn = (within // GROUP_M).to(gl.int32)

    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[2, 2],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    shared_a: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_a,
        [BM, GROUP_K],
        gl.uint8,
    )
    shared_b: gl.constexpr = cdna4.compute_efficient_padded_shared_layout(
        dot_b,
        [GROUP_K, 32],
        gl.uint8,
    )
    load_a: gl.constexpr = _async_layout(shared_a, [BM, GROUP_K], 4)
    load_b: gl.constexpr = _async_layout(shared_b, [GROUP_K, 32], 4)
    a_smem = gl.allocate_shared_memory(gl.uint8, [BM, GROUP_K], shared_a)
    b0_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 32], shared_b)
    b1_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 32], shared_b)
    b2_smem = gl.allocate_shared_memory(gl.uint8, [GROUP_K, 32], shared_b)
    am = gl.arange(0, BM, layout=gl.SliceLayout(1, load_a))
    ak = gl.arange(0, GROUP_K, layout=gl.SliceLayout(0, load_a))
    bk = gl.arange(0, GROUP_K, layout=gl.SliceLayout(1, load_b))
    bn = gl.arange(0, 32, layout=gl.SliceLayout(0, load_b))
    a_offsets = am[:, None] * SXM + ak[None, :] * SXK
    b_offsets = bn[None, :] * SWN + bk[:, None] * SWK
    a_mask = pm * BM + am[:, None] < M
    b_mask = pn * 96 + bn[None, :] < N
    a_ptr = X.to(gl.pointer_type(gl.uint8)) + pm * BM * SXM
    b_ptr = W.to(gl.pointer_type(gl.uint8)) + pn * 96 * SWN

    NUM_GROUPS: gl.constexpr = K // GROUP_K
    SCALE_K: gl.constexpr = _next_power_of_two(NUM_GROUPS)
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 4], [16, 4], [4, 1], [1, 0])
    sm = gl.arange(0, BM, layout=gl.SliceLayout(1, scale_layout))
    sk = gl.arange(0, SCALE_K, layout=gl.SliceLayout(0, scale_layout))
    xs = cdna4.buffer_load(
        XS + pm * BM * SXSM,
        sm[:, None] * SXSM + sk[None, :] * SXSK,
        mask=sk[None, :] < NUM_GROUPS,
        other=0.0,
    )
    xs_smem = gl.allocate_shared_memory(
        gl.float32,
        [BM, SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0, 1]),
    )
    xs_smem.store(xs)
    weight_layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    wg = gl.arange(0, SCALE_K, layout=weight_layout)
    ws0 = cdna4.buffer_load(
        WS + (pn * 96 // GROUP_N) * SWSN,
        wg * SWSK,
        mask=wg < NUM_GROUPS,
        other=0.0,
    )
    ws2 = cdna4.buffer_load(
        WS + ((pn * 96 + 64) // GROUP_N) * SWSN,
        wg * SWSK,
        mask=wg < NUM_GROUPS,
        other=0.0,
    )
    ws0_smem = gl.allocate_shared_memory(
        gl.float32,
        [SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    ws2_smem = gl.allocate_shared_memory(
        gl.float32,
        [SCALE_K],
        gl.SwizzledSharedLayout(1, 1, 1, [0]),
    )
    ws0_smem.store(ws0)
    ws2_smem.store(ws2)
    gl.barrier()
    _small_stage(
        a_smem,
        b0_smem,
        b1_smem,
        b2_smem,
        a_ptr,
        b_ptr,
        a_offsets,
        b_offsets,
        a_mask,
        b_mask,
        0,
        GROUP_K,
        SXK,
        SWN,
        SWK,
    )
    zero = gl.full((BM, 32), 0, gl.float32, layout=mma)
    acc0 = gl.full((BM, 32), 0, gl.float32, layout=mma)
    acc1 = gl.full((BM, 32), 0, gl.float32, layout=mma)
    acc2 = gl.full((BM, 32), 0, gl.float32, layout=mma)
    for kg in range(NUM_GROUPS):
        scale_index = gl.full((BM, 1), kg, gl.int32, layout=mma)
        xs_acc = gl.sum(xs_smem.gather(scale_index, 1), 1)[:, None]
        weight_index = gl.full((1,), kg, gl.int32, layout=weight_layout)
        sw0 = gl.sum(ws0_smem.gather(weight_index, 0), 0)
        sw2 = gl.sum(ws2_smem.gather(weight_index, 0), 0)
        sw1 = gl.where(
            (pn * 96 + 32) // GROUP_N == pn * 96 // GROUP_N,
            sw0,
            sw2,
        )
        async_copy.wait_group(0)
        a = async_copy.load_shared_relaxed(a_smem, dot_a)
        b0 = async_copy.load_shared_relaxed(b0_smem, dot_b)
        p0 = cdna4.mfma_scaled(a, None, "e4m3", b0, None, "e4m3", zero)
        acc0 += p0 * xs_acc * sw0
        b1 = async_copy.load_shared_relaxed(b1_smem, dot_b)
        p1 = cdna4.mfma_scaled(a, None, "e4m3", b1, None, "e4m3", zero)
        acc1 += p1 * xs_acc * sw1
        b2 = async_copy.load_shared_relaxed(b2_smem, dot_b)
        if kg + 1 < NUM_GROUPS:

            gl.barrier()
            _small_stage(
                a_smem,
                b0_smem,
                b1_smem,
                b2_smem,
                a_ptr,
                b_ptr,
                a_offsets,
                b_offsets,
                a_mask,
                b_mask,
                kg + 1,
                GROUP_K,
                SXK,
                SWN,
                SWK,
            )
        p2 = cdna4.mfma_scaled(a, None, "e4m3", b2, None, "e4m3", zero)
        acc2 += p2 * xs_acc * sw2

    gl.barrier()

    first64 = gl.join(acc0.to(gl.bfloat16), acc1.to(gl.bfloat16))
    first64 = first64.permute((0, 2, 1)).reshape((BM, 64))
    output64: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    output32: gl.constexpr = gl.BlockedLayout([1, 4], [8, 8], [4, 1], [1, 0])
    first64 = gl.convert_layout(first64, output64)
    om64 = gl.arange(0, BM, layout=gl.SliceLayout(1, output64))
    on64 = gl.arange(0, 64, layout=gl.SliceLayout(0, output64))
    cdna4.buffer_store(
        ptr=Y + pm * BM * N + pn * 96,
        offsets=om64[:, None] * N + on64[None, :],
        stored_value=first64,
        cache=".wt",
    )
    last32 = gl.convert_layout(acc2.to(gl.bfloat16), output32)
    om32 = gl.arange(0, BM, layout=gl.SliceLayout(1, output32))
    on32 = gl.arange(0, 32, layout=gl.SliceLayout(0, output32))
    cdna4.buffer_store(
        ptr=Y + pm * BM * N + pn * 96 + 64,
        offsets=om32[:, None] * N + on32[None, :],
        stored_value=last32,
        cache=".wt",
    )


def fp8_a8w8_block_scaled_gemm_fn(
    x: torch.Tensor,
    x_scales: torch.Tensor,
    weight: torch.Tensor,
    weight_scales: torch.Tensor,
    *,
    out: torch.Tensor,
    group_n: int = 128,
    group_k: int = 128,
    block_m: int = 32,
    precision_config: FP8PrecisionConfig = FP8_E4M3_FN,
) -> None:

    m, k = x.shape
    n = weight.shape[0]
    bm = 64 if m <= 2048 else 128
    group_m = 1  # kbcheck variant: delivered builder picks 2 if m <= 2048 else 4
    cache = ".wt" if m <= 1024 else ".cs"
    if m == 1024 and n % 96 == 0:
        _small_kernel[(m // 64 * (n // 96),)](
            x,
            x_scales,
            weight,
            weight_scales,
            out,
            m,
            n,
            k,
            *x.stride(),
            *x_scales.stride(),
            *weight.stride(),
            *weight_scales.stride(),
            group_n,
            group_k,
            num_warps=4,
        )
        return
    if m > 1024 and m % bm == 0 and n % 192 == 0:
        _wide_kernel[(m // bm * (n // 192),)](
            x,
            x_scales,
            weight,
            weight_scales,
            out,
            m,
            n,
            k,
            *x.stride(),
            *x_scales.stride(),
            *weight.stride(),
            *weight_scales.stride(),
            group_n,
            group_k,
            bm,
            group_m,
            ".wt",
            num_warps=4,
        )
        return

    _gemm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, 128),)](
        x,
        x_scales,
        weight,
        weight_scales,
        out,
        m,
        n,
        k,
        *x.stride(),
        *x_scales.stride(),
        *weight.stride(),
        *weight_scales.stride(),
        group_n,
        group_k,
        bm,
        group_m,
        cache,
        m <= 2048,
        m != 6145,
        num_warps=4,
    )
